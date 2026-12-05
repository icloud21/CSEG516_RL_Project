"""Replay matched raw and scaled KOSPI single-policy runs and check their accounts."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
POST = HERE.parent
sys.path.insert(0, str(POST))

from evaluate import DEFAULT_PANEL, FEE, INITIAL_CASH, MODELS, OpenMarket, save_npz, sha
import numpy as np
from analyze import account
from scaled_observation import FoldScale, ScaledEnv
from train import selected

STREAMS = (1, 4, 7, 10, 13)
RESULTS = HERE / 'results'


def inspect_fold(stream, fold, market, panel_sha):
    folder = Path('stream_%02d' % stream) / ('fold_%02d' % fold)
    base = POST / 'runs' / folder
    test = HERE / 'runs' / folder
    raw_meta = json.loads((base / 'fold.json').read_text())
    meta = json.loads((test / 'fold.json').read_text())
    for key in ('stream', 'fold', 'train_dates', 'validation_dates', 'trade_dates',
                'training', 'turbulence_threshold', 'panel_sha256'):
        assert raw_meta[key] == meta[key], (key, stream, fold)
    for meta_i, folder_i in ((raw_meta, base), (meta, test)):
        assert meta_i['panel_sha256'] == panel_sha
        assert meta_i['selected_sha256'] == sha(folder_i / 'selected.zip')
        scores = {k: (v if v is not None else float('nan')) for k, v in meta_i['scores'].items()}
        assert meta_i['winner'] == selected(scores)
    valid = market.index(meta['validation_dates'][0])
    start = market.index(meta['trade_dates'][0])
    stop = start + len(meta['trade_dates'])
    assert start - valid == 63 and 0 < stop - start <= 63
    assert meta['train_dates'] == [int(market.dates[1]), int(market.dates[valid-1])]
    np.testing.assert_array_equal(market.dates[valid:start], meta['validation_dates'])
    np.testing.assert_array_equal(market.dates[start:stop], meta['trade_dates'])
    scale = FoldScale.fit(market, valid)
    assert scale.sha256 == meta['scale_sha256']
    assert [scale.first_date, scale.last_date] == meta['scale_fit_dates']
    assert scale.fit_count == meta['scale_fit_count'] == valid - 1
    return meta, test / 'selected.zip', scale, start, stop


def verify_ledger(market, start, stop, ledger, initial_cash, initial_shares, threshold):
    shares = ledger['shares']
    cash = ledger['cash']
    nav = ledger['nav']
    fills = ledger['fills']
    prior = np.vstack([initial_shares, shares[:-1]])
    prior_cash = np.r_[initial_cash, cash[:-1]]
    opening = market.opens[start:stop]
    closing = market.prices[start:stop]
    prior_prices = market.prices[start-1:stop-1]
    tradable = market.tradable[start:stop]
    charges = FEE * np.abs(fills * opening).sum(axis=1)
    np.testing.assert_array_equal(shares, prior + fills)
    np.testing.assert_array_equal(ledger['forced_exit'], market.turbulence[start-1:stop-1] >= threshold)
    np.testing.assert_array_equal(fills[~tradable], 0)
    assert np.all(shares >= 0) and np.all(cash >= -1e-6) and np.isfinite(nav).all()
    np.testing.assert_allclose(cash, prior_cash - (fills * opening).sum(axis=1) - charges, rtol=0, atol=.001)
    np.testing.assert_allclose(nav, cash + (shares * closing).sum(axis=1), rtol=0, atol=.001)
    # Overnight price changes accrue to yesterday's holders. Intraday changes on
    # the executed position and the fees then account for the rest of today's P&L.
    prior_nav = prior_cash + (prior * prior_prices).sum(axis=1)
    pnl = prior * (closing - prior_prices) + fills * (closing - opening)
    np.testing.assert_allclose(nav-prior_nav, pnl.sum(axis=1)-charges, rtol=0, atol=.001)
    signals = ledger['order']
    expected_sells = np.where(ledger['forced_exit'][:, None], -prior,
                              np.maximum(-prior, np.minimum(signals, 0))) * tradable
    np.testing.assert_array_equal(np.minimum(fills, 0), expected_sells)
    max_buys = np.where((signals > 3) & ~ledger['forced_exit'][:, None] & tradable, signals, 0)
    assert np.all(np.maximum(fills, 0) <= max_buys)
    return charges


def scaled_fold(market, stream, fold, previous, panel_hash):
    meta, path, scale, start, stop = inspect_fold(stream, fold, market, panel_hash)
    folder = RESULTS / 'ledgers' / ('stream_%02d' % stream)
    folder.mkdir(exist_ok=True, parents=True)
    ledger_path = folder / ('fold_%02d.npz' % fold)
    threshold = meta['turbulence_threshold']
    env = ScaledEnv(market, start, stop, threshold, previous_state=previous, scale=scale)
    obs = env.reset()
    initial_cash = env.cash
    initial_shares = env.shares.copy()
    keys = ('date', 'nav', 'cash', 'shares', 'fills', 'order', 'forced_exit')
    receipt = [sha(path.parent / 'fold.json'), panel_hash, sha(Path(__file__)), sha(HERE/'scaled_observation.py')]
    if ledger_path.is_file():
        with np.load(str(ledger_path), allow_pickle=False) as f:
            if f['receipt'].tolist() != receipt:
                raise ValueError('Checkpoint differs from evaluation inputs: {}'.format(ledger_path))
            ledger = {key: f[key] for key in keys}
            state = f['end_state']
    else:
        model = MODELS[meta['winner']].load(str(path), n_cpu_tf_sess=1)
        ledger = {key: [] for key in keys}
        try:
            for day in range(start, stop):
                before = env.shares.copy()
                actions, _ = model.predict(obs, deterministic=True)
                obs, _, done, _ = env.step(actions)
                assert done == (day+1 == stop) and env.day == day
                fields = (market.dates[day], env.value, env.cash, env.shares.copy(),
                          env.shares-before, (10*actions).astype(np.int16), env.liquidate)
                for key, value in zip(keys, fields):
                    ledger[key].append(value)
        finally:
            model.sess.close()
        ledger = {key: np.asarray(value) for key, value in ledger.items()}
        state = np.asarray(env.render())
    charges = verify_ledger(market, start, stop, ledger, initial_cash, initial_shares, threshold)
    np.testing.assert_array_equal(ledger['date'], meta['trade_dates'])
    np.testing.assert_array_equal(state[31:61], ledger['shares'][-1])
    np.testing.assert_array_equal(state[1:31], market.prices[stop-1])
    assert state[0] == ledger['cash'][-1]
    if not ledger_path.is_file():
        save_npz(ledger_path, dict(ledger, receipt=receipt, end_state=state))
    return dict(ledger, fees=charges, fold=np.full(stop-start, fold)), state


def metrics(nav):
    nav = np.r_[INITIAL_CASH, nav]
    return float(100*(nav[-1]/nav[0]-1)), float(100*(nav/np.maximum.accumulate(nav)-1).min())


def write_csv(path, fields, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(fields)
        w.writerows(rows)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--follow', action='store_true', help='wait for the current training job')
    args = parser.parse_args()
    market = OpenMarket(DEFAULT_PANEL)
    panel_hash = sha(DEFAULT_PANEL)
    config = json.loads((POST/'runs'/'config.json').read_text())
    assert panel_hash == config['panel_sha256'] and config['env_sha256'] == sha(POST/'market_env.py')
    start = market.index(config['start'])
    stop = market.index(config['last']) + 1
    dates = market.dates[start:stop]
    assert (len(dates), config['folds']) == (1307, 21)
    all_parts = {s: [] for s in STREAMS}
    states = {s: None for s in STREAMS}
    raw = {}
    for pair, stream in enumerate(STREAMS, 1):
        _, data = account(POST/'results'/('pair_%02d' % pair)/'single.npz', dates)
        np.testing.assert_array_equal(data['open'], market.opens[start:stop])
        np.testing.assert_array_equal(data['close'], market.prices[start:stop])
        np.testing.assert_array_equal(data['tradable'], market.tradable[start:stop])
        np.testing.assert_array_equal(data['prev_close'], market.prices[start-1:stop-1])
        np.testing.assert_array_equal(data['forced_exit'], market.turbulence[start-1:stop-1] >= data['threshold'])
        data['nav'] = data['equity']
        charges = verify_ledger(market,start,stop,data,INITIAL_CASH,np.zeros(30),data['threshold'])
        raw[stream] = dict(nav=data['nav'], cash=data['cash'], forced_exit=data['forced_exit'], fees=charges)
    print('Verified original opening prices, trading calendars, gates and daily accounts (5 x 1307).', flush=True)
    while any(len(parts) < config['folds'] for parts in all_parts.values()):
        progressed = False
        for stream in STREAMS:
            fold = len(all_parts[stream]) + 1
            if fold > config['folds']:
                continue
            meta = HERE/'runs'/('stream_%02d' % stream)/('fold_%02d' % fold)/'fold.json'
            if not meta.is_file():
                if args.follow:
                    continue
                raise FileNotFoundError(str(meta))
            part, states[stream] = scaled_fold(market, stream, fold, states[stream], panel_hash)
            all_parts[stream].append(part)
            progressed = True
            print('Verified scaled stream {} fold {}/{}.'.format(stream,fold,config['folds']), flush=True)
        if not progressed:
            time.sleep(20)

    daily = []
    per_run = []
    for pair, stream in enumerate(STREAMS, 1):
        base = raw[stream]
        parts = all_parts[stream]
        new = {key: np.concatenate([a[key] for a in parts])
               for key in ('date','fold','cash','nav','fees','forced_exit')}
        np.testing.assert_array_equal(new['date'], dates)
        np.testing.assert_array_equal(new['forced_exit'], base['forced_exit'])
        raw_return, raw_mdd = metrics(base['nav'])
        scaled_return, scaled_mdd = metrics(new['nav'])
        per_run.append((pair,stream,raw_return,scaled_return,scaled_return-raw_return,
                        raw_mdd,scaled_mdd,scaled_mdd-raw_mdd))
        for i, date in enumerate(dates):
            daily.append((pair,stream,new['fold'][i],date,base['nav'][i],new['nav'][i],base['cash'][i],
                          new['cash'][i],int(new['forced_exit'][i]),base['fees'][i],new['fees'][i]))
    write_csv(RESULTS/'paired_daily.csv', ('pair','stream','fold','date','raw_nav','scaled_nav','raw_cash',
              'scaled_cash','forced_exit','raw_fee_krw','scaled_fee_krw'), daily)
    write_csv(RESULTS/'paired_runs.csv', ('pair','stream','raw_return_pct','scaled_return_pct',
              'return_difference_pp','raw_max_drawdown_pct','scaled_max_drawdown_pct','max_drawdown_difference_pp'), per_run)
    summary = dict(start=config['start'],last=config['last'],trading_days=len(dates),folds=config['folds'],
                   paired_streams=STREAMS,starting_cash_krw=INITIAL_CASH,forced_exit_days=int(new['forced_exit'].sum()))
    values = np.asarray(per_run)
    for label, ri, di in (('raw', 2, 5), ('scaled', 3, 6)):
        summary[label] = dict(mean_return_pct=values[:,ri].mean(), sample_sd_pp=values[:,ri].std(ddof=1),
                              mean_max_drawdown_pct=values[:,di].mean())
    summary['difference'] = {key: summary['scaled'][key] - summary['raw'][key] for key in summary['raw']}
    summary['pairs_with_higher_return'] = int((values[:,4] > 0).sum())
    path = RESULTS/'summary.json'
    path.with_suffix('.tmp').write_text(json.dumps(summary, indent=2,allow_nan=False))
    path.with_suffix('.tmp').replace(path)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
