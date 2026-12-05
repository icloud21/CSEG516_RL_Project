"""Replay one-time half-sale risk episodes in five matched, continuous accounts."""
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
from analyze import account
from train import selected
from episode_env import HalfEnv
import numpy as np

STREAMS = (1, 4, 7, 10, 13)
OUT = HERE / 'results'
ARMS = ('fixed_half', 'reselected_half')
FIELDS = ('date','equity','cash','prior_cash','prior_equity','prior_shares','shares','fills',
          'fees','gross_pnl','open','prev_close','close','forced_exit','episode_start',
          'tradable','votes','order','fold','winner')


def inspect_weights(bank, stream, fold, market, panel_hash):
    path = Path('stream_%02d' % stream) / ('fold_%02d' % fold)
    folder = bank / path
    meta = json.loads((folder/'fold.json').read_text())
    base = json.loads((POST/'runs'/path/'fold.json').read_text())
    for key in ('training','train_dates','validation_dates','trade_dates','panel_sha256',
                'stream','fold','turbulence_threshold'):
        assert meta[key] == base[key], (key,folder)
    assert meta['panel_sha256'] == panel_hash and meta['selected_sha256'] == sha(folder/'selected.zip')
    scores = {k:(float('nan') if v is None else v) for k,v in meta['scores'].items()}
    assert selected(scores) == meta['winner']
    dates = meta['trade_dates']
    start = market.index(dates[0])
    stop = start + len(dates)
    assert market.dates[start:stop].tolist() == dates
    return folder, meta, start, stop


def replay_fold(market, bank, stream, fold, portfolio, episode, panel_hash,
                env_class=HalfEnv, won_orders=False, full_gate=False):
    folder, meta, start, stop = inspect_weights(bank, stream, fold, market, panel_hash)
    threshold = meta['turbulence_threshold']
    env = env_class(market,start,stop,threshold,previous_state=portfolio,previous_episode=episode)
    obs = env.reset()
    old_risk, pending = (False,np.zeros(len(market.tickers),dtype=np.int64)) if episode is None else episode
    old_risk = bool(old_risk)
    pending = np.asarray(pending).copy()
    model = MODELS[meta['winner']].load(str(folder/'selected.zip'), n_cpu_tf_sess=1)
    ledger = {key:[] for key in FIELDS}
    try:
        for day in range(start,stop):
            prev_shares = env.shares.copy()
            prior_cash = env.cash
            prior_equity = env.value
            vote = model.predict(obs,deterministic=True)[0]
            obs, _, done, _ = env.step(vote)
            opening, prev_close, close = market.opens[day], market.prices[day-1], market.prices[day]
            active = bool(market.turbulence[day-1] >= threshold)
            onset = active and not old_risk
            assert env.day == day and done == (day+1 == stop)
            assert bool(env.liquidate) == active and bool(env.first_alert) == onset
            tradable = market.tradable[day]
            fills = env.shares-prev_shares
            order = (vote*10).astype(np.int16)
            if active:
                if full_gate:
                    delivered = np.where(tradable,prev_shares,0)
                else:
                    if onset:
                        pending = prev_shares//2
                    delivered = np.where(tradable,pending,0)
                    pending -= delivered
                np.testing.assert_array_equal(fills, -delivered)
            else:
                pending.fill(0)
                signed_qty = order.astype(np.int64)
                if won_orders:
                    quantity = np.floor(np.abs(signed_qty)*prev_close.mean()/prev_close).astype(np.int64)
                    signed_qty = np.sign(signed_qty)*quantity
                expected_sales = -np.minimum(np.maximum(-signed_qty,0),prev_shares)*tradable
                np.testing.assert_array_equal(np.minimum(fills,0), expected_sales)
                assert np.all(np.maximum(fills,0) <= np.where((order>3) & tradable,signed_qty,0))
            old_risk = active
            fees = FEE * abs(fills) * opening
            gross = prev_shares * (close-prev_close) + fills * (close-opening)
            assert not np.any(fills[~tradable]) and env.cash >= -1e-5 and not np.any(env.shares < 0)
            assert abs(prior_cash-env.cash-np.dot(fills,opening)-fees.sum()) < .001
            assert abs(env.value-prior_equity-gross.sum()+fees.sum()) < .001
            values = (market.dates[day],env.value,env.cash,prior_cash,prior_equity,prev_shares,
                      env.shares.copy(),fills,fees,gross,opening,prev_close,close,active,onset,
                      tradable,vote[None,:],order,fold,meta['winner'])
            for key,value in zip(FIELDS,values):
                ledger[key].append(value)
    finally:
        model.sess.close()
    final_flag, final_pending = env.episode_state()
    assert final_flag == old_risk
    np.testing.assert_array_equal(final_pending,pending)
    return {key:np.asarray(values) for key,values in ledger.items()}, env.render(), env.episode_state()


def write_arm(market, stream, arm, chunks):
    pair = STREAMS.index(stream)+1
    dest = OUT/('pair_%02d' % pair)
    dest.mkdir(parents=True,exist_ok=True)
    data = {k:np.concatenate([c[k] for c in chunks]) for k in FIELDS}
    data['ticker'] = market.tickers
    save_npz(dest/(arm+'.npz'),data)
    return data


def check_baseline(market, dates):
    start = market.index(dates[0])
    stop = market.index(dates[-1])+1
    for pair in range(1,6):
        _,b = account(POST/'results'/('pair_%02d'%pair)/'single.npz', dates)
        for key, actual in (('open',market.opens[start:stop]),('close',market.prices[start:stop]),
                            ('prev_close',market.prices[start-1:stop-1]),('tradable',market.tradable[start:stop])):
            np.testing.assert_array_equal(b[key],actual)
        risk = market.turbulence[start-1:stop-1] >= b['threshold']
        np.testing.assert_array_equal(risk,b['forced_exit'])
        np.testing.assert_array_equal(b['fills'][risk],-b['prior_shares'][risk]*b['tradable'][risk])


def metrics(a):
    nav = np.r_[INITIAL_CASH,a['equity']]
    return dict(return_pct=float(100*(nav[-1]/nav[0]-1)),
                mdd_pct=float(100*(nav/np.maximum.accumulate(nav)-1).min()),
                mean_cash_pct=float(100*np.mean(a['cash']/a['equity'])),
                fees_pp=float(100*a['fees'].sum()/INITIAL_CASH))


def summarize(dates):
    arms=['full']
    for arm in ARMS:
        if all((OUT/('pair_%02d'%pair)/(arm+'.npz')).is_file() for pair in range(1,6)):
            arms.append(arm)
    rows=[]
    for pair,stream in enumerate(STREAMS,1):
        for arm in arms:
            folder='pair_%02d'%pair
            path=(POST/'results'/folder/'single.npz' if arm=='full' else OUT/folder/(arm+'.npz'))
            _,a=account(path, dates)
            if arm=='full':
                baseline_risk=a['forced_exit']
            else:
                np.testing.assert_array_equal(baseline_risk,a['forced_exit'])
                np.testing.assert_array_equal(a['episode_start'],baseline_risk & ~np.r_[False,baseline_risk[:-1]])
            np.testing.assert_allclose(a['fees'],FEE*np.abs(a['fills'])*a['open'],rtol=0,atol=.001)
            np.testing.assert_allclose(a['gross_pnl'],a['prior_shares']*(a['close']-a['prev_close'])
                                       +a['fills']*(a['close']-a['open']),rtol=0,atol=.001)
            rows.append(dict(pair=pair,stream=stream,arm=arm,**metrics(a)))
    summary=dict(first=int(dates[0]),last=int(dates[-1]),sessions=len(dates),
                 risk_days=int(baseline_risk.sum()),episodes=int(np.sum(baseline_risk & ~np.r_[False,baseline_risk[:-1]])))
    for arm in arms:
        subset=[row for row in rows if row['arm']==arm]
        returns=[r['return_pct'] for r in subset]
        summary[arm]=dict(mean_return_pct=float(np.mean(returns)),sample_sd_pp=float(np.std(returns,ddof=1)),
                          mean_mdd_pct=float(np.mean([r['mdd_pct'] for r in subset])),
                          mean_cash_pct=float(np.mean([r['mean_cash_pct'] for r in subset])),
                          fees_pp=float(np.mean([r['fees_pp'] for r in subset])))
    output=OUT/'summary.json'
    output.with_suffix('.tmp').write_text(json.dumps(summary, indent=2,allow_nan=False))
    output.with_suffix('.tmp').replace(output)
    output=OUT/'paired_runs.csv'
    with output.with_suffix('.tmp').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output.with_suffix('.tmp').replace(output)
    print(json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arm',choices=ARMS)
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    market=OpenMarket(DEFAULT_PANEL)
    dates=market.dates[market.index(20200901):market.index(20251230)+1]
    check_baseline(market,dates)
    print('Verified original full-gate ledgers.',flush=True)
    bank=(POST if args.arm=='fixed_half' else HERE)/'runs'
    panel_hash=sha(DEFAULT_PANEL)
    chunks={s:[] for s in STREAMS}
    states={s:None for s in STREAMS}
    episodes={s:None for s in STREAMS}
    while any(len(c)<21 for c in chunks.values()):
        advanced=False
        for stream in STREAMS:
            fold=len(chunks[stream])+1
            if fold>21:
                continue
            meta=bank/('stream_%02d'%stream)/('fold_%02d'%fold)/'fold.json'
            if not meta.is_file():
                if args.follow:
                    continue
                raise FileNotFoundError(meta)
            ledger,states[stream],episodes[stream]=replay_fold(market,bank,stream,fold,states[stream],episodes[stream],panel_hash)
            chunks[stream].append(ledger)
            advanced=True
            if fold == 21:
                data=write_arm(market,stream,args.arm,chunks[stream])
                print(args.arm,stream,metrics(data),flush=True)
        if not advanced:
            time.sleep(15)
    summarize(dates)


if __name__=='__main__':
    main()
