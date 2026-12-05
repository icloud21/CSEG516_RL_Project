"""Evaluate the SMA filter and won-sized orders with winners validated under that same rule."""
import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from attribution import audit
from cap_overlay import TrendFullEnv, TrendHalfEnv, WonFullEnv, WonHalfEnv
from evaluate_half import (DEFAULT_PANEL, FIELDS, OUT, POST, STREAMS, OpenMarket,
                           account, check_baseline, metrics, np, replay_fold, save_npz, sha)

ENVS = {'half_sma200':TrendHalfEnv, 'half_won_orders':WonHalfEnv,
        'full_sma200':TrendFullEnv, 'full_won_orders':WonFullEnv}


@dataclass
class ForwardAccount:
    portfolio: object = None
    episode: object = None
    folds: list = field(default_factory=list)


def run_next(market, bank, variant, stream, track, panel_hash):
    fold = len(track.folds) + 1
    ledger, track.portfolio, track.episode = replay_fold(
        market, bank, stream, fold, track.portfolio, track.episode, panel_hash,
        ENVS[variant], won_orders=variant.endswith('_won_orders'), full_gate=variant.startswith('full_'))
    if variant.endswith('_sma200'):
        indices = np.searchsorted(market.dates,ledger['date'])-1
        trailing = np.array([market.prices[j-199:j+1].mean(axis=0) for j in indices])
        assert np.all(ledger['fills'][ledger['prev_close'] < trailing] <= 0)
    track.folds.append(ledger)
    if len(track.folds) == 21:
        result = {key:np.concatenate([part[key] for part in track.folds]) for key in FIELDS}
        result['ticker'] = market.tickers
        destination = OUT / ('reselected_'+variant)
        destination.mkdir(exist_ok=True)
        pair = STREAMS.index(stream)+1
        save_npz(destination/('pair_%02d.npz'%pair), result)
        print(variant, stream, metrics(result), flush=True)


def compare(before, after):
    delta_gross = np.mean([b['gross']-a['gross'] for a,b in zip(before,after)],axis=0)
    savings = np.mean([a['fees']-b['fees'] for a,b in zip(before,after)])
    periods = np.mean([b['episode']-a['episode'] for a,b in zip(before,after)],axis=0)
    paired = np.array([(b['value'][-1]-a['value'][-1])/1e7 for a,b in zip(before,after)])
    np.testing.assert_allclose([periods.sum(),delta_gross.sum()+savings],paired.mean(),atol=1e-7)
    return dict(mean_delta_pp=paired.mean(),paired_delta_pp=paired.tolist(),
                gross_delta_pp=delta_gross.sum(),fee_savings_pp=savings,
                risk_open_until_next_clear_open_pp=periods[1:].sum(),
                outside_risk_episodes_pp=periods[0],by_ticker_gross_pp=delta_gross.tolist())


def summarize(variant, dates):
    destination = OUT/('reselected_'+variant)
    names = ('full','fixed_half','fixed_overlay','reselected_overlay')
    summaries = {name:[] for name in names}
    journals = {name:[] for name in names}
    folds_changed = []
    for pair in range(1,6):
        filename = 'pair_%02d'%pair
        paths = [POST/'results'/filename/'single.npz', OUT/filename/'fixed_half.npz',
                 OUT/('fixed_'+variant)/(filename+'.npz'), destination/(filename+'.npz')]
        for name,path in zip(names,paths):
            _, ledger = account(path,dates)
            if name == 'full':
                common = {k:ledger[k] for k in ('date','ticker','forced_exit','open','prev_close','close')}
            for k,vec in common.items():
                np.testing.assert_array_equal(ledger[k],vec)
            summaries[name].append(metrics(ledger))
            journals[name].append(audit(ledger))
            if name == 'fixed_overlay':
                fixed_winners = ledger['winner'].copy()
            if name == 'reselected_overlay':
                indices = np.r_[True,np.diff(ledger['fold'])!=0]
                folds_changed.append(int(np.sum(fixed_winners[indices]!=ledger['winner'][indices])))
    summary = {}
    for name,rows in summaries.items():
        returns = np.array([r['return_pct'] for r in rows])
        summary[name] = dict(mean_return_pct=returns.mean(),sample_sd_pp=returns.std(ddof=1),
                             mean_mdd_pct=np.mean([r['mdd_pct'] for r in rows]),
                             mean_cash_pct=np.mean([r['mean_cash_pct'] for r in rows]),
                             mean_fees_pp=np.mean([r['fees_pp'] for r in rows]),
                             paired_details=rows)
    effects = {}
    for before, after in [('full','reselected_overlay'),('full','fixed_overlay'),('fixed_half','fixed_overlay'),
                          ('fixed_overlay','reselected_overlay'),('fixed_half','reselected_overlay')]:
        effects[after+'_vs_'+before] = compare(journals[before],journals[after])
    output = dict(variant=variant, first=int(dates[0]),last=int(dates[-1]),sessions=len(dates),
                  tickers=['%06d'%v for v in common['ticker']], summary=summary, comparisons=effects,
                  folds_with_different_winner_by_seed=folds_changed)
    tmp = destination/'summary.tmp'
    tmp.write_text(json.dumps(output,indent=2,allow_nan=False))
    tmp.replace(destination/'summary.json')
    print(variant, {k:v['mean_return_pct'] for k,v in summary.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sma-bank',type=Path,required=True)
    parser.add_argument('--won-bank',type=Path,required=True)
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--full-gate',action='store_true',help='use full liquidation on risk days')
    args = parser.parse_args()
    gate = 'full_' if args.full_gate else 'half_'
    banks = {gate+'sma200':args.sma_bank, gate+'won_orders':args.won_bank}
    market = OpenMarket(DEFAULT_PANEL)
    dates = market.dates[market.index(20200901):market.index(20251230)+1]
    check_baseline(market,dates)
    panel_hash = sha(DEFAULT_PANEL)
    tracks = {(variant,s):ForwardAccount() for variant in banks for s in STREAMS}
    completed = set()
    while len(completed) < len(banks):
        progressed = False
        for (variant,stream),track in tracks.items():
            if len(track.folds) == 21:
                continue
            fold = len(track.folds)+1
            meta = banks[variant]/('stream_%02d'%stream)/('fold_%02d'%fold)/'fold.json'
            if not meta.is_file():
                if args.follow:
                    continue
                raise FileNotFoundError(meta)
            run_next(market,banks[variant],variant,stream,track,panel_hash)
            progressed = True
            if all(len(tracks[variant,s].folds)==21 for s in STREAMS):
                summarize(variant,dates)
                completed.add(variant)
        if not progressed and len(completed)!=len(banks):
            time.sleep(10)

if __name__ == '__main__':
    main()
