"""Reconcile paired Korean equity accounts and separate risk-episode, stock and fee contributions."""
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
INITIAL = 1_000_000_000
PER_POINT = INITIAL / 100
ARMS = ('full', 'fixed_half', 'reselected_half')


def receipt(path):
    fields = ('date', 'ticker', 'cash', 'equity', 'shares', 'prior_shares', 'fills', 'fees',
              'gross_pnl', 'open', 'prev_close', 'close', 'forced_exit')
    with np.load(str(path), allow_pickle=False) as data:
        return {k: data[k] for k in fields}


def exposure_periods(flags):
    previous = np.r_[False, flags[:-1]]
    episode = np.cumsum(flags & ~previous) * flags
    overnight_episode = np.r_[0, episode[:-1]]
    return episode, overnight_episode


def audit(arm):
    prices = arm['open']
    # On a day without any opening print there is no observable overnight /
    # intraday split. Keep its entire mark change with the current session.
    opening_mark = np.where(prices > 0, prices, arm['prev_close'])
    overnight = arm['prior_shares'] * (opening_mark-arm['prev_close'])
    intraday = arm['shares'] * (arm['close']-opening_mark)
    fees = abs(arm['fills']*prices)*.001
    np.testing.assert_allclose(overnight+intraday, arm['gross_pnl'], rtol=0, atol=1e-4)
    np.testing.assert_allclose(fees, arm['fees'], rtol=0, atol=1e-4)
    np.testing.assert_allclose(arm['cash'] + (arm['shares']*arm['close']).sum(axis=1), arm['equity'], rtol=0, atol=.001)
    np.testing.assert_allclose((overnight+intraday-fees).sum(axis=1), np.diff(np.r_[INITIAL,arm['equity']]), rtol=0, atol=.001)
    flags = arm['forced_exit'].astype(bool)
    episode, prior_episode = exposure_periods(flags)
    segmented = np.bincount(episode, weights=(intraday-fees).sum(axis=1))
    segmented += np.bincount(prior_episode, weights=overnight.sum(axis=1), minlength=len(segmented))
    return dict(gross=(overnight+intraday).sum(axis=0)/PER_POINT, fees=fees.sum()/PER_POINT,
                episode=segmented/PER_POINT, cash_pct=(100*arm['cash']/arm['equity']).mean(),
                risk_cash_pct=(100*arm['cash'][flags]/arm['equity'][flags]).mean(),
                value=arm['equity'], daily=np.diff(np.r_[INITIAL,arm['equity']])/PER_POINT)


def main():
    collections = {k: [] for k in ARMS}
    for pair in range(1,6):
        folder = 'pair_%02d' % pair
        baseline = receipt(HERE.parent/'results'/folder/'single.npz')
        for name in ARMS:
            data = baseline if name == 'full' else receipt(OUT/folder/(name+'.npz'))
            for k in ('date','ticker','forced_exit','open','prev_close','close'):
                np.testing.assert_array_equal(data[k], baseline[k])
            collections[name].append(audit(data))
    day = baseline['date']
    flags = baseline['forced_exit'].astype(bool)
    episode, _ = exposure_periods(flags)
    ids = sorted(set(episode)-{0})
    meta = json.loads((HERE.parents[2]/'data'/'post2020'/'metadata.json').read_text(encoding='utf-8'))
    names = {r['ticker']:r['name'] for r in meta['tickers']}
    summary = dict(start=int(day[0]), end=int(day[-1]), market_days=len(day), episodes=len(ids), arms={})
    first_open = baseline['open'][0]
    assert np.all(first_open > 0)
    initial_lots = np.floor((INITIAL / len(first_open)) / (1.001 * first_open))
    residual_cash = INITIAL - initial_lots.dot(1.001 * first_open)
    passive_nav = np.r_[INITIAL, residual_cash + baseline['close'].dot(initial_lots)]
    summary['equal_weight_buy_hold'] = dict(
        return_pct=100*(passive_nav[-1]/INITIAL-1),
        mdd_pct=100*(passive_nav/np.maximum.accumulate(passive_nav)-1).min(),
        method='Buy equal initial won budgets at first open, integer units and 0.1% entry fee; hold and mark to final close.')
    marks = np.where(baseline['open'] > 0, baseline['open'], baseline['prev_close'])
    summary['market_during_episodes'] = []
    for i in ids:
        days = np.flatnonzero(episode == i)
        start = days[0]
        next_open = days[-1] + 1
        final_mark = marks[next_open] if next_open < len(day) else baseline['close'][-1]
        summary['market_during_episodes'].append(dict(
            first=int(day[start]), last=int(day[days[-1]]),
            next_clear_open=int(day[next_open]) if next_open < len(day) else None,
            equal_weight_price_change_pct=float(100*np.mean(final_mark/marks[start]-1))))
    for name, books in collections.items():
        nav = np.array([r['value'] for r in books])
        returns = (nav[:,-1]/INITIAL - 1)*100
        with_initial = np.column_stack((np.full(5,INITIAL),nav))
        mdd = (100*(with_initial/np.maximum.accumulate(with_initial,axis=1)-1)).min(axis=1)
        summary['arms'][name] = dict(returns_pct=returns.tolist(), mean_return_pct=returns.mean(),
             sample_sd_pp=returns.std(ddof=1), mdds_pct=mdd.tolist(), mean_mdd_pct=mdd.mean(),
             mean_cash_pct=np.mean([r['cash_pct'] for r in books]), mean_risk_cash_pct=np.mean([r['risk_cash_pct'] for r in books]))
    summary['comparisons'] = {}
    for first, second in [('full','fixed_half'),('fixed_half','reselected_half'),('full','reselected_half')]:
        def delta(k):
            return np.mean([b[k]-a[k] for a,b in zip(collections[first],collections[second])],axis=0)
        gross = delta('gross')
        fee_saving = -delta('fees')
        period = delta('episode')
        total = summary['arms'][second]['mean_return_pct'] - summary['arms'][first]['mean_return_pct']
        np.testing.assert_allclose([gross.sum()+fee_saving, period.sum(), delta('daily').sum()], total, atol=1e-7)
        contributions = []
        for index in np.argsort(gross)[::-1]:
            ticker = '%06d' % baseline['ticker'][index]
            contributions.append(dict(ticker=ticker,name=names[ticker],gross_pp=gross[index]))
        summary['comparisons'][second+'_vs_'+first] = dict(total_pp=total, fee_saving_pp=fee_saving,
             gross_pp=gross.sum(), risk_open_to_next_clear_open_pp=period[1:].sum(), remainder_pp=period[0],
             episodes=[dict(first=int(day[episode==i][0]),last=int(day[episode==i][-1]),
                            trading_days=int((episode==i).sum()),net_delta_pp=period[i]) for i in ids],
             gross_stock_contribution=contributions,
             calendar_year_delta_pp={str(y):float(delta('daily')[day//10000==y].sum()) for y in np.unique(day//10000)})
    with (OUT/'attribution.json').open('w',encoding='utf-8') as file:
        json.dump(summary,file,indent=2,ensure_ascii=False,allow_nan=False)
    curves = {k:np.mean([r['value'] for r in books],axis=0) for k,books in collections.items()}
    with (OUT/'average_daily.csv').open('w',newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['date','risk_episode']+[k+'_mean_account_krw' for k in ARMS])
        writer.writerows(zip(day,episode,*(curves[k] for k in ARMS)))
    print(summary['arms'])
    print({k:(v['total_pp'],v['gross_pp'],v['fee_saving_pp'],v['risk_open_to_next_clear_open_pp'],v['remainder_pp'])
           for k,v in summary['comparisons'].items()})


if __name__ == '__main__':
    main()
