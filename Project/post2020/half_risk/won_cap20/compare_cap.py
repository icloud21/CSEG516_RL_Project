"""Reconcile the cap's incremental realized return on the five matched post-2020 accounts."""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / 'results'
INITIAL = 1_000_000_000
ARMS = ('baseline', 'won_full', 'won_half', 'cap_fixed', 'cap_selected')
LABELS = dict(baseline='기존 주수 주문 · 전량 청산', won_full='원화 주문 · 전량 청산',
              won_half='원화 주문 · 첫 경보 50% 매도', cap_fixed='원화 주문 · 첫 경보 50% 매도 · 20% 한도 (무한도 모델 고정)',
              cap_selected='원화 주문 · 첫 경보 50% 매도 · 20% 한도')


def read_account(path):
    with np.load(str(path), allow_pickle=False) as ledger:
        nav, price, shares = ledger['equity'], ledger['close'], ledger['shares']
        gross, costs = ledger['gross_pnl'], ledger['fees']
        net = gross.sum(axis=1) - costs.sum(axis=1)
        np.testing.assert_allclose(net, np.diff(np.r_[INITIAL, nav]), rtol=0, atol=.001)
        np.testing.assert_allclose(nav, ledger['cash'] + (shares*price).sum(axis=1), rtol=0, atol=.001)
        weight = 100 * shares * price / nav[:, None]
        nav = np.r_[INITIAL, nav]
        book = dict(returns=100*(nav[-1]/INITIAL-1), mdd=100*np.min(nav/np.maximum.accumulate(nav)-1),
                    gross=gross.sum(axis=0)*100/INITIAL, fee=costs.sum()*100/INITIAL,
                    mean_max_weight=weight.max(axis=1).mean(), peak_weight=weight.max(),
                    days_above_20=(weight.max(axis=1) > 20).sum(), date=ledger['date'],
                    positions=shares, fills=ledger['fills'], ticker=ledger['ticker'])
        if 'cap_blocked_shares' in ledger.files:
            opening = ledger['open']
            marks = np.where(ledger['tradable'], opening, ledger['prev_close'])
            opening_nav = ledger['prior_cash'] + (ledger['prior_shares']*marks).sum(axis=1)
            room = np.maximum(0, np.floor(.20*opening_nav[:,None]/marks) - ledger['prior_shares'])
            buys = np.maximum(book['fills'],0)
            shadow = buys + ledger['cap_blocked_shares'] - ledger['cap_extra_shares']
            bound = shadow > room
            assert np.all(buys[buys>0] <= room[buys>0]) and not np.any(bound[ledger['forced_exit']])
            book['limited_dates'] = ledger['date'][bound.any(axis=1)].tolist()
            book['limited_orders'] = int(bound.sum())
            book['first_limit'] = None
            if np.any(bound):
                day, stock = np.argwhere(bound)[0]
                book['first_limit'] = dict(date=int(ledger['date'][day]), ticker='%06d'%ledger['ticker'][stock],
                    pretrade_nav_krw=float(opening_nav[day]), opening_price=float(marks[day,stock]),
                    starting_units=int(ledger['prior_shares'][day,stock]), uncapped_buy=int(shadow[day,stock]),
                    capped_buy=int(buys[day,stock]))
        return book


def main():
    groups = {arm:[] for arm in ARMS}
    for pair in range(1,6):
        for arm in ARMS:
            book = read_account(OUT/('pair_%02d'%pair)/(arm+'.npz'))
            groups[arm].append(book)
            np.testing.assert_array_equal(book['date'],groups['baseline'][-1]['date'])
            np.testing.assert_array_equal(book['ticker'],groups['baseline'][-1]['ticker'])
        # If the winner is frozen, both accounts must agree until the first binding order.
        uncapped = groups['won_half'][-1]
        capped = groups['cap_fixed'][-1]
        changed = np.any(capped['fills']!=uncapped['fills'],axis=1)
        first_change = capped['date'][changed][:1].tolist()
        assert first_change == capped['limited_dates'][:1]
    meta = json.loads((HERE.parents[3]/'data/post2020/metadata.json').read_text(encoding='utf-8'))
    names = {obj['ticker']:obj['name'] for obj in meta['tickers']}
    result = dict(arms={},differences={})
    for arm,books in groups.items():
        returns = np.asarray([b['returns'] for b in books])
        stats = dict(returns_pct=returns.tolist(), mean_return_pct=returns.mean(),
                     sample_sd_pp=returns.std(ddof=1), mean_mdd_pct=np.mean([b['mdd'] for b in books]),
                     mean_largest_position_at_close_pct=np.mean([b['mean_max_weight'] for b in books]),
                     largest_position_at_close_pct=[b['peak_weight'] for b in books])
        if 'limited_orders' in books[0]:
            stats.update(limited_orders=[b['limited_orders'] for b in books],
                         limited_days=[len(b['limited_dates']) for b in books],
                         first_limit_per_run=[b['first_limit'] for b in books])
        result['arms'][arm] = stats
    for base, changed in [('baseline','won_full'),('won_full','won_half'),('won_half','cap_fixed'),
                          ('cap_fixed','cap_selected'),('won_half','cap_selected'),('baseline','cap_selected')]:
        pairs = list(zip(groups[base],groups[changed]))
        diff = np.array([b['returns']-a['returns'] for a,b in pairs])
        gross = np.mean([b['gross']-a['gross'] for a,b in pairs],axis=0)
        saved_fee = np.mean([a['fee']-b['fee'] for a,b in pairs])
        np.testing.assert_allclose(gross.sum()+saved_fee, diff.mean(), atol=1e-7, rtol=0)
        tickers = pairs[0][0]['ticker']
        result['differences'][changed+'_vs_'+base] = dict(
            mean_pp=diff.mean(), paired_pp=diff.tolist(), fee_saving_pp=saved_fee,
            name_gross_pp={names['%06d'%tickers[i]]:gross[i] for i in np.argsort(-gross)})
    (OUT/'cap_effect.json').write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                        allow_nan=False), encoding='utf-8')
    historical = json.loads((HERE/'paper_results'/'summary.json').read_text(encoding='utf-8'))
    with (OUT/'비교결과.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['거래 기간','전략','평균 누적수익률(%)','실행 간 표본 표준편차(%p)','평균 최대낙폭(%)',
                         '동일 기간 기존 전략 대비(%p)','1회 수익률(%)','2회 수익률(%)','3회 수익률(%)',
                         '4회 수익률(%)','5회 수익률(%)'])
        for period,metrics in [('2020-09-01 ~ 2025-12-30',result['arms']),
                               ('2016-01-05 ~ 2020-08-14',historical['summary'])]:
            for arm,row in metrics.items():
                returns = row.get('returns_pct')
                if returns is None:
                    returns = [r['metrics'][arm]['return_pct'] for r in historical['runs']]
                np.testing.assert_allclose([np.mean(returns), np.std(returns,ddof=1)],
                                           [row['mean_return_pct'],row['sample_sd_pp']])
                writer.writerow([period, LABELS[arm], row['mean_return_pct'], row['sample_sd_pp'],
                                 row['mean_mdd_pct'], row['mean_return_pct']-metrics['baseline']['mean_return_pct'],
                                 *returns])


if __name__ == '__main__':
    main()
