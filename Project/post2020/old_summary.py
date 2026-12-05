"""Summarize archived matched observations after reconciling each account."""
import json
from pathlib import Path

import numpy as np


def summarize():
    root = Path(__file__).resolve().parent / 'results'
    books = [json.loads((root / name).read_text()) for name in ('old_author_results.json', 'old_author_results_tf154_cpu_repeat.json')]
    tickers = books[0]['tickers']
    assert all(b['tickers'] == tickers for b in books)
    records = [r for b in books for r in b['records']]
    arms = {}
    for n, label in ((1, 'single'), (3, 'median')):
        arm = [r for r in records if len(r['group']) == n]
        assert len(arm) == (10 if n == 1 else 20)
        gross = np.mean([r['gross'] for r in arm], axis=0) / 1e7
        fees = np.mean([r['fees'] for r in arm], axis=0) / 1e7
        weights = np.mean([np.asarray(r['position_days']) / r['trade_days'] for r in arm], axis=0) * 100
        arm_summary = dict(return_pct=float(sum(gross-fees)), gross_pp=gross.tolist(), fees_pp=fees.tolist(),
                           fee_pp=float(sum(fees)), mean_fills=float(np.mean([r['fills'] for r in arm])),
                           mean_cash_pct=float(100*np.mean([r['daily_cash']/r['trade_days'] for r in arm])),
                           average_weights_pct=weights.tolist())
        arms[label] = arm_summary
    sizes = [r for r in records if len(r['group']) == 3]
    arms['changed_vs_first_pct'] = 100*sum(r['changed_vs_member1'] for r in sizes)/sum(r['order_slots'] for r in sizes)
    diff = np.array(arms['median']['gross_pp'])-arms['single']['gross_pp']
    arms['stock_gross_difference_pp'] = {str(tickers[i]).zfill(6):float(diff[i]) for i in np.argsort(diff)[::-1]}
    arms['fee_saving_pp'] = arms['single']['fee_pp']-arms['median']['fee_pp']
    arms['total_improvement_pp'] = arms['median']['return_pct']-arms['single']['return_pct']
    np.testing.assert_allclose(diff.sum()+arms['fee_saving_pp'], arms['total_improvement_pp'])
    (root/'old_summary.json').write_text(json.dumps(arms, indent=2))
    for k in ('changed_vs_first_pct','stock_gross_difference_pp','fee_saving_pp','total_improvement_pp'):
        print(k, arms[k])
    for name in ('single','median'):
        a=arms[name]
        print(name, [a[k] for k in ('return_pct','mean_cash_pct','mean_fills','fee_pp')])


if __name__ == '__main__':
    summarize()
