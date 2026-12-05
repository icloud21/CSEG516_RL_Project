"""Fresh inference on the authors' notebook calendar, compared with the archived ledgers."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

OUT = Path(__file__).resolve().parent
PAPER_DIR = OUT.parents[1]
sys.path.insert(0, str(PAPER_DIR))
import paper_comparison as experiment
from paper_comparison import np

CASES = ('half_notional', 'full_notional')


def rerun_history(run):
    for case in CASES:
        experiment.RESULT_FOLDERS[case] = str(OUT / case)
    return experiment.run_one((run, 'half_notional', experiment.PRIMARY_BANK))


def main():
    historical = {case:experiment.output_folder(case, experiment.PRIMARY_BANK) for case in CASES}
    with ProcessPoolExecutor(max_workers=5) as pool:
        all_runs = list(pool.map(rerun_history, range(1,6)))
    details = {}
    for case in CASES:
        experiment.RESULT_FOLDERS[case] = str(OUT / case)
        runs = [r[case] for r in all_runs]
        experiment.summarize(case, runs, experiment.PRIMARY_BANK)
        combined = json.loads((OUT/case/'paper.json').read_text())
        original = json.loads((historical[case]/'paper.json').read_text())
        assert combined == original, 'Historical scores, choices or metrics differed'
        for run in range(1,6):
            filename = 'paper_run_%02d.npz' % run
            with np.load(str(historical[case]/filename)) as old, np.load(str(OUT/case/filename)) as new:
                assert set(old.files) == set(new.files)
                for name in new.files:
                    np.testing.assert_array_equal(old[name], new[name], err_msg=name)
                assert len(new['dates']) == 1134 and new['dates'][0] == 20160105 and new['dates'][-1] == 20200814
        details[case] = combined
    summary = details['half_notional']['summary'].copy()
    summary['full_notional'] = details['full_notional']['summary']['full_notional']
    out = dict(runs=5, first=20160105,last=20200814, sessions=1134,
               prior_ledger_parity='exact for all dates, tickers, NAV, stock P&L, commissions, positions and risk flags',
               prior_model_selection_parity='exact for all scores, winners and metrics',
               summary=summary)
    (OUT/'verification.json').write_text(json.dumps(out, indent=2, allow_nan=False), encoding='utf-8')
    with (OUT/'returns.csv').open('w',newline='',encoding='utf-8-sig') as file:
        writer=csv.writer(file)
        writer.writerow(['run','baseline_pct','won_full_pct','won_half_pct','baseline_mdd_pct','won_full_mdd_pct','won_half_mdd_pct'])
        for primary,secondary in zip(details['half_notional']['runs'],details['full_notional']['runs']):
            arms=[primary['metrics']['full'], secondary['metrics']['full_notional'],primary['metrics']['half_notional']]
            writer.writerow([primary['run']]+[s[key] for key in ('return_pct','mdd_pct') for s in arms])
    print('All five reruns match the archived portfolios exactly.')


if __name__ == '__main__':
    main()
