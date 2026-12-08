"""Recalculate paired-seed and paired-date intervals for the four next-open accounts."""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evidence"))
from verify_report import PAIR_COLS, SEEDS, START, T_DF4, account_metrics, market_time_interval, trajectories


TABLE = ROOT / "reports/next-open-crossover-intervals.csv"
STEPS = (("share", "fixed"), ("fixed", "reselected"), ("reselected", "won"), ("share", "won"))
FIELDS = ("period", "from_arm", "to_arm", "mean_change_pp", "seeds_improved", "seed_ci_low_pp",
          "seed_ci_high_pp", "block20_ci_low_pp", "block20_ci_high_pp")


def interval_rows():
    rows = []
    for period in ("early", "late"):
        dates, controls = trajectories("open_%s_10bp" % period, period, PAIR_COLS + ["hold"])
        new_cols = ["%s_%d" % (arm, seed) for seed in SEEDS for arm in ("fixed", "reselected")]
        new_dates, cross = trajectories("open_cross_" + period, period, new_cols)
        np.testing.assert_array_equal(new_dates, dates)
        accounts = {"share": controls[:, :5], "fixed": cross[:, ::2], "reselected": cross[:, 1::2],
                    "won": controls[:, 5:10]}
        for left, right in STEPS:
            levels = np.column_stack([accounts[left], accounts[right]])
            total_returns, _ = account_metrics(levels)
            changes = total_returns[5:] - total_returns[:5]
            mean = changes.mean()
            margin = T_DF4 * changes.std(ddof=1) / np.sqrt(len(SEEDS))
            daily_logs = np.diff(np.log(np.vstack([np.full(levels.shape[1], START), levels])), axis=0)
            lo, hi = market_time_interval(daily_logs, block=20, draws=20000)
            rows.append((period, left, right, mean, int((changes > 0).sum()), mean-margin, mean+margin, lo, hi))
    return rows


def verify_intervals():
    actual = interval_rows()
    with TABLE.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        if tuple(next(reader)) != FIELDS:
            raise ValueError("Unexpected next-open crossover interval columns")
        stored = list(reader)
    if len(stored) != len(actual):
        raise ValueError("Missing or additional next-open crossover intervals")
    for computed, published in zip(actual, stored):
        if tuple(published[:3]) != computed[:3]:
            raise ValueError("Unexpected period or order-sizing contrast")
        np.testing.assert_allclose(np.asarray(published[3:], dtype=float), computed[3:], atol=1e-7, rtol=0)
    print("Verified eight next-open crossover comparisons from daily accounts (five seeds; 20-day blocks).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate the published table; default is read-only verification")
    args = parser.parse_args()
    if args.write:
        with TABLE.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(FIELDS)
            writer.writerows(interval_rows())
    else:
        verify_intervals()
