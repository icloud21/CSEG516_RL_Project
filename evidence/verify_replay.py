"""Compare newly generated policy accounts against the report's archived daily NAVs."""
import argparse
import csv
from pathlib import Path

import numpy as np

from verify_report import PAIR_COLS, check_integrity, trajectories


def compare(stage, root):
    if stage == "close":
        scenarios = [("notebook", "notebook_close", root / "results/close_nav")]
    else:
        fee = "10bp" if stage == "open" else "30bp"
        directory = "next_open/results" if stage == "open" else "cost_sensitivity/replayed_30bp"
        scenarios = [(period, "open_%s_%s" % (period, fee), root / directory / case)
                     for period, case in (("early", "early_sensitivity"), ("late", "late_strict"))]
    for period, reference, output in scenarios:
        columns = PAIR_COLS + (["hold"] if stage == "open" else [])
        dates, nav = trajectories(reference, period, columns)
        max_error = 0.0
        for column, label in enumerate(PAIR_COLS):
            arm, seed = label.split("_")
            if stage == "close":
                with (output / (label + ".csv")).open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                actual_dates = [int(row["date"]) for row in rows]
                actual_nav = [float(row["equity_krw"]) for row in rows]
            else:
                with np.load(output / arm / ("seed_%s.npz" % seed), allow_pickle=False) as ledger:
                    actual_dates, actual_nav = ledger["dates"], ledger["nav"]
            np.testing.assert_array_equal(actual_dates, dates)
            np.testing.assert_allclose(actual_nav, nav[:, column], rtol=0, atol=0.01,
                                       err_msg="%s/%s daily NAV in KRW" % (reference, label))
            max_error = max(max_error, np.max(np.abs(actual_nav - nav[:, column])))
        print("%s: %d accounts x %d daily values. Max difference %.6f KRW."
              % (reference, len(PAIR_COLS), len(dates), max_error))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("close", "open", "cost", "all"), default="all")
    parser.add_argument("--output-root", type=Path, default=
                        Path(__file__).resolve().parents[1] / "Project/post2020/paired_order_training")
    args = parser.parse_args()
    check_integrity()
    for name in (("close", "open", "cost") if args.stage == "all" else (args.stage,)):
        compare(name, args.output_root)
