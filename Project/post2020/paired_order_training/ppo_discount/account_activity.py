"""Summarize equity exposure and gross trading activity from next-open ledgers."""
import csv
from pathlib import Path

import numpy as np


RESULTS = Path(__file__).resolve().parent / "results"
RULES = ("ppo099", "ppo095", "sharpe099", "sharpe095")
SEEDS = (84217, 156419, 237467, 318721, 409261)
INITIAL = 1_000_000_000
FEE = 0.001


def main():
    rows = []
    for period in ("early", "late"):
        for seed in SEEDS:
            with np.load(RESULTS / period / f"seed_{seed}.npz", allow_pickle=False) as ledger:
                for rule in RULES:
                    nav = ledger[rule + "_nav"]
                    cash = ledger[rule + "_cash"]
                    shares = ledger[rule + "_shares"]
                    fees = ledger[rule + "_fees"]
                    previous_nav = np.r_[INITIAL, nav[:-1]]
                    if not (np.all(nav > 0) and np.all(cash >= -0.0001) and np.all(fees >= 0)):
                        raise ValueError(f"Invalid account: {period}, {seed}, {rule}")
                    stock_weight = 100 * (1 - cash / nav)
                    gross_turnover = 100 * fees / (FEE * previous_nav)
                    rows.append((period, seed, rule, stock_weight.mean(), gross_turnover.mean(),
                                 fees.sum(), np.count_nonzero(np.all(shares == 0, axis=1))))
    with (RESULTS / "account-activity.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("period", "seed", "strategy", "mean_closing_stock_weight_pct",
                         "mean_daily_gross_turnover_pct_of_previous_nav", "total_fees_krw", "all_cash_days"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
