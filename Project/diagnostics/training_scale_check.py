"""Measure two separate changes to the reimplementation, holding seeds and trading rules fixed."""
import argparse
import csv
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import run_experiments as run


class RawObservations(run.TradingData):
    """The author's unscaled balance, price, stock counts, MACD, RSI, CCI and DX."""

    def __init__(self):
        super().__init__()
        n = self.action_dim
        self.raw_indicators = np.empty((len(self.dates), 4 * n), dtype=np.float32)
        lookup_day = {int(date): i for i, date in enumerate(self.dates)}
        lookup_tic = {ticker: j for j, ticker in enumerate(self.tickers)}
        with self.path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                i = lookup_day[int(row["datadate"])]
                j = lookup_tic[row["tic"].strip().zfill(6)]
                self.raw_indicators[i, j::n] = [float(row[k]) for k in ("macd", "rsi", "cci", "adx")]

    def observation(self, days, cash, shares, with_rank=False, *, with_gap=False):
        if with_rank or with_gap:
            raise ValueError("This diagnostic evaluates only the baseline 181 inputs.")
        return np.column_stack((cash, self.prices[days], shares, self.raw_indicators[days])).astype(np.float32)


def set_condition(condition):
    if condition not in ("raw_state", "original_reward"):
        raise ValueError(condition)
    # The environment always emits 1e-4 times P&L. Only the second experiment
    # removes the subsequent 0.01 multiplier in the local learner.
    run.rl_models.OBS_REWARD_FACTOR = 1.0 if condition == "original_reward" else 0.01
    run._worker_data = RawObservations() if condition == "raw_state" else run.TradingData()


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def final_return(daily):
    return (float(daily[-1]["equity"]) / float(daily[0]["equity"]) - 1) * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", nargs="+", choices=("raw_state", "original_reward"),
                        default=["raw_state", "original_reward"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    seeds = range(42, 47)
    summary = []
    for condition in args.condition:
        set_condition(condition)
        data = run._worker_data
        with tempfile.TemporaryDirectory(prefix="kospi_scale_check_") as scratch:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=set_condition, initargs=(condition,)) as pool:
                jobs = [pool.submit(run.fit_fold, (str(Path(scratch) / str(seed)), condition, i, seed, 16))
                        for seed in seeds for i in range(len(data.folds()))]
                finished = dict.fromkeys(seeds, 0)
                for job in as_completed(jobs):
                    seed, _, _, _ = job.result()
                    finished[seed] += 1
                    if finished[seed] != len(data.folds()):
                        continue
                    dest = Path(scratch) / str(seed)
                    run.evaluate_variant(data, dest, condition)
                    new = read_rows(dest / condition / "daily.csv")
                    base_dir = ROOT / "results" / f"seed_{seed}" / "baseline"
                    old = read_rows(base_dir / "daily.csv")
                    if [r["date"] for r in new] != [r["date"] for r in old]:
                        raise ValueError("Mismatched evaluation dates")
                    before, after = final_return(old), final_return(new)
                    old_folds = read_rows(base_dir / "folds.csv")
                    new_folds = read_rows(dest / condition / "folds.csv")
                    switches = sum(a["model"] != b["model"] for a, b in zip(old_folds, new_folds))
                    row = {"condition": condition, "seed": seed, "baseline_return_pct": before,
                           "diagnostic_return_pct": after, "difference_pp": after - before,
                           "different_winners_out_of_18": switches}
                    print(row, flush=True)
                    summary.append(row)
            name = f"scale_check_{condition}.csv"
            run.write_rows(Path(__file__).with_name(name),
                           sorted((r for r in summary if r["condition"] == condition), key=lambda r: r["seed"]))


if __name__ == "__main__":
    main()
