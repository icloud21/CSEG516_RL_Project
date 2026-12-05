"""Export paired validation winners from the two next-open replay scenarios in the report."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from verify_report import DATA, PAIR_COLS, SEEDS, check, trajectories


DEFAULT_RESULTS = DATA.parents[1] / "Project/post2020/paired_order_training/next_open/results"
PERIODS = (("early", "sensitivity", 18), ("late", "strict", 21))
WINDOW = ("fold", "validation_start", "validation_end", "trade_start", "trade_end")
ALGORITHMS = {"A2C": "A2C", "PPO": "PPO2", "DDPG": "DDPG"}


def read_folds(results, period, scenario, arm, seed, days, nav):
    stem = results / f"{period}_{scenario}" / arm / f"seed_{seed}"
    log = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    check((log["period"], log["scenario"], log["arm"], log["seed"]) == (period, scenario, arm, seed),
          f"Replay identity mismatch for {stem}")
    ledger = stem.with_suffix(".npz")
    check(hashlib.sha256(ledger.read_bytes()).hexdigest() == log["daily_sha256"], f"Hash mismatch for {ledger}")
    with np.load(ledger, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["dates"], days)
        np.testing.assert_allclose(data["nav"], nav, rtol=0, atol=.01)
    for fold in log["folds"]:
        scores = fold["scores"]
        check(set(scores) == set(ALGORITHMS) and scores[fold["winner"]] == max(scores.values()),
              f"Validation winner mismatch in {stem}, fold {fold['fold']}")
    return log["folds"]


def export(results, output):
    records = []
    for period, scenario, fold_count in PERIODS:
        days, nav = trajectories(f"open_{period}_10bp", period, PAIR_COLS + ["hold"])
        for i, seed in enumerate(SEEDS):
            share = read_folds(results, period, scenario, "share", seed, days, nav[:, i])
            won = read_folds(results, period, scenario, "won", seed, days, nav[:, len(SEEDS) + i])
            check(len(share) == len(won) == fold_count, f"Unexpected number of folds for {period} {seed}")
            for fold, (s, w) in enumerate(zip(share, won), start=1):
                window = tuple(s[k] for k in WINDOW)
                check(window[0] == fold and window == tuple(w[k] for k in WINDOW),
                      f"Window mismatch for {period} {seed} fold {fold}")
                records.append((period, seed, *window, ALGORITHMS[s["winner"]], ALGORITHMS[w["winner"]]))

    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("period", "seed", *WINDOW, "share_winner", "won_winner"))
        writer.writerows(records)
    print(f"Exported {len(records)} paired selections from replay accounts matched to the published daily values.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="next_open/results replay directory")
    parser.add_argument("--output", type=Path, default=DATA / "next_open_policy_selections.csv")
    args = parser.parse_args()
    export(args.results, args.output)
