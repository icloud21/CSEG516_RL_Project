"""Check matched account paths and selection scores, then summarize the five pairs."""
import csv
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
BASE = HERE.parent / "paired_training" / "results"
sys.path.insert(0, str(HERE.parents[3] / "paper_reproduction" / "recheck"))
from selection_diagnosis import select

ALGOS = ("PPO", "A2C", "DDPG")
REPEATS = 10


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def metrics(nav):
    assert nav.shape == (1134,) and nav[0] == 1e9 and np.isfinite(nav).all()
    peak = nav[0]
    worst = 0.0
    for amount in nav:
        peak = max(peak, amount)
        worst = min(worst, amount / peak - 1)
    return float((nav[-1] / nav[0] - 1) * 100), float(worst * 100)


def check_scores(row, archived):
    first = []
    means = []
    for algo in ALGOS:
        draws = np.asarray(row["scores"][algo], dtype=float)
        assert draws.shape == (REPEATS,)
        first.append(draws[0])
        means.append(np.mean(draws))
        expected = np.asarray([archived["validation_sharpe"][algo], row["mean_scores"][algo]], dtype=float)
        np.testing.assert_allclose([first[-1], means[-1]], expected, rtol=1e-13, atol=1e-13, equal_nan=True)
        if algo == "DDPG":
            np.testing.assert_array_equal(draws, np.repeat(draws[0], REPEATS))
    assert select(*first) == row["single_winner"] == archived["winner"]
    assert select(*means) == row["repeated_winner"]


def summarize():
    archived_summary = read(BASE / "summary.json")
    seeds = archived_summary["seeds"]
    assert seeds == [84217, 156419, 237467, 318721, 409261]
    winners = {arm: Counter() for arm in ("single", "repeated")}
    pairs = []
    for seed in seeds:
        archive = read(BASE / ("won_%d.json" % seed))
        data = read(RESULTS / ("seed_%d.json" % seed))
        assert data["seed"] == archive["seed"] == seed and data["repeats"] == REPEATS
        assert len(data["folds"]) == len(archive["folds"]) == 18
        changed = 0
        for idx, (fold, original) in enumerate(zip(data["folds"], archive["folds"]), 1):
            assert fold["fold"] == original["fold"] == idx
            check_scores(fold, original)
            for arm in winners:
                winners[arm][fold[arm + "_winner"]] += 1
            changed += int(fold["single_winner"] != fold["repeated_winner"])
        with np.load(str(RESULTS / ("seed_%d.npz" % seed)), allow_pickle=False) as data_path:
            dates = data_path["dates"]
            assert dates.shape == (1134,) and (dates[0], dates[-1]) == (20160104, 20200813)
            assert np.all(np.diff(dates) > 0)
            with np.load(str(BASE / ("won_%d.npz" % seed)), allow_pickle=False) as ref:
                np.testing.assert_array_equal(dates, ref["dates"])
                np.testing.assert_array_equal(data_path["single"], ref["nav"])
            single, repeated = metrics(data_path["single"]), metrics(data_path["repeated"])
        np.testing.assert_allclose(single, [archive["metrics"]["return_pct"], archive["metrics"]["mdd_pct"]],
                                   rtol=0, atol=1e-12)
        pairs.append(dict(seed=seed, single_return_pct=single[0], repeated_return_pct=repeated[0],
                          change_pp=repeated[0] - single[0], single_mdd_pct=single[1],
                          repeated_mdd_pct=repeated[1], changed_winners=changed))
    summary = {}
    for arm in winners:
        returns = [row[arm + "_return_pct"] for row in pairs]
        summary[arm] = dict(mean_return_pct=statistics.mean(returns), sample_sd_pp=statistics.stdev(returns),
                            mean_mdd_pct=statistics.mean(row[arm + "_mdd_pct"] for row in pairs))
    for name, value in summary["single"].items():
        np.testing.assert_allclose(value, archived_summary["summary"]["won"][name], rtol=0, atol=1e-12)
    output = dict(first=20160104, last=20200813, sessions=1134, seeds=seeds, repeats=REPEATS,
                  validation_sessions=63, fixed_bank="../paired_training/runs/won",
                  validation_and_trade="won orders, full liquidation on risk",
                  selection="one path Sharpe versus arithmetic mean of ten path Sharpes; undefined propagates",
                  first_noise="530000 + seed_ordinal*1000 + fold*10 + algo_idx",
                  additional_noise="1530000 + r*10000 + seed_ordinal*1000 + fold*10 + algo_idx; r=1..9",
                  noise_indices="seed ordinal 1..5, fold 1..18; PPO=0, A2C=1, DDPG=2 (deterministic)",
                  shared_trade_noise="530000 + seed_ordinal*1000 + fold*10 + 4",
                  ddof=1, summary=summary,
                  delta={key: value-summary["single"][key] for key, value in summary["repeated"].items()},
                  improved_pairs=sum(row["change_pp"] > 0 for row in pairs),
                  tied_pairs=sum(row["change_pp"] == 0 for row in pairs),
                  changed_winners=sum(row["changed_winners"] for row in pairs),
                  total_selections=18*len(seeds),
                  winner_counts={arm: {k: counts[k] for k in ALGOS} for arm, counts in winners.items()},
                  pairs=pairs)
    temp = RESULTS / "paired.csv.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    temp.replace(RESULTS / "paired.csv")
    temp = RESULTS / "summary.json.tmp"
    temp.write_text(json.dumps(output, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(RESULTS / "summary.json")
    print(json.dumps(output, allow_nan=False, indent=2))
    return output


if __name__ == "__main__":
    summarize()
