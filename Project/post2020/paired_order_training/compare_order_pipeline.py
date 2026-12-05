"""Compare the reproduced share-order protocol with two staged KRW-order changes."""
from hashlib import sha256
import json
from pathlib import Path
import statistics

import numpy as np

HERE = Path(__file__).resolve().parent
LATE = HERE / "results"
EARLY = HERE.parent / "half_risk" / "paper" / "paired_training" / "results"
INITIAL = 1_000_000_000.
T_975_DF4 = 2.7764451051977987


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def later_share_baseline(seed, matched_share_trained):
    folder = LATE / ("seed_%d" % seed) / "share"
    path = folder / "fold_21.npz"
    receipt = read(path.with_suffix(".json"))
    assert sha256(path.read_bytes()).hexdigest() == receipt["ledger_sha256"]
    with np.load(str(path), allow_pickle=False) as data:
        states = data["states"]
        assert states.shape == (3, 181) and data["dates"][-1] == 20251230
        cash = states[:, 0]
        equity = cash + (states[:, 1:31] * states[:, 31:61]).sum(axis=1)
        np.testing.assert_allclose(equity[2], data["nav"][-1], rtol=0, atol=1e-5)
    ret = (equity / INITIAL - 1) * 100
    np.testing.assert_allclose(ret[2], matched_share_trained, rtol=0, atol=1e-9)
    # Row 0 is PaperEnv, selecting the validation winner in PaperEnv.
    return float(ret[0])


def paired_change(changes):
    assert len(changes) == 5
    mean = statistics.mean(changes)
    radius = T_975_DF4 * statistics.stdev(changes) / len(changes)**.5
    return dict(mean_pp=mean, ci95_pp=[mean-radius, mean+radius],
                improved_pairs=sum(d > 0 for d in changes))


def compare(summary, original):
    seeds = summary["seeds"]
    assert seeds == [84217, 156419, 237467, 318721, 409261] == [r["seed"] for r in summary["pairs"]]
    rows = []
    for row in summary["pairs"]:
        a, b, c = original[row["seed"]], row["share_return_pct"], row["won_return_pct"]
        rows.append(dict(seed=row["seed"], share_everywhere=a, won_validation_trading=b,
                         won_everywhere=c, execution_and_selection_pp=b-a,
                         training_only_pp=c-b, entire_protocol_pp=c-a))
    return dict(start=summary["first"], end=summary["last"],
                mean_returns_pct={k: statistics.mean(r[k] for r in rows)
                                  for k in ("share_everywhere", "won_validation_trading", "won_everywhere")},
                effects={k: paired_change([r[k] for r in rows])
                         for k in ("execution_and_selection_pp", "training_only_pp", "entire_protocol_pp")},
                pairs=rows)


if __name__ == "__main__":
    early_original = {r["seed"]: r["original_return_pct"] for r in read(LATE / "pipeline_early.json")["pairs"]}
    late = read(LATE / "summary.json")
    late_original = {r["seed"]: later_share_baseline(r["seed"], r["share_return_pct"]) for r in late["pairs"]}
    report = dict(comparison="Exploratory five-seed comparisons on two previously examined market paths.",
                  interval="Nominal paired Student t 95% CI, four degrees of freedom, across seeds within period.",
                  early=compare(read(EARLY / "summary.json"), early_original),
                  late=compare(late, late_original))
    path = LATE / "order_pipeline_comparison.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    for period in ("early", "late"):
        print(period, report[period]["mean_returns_pct"], report[period]["effects"])
