"""Compare the archived expanding and fresh five-calendar-year won-order accounts."""
import argparse
import calendar
import csv
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "paired_training"
sys.path.insert(0, str(BASE))
import evaluate as paired
from evaluate import END, START, SEEDS, np, paper
from train import ACTUAL, ALGORITHMS, BUDGET

RESULTS = HERE / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate_recent(seed):
    # This worker exclusively evaluates rolling accounts. The archived evaluator
    # resolves input/output roots from these two module-level settings at call time.
    paired.RUNS = HERE / "runs"
    paired.RESULTS = RESULTS
    return paired.evaluate(("won", seed))["metrics"]


def audit_account(directory, seed, market, rolling):
    base = directory / "results" / ("won_%d" % seed)
    result = read(base.with_suffix(".json"))
    run = SEEDS.index(seed) + 1
    assert (result["arm"], result["seed"], result["run"]) == ("won", seed, run)
    curve = base.with_suffix(".npz")
    assert paper.digest(curve) == result["daily_nav_sha256"]
    with np.load(str(curve), allow_pickle=False) as data:
        nav, dates = data["nav"], data["dates"]
    np.testing.assert_array_equal(dates, market.dates[market.index(START):market.index(END) + 1])
    assert nav.shape == dates.shape == (1134,) and np.isfinite(nav).all() and nav[0] == paper.INITIAL_CASH
    assert result["metrics"] == paper.summary_metrics(nav)
    assert len(result["folds"]) == 18
    folds = []
    for i, info in enumerate(result["folds"], 1):
        folder = directory / "runs" / "won" / ("seed_%d" % seed) / ("fold_%02d" % i)
        record = read(folder / "fold.json")
        original = read(paired.ARCHIVE / folder.name / "fold.json")
        assert (record["arm"], record["seed"], record["fold"], info["fold"]) == ("won", seed, i, i)
        assert (record["state_dim"], record["training_risk_threshold"]) == (181, None)
        assert record["requested_steps"] == BUDGET and record["training_steps"] == ACTUAL
        assert record["training_seeds"] == {a: seed + 10*i + n for n, a in enumerate(ALGORITHMS)}
        for key in ("validation_dates", "trade_dates", "turbulence_threshold", "training_steps"):
            assert record[key] == original[key], (folder, key)
        for key in ("model_sha256", "training_seeds", "train_dates", "first_order_date", "turbulence_threshold"):
            assert record[key] == info[key], (folder, key)
        val = record["validation_dates"]
        days = [d for d in record["trade_dates"] if d <= END]
        assert (val[0], val[-1]) == (info["validation_start"], info["validation_end"])
        assert (days[0], days[-1]) == (info["trade_start"], info["trade_end"])
        assert info["risk_sessions"] == int(paper.risk_days(market, days, info["turbulence_threshold"]).sum())
        assert record["train_dates"][1] == int(market.dates[market.index(val[0]) - 1])
        first = 0
        if rolling:
            bound = val[0] - 50000
            if bound % 10000 == 229 and not calendar.isleap(bound // 10000):
                bound -= 1
            first = int(np.searchsorted(market.dates, bound))
            assert record["lookback_years"] == 5 and record["window_lower_bound"] == bound
            assert record["training_sessions"] == market.index(val[0]) - first
        assert record["train_dates"][0] == int(market.dates[first])
        assert record["first_order_date"] == int(market.dates[first + 1])
        for name, digest in record["model_sha256"].items():
            assert paper.digest(folder / (name + ".zip")) == digest
        assert set(record["model_sha256"]) == set(ALGORITHMS)
        folds.append(record)
    return result, folds


def describe(metrics):
    gains = [r["return_pct"] for r in metrics]
    return dict(mean_return_pct=np.mean(gains), sample_sd_pp=np.std(gains, ddof=1),
                mean_mdd_pct=np.mean([r["mdd_pct"] for r in metrics]))


def summarize(check_baseline=False):
    market = paper.market_from_published_panel()
    archived = read(BASE / "results" / "summary.json")
    assert archived["seeds"] == list(SEEDS) and archived["validation_and_trade"] == "won_full"
    assert (archived["first"], archived["last"], archived["sessions"]) == (START, END, 1134)
    full_metrics, recent_metrics, pairs = [], [], []
    for seed in SEEDS:
        full, full_folds = audit_account(BASE, seed, market, False)
        full_metrics.append(full["metrics"])
        if check_baseline:
            continue
        recent, recent_folds = audit_account(HERE, seed, market, True)
        recent_metrics.append(recent["metrics"])
        for a, b in zip(full_folds, recent_folds):
            for key in ("source_revision", "panel_sha256", "runtime", "env_sha256", "won_env_sha256",
                        "training_code_sha256", "arm", "seed", "fold", "state_dim", "first_day",
                        "training_risk_threshold", "training_seeds",
                        "requested_steps", "training_steps", "validation_dates", "trade_dates", "turbulence_threshold"):
                assert a[key] == b[key], (seed, a["fold"], key)
        x, y = full["metrics"], recent["metrics"]
        pairs.append(dict(seed=seed, expanding_return_pct=x["return_pct"], five_year_return_pct=y["return_pct"],
                          change_pp=y["return_pct"] - x["return_pct"],
                          expanding_mdd_pct=x["mdd_pct"], five_year_mdd_pct=y["mdd_pct"]))
    full_summary = describe(full_metrics)
    assert full_summary == archived["summary"]["won"]
    if check_baseline:
        print(json.dumps(full_summary), flush=True)
        return
    recent_summary = describe(recent_metrics)
    summary = dict(first=START, last=END, sessions=1134, seeds=SEEDS, first_eligible_trade=20160105,
                   selection=archived["selection"], common_noise=archived["common_noise"],
                   validation_and_trade="won_full", execution_sd_ddof=1,
                   lookback="five calendar years up to, excluding, each validation start",
                   expanding_source="../paired_training/results",
                   summary=dict(expanding=full_summary, five_year=recent_summary),
                   delta={k: recent_summary[k] - full_summary[k] for k in full_summary},
                   improved_pairs=sum(r["change_pp"] > 0 for r in pairs),
                   tied_pairs=sum(r["change_pp"] == 0 for r in pairs), pairs=pairs)
    temp = RESULTS / ("paired.%d.tmp" % os.getpid())
    with temp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0]))
        w.writeheader()
        w.writerows(pairs)
    temp.replace(RESULTS / "paired.csv")
    paired.write_json(RESULTS / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-baseline", action="store_true")
    mode.add_argument("--aggregate-only", action="store_true")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    if not (args.check_baseline or args.aggregate_only):
        with ProcessPoolExecutor(max_workers=min(args.workers, len(SEEDS)),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            list(pool.map(evaluate_recent, SEEDS))
    summarize(args.check_baseline)
