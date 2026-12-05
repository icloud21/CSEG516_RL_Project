"""Replay validation and trading at 30 bp per side on the frozen next-opening models."""
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[variable] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "next_open"))
import replay
import summarize
import cap_overlay
import market_env

RATE = .003
RESULTS = HERE / "replayed_30bp"


def initialize():
    replay.initialize()
    # Separate worker processes retain the original classes and the original market panel.
    # These are the three module-level fee bindings used for normal, forced and delayed fills.
    assert market_env.FEE == cap_overlay.FEE == replay.paper.FEE == .001
    market_env.FEE = cap_overlay.FEE = replay.paper.FEE = RATE
    replay.OUT = RESULTS


def run(task):
    period, scenario, arm, seed = task
    receipt = RESULTS / (period + "_" + scenario) / arm / ("seed_%d.json" % seed)
    if not receipt.exists():
        replay.run_task(task)


def main():
    primary = replay.read(summarize.RESULTS / "summary.json")["primary_cases"]
    tasks = [(*case.split("_"), arm, seed) for case in primary.values() for seed in replay.SEEDS
             for arm in ("share", "won")]
    with ProcessPoolExecutor(int(os.getenv("KOSPI_REPLAY_WORKERS", "5")), mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize) as pool:
        list(pool.map(run, tasks))

    tape = summarize.reference_prices()
    baseline = summarize.RESULTS
    summarize.RESULTS, summarize.FEE = RESULTS, RATE
    cases = {}
    for case in primary.values():
        rows = []
        for seed in replay.SEEDS:
            row = {"seed": seed}
            for arm in ("share", "won"):
                path = Path(case) / arm / ("seed_%d.json" % seed)
                archived = replay.read(baseline / path)
                stressed = replay.read(RESULTS / path)
                for old, new in zip(archived["folds"], stressed["folds"]):
                    for key in ("train_start", "model_sha256", "training_seeds", "validation_start",
                                "validation_end", "trade_start", "trade_end", "threshold"):
                        if key in old or key in new:
                            assert old[key] == new[key], key
                changes = sum(a["winner"] != b["winner"] for a, b in zip(archived["folds"], stressed["folds"]))
                gain, mdd = summarize.verify_account(case, arm, seed, tape[case])
                row.update({arm + "_return_pct": gain, arm + "_mdd_pct": mdd,
                            arm + "_changed_winners": changes})
            row["change_pp"] = row["won_return_pct"] - row["share_return_pct"]
            rows.append(row)
        fields = ("share_return_pct", "won_return_pct", "change_pp", "share_mdd_pct", "won_mdd_pct")
        cases[case] = dict(means={k:sum(row[k] for row in rows)/len(rows) for k in fields},
                           improved_pairs=sum(row["change_pp"] > 0 for row in rows), pairs=rows)
    result = dict(cost_per_side=RATE, base_per_side=.001, training_cost_per_side=.001,
                  seeds=replay.SEEDS, initial_krw=summarize.INITIAL,
                  method="Frozen weights and original random draws. Re-select each fold using the higher fee "
                         "and feed back actual cash and positions through every opening. Cash- and whole-share-"
                         "constrained fills; both buying and selling incur the fee. No additional spread or impact.",
                  cases=cases)
    target = HERE / "replayed_30bp.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({k:(v["means"],v["improved_pairs"]) for k,v in cases.items()}, flush=True)


if __name__ == "__main__":
    main()
