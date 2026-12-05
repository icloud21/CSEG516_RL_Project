"""Train and compare KOSPI ensembles with baseline, previous-rank, or opening-gap inputs."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# Multiple folds train concurrently. A single BLAS thread per process avoids
# oversubscribing the CPU for the small policy networks.
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

import rl_models
import trading_env
from rl_models import load_policy, train_model
from trading_env import BatchTradingEnv, TradingData, TradingEnv


ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT.parent / "data" / "eaastudrl" / "kospi30_done_data.csv"
BUDGET = {"A2C": 30_000, "PPO": 100_000, "DDPG": 10_000}
INITIAL_CASH = 1_000_000_000.0
_worker_data = None


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def write_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configuration(seed, n_envs):
    source_files = [Path(__file__), Path(trading_env.__file__), Path(rl_models.__file__), DATA_FILE]
    return {
        "seed": seed,
        "training_steps_per_fold": BUDGET,
        "parallel_training_environments": n_envs,
        "implementation": "NumPy actor-critic implementation, trained separately for each feature set",
        "training_settings": getattr(rl_models, "MODEL_SETTINGS", {}),
        "baseline_state": "181 paper inputs",
        "rank_state": "181 paper inputs and 30 within-universe previous-session return ranks",
        "validation": "63 consecutive valuations, highest 2 * daily mean / sample std",
        "selection_tie_priority": ["PPO", "DDPG", "A2C"],
        "evaluation": [20160104, 20200813],
        "initial_cash_krw": INITIAL_CASH,
        "cash_benchmark": "zero",
        "market_benchmark": "arithmetic mean of the same 30 closing prices",
        "source_sha256": {path.name: file_digest(path) for path in source_files},
        "runtime": {"python": sys.version.split()[0], "numpy": np.__version__},
    }


def initialize_worker():
    global _worker_data
    _worker_data = TradingData()


def sharpe(values):
    returns = np.diff(values) / values[:-1]
    deviation = np.std(returns, ddof=1)
    return float(2 * returns.mean() / deviation) if deviation > 0 else 0.0


def evaluate_from_cash(data, fold, with_rank, policy, threshold, *, with_gap=False):
    env = TradingEnv(data, fold.val_start, fold.val_end, with_rank=with_rank,
                     turbulence_threshold=threshold, with_gap=with_gap)
    obs = env.reset()
    equity = [env.asset_value]
    for _ in range(fold.val_start, fold.val_end):
        obs, _, _, _ = env.step(policy.predict(obs))
        equity.append(env.asset_value)
    values = np.asarray(equity)
    if not np.isfinite(values).all() or not np.all(values > 0):
        raise ValueError("Invalid validation account value")
    return sharpe(values), float(values[-1] / values[0] - 1)


def fit_fold(task):
    destination, variant, fold_idx, seed, n_envs = task
    data = _worker_data
    fold = data.folds()[fold_idx]
    with_rank = variant == "rank"
    with_gap = variant == "gap"
    threshold = float(data.threshold(fold.val_start))
    if not np.isfinite(threshold):
        raise ValueError("Invalid turbulence threshold")
    folder = Path(destination) / variant / "checkpoints" / f"fold_{fold_idx + 1:02d}"
    folder.mkdir(exist_ok=True, parents=True)
    record = folder / "validation.json"
    if record.exists() and (folder / "selected.npz").exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        return seed, fold_idx + 1, saved["model"], 0.0
    started = time.perf_counter()
    scores, policies = {}, {}
    for alg_index, (algorithm, steps) in enumerate(BUDGET.items()):
        # A/B get the same per-fold, per-algorithm stream regardless of worker order.
        train_seed = int(np.random.SeedSequence([seed, fold_idx + 1, alg_index]).generate_state(1)[0])
        env = BatchTradingEnv(data, fold.train_start, fold.train_end, with_rank=with_rank,
                              n_envs=n_envs, with_gap=with_gap)
        model = train_model(algorithm, env, steps, train_seed)
        if model.training_steps != steps:
            raise ValueError(f"{algorithm} completed {model.training_steps}, expected {steps}")
        val_sharpe, val_return = evaluate_from_cash(data, fold, with_rank, model, threshold, with_gap=with_gap)
        scores[algorithm] = {"seed": train_seed, "steps": steps, "sharpe": val_sharpe, "return": val_return}
        policies[algorithm] = model
    winner = max(("PPO", "DDPG", "A2C"), key=lambda name: scores[name]["sharpe"])
    temp = folder / "selected.tmp.npz"
    policies[winner].save(temp)
    temp.replace(folder / "selected.npz")
    duration = time.perf_counter() - started
    write_json(record, {"fold": fold_idx + 1, "model": winner, "threshold": threshold, "scores": scores})
    return seed, fold_idx + 1, winner, duration


def evaluate_variant(data, dest, variant):
    folder = dest / variant
    dates = data.dates
    folds = data.folds()
    first, last = folds[0].test_start, folds[-1].test_end
    prices = data.prices.mean(axis=1)
    daily, fold_rows = [], []
    account = None
    pending = None
    selected_before = ""
    trading_fields = ("fee", "buy_value", "sell_value", "buy_orders", "sell_orders")
    for fi, fold in enumerate(folds, 1):
        ckpt = folder / "checkpoints" / f"fold_{fi:02d}"
        result = json.loads((ckpt / "validation.json").read_text(encoding="utf-8"))
        selected = result["model"]
        policy = load_policy(ckpt / "selected.npz")
        env = TradingEnv(data, fold.test_start, fold.test_end, with_rank=(variant == "rank"),
                         account=account, turbulence_threshold=result["threshold"], with_gap=(variant == "gap"))
        obs = env.reset()
        previous_day_value = daily[-1]["equity"] if daily else INITIAL_CASH
        for day in range(fold.test_start, fold.test_end + 1):
            if day > fold.test_start:
                obs, _, _, pending = env.step(policy.predict(obs))
                acting_model = selected
            else:
                acting_model = selected_before if pending else ""
            trades = pending if pending is not None else dict.fromkeys(trading_fields, 0)
            equity = float(env.asset_value)
            cash = float(env.cash)
            if env.day != day or not (math.isfinite(equity) and equity > 0 and cash >= -0.01):
                raise ValueError(f"Invalid account or date at {dates[day]}")
            daily.append({
                "date": int(dates[day]), "equity": equity, "cash": cash, "stock_value": equity - cash,
                "fees": float(trades["fee"]), "traded_value": float(trades["buy_value"] + trades["sell_value"]),
                "orders": int(trades["buy_orders"] + trades["sell_orders"]), "model": selected, "fold": fi,
                "benchmark": float(prices[day] / prices[first] * INITIAL_CASH), "execution_model": acting_model,
            })
        # The previous model owns the last close of its block. Its overnight
        # inventory and transaction fees are marked on the next block's first close.
        if fi < len(folds):
            pending = env.trade_at_close(policy.predict(obs))
            account = env.account
            selected_before = selected
        scores = result["scores"]
        row = {"fold": fi, "model": selected, "validation_sharpe": scores[selected]["sharpe"]}
        for alg in BUDGET:
            row[f"{alg}_sharpe"] = scores[alg]["sharpe"]
            row[f"{alg}_validation_return"] = scores[alg]["return"]
        for key in ("train_start", "train_end", "val_start", "val_end", "test_start", "test_end"):
            row[key.replace("val_", "validation_")] = int(dates[getattr(fold, key)])
        row.update({"turbulence_threshold": result["threshold"], "end_equity": daily[-1]["equity"],
                    "fold_return": daily[-1]["equity"] / previous_day_value - 1})
        fold_rows.append(row)
    if [r["date"] for r in daily] != dates[first:last + 1].tolist() or len(daily) != 1134:
        raise ValueError("Trading calendar has missing or duplicated dates")
    if daily[0]["equity"] != INITIAL_CASH or daily[0]["date"] != 20160104 or daily[-1]["date"] != 20200813:
        raise ValueError("Initial account or evaluation interval differs from the specified experiment")
    write_rows(folder / "daily.csv", daily)
    write_rows(folder / "folds.csv", fold_rows)
    print(f"{variant}: {len(daily)} valuations, cumulative return {daily[-1]['equity']/INITIAL_CASH-1:+.3%}", flush=True)


def prepare_arm(dest, variant, config):
    """Validate a run before reusing any folds; never mix old and new training code."""
    folder = dest / variant
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "config.json"
    legacy_path = dest / "config.json"
    if legacy_path.exists():
        legacy = json.loads(legacy_path.read_text(encoding="utf-8"))
        current_settings = {k: v for k, v in config.items() if k != "source_sha256"}
        old_settings = {k: v for k, v in legacy.items() if k != "source_sha256"}
        common_sources = (Path(rl_models.__file__).name, DATA_FILE.name)
        if current_settings != old_settings or any(config["source_sha256"][k] != legacy["source_sha256"][k]
                                                  for k in common_sources):
            raise RuntimeError("Different dataset, learner, seed, or settings; choose a new --output directory.")
        if variant in ("baseline", "rank") and not manifest.exists():
            # The first study put a single manifest above the two arms.
            # Its archived sources and completed portfolios remain immutable.
            archive = dest.parent / "baseline_rank_sources.zip"
            artifacts = [folder / "daily.csv", folder / "folds.csv"]
            for i in range(1, 19):
                ckpt = folder / "checkpoints" / f"fold_{i:02d}"
                artifacts.extend([ckpt / "validation.json", ckpt / "selected.npz"])
            if archive.is_file() and all(p.is_file() for p in artifacts):
                with zipfile.ZipFile(archive) as original:
                    for name in ("run_experiments.py", "trading_env.py", "rl_models.py"):
                        if hashlib.sha256(original.read(name)).hexdigest() != legacy["source_sha256"][name]:
                            raise RuntimeError(f"Archived source does not match prior run: {name}")
                return False
            if any(p.exists() for p in artifacts):
                raise RuntimeError("Partial archived study; restore its sources or run into a new --output directory.")
    settings = dict(config, variant=variant)
    if variant == "gap":
        settings["gap_state"] = {
            "dimensions": 211, "rank_included": False,
            "formula": "100 * (adjusted_open[t] / adjusted_close[t-1] - 1)",
            "unit": "percentage points; no fitted scaling or clipping",
            "first_session_or_missing_nonpositive_open": 0.0,
            "signal_time": "open t; order at close t; mark at close t+1",
            "gate_on_same_day_volume": False,
        }
        baseline = dest / "baseline" / "daily.csv"
        if baseline.is_file():
            settings["paired_baseline_daily_sha256"] = file_digest(baseline)
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise RuntimeError(f"Configuration mismatch in {folder}; use a new --output directory.")
    else:
        if (folder / "checkpoints").exists():
            raise RuntimeError(f"Missing configuration for existing checkpoints in {folder}.")
        write_json(manifest, settings)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=["baseline", "rank", "gap"], default=["baseline", "rank"])
    seed_args = parser.add_mutually_exclusive_group()
    seed_args.add_argument("--seed", type=int, help="run just one paired seed")
    seed_args.add_argument("--seeds", type=int, nargs="+", help="defaults to 42 43 44 45 46")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--n-envs", type=int, default=16)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.workers < 1 or args.n_envs < 1 or any(n % args.n_envs for n in BUDGET.values()):
        parser.error("workers must be positive; n-envs must divide all training budgets")
    seeds = [args.seed] if args.seed is not None else (args.seeds or [42, 43, 44, 45, 46])
    if len(seeds) != len(set(seeds)) or min(seeds) < 0:
        parser.error("use distinct nonnegative seeds")
    destinations = {seed: args.output.resolve() / f"seed_{seed}" for seed in seeds}
    configs = {seed: configuration(seed, args.n_envs) for seed in seeds}
    data = TradingData()
    folds = data.folds()
    if len(folds) != 18:
        raise ValueError("Expected 18 rolling folds")
    for variant in args.variants:
        tasks = [(str(dest), variant, i, seed, args.n_envs)
                 for seed, dest in destinations.items() if prepare_arm(dest, variant, configs[seed])
                 for i in range(len(folds))]
        if not tasks:
            print(f"{variant}: using complete archived runs for seeds {seeds}", flush=True)
            continue
        print(f"{variant}: {len(tasks)} fold runs; {args.workers} workers; seeds {seeds}", flush=True)
        completed = dict.fromkeys(seeds, 0)
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), initializer=initialize_worker) as executor:
            futures = [executor.submit(fit_fold, t) for t in tasks]
            for count, future in enumerate(as_completed(futures), 1):
                seed, number, model, seconds = future.result()
                print(f"{variant} {count:02d}/{len(tasks)}: seed {seed}, fold {number:02d}, {model}, {seconds:.1f}s", flush=True)
                completed[seed] += 1
                if completed[seed] == len(folds):
                    evaluate_variant(data, destinations[seed], variant)
    from summarize_experiments import summarize, summarize_study_comparison
    if "rank" in args.variants or "baseline" in args.variants:
        for dest in destinations.values():
            if all((dest / v / "daily.csv").exists() for v in ("baseline", "rank")):
                summarize(dest)
    if "gap" in args.variants and all((dest / v / "daily.csv").exists()
                                     for dest in destinations.values() for v in ("baseline", "gap")):
        comparison_dir = args.output.resolve() / "gap_comparison"
        if seeds != [42, 43, 44, 45, 46]:
            comparison_dir = comparison_dir / ("seeds_" + "_".join(map(str, seeds)))
        summarize_study_comparison(args.output.resolve(), second="gap", output_dir=comparison_dir, seeds=seeds)


if __name__ == "__main__":
    main()
