"""Replay a change to PPO2's training discount against the archived next-open accounts."""
import argparse
import csv
import gzip
import multiprocessing
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path


HERE = Path(__file__).resolve().parent
OPEN = HERE.parent / "next_open"
sys.path.insert(0, str(OPEN / "single_policy_ablation"))
import replay_single_policies as prior
from replay_single_policies import replay, np, paper

RULES = ("ppo099", "ppo095", "sharpe099", "sharpe095")
EXISTING = OPEN / "single_policy_ablation/results"
SELECTION_FIELDS = ("period", "seed", "fold", "validation_start", "validation_end", "trade_start",
                    "trade_end", "winner099", "winner095", "score_ppo099", "score_ppo095",
                    "score_a2c", "score_ddpg")


def load_model(name, weights, expected_hash):
    if paper.digest(weights) != expected_hash:
        raise ValueError("Unexpected model checksum: " + str(weights))
    return replay.CLASSES[name].load(str(weights), n_cpu_tf_sess=1)


def evaluate_fold(period, seed, fold, bank, market, cutoff, baseline, histories, previous, pending):
    suffix = Path("seed_%d" % seed) / ("fold_%02d" % fold)
    old_dir = replay.BANK[period] / "won" / suffix
    new_dir = bank / period / suffix
    old, new = replay.read(old_dir / "fold.json"), replay.read(new_dir / "fold.json")
    assert old["arm"] == new["arm"] == "won" and new["period"] == period and new["gamma"] == .95
    assert old["panel_sha256"] == replay.DIGESTS[period] and old["state_dim"] == 181
    assert old["fold"] == fold and old["seed"] == seed
    assert old["training_seeds"]["PPO"] == seed + 10*fold + 1 and old["training_steps"]["PPO"] == 99968
    for key in ("seed", "fold", "train_dates", "validation_dates", "trade_dates", "panel_sha256",
                "state_dim", "training_risk_threshold", "turbulence_threshold"):
        assert new[key] == old[key], (period, seed, fold, key)
    assert new["training_seeds"]["PPO"] == old["training_seeds"]["PPO"]
    assert new["training_steps"]["PPO"] == old["training_steps"]["PPO"]
    assert new["parent_ppo_sha256"] == old["model_sha256"]["PPO"]
    assert old["train_dates"][0] == 20090102 and old["training_risk_threshold"] is None
    valid, trade = old["validation_dates"], [d for d in old["trade_dates"] if d <= cutoff]
    v, t = market.index(valid[0]), market.index(trade[0])
    end = t + len(trade)
    assert len(valid) == 63 and market.dates[v:t].tolist() == valid
    assert market.dates[t:end].tolist() == trade and market.dates[v-1] == old["train_dates"][-1]
    assert (baseline["validation_start"], baseline["validation_end"], baseline["trade_start"],
            baseline["trade_end"]) == (valid[0], valid[-1], trade[0], trade[-1])
    threshold = old["turbulence_threshold"]
    assert threshold == baseline["threshold"] and baseline["fold"] == fold
    assert old["model_sha256"] == baseline["model_sha256"]
    run = replay.SEEDS.index(seed) + 1
    models, scores = {}, {}
    try:
        for name in paper.NAMES:
            models[name] = load_model(name, old_dir / (name + ".zip"), old["model_sha256"][name])
        models["new"] = load_model("PPO", new_dir / "PPO.zip", new["model_sha256"]["PPO"])
        assert models["PPO"].gamma == .99 and models["new"].gamma == .95
        for key in ("n_steps", "nminibatches", "noptepochs", "ent_coef", "lam", "vf_coef", "max_grad_norm"):
            assert getattr(models["PPO"], key) == getattr(models["new"], key), key
        for candidate, model in models.items():
            name = "PPO" if candidate == "new" else candidate
            valid_env = replay.WonFullEnv(market, v, t, threshold)
            val_noise = paper.noise_for(run, fold, paper.NAMES.index(name))
            replay.trajectory(valid_env, model, name, val_noise, np.zeros(30, dtype=bool))
            assert len(valid_env.asset_memory) == 64 and valid_env.asset_memory[0] == paper.INITIAL_CASH
            scores[candidate] = paper.sharpe(np.asarray(valid_env.asset_memory))
            if candidate != "new":
                expected = baseline["scores"][name]
                if expected is None:
                    assert not np.isfinite(scores[candidate])
                else:
                    np.testing.assert_allclose(scores[candidate], expected, rtol=0, atol=1e-8)
        winner099 = paper.select(*(scores[n] for n in paper.NAMES))
        winner095 = paper.select(*(scores["new" if n == "PPO" else n] for n in paper.NAMES))
        assert winner099 == baseline["winner"]
        assignments = dict(ppo099="PPO", ppo095="new", sharpe099=winner099,
                           sharpe095="new" if winner095 == "PPO" else winner095)
        trade_noise = paper.noise_for(run, fold, 4)
        for account, candidate in assignments.items():
            env = replay.WonFullEnv(market, t, end, threshold, previous_state=previous[account])
            history = histories[account]
            if history["dates"]:
                assert history["dates"][-1] == market.dates[t-1]
            else:
                assert fold == 1
            expected = history["nav"][-1] if history["nav"] else paper.INITIAL_CASH
            np.testing.assert_allclose(env.value, expected, atol=.0001, rtol=0)
            name = "PPO" if candidate == "new" else candidate
            previous[account] = replay.trajectory(
                env, models[candidate], name, trade_noise, pending[account], history)
    finally:
        for model in models.values():
            model.sess.close()
    return (period, seed, fold, valid[0], valid[-1], trade[0], trade[-1], winner099, winner095,
            scores["PPO"], scores["new"], scores["A2C"], scores["DDPG"])


def evaluate_pair(task):
    period, seed, bank, output, first_fold = task
    start, last, folds = replay.PERIODS[period]
    scenario = "sensitivity" if period == "early" else "strict"
    market = replay.MARKETS[scenario]
    archive = prior.CONTROLS / period / ("seed_%d.json" % seed)
    reference = replay.read(archive)
    assert reference["market_sha256"] == replay.DIGESTS["late"]
    assert paper.digest(archive.with_suffix(".npz")) == reference["daily_sha256"]
    histories = {rule: {key: [] for key in prior.KEYS} for rule in RULES}
    previous = dict.fromkeys(RULES)
    pending = {rule: np.zeros(30, dtype=bool) for rule in RULES}
    if period == "early":
        opening = dict(dates=start, nav=paper.INITIAL_CASH, cash=paper.INITIAL_CASH,
                       shares=np.zeros(30, int), fills=np.zeros(30, int), fees=0.,
                       tradable=market.tradable[market.index(start)], risk=False, delayed=0,
                       delayed_after_clear=0)
        for history in histories.values():
            for key, value in opening.items():
                history[key].append(value)
    selections = [evaluate_fold(period, seed, fold, bank, market, last, reference["folds"][fold-1],
                                histories, previous, pending)
                  for fold in range(1, (1 if first_fold else folds) + 1)]
    dates = np.asarray(histories["sharpe099"]["dates"], dtype=int)
    expected_end = dates[-1] if first_fold else last
    np.testing.assert_array_equal(dates, market.dates[market.index(start):market.index(expected_end)+1])
    size = len(dates)
    with np.load(str(archive.with_suffix(".npz")), allow_pickle=False) as selector:
        for key in prior.KEYS:
            np.testing.assert_allclose(histories["sharpe099"][key], selector[key][:size], atol=.0001, rtol=0)
    with gzip.open(str(EXISTING / (period + "_daily.csv.gz")), "rt") as stream:
        old_accounts = np.genfromtxt(stream, names=True, delimiter=",")
    np.testing.assert_array_equal(dates, old_accounts["date"][:size])
    for account, reference_name in (("ppo099","ppo2"), ("sharpe099","sharpe")):
        np.testing.assert_allclose(histories[account]["nav"], old_accounts[reference_name+"_"+str(seed)][:size],
                                   atol=.0001, rtol=0)
    for history in histories.values():
        np.testing.assert_array_equal(dates, history["dates"])
        assert np.isfinite(history["nav"]).all() and np.min(history["nav"]) > 0
    if not first_fold:
        dest = output / period / ("seed_%d" % seed)
        dest.parent.mkdir(parents=True, exist_ok=True)
        raw = {account+"_"+key: history[key] for account, history in histories.items()
               for key in prior.KEYS if key != "dates"}
        raw["dates"] = dates
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(str(tmp), **raw)
        tmp.replace(dest.with_suffix(".npz"))
        tmp = dest.with_suffix(".tmp.csv")
        with tmp.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(SELECTION_FIELDS)
            writer.writerows(selections)
        tmp.replace(dest.with_suffix(".csv"))
    print("Verified", period, seed, size, "daily values per control and the original validation scores.", flush=True)


def evaluate_when_ready(pool, tasks, workers):
    remaining = list(tasks)
    active = set()
    while remaining or active:
        for task in remaining[:]:
            if len(active) >= workers:
                break
            period, seed, bank, _, first_fold = task
            end = 1 if first_fold else replay.PERIODS[period][2]
            source = bank / period / ("seed_%d" % seed)
            if all((source / ("fold_%02d" % fold) / "fold.json").is_file() for fold in range(1, end + 1)):
                active.add(pool.submit(evaluate_pair, task))
                remaining.remove(task)
        if active:
            done, active = wait(active, timeout=15, return_when=FIRST_COMPLETED)
            for item in done:
                item.result()
        elif remaining:
            time.sleep(15)


def assemble(output):
    metric_rows, selection_rows = [], []
    for period, (first, last, folds) in replay.PERIODS.items():
        columns = {}
        for seed in replay.SEEDS:
            source = output / period / ("seed_%d" % seed)
            with np.load(str(source.with_suffix(".npz")), allow_pickle=False) as raw:
                if not columns:
                    columns["date"] = raw["dates"]
                    assert columns["date"][0] == first and columns["date"][-1] == last
                np.testing.assert_array_equal(columns["date"], raw["dates"])
                for account in RULES:
                    nav = raw[account+"_nav"]
                    columns[account+"_"+str(seed)] = nav
                    stats = paper.summary_metrics(np.r_[paper.INITIAL_CASH, nav])
                    metric_rows.append((period, seed, account, stats["return_pct"], stats["mdd_pct"]))
            with source.with_suffix(".csv").open(newline="") as stream:
                reader = csv.reader(stream)
                assert tuple(next(reader)) == SELECTION_FIELDS
                selections = list(reader)
                assert len(selections) == folds
                selection_rows.extend(selections)
        with gzip.open(str(output / (period + "_daily.csv.gz")), "wt", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(columns)
            writer.writerows(zip(*columns.values()))
    for filename, header, records in (
        ("by_seed.csv", ("period", "seed", "strategy", "return_pct", "mdd_pct"), metric_rows),
        ("selections.csv", SELECTION_FIELDS, selection_rows)):
        with (output / filename).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, default=HERE / "runs/gamma095")
    parser.add_argument("--output", type=Path, default=prior.REPO / "reproduction-output/ppo-discount")
    parser.add_argument("--period", choices=("early", "late"))
    parser.add_argument("--seed", type=int, choices=replay.SEEDS)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--first-fold", action="store_true", help="Check the first fold; do not write output.")
    parser.add_argument("--wait-for-models", action="store_true",
                        help="Start each account when all required training receipts are present.")
    parser.add_argument("--assemble", action="store_true", help="Collect all ten previously checked seed-periods.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.assemble:
        assemble(args.output)
    else:
        periods = [args.period] if args.period else replay.PERIODS
        seeds = [args.seed] if args.seed else replay.SEEDS
        tasks = [(p, s, args.bank, args.output, args.first_fold) for p in periods for s in seeds]
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), mp_context=multiprocessing.get_context("spawn"),
                                 initializer=replay.initialize) as pool:
            if args.wait_for_models:
                evaluate_when_ready(pool, tasks, args.workers)
            else:
                list(pool.map(evaluate_pair, tasks))
        if not args.first_fold and not args.period and not args.seed:
            assemble(args.output)
