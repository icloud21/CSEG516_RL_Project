"""Walk forward with five model-selection rules on the shared KRW-sized candidate bank."""
import argparse
import csv
import gzip
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
CONTROLS = HERE / "controls"
sys.path.insert(0, str(HERE.parent))
import replay
from replay import np, paper

RULES = ("sharpe", "a2c", "ppo2", "ddpg", "return_select")
LABEL = {"PPO": "ppo2", "DDPG": "ddpg", "A2C": "a2c"}
KEYS = ("dates", "nav", "cash", "shares", "fills", "fees", "tradable", "risk", "delayed", "delayed_after_clear")


def evaluate(pair):
    period, seed = pair
    start, last, folds = replay.PERIODS[period]
    scenario = "sensitivity" if period == "early" else "strict"
    market = replay.MARKETS[scenario]
    archive = CONTROLS / period / ("seed_%d.json" % seed)
    saved = replay.read(archive)
    assert saved["market_sha256"] == replay.DIGESTS["late"]
    run = replay.SEEDS.index(seed) + 1
    histories = {rule: {key: [] for key in KEYS} for rule in RULES}
    previous = dict.fromkeys(RULES)
    pending = {rule: np.zeros(30, dtype=bool) for rule in RULES}
    selections = []
    for fold in range(1, folds + 1):
        folder = replay.BANK[period] / "won" / ("seed_%d" % seed) / ("fold_%02d" % fold)
        info = replay.read(folder / "fold.json")
        baseline = saved["folds"][fold - 1]
        assert (info["arm"], info["seed"], info["fold"]) == ("won", seed, fold)
        assert info["state_dim"] == 181 and info["panel_sha256"] == replay.DIGESTS[period]
        assert info["training_steps"] == {"A2C": 30000, "PPO": 99968, "DDPG": 10000}
        threshold = info["turbulence_threshold"]
        assert threshold == baseline["threshold"]
        valid = info["validation_dates"]
        trade = [d for d in info["trade_dates"] if d <= last]
        v, t = market.index(valid[0]), market.index(trade[0])
        end = t + len(trade)
        assert len(valid) == 63 and market.dates[v:t].tolist() == valid
        assert market.dates[t:end].tolist() == trade and market.dates[v-1] == info["train_dates"][-1]
        scores, returns, models = {}, {}, {}
        try:
            for index, name in enumerate(paper.NAMES):
                weights = folder / (name + ".zip")
                assert paper.digest(weights) == info["model_sha256"][name] == baseline["model_sha256"][name]
                models[name] = replay.CLASSES[name].load(str(weights), n_cpu_tf_sess=1)
                env = replay.WonFullEnv(market, v, t, threshold)
                replay.trajectory(env, models[name], name, paper.noise_for(run, fold, index), np.zeros(30, bool))
                nav = np.asarray(env.asset_memory)
                assert len(nav) == 64 and nav[0] == paper.INITIAL_CASH
                returns[name] = 100 * (nav[-1] / nav[0] - 1)
                scores[name] = paper.sharpe(nav)
                archived = baseline["scores"][name]
                if archived is None:
                    assert not np.isfinite(scores[name])
                else:
                    np.testing.assert_allclose(scores[name], archived, rtol=0, atol=1e-8)
            winners = {rule: name for name, rule in LABEL.items()}
            winners["sharpe"] = paper.select(*(scores[name] for name in paper.NAMES))
            winners["return_select"] = paper.select(*(returns[name] for name in paper.NAMES))
            assert winners["sharpe"] == baseline["winner"]
            noise = paper.noise_for(run, fold, 4)
            for rule in RULES:
                name = winners[rule]
                history = histories[rule]
                env = replay.WonFullEnv(market, t, end, threshold, previous_state=previous[rule])
                expected = history["nav"][-1] if history["nav"] else paper.INITIAL_CASH
                np.testing.assert_allclose(env.value, expected, rtol=0, atol=0.0001)
                previous[rule] = replay.trajectory(env, models[name], name, noise, pending[rule], history)
            selections.append([period, seed, fold, LABEL[winners["sharpe"]], LABEL[winners["return_select"]],
                               valid[0], valid[-1], trade[0], trade[-1]]
                              + [metric[name] for metric in (scores, returns) for name in paper.NAMES])
        finally:
            for model in models.values():
                model.sess.close()
        if fold % 5 == 0:
            print(period, seed, "completed fold", fold, "/", folds, flush=True)
    dates = histories["sharpe"]["dates"]
    for rule in RULES:
        np.testing.assert_array_equal(histories[rule]["dates"], dates)
    nav = np.column_stack([histories[rule]["nav"] for rule in RULES])
    if period == "early":
        dates = [start] + dates
        nav = np.vstack((np.full(len(RULES), paper.INITIAL_CASH), nav))
    np.testing.assert_array_equal(dates, market.dates[market.index(start):market.index(last)+1])
    npz = archive.with_suffix(".npz")
    assert paper.digest(npz) == saved["daily_sha256"]
    with np.load(str(npz), allow_pickle=False) as reference:
        np.testing.assert_array_equal(reference["dates"], dates)
        np.testing.assert_allclose(nav[:, 0], reference["nav"], rtol=0, atol=0.0001)
    assert np.all(np.isfinite(nav)) and np.all(nav > 0)
    print(period, seed, "matched all daily control values", flush=True)
    return period, seed, dates, nav, selections


def write(results, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "selections.csv").open("w", newline="") as pick, (output / "by_seed.csv").open("w", newline="") as summary:
        choices, metrics = csv.writer(pick), csv.writer(summary)
        choices.writerow(["period", "seed", "fold", "sharpe", "return_select", "validation_start",
                          "validation_end", "trade_start", "trade_end"]
                         + [m + "_" + LABEL[n] for m in ("sharpe", "validation_return_pct") for n in paper.NAMES])
        metrics.writerow(["period", "seed", "strategy", "return_pct", "mdd_pct"])
        for period in replay.PERIODS:
            values = []
            for seed in replay.SEEDS:
                _, _, dates, nav, selected = results[period, seed]
                if values:
                    np.testing.assert_array_equal(dates, values[0])
                else:
                    values.append(dates)
                choices.writerows(selected)
                for i, rule in enumerate(RULES):
                    account = nav[:, i]
                    values.append(account)
                    stats = paper.summary_metrics(np.r_[paper.INITIAL_CASH, account])
                    metrics.writerow([period, seed, rule, stats["return_pct"], stats["mdd_pct"]])
            with gzip.open(str(output / (period + "_daily.csv.gz")), "wt", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["date"] + ["%s_%d" % (rule, seed) for seed in replay.SEEDS for rule in RULES])
                writer.writerows(zip(*values))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--output", type=Path, default=REPO / "reproduction-output/single-policy")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    pairs = [(period, seed) for seed in replay.SEEDS for period in replay.PERIODS]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn"),
                             initializer=replay.initialize) as pool:
        outcomes = {(r[0], r[1]): r for r in pool.map(evaluate, pairs)}
    write(outcomes, args.output)
