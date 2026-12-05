"""Evaluate order-sampling sensitivity conditional on the 90 Table 4 winners.

Use the reproduction's Python 3.7/SB2 environment. Each stochastic account's
Gaussian generator has a preassigned seed per training bank, fold and account.
No training, selection, or cross-account portfolio reset is performed.
"""
import csv
import gc
import json
import multiprocessing
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "paper_reproduction"
sys.path.insert(0, str(PAPER))
from run_historical import DATA, digest


SAMPLES = 32
GRAPH_SEED = 20261203
OUTPUT = HERE / "order_sampling"


def clear_tf_logging():
    import tensorflow as tf
    tf.logging.set_verbosity(tf.logging.ERROR)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="stable-baselines is in maintenance mode.*")


def sample_ops(model, run, fold):
    """SB2 2.10.2 DiagGaussianProbabilityDistribution.sample(), explicit op seed."""
    import tensorflow as tf
    from stable_baselines.common.distributions import DiagGaussianProbabilityDistribution

    policy = model.step.__self__
    dist = policy.proba_distribution
    assert isinstance(dist, DiagGaussianProbabilityDistribution)
    with model.graph.as_default():
        tf.set_random_seed(GRAPH_SEED)
        actions = []
        for account in range(1, SAMPLES + 1):
            seed = run * 100000 + fold * 1000 + account
            noise = tf.random_normal(tf.shape(dist.mean), dtype=dist.mean.dtype, seed=seed)
            actions.append(dist.mean + dist.std * noise)
        return policy.obs_ph, dist.mean, actions


def evaluate_bank(run):
    clear_tf_logging()
    import numpy as np
    from stable_baselines import A2C, DDPG, PPO2
    from restore_env import MarketData, PaperEnv, INITIAL_CASH

    data = MarketData(DATA)
    bank = PAPER / "results" / "run_{:02d}".format(run)
    algorithms = {"A2C": A2C, "PPO": PPO2, "DDPG": DDPG}
    previous = [None] * (SAMPLES + 1)
    archived_previous = None
    trajectories, dates = [], []
    for fold in range(1, 19):
        folder = bank / "fold_{:02d}".format(fold)
        record = json.loads((folder / "fold.json").read_text(encoding="utf-8"))
        weights = folder / "selected.zip"
        assert digest(weights) == record["selected_sha256"]
        source_actions = folder / "path.npz"
        assert digest(source_actions) == record["path_sha256"]
        with np.load(str(source_actions)) as raw:
            archived_actions = raw["trade_actions"].copy()
        days = record["trade_dates"]
        start, stop = data.index(days[0]), data.index(days[-1]) + 1
        assert len(days) == 63 and data.dates[start:stop].tolist() == days
        dates.extend(days)
        settings = (data, start, stop, record["turbulence_threshold"])
        reference = PaperEnv(*settings, previous_state=archived_previous)
        for i, action in enumerate(archived_actions):
            _, _, done, _ = reference.step(action)
            assert done == (i == 62)
        np.testing.assert_array_equal(reference.asset_memory, record["nav"])
        archived_previous = reference.render()
        np.testing.assert_array_equal(archived_previous, record["last_state"])
        envs = [PaperEnv(*settings, previous_state=state) for state in previous]
        observations = [env.reset() for env in envs]
        if trajectories:
            np.testing.assert_array_equal([env.asset_memory[0] for env in envs], trajectories[-1][-1])
        name = record["winner"]
        model = algorithms[name].load(str(weights), n_cpu_tf_sess=1)
        try:
            if name != "DDPG":
                obs_ph, mean_op, draws = sample_ops(model, run, fold)
            for day in range(63):
                for account, env in enumerate(envs):
                    obs = observations[account]
                    if name == "DDPG" or account == 0:
                        action, _ = model.predict(obs, deterministic=True)
                        if name != "DDPG":
                            mean = model.sess.run(mean_op, {obs_ph: obs[None, :]})[0]
                            np.testing.assert_array_equal(action, np.clip(mean, -1, 1))
                    else:
                        raw_action = model.sess.run(draws[account - 1], {obs_ph: obs[None, :]})[0]
                        action = np.clip(raw_action, model.action_space.low, model.action_space.high)
                    if not np.isfinite(action).all():
                        raise ValueError("Nonfinite policy action")
                    observations[account], _, done, _ = env.step(action)
                    assert done == (day == 62)
            trajectories.append(np.array([env.asset_memory for env in envs]).T)
            previous = [env.render() for env in envs]
            for env in envs:
                assert env.asset_memory[-1] == env.value
        finally:
            model.sess.close()
        del model
        gc.collect()
    equity = np.concatenate(trajectories)
    assert equity.shape == (1134, SAMPLES + 1) and len(dates) == 1134
    np.testing.assert_array_equal(equity[0], np.full(SAMPLES + 1, INITIAL_CASH))
    target = OUTPUT / "run_{:02d}_daily.csv".format(run)
    with target.with_suffix(".partial").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["trade_date", "deterministic"] + ["draw_{:02d}".format(a) for a in range(1, SAMPLES + 1)])
        writer.writerows([d] + row.tolist() for d, row in zip(dates, equity))
    target.with_suffix(".partial").replace(target)
    returns = 100 * (equity[-1] / INITIAL_CASH - 1)
    print("bank {} deterministic {:.4f}, stochastic mean {:.4f}, SD {:.4f}".format(
        run, returns[0], returns[1:].mean(), returns[1:].std(ddof=1)), flush=True)
    return returns


def main():
    import numpy as np
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context("spawn")) as pool:
        returns = np.array(list(pool.map(evaluate_bank, range(1, 6))))
    with (OUTPUT / "terminal_returns.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("training_bank", "execution", "draw", "cumulative_return_pct"))
        for bank, row in enumerate(returns, 1):
            writer.writerow((bank, "deterministic", "", row[0]))
            writer.writerows((bank, "stochastic", index, value) for index, value in enumerate(row[1:], 1))
    stochastic = returns[:, 1:]
    within = stochastic.var(axis=1, ddof=1).mean()
    between = stochastic.mean(axis=1).var(ddof=1) - within / SAMPLES
    summary = {
        "banks": len(returns), "stochastic_paths_per_bank": SAMPLES,
        "deterministic_return_pct": returns[:, 0].tolist(),
        "deterministic_mean_return_pct": returns[:, 0].mean(),
        "deterministic_sd_across_banks_pp": returns[:, 0].std(ddof=1),
        "stochastic_bank_mean_return_pct": stochastic.mean(axis=1).tolist(),
        "stochastic_bank_sd_pp": stochastic.std(axis=1, ddof=1).tolist(),
        "stochastic_mean_return_pct": stochastic.mean(),
        "stochastic_pooled_within_bank_variance_pp2": within,
        "stochastic_between_bank_variance_corrected_pp2": between,
        "stochastic_estimated_single_run_sd_pp": np.sqrt(within + between),
        "original_action_replay_verified_navs": 5 * 18 * 63,
        "graph_seed": GRAPH_SEED,
        "op_seed_formula": "100000 * bank + 1000 * fold + draw; 1-based bank, fold and draw",
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
