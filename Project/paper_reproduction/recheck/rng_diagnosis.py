"""Repeat Table 4 trading with archived winners fixed and fresh execution noise.

Run once in each matching SB2 environment with the version as its argument.
The same innovation seeds are used for corresponding runs in the two versions.
Training, validation/selection, market dates and execution rules are held fixed.
"""
import argparse
import gc
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "variance_study"))
import replay_order_sampling as order
import numpy as np
from restore_env import INITIAL_CASH, MarketData, PaperEnv
from run_historical import DATA, digest


def replay(task):
    import pandas as pd
    import tensorflow as tf
    from stable_baselines import A2C, PPO2, DDPG

    run, version = task
    order.clear_tf_logging()
    assert version == tf.__version__
    folder = "author_results" if version == "1.15.4" else "author_results_tf150"
    bank = HERE / folder / ("run_%02d" % run)
    cfg = json.loads((bank / "config.json").read_text())
    assert cfg["runtime"][3] == version and cfg["data_sha256"] == digest(DATA)
    data = MarketData(DATA)
    panel = pd.read_csv(DATA, index_col=0).sort_values(["datadate", "tic"])
    shape = (len(data.dates), len(data.tickers))
    data.indicators = np.concatenate([panel[k].to_numpy().reshape(shape)
                                     for k in ("macd", "rsi", "cci", "adx")], axis=1)
    data.turbulence = panel.turbulence.to_numpy().reshape(shape)[:, 0]
    np.testing.assert_array_equal(data.indicators.astype(np.float32), data.observations[:, 61:])
    prev = [None] * order.SAMPLES
    last_reference = None
    checked_ddpg = 0
    for fold in range(1, 19):
        path = bank / ("fold_%02d" % fold)
        info = json.loads((path / "fold.json").read_text())
        dates = info["trade_dates"]
        weight, actions_path = path / "selected.zip", path / "path.npz"
        assert digest(weight) == info["selected_sha256"] and digest(actions_path) == info["path_sha256"]
        with np.load(str(actions_path), allow_pickle=False) as arrays:
            original = arrays["trade_actions"]
        args = (data, data.index(dates[0]), data.index(dates[-1]) + 1, info["turbulence_threshold"])
        assert data.dates[args[1]:args[2]].tolist() == dates and original.shape == (63, 30)
        reference = PaperEnv(*args, previous_state=last_reference)
        reference_obs = reference.reset()
        envs = [PaperEnv(*args, previous_state=p) for p in prev]
        obs = [env.reset() for env in envs]
        name = info["winner"]
        model = {"A2C": A2C, "PPO": PPO2, "DDPG": DDPG}[name].load(str(weight), n_cpu_tf_sess=1)
        try:
            if name != "DDPG":
                obs_ph, mean_op, draws = order.sample_ops(model, run, fold)
            for day in range(63):
                if name == "DDPG":
                    ref_action = model.predict(reference_obs, deterministic=True)[0]
                    np.testing.assert_array_equal(ref_action, original[day])
                    checked_ddpg += 1
                else:
                    ref_mean = model.sess.run(mean_op, {obs_ph: reference_obs[None, :]})[0]
                    np.testing.assert_array_equal(model.predict(reference_obs, deterministic=True)[0],
                                                  np.clip(ref_mean, -1, 1))
                reference_obs, _, done, _ = reference.step(original[day])
                assert done == (day == 62)
                for draw, env in enumerate(envs):
                    if name == "DDPG":
                        action = model.predict(obs[draw], deterministic=True)[0]
                    else:
                        sample = model.sess.run(draws[draw], {obs_ph: obs[draw][None, :]})[0]
                        action = np.clip(sample, model.action_space.low, model.action_space.high)
                    obs[draw], _, done, _ = env.step(action)
                    assert done == (day == 62)
        finally:
            model.sess.close()
        np.testing.assert_array_equal(reference.asset_memory, info["nav"])
        last_reference = reference.render()
        np.testing.assert_array_equal(last_reference, info["last_state"])
        prev = [env.render() for env in envs]
        del model
        gc.collect()
    return (np.array([env.value for env in envs]) / INITIAL_CASH - 1) * 100, checked_ddpg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("1.15.4", "1.15.0"))
    version = parser.parse_args().version
    with ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context("spawn")) as pool:
        results = list(pool.map(replay, [(r, version) for r in range(1, 6)]))
    returns = np.stack([r[0] for r in results])
    means = returns.mean(axis=1)
    within = returns.var(axis=1, ddof=1).mean()
    between = means.var(ddof=1) - within / order.SAMPLES
    result = {"tensorflow": version, "draws_per_run": order.SAMPLES, "runs": len(returns),
              "original_daily_navs_verified": 63 * 18 * 5,
              "archived_ddpg_action_vectors_verified": sum(r[1] for r in results),
              "graph_seed": order.GRAPH_SEED,
              "op_seed": "100000 * run + 1000 * fold + draw (all one-based)",
              "terminal_returns_pct": returns.tolist(), "run_means_pct": means.tolist(),
              "mean_return_pct": float(means.mean()), "pooled_within_sd_pp": float(np.sqrt(within)),
              "run_within_sd_pp": returns.std(axis=1, ddof=1).tolist(),
              "between_sd_pp_corrected_for_finite_draws": float(np.sqrt(between)),
              "estimated_fraction_within": float(within / (within + between))}
    target = HERE / ("rng_diagnosis_tf%s.json" % version.replace(".", ""))
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(version, means, result["pooled_within_sd_pp"], result["estimated_fraction_within"])


if __name__ == "__main__":
    main()
