"""Paired replay of frozen TF 1.15.4 candidates selected by validation return or Sharpe."""
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ("RCALL_NUM_CPU", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[key] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np

from compare_baselines import candidate_files
from verify_feature_inputs import market_from_published_panel
from selection_diagnosis import select
from restore_env import INITIAL_CASH, PaperEnv
from verify_results import sharpe


HERE = Path(__file__).resolve().parent
BANKS = ("author_results", "author_results_tf154_cpu_repeat")
MODELS = ("PPO", "A2C", "DDPG")
DRAWS = 8


def replay(bank_index, run):
    from stable_baselines import A2C, DDPG, PPO2
    import tensorflow as tf
    tf.logging.set_verbosity(tf.logging.ERROR)
    bank = HERE / BANKS[bank_index] / ("run_%02d" % run)
    cfg = json.loads((bank / "config.json").read_text())
    assert cfg["runtime"][3] == tf.__version__ == "1.15.4" and not cfg["cuda_build"]
    classes = {"PPO": PPO2, "A2C": A2C, "DDPG": DDPG}
    data = market_from_published_panel()
    prior = [[None] * DRAWS for _ in range(2)]
    archived_prior = None
    folds = []
    for fold in range(1, 19):
        directory = bank / ("fold_%02d" % fold)
        record = json.loads((directory / "fold.json").read_text())
        with np.load(str(directory / "path.npz"), allow_pickle=False) as z:
            validation = [z["validation_nav_" + m] for m in MODELS]
            archived_actions = z["trade_actions"]
        assert all(len(nav) == 63 and nav[0] == INITIAL_CASH for nav in validation)
        val_return = [float(nav[-1] / nav[0] - 1) for nav in validation]
        chosen = [select(*(sharpe(nav) for nav in validation)), select(*val_return)]
        assert chosen[0] == record["winner"]
        assert record["validation_dates"][-1] < record["trade_dates"][0]
        start = data.index(record["trade_dates"][0])
        stop = data.index(record["trade_dates"][-1]) + 1
        assert data.dates[start:stop].tolist() == record["trade_dates"]
        settings = (data, start, stop, record["turbulence_threshold"])
        reference = PaperEnv(*settings, previous_state=archived_prior)
        reference.reset()
        for action in archived_actions:
            reference.step(action)
        np.testing.assert_array_equal(reference.asset_memory, record["nav"])
        archived_prior = reference.render()
        np.testing.assert_array_equal(archived_prior, record["last_state"])
        files = candidate_files(bank, record)
        # Day/draw-specific Gaussian innovations are identical in both arms,
        # including across a switch of stochastic model. DDPG consumes no noise.
        rng = np.random.RandomState(20261204 + 10000 * bank_index + 100 * run + fold)
        noise = rng.standard_normal((63, DRAWS, 30)).astype(np.float32)
        for name in sorted(set(chosen)):
            model = classes[name].load(str(files[name]), n_cpu_tf_sess=1)
            try:
                if name != "DDPG":
                    policy = model.step.__self__
                    dist = policy.proba_distribution
                for arm, winner in enumerate(chosen):
                    if winner != name:
                        continue
                    envs = [PaperEnv(*settings, previous_state=p) for p in prior[arm]]
                    obs = np.asarray([e.reset() for e in envs])
                    for day in range(63):
                        if name == "DDPG":
                            actions = model.predict(obs, deterministic=True)[0]
                        else:
                            mean, std = model.sess.run([dist.mean, dist.std], {policy.obs_ph: obs})
                            if day == 0:
                                np.testing.assert_array_equal(np.clip(mean, -1, 1),
                                                              model.predict(obs, deterministic=True)[0])
                            actions = np.clip(mean + std * noise[day], -1, 1)
                        obs = np.asarray([env.step(action)[0] for env, action in zip(envs, actions)])
                    prior[arm] = [e.render() for e in envs]
                    if arm == 0:
                        sharpe_nav = [e.asset_memory[-1] for e in envs]
                    else:
                        cr_nav = [e.asset_memory[-1] for e in envs]
            finally:
                model.sess.close()
        folds.append(dict(fold=fold, sharpe=chosen[0], validation_return=chosen[1],
                          validation_return_tie=val_return.count(max(val_return)) > 1))
        if all(f["sharpe"] == f["validation_return"] for f in folds):
            np.testing.assert_array_equal(sharpe_nav, cr_nav)
    terminal = (np.asarray([sharpe_nav, cr_nav]) / INITIAL_CASH - 1) * 100
    return dict(bank=BANKS[bank_index], run=run, folds=folds, terminal_pct=terminal.tolist(),
                mean_over_execution_draws_pct=terminal.mean(axis=1).tolist())


def main():
    jobs = [(idx, run) for idx in range(2) for run in range(1, 6)]
    with ProcessPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(replay, i, r) for i, r in jobs]
        results = [future.result() for future in futures]
    groups = {}
    for name in BANKS + ("all",):
        runs = [r for r in results if name == "all" or r["bank"] == name]
        pairs = np.array([r["mean_over_execution_draws_pct"] for r in runs])
        diff = pairs[:, 1] - pairs[:, 0]
        folds = [f for r in runs for f in r["folds"]]
        groups[name] = dict(n_banks=len(runs), windows=len(folds),
                            different_winners=sum(f["sharpe"] != f["validation_return"] for f in folds),
                            ties_validation_return=sum(f["validation_return_tie"] for f in folds),
                            mean_pct=pairs.mean(axis=0).tolist(), sd_between_bank_means_pp=pairs.std(axis=0, ddof=1).tolist(),
                            mean_difference_pp=float(diff.mean()), improved_banks=int(sum(diff > 0)))
    payload = dict(methods=["validation_sharpe", "validation_net_return"], draws_per_bank=DRAWS,
                   group_summary=groups, replayed_archive_nav_marks=10*18*63, runs=results)
    (HERE / "return_selector_replay.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(groups))


if __name__ == "__main__":
    main()
