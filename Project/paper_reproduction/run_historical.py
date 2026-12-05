"""Re-train the KOSPI Table 4 three-model ensemble with Stable Baselines 2.

Based on Kong and So's EAASTUDRL, revision 7f34003a422470140d7ba94b474bde7ecaae6879,
model/models_kospi.py (train_A2C/PPO/DDPG, run_ensemble_strategy, DRL_validation
and DRL_prediction) and run_DRL_kospi.ipynb. Supports Python 3.7.
"""
import argparse
import contextlib
import csv
import gc
import hashlib
import json
import multiprocessing
import os
import platform
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "TF_NUM_INTEROP_THREADS", "TF_NUM_INTRAOP_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

BASE = Path(__file__).resolve().parent
DATA = BASE.parents[1] / "data" / "eaastudrl" / "kospi30_done_data.csv"
DATA_HASH = "cc800a9551f83ca2a58f027669e711241392c00237deff09b84246dd874a4e43"
BUDGET = (("A2C", 30000), ("PPO", 100000), ("DDPG", 10000))
PAPER_VERSION = "7f34003a422470140d7ba94b474bde7ecaae6879"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, record):
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    temp.replace(path)


@contextlib.contextmanager
def claim_run(path):
    # A process crash releases OS locking; completed fold directories are durable.
    with path.open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def split_dates(market):
    import numpy as np
    window = 63
    dates = market.dates
    first = int(np.searchsorted(dates, 20151001, side="right"))
    ref = market.turbulence[(dates < 20151000) & (dates >= 20090000)]
    upper = np.quantile(ref, .90)
    folds = []
    for i in range(window * 2, len(dates) - first, window):
        valid_start, test_start, stop = first + i - 2 * window, first + i - window, first + i
        # The historical driver's last included turbulence is the validation start.
        trailing = market.turbulence[valid_start - window + 1:valid_start + 1]
        cutoff = upper if trailing.mean() > upper else np.quantile(ref, 1)
        folds.append((i, valid_start, test_start, stop, float(cutoff)))
    if (len(folds) != 18 or dates[folds[0][2]] != 20160105 or
            dates[folds[-1][3] - 1] != 20200814):
        raise ValueError("Historical notebook dates do not match the archived Korean ledger")
    return folds


def select_winner(scores):
    ppo, a2c, ddpg = (scores[k] for k in ("PPO", "A2C", "DDPG"))
    if ppo >= a2c and ppo >= ddpg:
        return "PPO"
    if a2c > ppo and a2c > ddpg:
        return "A2C"
    return "DDPG"


def validation_sharpe(nav):
    import numpy as np
    values = np.asarray(nav, dtype=np.float64)
    daily = values[1:] / values[:-1] - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(2 * daily.mean() / daily.std(ddof=1))


def rollout(model, vec, first_obs, sessions, record_actions=False):
    import numpy as np
    obs = first_obs
    actions = []
    state = None
    for i in range(sessions):
        # Preserve SB2 prediction defaults. Sampling even at the terminal call
        # matters for the later use of the same live stochastic actor.
        action, _ = model.predict(obs)
        if record_actions:
            actions.append(action[0].copy())
        obs, _, done, info = vec.step(action)
        if i == sessions - 2:
            state = vec.envs[0].render()
        if bool(done[0]) != (i == sessions - 1):
            raise ValueError("Unexpected terminal date")
    nav = np.asarray(info[0]["equity_history"], dtype=np.float64)
    if nav.size != sessions or not np.isfinite(nav).all():
        raise ValueError("Invalid account history")
    return nav, state, np.asarray(actions, dtype=np.float32)


def train(algorithm, steps, env):
    import numpy as np
    from stable_baselines import A2C, DDPG, PPO2
    from stable_baselines.common.noise import OrnsteinUhlenbeckActionNoise
    kwargs = dict(n_cpu_tf_sess=1)
    if algorithm == "A2C":
        model = A2C("MlpPolicy", env, verbose=0, **kwargs)
    elif algorithm == "PPO":
        model = PPO2("MlpPolicy", env, ent_coef=.005, nminibatches=8, **kwargs)
    else:
        size = env.action_space.shape[-1]
        noise = OrnsteinUhlenbeckActionNoise(mean=np.zeros(size), sigma=.5 * np.ones(size))
        model = DDPG("MlpPolicy", env, param_noise=None, action_noise=noise, **kwargs)
    model.learn(total_timesteps=steps)
    return model


def fit_fold(market, fold, prev, save_to, run_number):
    import numpy as np
    from stable_baselines.common.vec_env import DummyVecEnv
    from restore_env import PaperEnv
    iteration, validation, test, stop, threshold = fold
    dates = market.dates
    train_start = int(np.searchsorted(dates, 20090000))
    training = DummyVecEnv([lambda: PaperEnv(market, train_start, validation)])
    validating = DummyVecEnv([lambda: PaperEnv(market, validation, test, threshold)])
    initial_validation = validating.reset()
    models, scores, paths, performed, seconds = {}, {}, {}, {}, {}
    trading = None
    try:
        for name, requested in BUDGET:
            started = time.monotonic()
            model = train(name, requested, training)
            models[name] = model
            nav, _, _ = rollout(model, validating, initial_validation, test - validation)
            scores[name] = validation_sharpe(nav)
            paths["validation_nav_" + name] = nav
            performed[name] = int(model.num_timesteps)
            seconds[name] = round(time.monotonic() - started, 3)
            print("run={} i={} {} completed {} steps in {:.1f}s".format(
                run_number, iteration, name, performed[name], seconds[name]), flush=True)

        winner = select_winner(scores)
        trading = DummyVecEnv([lambda: PaperEnv(market, test, stop, threshold, prev)])
        nav, state, actions = rollout(models[winner], trading, trading.reset(), stop - test, True)
        if len(state) != 181 or not np.isclose(nav[-1], state[0] + np.dot(state[1:31], state[31:61]),
                                                atol=.0001, rtol=0):
            raise ValueError("Terminal account does not match cash plus stock holdings")
        if prev is not None and not np.isclose(nav[0], prev[0] + np.dot(prev[1:31], prev[31:61]),
                                               atol=.0001, rtol=0):
            raise ValueError("Previous block closing account was not carried forward")
        paths["trade_actions"] = actions
        np.savez_compressed(str(save_to / "path.npz"), **paths)
        weights = save_to / "selected.zip"
        models[winner].save(str(weights))
        result = dict(iteration=iteration, winner=winner,
                      scores={k: float(v) if np.isfinite(v) else None for k, v in scores.items()},
                      train_dates=[int(dates[train_start]), int(dates[validation - 1])],
                      validation_dates=dates[validation:test].tolist(), trade_dates=dates[test:stop].tolist(),
                      nav=nav.tolist(), last_state=state, selected_sha256=digest(weights),
                      path_sha256=digest(save_to / "path.npz"), training_steps=performed, seconds=seconds,
                      turbulence_threshold=threshold)
        write_json(save_to / "fold.json", result)
        return result
    finally:
        for obj in models.values():
            obj.sess.close()
        for env in (trading, validating, training):
            if env is not None:
                env.close()


def read_complete(folder, iteration):
    import numpy as np
    with (folder / "fold.json").open(encoding="utf-8") as f:
        out = json.load(f)
    if (out["iteration"] != iteration or len(out["nav"]) != 63
            or not np.isfinite(out["nav"]).all() or len(out["last_state"]) != 181
            or out["selected_sha256"] != digest(folder / "selected.zip")
            or out["path_sha256"] != digest(folder / "path.npz")):
        raise ValueError("Invalid previously completed fold {}".format(folder))
    return out


def run_repeat(task):
    import gym
    import numpy as np
    import stable_baselines
    import tensorflow as tf
    from restore_env import MarketData
    run_number, csv_file, result_root, max_folds = task
    destination = Path(result_root) / "run_{:02d}".format(run_number)
    destination.mkdir(exist_ok=True, parents=True)
    versions = dict(stable_baselines=stable_baselines.__version__, tensorflow=tf.__version__, gym=gym.__version__,
                    numpy=np.__version__, python=sys.version.split()[0], host=platform.platform())
    expected = {"stable_baselines": "2.10.2", "tensorflow": "1.15.4", "gym": "0.15.3",
                "python": "3.7.11", "numpy": "1.19.1"}
    if any(versions[key] != value for key, value in expected.items()):
        raise ValueError("Unexpected legacy runtime versions: {}".format(versions))
    config = dict(versions=versions, historical_revision=PAPER_VERSION, data_sha256=digest(Path(csv_file)),
                  driver_sha256=digest(Path(__file__)), environment_sha256=digest(BASE / "restore_env.py"),
                  requested_steps=dict(BUDGET), seed=None, n_envs=1, tf_threads=1, device="CPU")
    if config["data_sha256"] != DATA_HASH:
        raise ValueError("KOSPI data hash mismatch")
    with claim_run(destination / ".lock"):
        config_path = destination / "config.json"
        if config_path.exists():
            with config_path.open(encoding="utf-8") as f:
                if json.load(f) != config:
                    raise ValueError("Previously saved configuration differs in {}".format(destination))
        else:
            write_json(config_path, config)
        market = MarketData(csv_file)
        previous = None
        all_rows = []
        for n, fold in enumerate(split_dates(market)[:max_folds], 1):
            sub = destination / "fold_{:02d}".format(n)
            if sub.exists():
                record = read_complete(sub, fold[0])
            else:
                with tempfile.TemporaryDirectory(prefix=".building_", dir=str(destination)) as scratch:
                    building = Path(scratch) / sub.name
                    building.mkdir()
                    record = fit_fold(market, fold, previous, building, run_number)
                    building.rename(sub)
                gc.collect()
            previous = record["last_state"]
            for i, (date, value) in enumerate(zip(record["trade_dates"], record["nav"])):
                marked = all_rows[-1][0] if i == 0 and all_rows else date
                all_rows.append((date, marked, n, record["winner"], value))
            print("run={} fold={}/18 winner={} last_nav={:.3f}".format(
                run_number, n, record["winner"], record["nav"][-1]), flush=True)
        tmp = destination / "daily.partial"
        with tmp.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("trade_date", "mark_date", "fold", "model", "equity"))
            writer.writerows(all_rows)
        tmp.replace(destination / ("daily.csv" if max_folds == 18 else "daily_through_{:02d}.csv".format(max_folds)))
        return run_number, max_folds, (all_rows[-1][-1] / 1e9 - 1) * 100


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-ids", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--workers", type=int, default=5, help="concurrent independent repetitions")
    parser.add_argument("--max-folds", type=int, default=18, choices=range(1, 19))
    parser.add_argument("--csv", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=BASE / "results")
    args = parser.parse_args()
    if args.workers < 1 or len(set(args.run_ids)) != len(args.run_ids) or min(args.run_ids) < 1:
        parser.error("Provide positive, distinct run IDs and a positive worker count")
    tasks = [(k, str(args.csv.resolve()), str(args.output.resolve()), args.max_folds) for k in args.run_ids]
    with ProcessPoolExecutor(max_workers=min(len(tasks), args.workers),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for future in as_completed([pool.submit(run_repeat, task) for task in tasks]):
            run, folds, ret = future.result()
            print("Completed run {} through {} of 18 folds: {:.4f}%".format(run, folds, ret), flush=True)


if __name__ == "__main__":
    main()
