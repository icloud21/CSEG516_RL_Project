"""Train independent walk-forward policy streams in the restored TF 1.15.4 CPU environment."""
import argparse
import contextlib
import fcntl
import functools
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
PAPER = HERE.parent / "paper_reproduction"
sys.path.insert(0, str(PAPER / "recheck"))
from run_author_driver import CACHE, REV, digest, load_functions, source_files

PANEL = BASE / "data" / "post2020" / "panel.csv"
HISTORY = BASE / "data" / "eaastudrl" / "kospi30_done_data.csv"
ROOT = HERE / "runs"
START = 20200901
END = 20251231
WINDOW = 63
FIRST_SEED = 4100000
ALGORITHMS = ("A2C", "PPO", "DDPG")
BUDGET = {"A2C": 30000, "PPO": 100000, "DDPG": 10000}
ACTUAL = {"A2C": 30000, "PPO": 99968, "DDPG": 10000}


def partitions(dates):
    import numpy as np
    first, end = np.searchsorted(dates, [START, END + 1])
    if dates[first] != START or dates[end - 1] < 20251229:
        raise ValueError("The dataset must cover the full preregistered trading period")
    for start in range(int(first), int(end), WINDOW):
        yield start - WINDOW, start, min(start + WINDOW, int(end))


def confirmed_dates():
    import numpy as np
    import pandas as pd
    from data_prep import RAW, parse_raw
    old = pd.read_csv(HISTORY, usecols=["datadate"]).datadate.unique()
    raw = parse_raw((RAW / "005930.txt").read_bytes())
    return np.union1d(old, [int(row[0]) for row in raw if int(row[0]) > old.max()])


def worker_init():
    global MARKET, FOLDS, NP, NS, VEC, ENV, MODELS, DATA_HASH
    import gym
    import numpy as np
    import pandas as pd
    import stable_baselines
    import tensorflow as tf
    from stable_baselines import A2C, DDPG, PPO2
    from stable_baselines.common.noise import OrnsteinUhlenbeckActionNoise
    from stable_baselines.common.vec_env import DummyVecEnv
    from market_env import OpenEnv, OpenMarket

    versions = (sys.version.split()[0], tf.__version__, stable_baselines.__version__, np.__version__, pd.__version__, gym.__version__)
    assert versions == ("3.7.11", "1.15.4", "2.10.2", "1.19.1", "1.0.3", "0.15.3"), versions
    tf.logging.set_verbosity(tf.logging.ERROR)
    NP, VEC, ENV = np, DummyVecEnv, OpenEnv
    DATA_HASH = None
    MARKET = OpenMarket(HISTORY)
    FOLDS = list(partitions(confirmed_dates()))
    MODELS = {"A2C": A2C, "PPO": PPO2, "DDPG": DDPG}
    NS = dict(np=np, time=time, OrnsteinUhlenbeckActionNoise=OrnsteinUhlenbeckActionNoise)
    load_functions(CACHE / "model/models_kospi.py", ["train_" + alg for alg in ALGORITHMS], NS)


def load_panel():
    global MARKET, DATA_HASH
    if DATA_HASH is not None:
        return
    from market_env import OpenMarket
    while not PANEL.is_file():
        time.sleep(2)
    full = OpenMarket(PANEL)
    assert FOLDS == list(partitions(full.dates))
    NP.testing.assert_array_equal(full.dates, confirmed_dates())
    cutoff = FOLDS[0][0]
    # Only use the historical warm start if its complete training inputs,
    # execution tape, and marks match the definitive file.
    for field in ("dates", "prices", "opens", "tradable", "observations", "turbulence"):
        NP.testing.assert_array_equal(getattr(MARKET, field)[:cutoff], getattr(full, field)[:cutoff])
    MARKET = full
    DATA_HASH = digest(PANEL)


def score(model, valid_start, trade_start, threshold):
    """Replicate author stochastic validation; the sample std uses ddof=1."""
    env = ENV(MARKET, valid_start, trade_start, turbulence_threshold=threshold)
    obs = env.reset()
    for idx in range(valid_start, trade_start):
        action, _ = model.predict(obs, deterministic=False)
        obs, _, finished, _ = env.step(action)
        assert finished == (idx + 1 == trade_start)
    values = NP.asarray(env.asset_memory)
    assert len(values) == WINDOW + 1
    daily = values[1:] / values[:-1] - 1
    std = daily.std(ddof=1)
    return float(2 * daily.mean() / std) if std else float("nan")


def selected(scores):
    a2c, ppo, ddpg = (scores[alg] for alg in ALGORITHMS)
    if ppo >= a2c and ppo >= ddpg:
        return "PPO"
    if a2c > ppo and a2c > ddpg:
        return "A2C"
    return "DDPG"


def train(task):
    stream, fold = task
    stream_dir = ROOT / ("stream_%02d" % stream)
    stream_dir.mkdir(exist_ok=True, parents=True)
    name = "fold_%02d" % fold
    out = stream_dir / name
    with (stream_dir / (name + ".lock")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        if fold > 1 or PANEL.is_file() or out.exists():
            load_panel()
        if out.exists():
            prev = json.loads((out / "fold.json").read_text())
            assert prev["panel_sha256"] == DATA_HASH and prev["selected_sha256"] == digest(out / "selected.zip")
            return stream, fold, "verified", 0
        return train_locked(stream, fold, out)


def train_locked(stream, fold, out):
    t0 = time.monotonic()
    valid_start, trade_start, trade_stop = FOLDS[fold - 1]
    dates = confirmed_dates() if DATA_HASH is None else MARKET.dates
    insample = MARKET.turbulence[(MARKET.dates < 20151000) & (MARKET.dates >= 20090000)]
    recent = MARKET.turbulence[valid_start - WINDOW:valid_start]
    q90 = float(NP.quantile(insample, .90))
    threshold = q90 if recent.mean() > q90 else float(insample.max())
    assert dates[valid_start - 1] < dates[valid_start] < dates[trade_start]
    status = {}
    scores = {}
    with tempfile.TemporaryDirectory(prefix="kospi_learn_") as scratch:
        weights = Path(scratch)
        NS["config_kospi"] = SimpleNamespace(TRAINED_MODEL_DIR=str(weights))
        for index, alg in enumerate(ALGORITHMS):
            seed = FIRST_SEED + stream * 10000 + fold * 10 + index
            NS["PPO2" if alg == "PPO" else alg] = functools.partial(MODELS[alg], seed=seed)
            train_env = VEC([lambda: ENV(MARKET, 1, valid_start)])
            with (weights / "trainer.log").open("a") as handle, contextlib.redirect_stdout(handle):
                model = NS["train_" + alg](train_env, model_name=alg, timesteps=BUDGET[alg])
            try:
                assert model.num_timesteps == ACTUAL[alg], (alg, model.num_timesteps)
                load_panel()
                scores[alg] = score(model, valid_start, trade_start, threshold)
                status[alg] = dict(seed=seed, steps=int(model.num_timesteps))
            finally:
                model.sess.close()
                train_env.close()
                del model
        winner = selected(scores)
        with tempfile.TemporaryDirectory(prefix=".writing_", dir=str(out.parent)) as staging:
            block = Path(staging) / out.name
            block.mkdir()
            archive = block / "selected.zip"
            shutil.copyfile(str(weights / ("kospi_%s.zip" % winner)), str(archive))
            record = dict(stream=stream, fold=fold, winner=winner,
                          scores={key:(val if NP.isfinite(val) else None) for key,val in scores.items()},
                          training=status, train_dates=[int(dates[1]), int(dates[valid_start-1])],
                          validation_dates=dates[valid_start:trade_start].tolist(),
                          trade_dates=dates[trade_start:trade_stop].tolist(), turbulence_threshold=threshold,
                          selected_sha256=digest(archive), panel_sha256=DATA_HASH,
                          seconds=round(time.monotonic()-t0, 2))
            (block / "fold.json").write_text(json.dumps(record, indent=2, allow_nan=False))
            block.rename(out)
    return stream, fold, winner, round(time.monotonic()-t0, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    if not 1 <= args.workers <= 15:
        p.error("use 1 through 15 workers")
    os.environ.update(TF_CPP_MIN_LOG_LEVEL="3", CUDA_VISIBLE_DEVICES="-1", PYTHONHASHSEED="0")
    for key in ("RCALL_NUM_CPU", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    from market_env import OpenMarket
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "controller.lock").open("a") as controller:
        # Do not accidentally start another full batch against the same results.
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source_files()
        dates = confirmed_dates()
        folds = list(partitions(dates))
        config = dict(training_source_revision=REV,
                      env_sha256=digest(HERE / "market_env.py"), train_sha256=digest(Path(__file__)),
                      versions=["3.7.11","1.15.4","2.10.2","1.19.1","1.0.3","0.15.3"],
                      start=START, last=int(dates[folds[-1][2]-1]), folds=len(folds), streams=15,
                      budgets=BUDGET, expected_steps=ACTUAL, base_seed=FIRST_SEED,
                      validation="stochastic, 2 * mean / sample_sd", deployment="deterministic",
                      triple_members=[list(range(i,i+3)) for i in range(1,16,3)])
        tasks = [(s, f) for f in range(1, len(folds)+1) for s in range(1,16)]
        print("Training {} fold-streams with {} workers".format(len(tasks), args.workers), flush=True)
        with multiprocessing.get_context("spawn").Pool(args.workers, initializer=worker_init) as pool:
            jobs = pool.imap_unordered(train, tasks)
            while not PANEL.is_file():
                time.sleep(2)
            np.testing.assert_array_equal(OpenMarket(PANEL).dates, dates)
            config["panel_sha256"] = digest(PANEL)
            path = ROOT / "config.json"
            if path.exists():
                if json.loads(path.read_text()) != config:
                    raise ValueError("Results do not match this version of the experiment")
            else:
                path.write_text(json.dumps(config, indent=2))
            for i, (s, f, model, elapsed) in enumerate(jobs, 1):
                print("{}/{} stream={:02d} fold={:02d} winner={} seconds={}".format(
                    i,len(tasks),s,f,model,elapsed), flush=True)


if __name__ == "__main__":
    main()
