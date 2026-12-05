"""Train fresh, matched KOSPI policies with different ordinary order units."""
import argparse
import contextlib
import fcntl
import functools
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("KOSPI_EARLY_BANK", HERE / "runs"))
SEEDS = (84217, 156419, 237467, 318721, 409261)
ALGORITHMS = ("A2C", "PPO", "DDPG")
BUDGET = dict(A2C=30000, PPO=100000, DDPG=10000)
ACTUAL = dict(A2C=30000, PPO=99968, DDPG=10000)
for name in ("RCALL_NUM_CPU", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[name] = "1"
os.environ.update(CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="3")


@functools.lru_cache(maxsize=1)
def initialize():
    sys.path.insert(0, str(HERE.parent))
    import paper_comparison as paper
    import gym
    import numpy as np
    import pandas as pd
    import stable_baselines
    import tensorflow as tf
    from stable_baselines import A2C, DDPG, PPO2
    from stable_baselines.common.noise import OrnsteinUhlenbeckActionNoise
    from stable_baselines.common.vec_env import DummyVecEnv
    from run_author_driver import CACHE, DATA, DATA_HASH, REV, digest, load_functions, source_files

    versions = [sys.version.split()[0], tf.__version__, stable_baselines.__version__,
                np.__version__, pd.__version__, gym.__version__]
    assert versions == ["3.7.11", "1.15.4", "2.10.2", "1.19.1", "1.0.3", "0.15.3"], versions
    assert not tf.test.is_gpu_available() and digest(DATA) == DATA_HASH
    tf.logging.set_verbosity(tf.logging.ERROR)
    source_files()
    market = paper.market_from_published_panel()
    assert market.dates[0] == 20090102 and market.dates[1] == 20090105

    class FirstDayWarmup:
        def _trade(self, actions, prices):
            # The author panel begins on Jan 2, before any previous close is available.
            # Retain this identical initial cash-only transition in every episode.
            if self.day > 0:
                super()._trade(actions, prices)

    class ShareTraining(FirstDayWarmup, paper.PaperEnv):
        pass

    class WonTraining(FirstDayWarmup, paper.FullWonOrderEnv):
        pass

    ns = dict(np=np, time=time, OrnsteinUhlenbeckActionNoise=OrnsteinUhlenbeckActionNoise)
    load_functions(CACHE / "model/models_kospi.py", ["train_" + s for s in ALGORITHMS], ns)
    origin = dict(source_revision=REV, panel_sha256=DATA_HASH, runtime=versions,
                  env_sha256=digest(paper.PAPER / "restore_env.py"),
                  won_env_sha256=digest(paper.HERE / "paper_comparison.py"),
                  training_code_sha256=digest(Path(__file__)))
    return SimpleNamespace(paper=paper, market=market, env={"share": ShareTraining, "won": WonTraining},
                           vec=DummyVecEnv, models=dict(A2C=A2C, PPO=PPO2, DDPG=DDPG), ns=ns,
                           origin=origin, digest=digest, strategy=tf.distribute.MirroredStrategy())


def publish_json(path, payload):
    with tempfile.NamedTemporaryFile(mode="w", dir=str(path.parent), delete=False) as tmp:
        json.dump(payload, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
    os.replace(tmp.name, str(path))


def train_fold(arm, seed, fold):
    s = initialize()
    output = ROOT / arm / ("seed_%d" % seed) / ("fold_%02d" % fold)
    output.mkdir(exist_ok=True, parents=True)
    reference = HERE.parents[2] / "paired_order_training" / "fold_calendar.json"
    calendar = json.loads(reference.read_text())["early"][fold-1]
    start, end = calendar["train_dates"]
    market = s.market
    stop = market.index(end) + 1
    assert start == int(market.dates[0]) and stop == market.index(calendar["validation_dates"][0])
    assert calendar["validation_dates"][-1] < calendar["trade_dates"][0]
    assert len(calendar["validation_dates"]) == len(calendar["trade_dates"]) == 63
    seeds = {name: seed + fold * 10 + i for i, name in enumerate(ALGORITHMS)}
    common = dict(s.origin, arm=arm, seed=seed, fold=fold, train_dates=[start, end],
                  first_order_date=int(market.dates[1]), state_dim=181, training_risk_threshold=None,
                  first_day="cash-only transition in both arms", training_seeds=seeds,
                  requested_steps=BUDGET, training_steps=ACTUAL, validation_dates=calendar["validation_dates"],
                  trade_dates=calendar["trade_dates"], turbulence_threshold=calendar["turbulence_threshold"])

    with (output / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = output / "config.json"
        if config.exists():
            if json.loads(config.read_text()) != common:
                raise ValueError("Training configuration changed: {}".format(output))
        else:
            publish_json(config, common)
        hashes = {}
        for name in ALGORITHMS:
            archive = output / (name + ".zip")
            receipt = output / (name + ".json")
            if receipt.exists():
                metadata = json.loads(receipt.read_text())
                assert metadata["seed"] == seeds[name] and metadata["steps"] == ACTUAL[name]
                hashes[name] = s.digest(archive)
                assert metadata["model_sha256"] == hashes[name]
                continue
            with tempfile.TemporaryDirectory(dir=str(output), prefix=".training_") as stage:
                s.ns["config_kospi"] = SimpleNamespace(TRAINED_MODEL_DIR=stage)
                s.ns["PPO2" if name == "PPO" else name] = functools.partial(s.models[name], seed=seeds[name])
                env = s.vec([lambda: s.env[arm](market, 0, stop)])
                assert env.observation_space.shape == (181,) and env.envs[0].threshold is None
                model = None
                begin = time.monotonic()
                try:
                    with s.strategy.scope(), (output / "trainer.log").open("a", buffering=1) as log, contextlib.redirect_stdout(log):
                        model = s.ns["train_" + name](env, model_name=name, timesteps=BUDGET[name])
                    assert model.num_timesteps == ACTUAL[name] and model.seed == seeds[name]
                    candidate = Path(stage) / ("kospi_" + name + ".zip")
                    hashes[name] = s.digest(candidate)
                    os.replace(str(candidate), str(archive))
                    publish_json(receipt, dict(seed=seeds[name], steps=int(model.num_timesteps),
                                               model_sha256=hashes[name], seconds=round(time.monotonic()-begin, 2)))
                    print("completed {} {} fold {} {}".format(arm, seed, fold, name), flush=True)
                finally:
                    if model is not None:
                        model.sess.close()
                    env.close()
        completed = dict(common, model_sha256=hashes)
        marker = output / "fold.json"
        if marker.exists():
            assert json.loads(marker.read_text()) == completed
        else:
            publish_json(marker, completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("share", "won"))
    parser.add_argument("--seed", required=True, type=int, choices=SEEDS)
    parser.add_argument("--fold", type=int, choices=range(1, 19))
    args = parser.parse_args()
    for fold in [args.fold] if args.fold is not None else range(1, 19):
        train_fold(args.arm, args.seed, fold)


if __name__ == "__main__":
    main()
