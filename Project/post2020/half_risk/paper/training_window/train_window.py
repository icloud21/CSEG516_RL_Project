"""Train the same won-order policies on the last five calendar years before validation."""
import argparse
import contextlib
import copy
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
sys.path.insert(0, str(HERE.parent / "paired_training"))
import train as baseline

ROOT = HERE / "runs"


def market_window(market, validation_start):
    import pandas as pd
    start_date = pd.Timestamp(str(validation_start)) - pd.DateOffset(years=5)
    lower = int(start_date.strftime("%Y%m%d"))
    start = int(market.dates.searchsorted(lower))
    stop = market.index(validation_start)
    assert 0 < start < stop - 1
    assert market.dates[start - 1] < lower <= market.dates[start]
    view = copy.copy(market)
    # Index zero is the initial cash-only day on every episode, as in the control.
    for field in ("dates", "observations", "prices", "indicators", "turbulence"):
        setattr(view, field, getattr(market, field)[start:stop])
    return lower, view


def train_fold(seed, fold):
    s = baseline.initialize()
    relative = Path("won") / ("seed_%d" % seed) / ("fold_%02d" % fold)
    control = json.loads((baseline.ROOT / relative / "fold.json").read_text())
    assert (control["arm"], control["seed"], control["fold"]) == ("won", seed, fold)
    assert all(control[key] == value for key, value in s.origin.items())
    assert control["training_steps"] == baseline.ACTUAL and control["requested_steps"] == baseline.BUDGET
    assert control["training_risk_threshold"] is None and control["state_dim"] == 181
    lower, market = market_window(s.market, control["validation_dates"][0])
    assert int(market.dates[-1]) == control["train_dates"][1]
    assert control["validation_dates"][-1] < control["trade_dates"][0]
    common = dict(control)
    del common["model_sha256"]
    common.update(train_dates=[int(market.dates[0]), int(market.dates[-1])],
                  first_order_date=int(market.dates[1]), lookback_years=5,
                  training_sessions=len(market.dates), window_lower_bound=lower,
                  window_code_sha256=s.digest(Path(__file__)))
    folder = ROOT / relative
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = folder / "config.json"
        if config.exists():
            assert json.loads(config.read_text()) == common, "Configuration mismatch in %s" % folder
        else:
            baseline.publish_json(config, common)
        hashes = {}
        for name in baseline.ALGORITHMS:
            model_seed = common["training_seeds"][name]
            steps = common["training_steps"][name]
            archive = folder / (name + ".zip")
            receipt = folder / (name + ".json")
            if receipt.exists():
                prior = json.loads(receipt.read_text())
                assert prior["seed"] == model_seed and prior["steps"] == steps
                hashes[name] = s.digest(archive)
                assert hashes[name] == prior["model_sha256"]
                continue
            with tempfile.TemporaryDirectory(dir=str(folder), prefix=".training_") as stage:
                s.ns["config_kospi"] = SimpleNamespace(TRAINED_MODEL_DIR=stage)
                s.ns["PPO2" if name == "PPO" else name] = functools.partial(s.models[name], seed=model_seed)
                env = s.vec([lambda: s.env["won"](market, 0, len(market.dates))])
                assert env.observation_space.shape == (181,) and env.envs[0].threshold is None
                model = None
                begin = time.monotonic()
                try:
                    with s.strategy.scope(), (folder / "trainer.log").open("a", buffering=1) as log, contextlib.redirect_stdout(log):
                        model = s.ns["train_" + name](env, model_name=name, timesteps=common["requested_steps"][name])
                    assert model.num_timesteps == steps and model.seed == model_seed
                    candidate = Path(stage) / ("kospi_" + name + ".zip")
                    hashes[name] = s.digest(candidate)
                    os.replace(str(candidate), str(archive))
                    baseline.publish_json(receipt, dict(seed=model_seed, steps=steps, model_sha256=hashes[name],
                                                        seconds=round(time.monotonic()-begin, 2)))
                    print("completed 5y {} fold {} {}".format(seed, fold, name), flush=True)
                finally:
                    if model is not None:
                        model.sess.close()
                    env.close()
        marker = folder / "fold.json"
        completed = dict(common, model_sha256=hashes)
        if marker.exists():
            assert json.loads(marker.read_text()) == completed
        else:
            baseline.publish_json(marker, completed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=baseline.SEEDS)
    parser.add_argument("--fold", type=int, choices=range(1, 19))
    args = parser.parse_args()
    for fold in range(1, 19) if args.fold is None else [args.fold]:
        train_fold(args.seed, fold)
