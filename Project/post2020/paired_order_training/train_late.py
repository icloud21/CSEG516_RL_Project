"""Extend the matched share/won training experiment to the later KOSPI calendar."""
import argparse
import contextlib
import fcntl
import functools
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
POST = HERE.parent
BASE = POST / "half_risk" / "paper" / "paired_training"
spec = importlib.util.spec_from_file_location("paper_paired_train", str(BASE / "train.py"))
baseline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)
ROOT = Path(os.environ.get("KOSPI_LATE_BANK", HERE / "runs"))
ARCHIVE = POST / "runs" / "stream_01"
PANEL = POST.parents[1] / "data" / "post2020" / "panel.csv"
SEEDS = baseline.SEEDS
N_FOLDS = 21


@functools.lru_cache(maxsize=1)
def load_market():
    import numpy as np
    import pandas as pd
    s = baseline.initialize()
    from restore_env import MarketData
    market = MarketData(PANEL)
    panel = pd.read_csv(PANEL, index_col=0).sort_values(["datadate", "tic"])
    shape = market.prices.shape
    market.indicators = np.concatenate([panel[k].values.reshape(shape)
                                        for k in ("macd", "rsi", "cci", "adx")], axis=1)
    market.turbulence = panel.turbulence.values.reshape(shape)[:, 0].copy()
    meta = json.loads(PANEL.with_name("metadata.json").read_text(encoding="utf-8"))
    market.panel_sha256 = s.digest(PANEL)
    assert market.panel_sha256 == meta["panel_sha256"]
    assert meta["original_sha256"] == s.origin["panel_sha256"]
    n = len(s.market.dates)
    np.testing.assert_array_equal(market.tickers, s.market.tickers)
    for field in ("dates", "prices", "indicators", "observations", "turbulence"):
        np.testing.assert_array_equal(getattr(market, field)[:n], getattr(s.market, field))
    assert market.dates[-1] == 20251230 and len(market.dates) - market.index(20200901) == 1307
    return market


def fold_calendar(market, fold):
    import numpy as np
    assert 1 <= fold <= N_FOLDS
    start = market.index(20200901) + (fold - 1) * 63
    end = min(len(market.dates), start + 63)
    valid = start - 63
    old = json.loads((HERE / "fold_calendar.json").read_text())["late"][fold-1]
    train_dates = [int(market.dates[0]), int(market.dates[valid - 1])]
    validation_dates = market.dates[valid:start].tolist()
    trade_dates = market.dates[start:end].tolist()
    assert old["validation_dates"] == validation_dates and old["trade_dates"] == trade_dates
    assert old["train_dates"][1] == train_dates[1] and old["panel_sha256"] == market.panel_sha256
    ref = market.turbulence[(market.dates < 20151000) & (market.dates >= 20090000)]
    upper = np.quantile(ref, .90)
    # The paper includes the anchored validation start in its trailing risk lookback.
    trailing = market.turbulence[valid-62:valid+1]
    threshold = float(upper if trailing.mean() > upper else ref.max())
    assert threshold == old["turbulence_threshold"]
    return dict(train_dates=train_dates, validation_dates=validation_dates, trade_dates=trade_dates,
                turbulence_threshold=threshold)


def train_fold(arm, seed, fold):
    s = baseline.initialize()
    market = load_market()
    calendar = fold_calendar(market, fold)
    stop = market.index(calendar["validation_dates"][0])
    folder = ROOT / arm / ("seed_%d" % seed) / ("fold_%02d" % fold)
    folder.mkdir(exist_ok=True, parents=True)
    seeds = {a: seed + 10 * fold + n for n, a in enumerate(baseline.ALGORITHMS)}
    common = dict(s.origin, **calendar)
    common.update(arm=arm, seed=seed, fold=fold, state_dim=181, training_risk_threshold=None,
                  first_order_date=int(market.dates[1]), first_day="cash-only transition in both arms",
                  training_seeds=seeds, requested_steps=baseline.BUDGET, training_steps=baseline.ACTUAL,
                  historical_sha256=s.origin["panel_sha256"], panel_sha256=market.panel_sha256,
                  extension_code_sha256=s.digest(Path(__file__)))
    with (folder / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = folder / "config.json"
        if config.exists():
            assert json.loads(config.read_text()) == common, "Mismatching configuration in %s" % folder
        else:
            baseline.publish_json(config, common)
        hashes = {}
        for name in baseline.ALGORITHMS:
            archive = folder / (name + ".zip")
            receipt = folder / (name + ".json")
            if receipt.exists():
                info = json.loads(receipt.read_text())
                hashes[name] = s.digest(archive)
                assert (info["seed"], info["steps"], info["model_sha256"]) == (
                    seeds[name], baseline.ACTUAL[name], hashes[name])
                continue
            with tempfile.TemporaryDirectory(dir=str(folder), prefix=".training_") as stage:
                s.ns["config_kospi"] = SimpleNamespace(TRAINED_MODEL_DIR=stage)
                s.ns["PPO2" if name == "PPO" else name] = functools.partial(s.models[name], seed=seeds[name])
                env = s.vec([lambda: s.env[arm](market, 0, stop)])
                assert env.observation_space.shape == (181,) and env.envs[0].threshold is None
                model = None
                begin = time.monotonic()
                try:
                    with s.strategy.scope(), (folder / "trainer.log").open("a", buffering=1) as log, contextlib.redirect_stdout(log):
                        model = s.ns["train_" + name](env, model_name=name, timesteps=baseline.BUDGET[name])
                    assert model.seed == seeds[name] and model.num_timesteps == baseline.ACTUAL[name]
                    candidate = Path(stage) / ("kospi_" + name + ".zip")
                    hashes[name] = s.digest(candidate)
                    os.replace(str(candidate), str(archive))
                    baseline.publish_json(receipt, dict(seed=seeds[name], steps=int(model.num_timesteps),
                                                        model_sha256=hashes[name], seconds=round(time.monotonic()-begin, 2)))
                    print("completed {} {} fold {} {}".format(arm, seed, fold, name), flush=True)
                finally:
                    if model is not None:
                        model.sess.close()
                    env.close()
        completed = dict(common, model_sha256=hashes)
        marker = folder / "fold.json"
        if marker.exists():
            assert json.loads(marker.read_text()) == completed
        else:
            baseline.publish_json(marker, completed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=("share", "won"), required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--fold", type=int, choices=range(1, N_FOLDS + 1))
    args = p.parse_args()
    for f in range(1, N_FOLDS + 1) if args.fold is None else [args.fold]:
        train_fold(args.arm, args.seed, f)
