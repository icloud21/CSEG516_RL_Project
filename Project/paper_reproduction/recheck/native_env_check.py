"""Compare the 2024 author Gym source, with exactly three Table 4 edits, to the restored environment."""
import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import types
from pathlib import Path
from urllib.request import urlopen

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
from run_historical import DATA, split_dates
from restore_env import MarketData, PaperEnv
import numpy as np
import pandas as pd

REV = "4cb678f18a0bf100436dd058f51b663e481e75b4"
SHA = {
    "train": "d102f4495f491a8a8881ed2f570ffbd39f7911f3ea66ea2b70a7e96b4e09a52e",
    "validation": "eeb596483b9382057cf9ced4367cafadbb594ece1a74a5eb2cf45a78b2ea12f8",
    "trade": "47fc26d68cc62d55a26b9f283efbcf0920b94a5c2ede8d5bb803fd45e2bf014a",
}
CHANGES = (("HMAX_NORMALIZE = 100", "HMAX_NORMALIZE = 10"),
           ("#actions = (actions.astype(int))", "actions = (actions.astype(int))"),
           ("np.where(actions > 0)", "np.where(actions > 3)"))


def author_classes(source_dir, output):
    config = types.ModuleType("config.config_kospi")
    config.RESULT = str(output)
    old = {k: sys.modules.get(k) for k in ("config", "config.config_kospi")}
    sys.modules["config"] = types.ModuleType("config")
    sys.modules["config.config_kospi"] = config
    result = {}
    try:
        for role, sha in SHA.items():
            name = "EnvMultipleStock_{}_kospi.py".format(role)
            url = "https://raw.githubusercontent.com/kongminseok/EAASTUDRL/{}/envs/{}".format(REV, name)
            if source_dir:
                payload = (source_dir / name).read_bytes()
            else:
                with urlopen(url, timeout=30) as response:
                    payload = response.read()
            assert hashlib.sha256(payload).hexdigest() == sha
            text = payload.decode("utf-8")
            for from_, to in CHANGES:
                assert text.count(from_) == 1
                text = text.replace(from_, to)
            module = types.ModuleType(name)
            exec(compile(text, name, "exec"), module.__dict__)
            result[role] = getattr(module, "StockEnv" + role.title())
    finally:
        for key, value in old.items():
            if value is None:
                del sys.modules[key]
            else:
                sys.modules[key] = value
    return result


def assert_obs(a, b):
    # DummyVecEnv presents float32 policy inputs to SB2. The full precision
    # accounting state is checked separately for the corresponding components.
    np.testing.assert_array_equal(np.asarray(a, np.float32), np.asarray(b, np.float32))


def compare(native, restored, actions, expected=None):
    assert_obs(native.reset(), restored.reset())
    for i, action in enumerate(actions):
        if i == len(actions) - 1:
            with contextlib.redirect_stdout(io.StringIO()):
                a, r, terminal, _ = native.step(action)
        else:
            a, r, terminal, _ = native.step(action)
        b, s, done, _ = restored.step(action)
        assert terminal == done == (i == len(actions) - 1)
        assert_obs(a, b)
        np.testing.assert_array_equal(np.asarray(native.render())[:61], np.asarray(restored.render())[:61])
        assert r == s
        assert native.asset_memory[-1] == restored.asset_memory[-1]
    if expected is not None:
        np.testing.assert_array_equal(native.asset_memory, expected)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, help="optional local directory containing all three pinned source files")
    p.add_argument("--results", type=Path, default=PAPER / "results")
    p.add_argument("--report", type=Path, default=HERE / "native_env_check.json")
    args = p.parse_args()
    panel = pd.read_csv(str(DATA), index_col=0).sort_values(["datadate", "tic"])
    panel.index = panel.datadate.factorize()[0]
    market = MarketData(DATA)
    folds = split_dates(market)
    rng = np.random.RandomState(901707)
    def frame(start, stop):
        x = panel.loc[start:stop - 1].copy()
        x.index = x.index - start
        return x
    counts = {"trade": 0, "validation": 0, "train": 0}
    episodes = dict.fromkeys(counts, 0)
    with tempfile.TemporaryDirectory() as tmp:
        native = author_classes(args.source_dir, tmp)
        # Each training validation boundary and its true turbulence threshold
        # are exercised. Draw independent per-stock actions for validation.
        for i, (_, v, s, e, threshold) in enumerate(folds):
            ns = native["validation"](frame(v, s), turbulence_threshold=threshold, iteration=i)
            rs = PaperEnv(market, v, s, threshold)
            actions = rng.uniform(-1, 1, (s-v, 30)).astype(np.float32)
            actions[::10] = np.asarray([-.11, 0, .29, .3, .39, .4] * 5, dtype=np.float32)
            compare(ns, rs, actions)
            episodes["validation"] += 1
            counts["validation"] += len(actions)
        # The full first and last growing training windows also include
        # periods of cash exhaustion and many episode days, not just short slices.
        for _, v, _, _, _ in (folds[0], folds[-1]):
            ns = native["train"](frame(0, v))
            rs = PaperEnv(market, 0, v)
            actions = rng.uniform(-1, 1, (v, 30)).astype(np.float32)
            compare(ns, rs, actions)
            episodes["train"] += 1
            counts["train"] += len(actions)
        for run in sorted(args.results.glob("run_*")):
            prev = rprev = None
            for i, (_, _, start, stop, threshold) in enumerate(folds, 1):
                folder = run / "fold_{:02d}".format(i)
                rec = json.loads((folder / "fold.json").read_text())
                assert abs(rec["turbulence_threshold"] - threshold) < 1e-9
                threshold = rec["turbulence_threshold"]
                npz = folder / "path.npz"
                assert hashlib.sha256(npz.read_bytes()).hexdigest() == rec["path_sha256"]
                with np.load(str(npz), allow_pickle=False) as fp:
                    actions = fp["trade_actions"]
                ns = native["trade"](frame(start, stop), turbulence_threshold=threshold,
                                     previous_state=prev if prev is not None else [], initial=prev is None,
                                     iteration=i, model_name="ensemble")
                rs = PaperEnv(market, start, stop, threshold, rprev)
                compare(ns, rs, actions, expected=rec["nav"])
                prev = ns.render()
                rprev = rs.render()
                episodes["trade"] += 1
                counts["trade"] += len(actions)
    assert episodes == {"trade": 90, "validation": 18, "train": 2}
    result = {"later_author_revision": REV, "source_sha256": SHA, "source_changes": CHANGES,
              "tested_windows": episodes, "tested_steps": counts,
              "exact_checks": ["float32 policy observation", "first 61 full-precision state entries",
                               "reward", "done", "daily portfolio value", "recorded trade episode NAVs"]}
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
