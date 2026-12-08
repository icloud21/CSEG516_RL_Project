"""Train a matched PPO2 discount variant using the original KOSPI training functions."""
import argparse
import contextlib
import fcntl
import functools
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from types import SimpleNamespace
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train_late as late

BASE = late.baseline
PERIODS = {"early": 18, "late": 21}
REPO = HERE.parents[3]


def check_archive(path, parent, gamma, np, same_weights):
    with ZipFile(str(path)) as archive, ZipFile(str(parent)) as ref:
        saved, source = (json.loads(f.read("data")) for f in (archive, ref))
        assert source["gamma"] == (gamma if same_weights else .99) and saved["gamma"] == gamma
        for key, value in source.items():
            if key != "gamma" and isinstance(value, (bool, int, float, str, type(None))):
                assert saved[key] == value, key
        assert archive.read("parameter_list") == ref.read("parameter_list")
        with np.load(io.BytesIO(archive.read("parameters")), allow_pickle=False) as a, \
             np.load(io.BytesIO(ref.read("parameters")), allow_pickle=False) as b:
            assert a.files == b.files
            same = all(np.array_equal(a[k], b[k]) for k in a.files)
            assert same == same_weights, (parent, gamma, same)


def train_fold(s, market, period, seed, fold, gamma, output):
    refroot = (BASE.ROOT if period == "early" else late.ROOT) / "won"
    suffix = Path("seed_%d" % seed) / ("fold_%02d" % fold)
    parent = refroot / suffix / "PPO.zip"
    original = json.loads((parent.parent / "fold.json").read_text())
    candidate_seed = seed + 10 * fold + 1
    assert original["training_seeds"]["PPO"] == candidate_seed
    assert original["requested_steps"]["PPO"] == 100000 and original["training_steps"]["PPO"] == 99968
    assert original["panel_sha256"] == (s.origin["panel_sha256"] if period == "early" else market.panel_sha256)
    # The public training drivers read a portable calendar instead of machine-local
    # folders. The environment, upstream training functions and observations are pinned.
    for field in ("runtime", "source_revision", "env_sha256", "won_env_sha256"):
        assert original[field] == s.origin[field], field
    calendar = json.loads((late.HERE / "fold_calendar.json").read_text())[period][fold - 1]
    assert calendar["validation_dates"] == original["validation_dates"]
    assert calendar["trade_dates"] == original["trade_dates"]
    assert original["model_sha256"]["PPO"] == s.digest(parent)
    stop = market.index(original["validation_dates"][0])
    assert original["train_dates"] == [int(market.dates[0]), int(market.dates[stop-1])]
    assert original["state_dim"] == 181 and original["arm"] == "won"
    assert original["training_risk_threshold"] is None
    folder = output / ("gamma%03d" % round(gamma * 100)) / period / suffix
    folder.mkdir(parents=True, exist_ok=True)
    target, receipt = folder / "PPO.zip", folder / "fold.json"
    published = HERE / "runs" / folder.relative_to(output) / "PPO.zip"
    with (folder / "train.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.is_file():
            done = json.loads(receipt.read_text())
            assert done["gamma"] == gamma and done["parent_ppo_sha256"] == s.digest(parent)
            assert done["model_sha256"]["PPO"] == s.digest(target) and done["period"] == period
            if published.is_file() and published.resolve() != target.resolve():
                check_archive(target, published, gamma, s.ns["np"], same_weights=True)
            return
        with tempfile.TemporaryDirectory(dir=str(folder)) as stage:
            s.ns["config_kospi"] = SimpleNamespace(TRAINED_MODEL_DIR=stage)
            s.ns["PPO2"] = functools.partial(s.models["PPO"], seed=candidate_seed, gamma=gamma)
            env = s.vec([lambda: s.env["won"](market, 0, stop)])
            assert env.observation_space.shape == (181,) and env.envs[0].threshold is None
            model = None
            started = time.monotonic()
            try:
                with s.strategy.scope(), (folder / "trainer.log").open("a", buffering=1) as log, contextlib.redirect_stdout(log):
                    model = s.ns["train_PPO"](env, model_name="PPO", timesteps=original["requested_steps"]["PPO"])
                assert model.gamma == gamma and model.seed == candidate_seed
                assert model.num_timesteps == original["training_steps"]["PPO"]
                fresh = Path(stage) / "kospi_PPO.zip"
                check_archive(fresh, parent, gamma, s.ns["np"], same_weights=(gamma == 0.99))
                if published.is_file() and published.resolve() != target.resolve():
                    check_archive(fresh, published, gamma, s.ns["np"], same_weights=True)
                os.replace(str(fresh), str(target))
                result = dict(original, gamma=gamma, period=period,
                              parent_ppo_sha256=s.digest(parent), model_sha256={"PPO": s.digest(target)},
                              discount_script_sha256=s.digest(Path(__file__)),
                              weights_equal_to_parent=gamma == 0.99, seconds=round(time.monotonic()-started, 2))
                BASE.publish_json(receipt, result)
                print("completed", period, seed, fold, gamma, result["seconds"], flush=True)
            finally:
                if model is not None:
                    model.sess.close()
                env.close()


def run_account(period, seed, folds, gamma, audit, output):
    assert os.environ["PYTHONHASHSEED"] == str(seed)
    s = BASE.initialize()
    market = s.market if period == "early" else late.load_market()
    if audit:
        train_fold(s, market, period, seed, 1, 0.99, output)
    for fold in folds:
        train_fold(s, market, period, seed, fold, gamma, output)


def launch(period, seed, output):
    log = output / ("train_%s_%d.log" % (period, seed))
    cmd = [sys.executable, str(Path(__file__)), "--period", period, "--seed", str(seed), "--output", str(output)]
    if seed == BASE.SEEDS[0]:
        cmd.append("--audit")
    with log.open("a", buffering=1) as out:
        subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT,
                       env=dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONUNBUFFERED="1"), check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=PERIODS)
    parser.add_argument("--seed", type=int, choices=BASE.SEEDS)
    parser.add_argument("--fold", type=int)
    parser.add_argument("--gamma", type=float, choices=(0.95, 0.99), default=0.95)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--output", type=Path, default=REPO / "training-output/ppo-discount")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.period:
        if args.seed is None or (args.fold is not None and not 1 <= args.fold <= PERIODS[args.period]):
            parser.error("missing seed or invalid fold")
        folds = [args.fold] if args.fold else range(1, PERIODS[args.period]+1)
        if os.environ.get("PYTHONHASHSEED") != str(args.seed):
            os.execve(sys.executable, [sys.executable] + sys.argv, dict(os.environ, PYTHONHASHSEED=str(args.seed)))
        run_account(args.period, args.seed, folds, args.gamma, args.audit, output)
    else:
        if args.seed or args.fold or args.audit or args.gamma != 0.95 or args.workers < 1:
            parser.error("batch mode accepts only --workers")
        with (output / "batch.lock").open("a") as batch_lock:
            fcntl.flock(batch_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                jobs = [pool.submit(launch, period, seed, output) for seed in BASE.SEEDS for period in PERIODS]
                for job in as_completed(jobs):
                    job.result()
