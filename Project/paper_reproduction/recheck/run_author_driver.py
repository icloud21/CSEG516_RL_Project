"""Execute the pinned authors' KOSPI ensemble functions; record inputs and outputs.

WSL with the restored Python 3.7.11 and Stable Baselines 2 environment.
The public 2022 study excludes its env/ directory. StockEnv* below use the
reconstructed order rules; the authors' date split, training, prediction,
model selection and CSV-based validation scoring execute from their Git blobs.
"""
import argparse
import ast
import contextlib
import csv
import fcntl
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
DATA = PAPER.parents[1] / "data" / "eaastudrl" / "kospi30_done_data.csv"
REV = "7f34003a422470140d7ba94b474bde7ecaae6879"
SOURCES = {"model/models_kospi.py": "a83571144de66a8479a8edb73cde8a27d30e0e2f",
           "preprocessing/preprocessors_kospi.py": "d227716764fc486dd14fdfab83ba9bbcb37c9534",
           "run_DRL_kospi.ipynb": "023e06c94b5120af6bb9bd2365b5ff87469f7821"}
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "kospi-paper-sb2" / REV
DATA_HASH = "cc800a9551f83ca2a58f027669e711241392c00237deff09b84246dd874a4e43"
sys.path.insert(0, str(PAPER))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_files():
    for path, expected in SOURCES.items():
        f = CACHE / path
        if not f.exists():
            f.parent.mkdir(exist_ok=True, parents=True)
            url = "https://raw.githubusercontent.com/kongminseok/EAASTUDRL/{}/{}".format(REV, path)
            data = urlopen(url, timeout=40).read()
        else:
            data = f.read_bytes()
        header = b"blob " + str(len(data)).encode("ascii") + b"\0"
        if hashlib.sha1(header + data).hexdigest() != expected:
            raise ValueError("Wrong source blob: " + path)
        if not f.exists():
            f.write_bytes(data)


def load_functions(path, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert set(n.name for n in tree.body) == set(names)
    exec(compile(tree, str(path), "exec"), namespace)


def run_one(task):
    run, destination, tensorflow_version, resume, feature = task
    root = Path(destination) / ("run_%02d" % run)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "worker.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_locked(run, root, tensorflow_version, resume, feature)


def run_locked(run, root, tensorflow_version, resume, feature):
    import gym
    import numpy as np
    import pandas as pd
    import stable_baselines
    import tensorflow as tf
    from stable_baselines import A2C, PPO2, DDPG
    from stable_baselines.common.noise import OrnsteinUhlenbeckActionNoise
    from stable_baselines.common.vec_env import DummyVecEnv
    from restore_env import MarketData, PaperEnv

    versions = [sys.version.split()[0], np.__version__, pd.__version__, tf.__version__,
                stable_baselines.__version__, gym.__version__]
    assert versions == ["3.7.11", "1.19.1", "1.0.3", tensorflow_version, "2.10.2", "0.15.3"]
    assert digest(DATA) == DATA_HASH
    state_dim = 181 if feature == "baseline" else 211
    meta_path = root / "config.json"
    if meta_path.is_file():
        prior_config = json.loads(meta_path.read_text(encoding="utf-8"))
        if prior_config.get("feature", "baseline") != feature or prior_config.get("state_dim", 181) != state_dim:
            raise ValueError("Output directory is for a different feature condition: {}".format(root))
        assert prior_config["runtime"] == versions
    log = root / "author_stdout.log"
    if log.exists() and not resume:
        raise FileExistsError("Use a new directory for a fresh run or --resume to continue: {}".format(root))
    saved = []
    existing_folders = sorted(root.glob("fold_*/fold.json"))
    for idx, file in enumerate(existing_folders, 1):
        block = file.parent
        record = json.loads(file.read_text(encoding="utf-8"))
        assert block.name == "fold_%02d" % idx and record["iteration"] == (idx + 1) * 63
        assert len(record["last_state"]) == state_dim and len(record["nav"]) == 63
        assert digest(block / "selected.zip") == record["selected_sha256"]
        assert digest(block / "path.npz") == record["path_sha256"]
        saved.append(record)
    if (root / "daily.csv").exists():
        assert len(saved) == 18 and resume
        return run, 100 * (saved[-1]["nav"][-1] / 1e9 - 1)
    # Keep partially written original models/validation CSVs for inspection.
    # A restarted author function writes its outputs in a fresh working folder.
    attempt = root
    if log.exists():
        attempt = Path(tempfile.mkdtemp(prefix="resume_", dir=str(root)))
    os.chdir(str(attempt))
    accounts = Path("results") / "kospi"
    weights = Path("trained_models")
    accounts.mkdir(parents=True)
    weights.mkdir()
    market = MarketData(DATA)
    df = pd.read_csv(DATA, index_col=0)
    # The notebook loads this exact CSV. Retain even the final bits of the
    # 64-bit indicators returned in render() by using its original parser.
    panel = df.sort_values(["datadate", "tic"])
    size = (len(market.dates), len(market.tickers))
    prices = panel.adjcp.to_numpy().reshape(size)
    indicators = np.concatenate([panel[c].to_numpy().reshape(size) for c in ("macd", "rsi", "cci", "adx")], axis=1)
    np.testing.assert_array_equal(prices, market.prices)
    np.testing.assert_array_equal(indicators.astype(np.float32), market.observations[:, 61:])
    market.indicators = indicators
    market.turbulence = panel.turbulence.to_numpy().reshape(size)[:, 0].copy()
    env_class = PaperEnv
    feature_metadata = {}
    if feature != "baseline":
        from feature_inputs import FeatureEnv, append_feature_inputs
        if feature == "high52":
            from high52_inputs import append_high52_inputs
            inputs = append_high52_inputs(market)
        else:
            inputs = append_feature_inputs(market, feature)
        feature_metadata = dict(feature_inputs=inputs, feature_code_sha256=digest(HERE / "feature_inputs.py"))
        env_class = FeatureEnv
    all_dates = df.loc[df.datadate > 20151001, "datadate"].unique()
    state = {"valid": [], "scores": [], "trained": {}, "daily": []}
    def append_daily(fi, winner, dates, nav):
        for j, (date, value) in enumerate(zip(dates, nav)):
            rows = state["daily"]
            mark_date = rows[-1][0] if j == 0 and rows else date
            rows.append((date, mark_date, fi, winner, value))
    for fi, record in enumerate(saved, 1):
        append_daily(fi, record["winner"], record["trade_dates"], record["nav"])

    def bounds(block):
        dates = block.datadate.unique()
        start = market.index(dates[0])
        stop = market.index(dates[-1]) + 1
        np.testing.assert_array_equal(dates, market.dates[start:stop])
        return start, stop

    class RecordingEnv(env_class):
        def __init__(self, frame, role, iteration=None, threshold=None, prior=None):
            self.role = role
            self.iteration = iteration
            self.tape = []
            start, stop = bounds(frame)
            state[role + "_days"] = market.dates[start:stop].tolist()
            super().__init__(market, start, stop, threshold, prior)

        def step(self, action):
            if self.role == "trade":
                self.tape.append(action.copy())
            out = super().step(action)
            if out[2] and self.role == "validation":
                nav = self.asset_memory.copy()
                state["valid"].append(np.array(nav))
                pd.DataFrame(nav).to_csv(accounts / ("kospi_account_value_validation_%s.csv" % self.iteration))
            elif out[2] and self.role == "trade":
                state["trade_nav"] = self.asset_memory.copy()
                state["actions"] = np.asarray(self.tape, dtype=np.float32)
            return out

    def training(frame):
        start, stop = bounds(frame)
        state["train_dates"] = [int(market.dates[start]), int(market.dates[stop - 1])]
        return env_class(market, start, stop)

    def validation(frame, turbulence_threshold, iteration):
        return RecordingEnv(frame, "validation", iteration, turbulence_threshold)

    def trading(frame, turbulence_threshold, initial, previous_state, model_name, iteration):
        return RecordingEnv(frame, "trade", iteration, turbulence_threshold, None if initial else previous_state)

    ns = dict(pd=pd, np=np, time=time, A2C=A2C, PPO2=PPO2, DDPG=DDPG, DummyVecEnv=DummyVecEnv,
              OrnsteinUhlenbeckActionNoise=OrnsteinUhlenbeckActionNoise, StockEnvTrain=training,
              StockEnvValidation=validation, StockEnvTrade=trading, result="kospi",
              config_kospi=SimpleNamespace(TRAINED_MODEL_DIR=str(weights)))
    load_functions(CACHE / "preprocessing/preprocessors_kospi.py", ["data_split"], ns)
    algs = ("A2C", "PPO", "DDPG")
    load_functions(CACHE / "model/models_kospi.py",
                   ["train_" + k for k in algs] + ["DRL_validation", "get_validation_sharpe",
                                                    "DRL_prediction", "run_ensemble_strategy"], ns)
    raw_score = ns["get_validation_sharpe"]
    raw_trade = ns["DRL_prediction"]

    def logged_score(iteration):
        score = raw_score(iteration)
        state["scores"].append(score)
        return score

    def logged_train(name, original):
        def measure(*args, **kwargs):
            model = original(*args, **kwargs)
            state["trained"][name] = (model, weights / ("kospi_" + kwargs["model_name"] + ".zip"))
            print("run={} trained {} {}".format(run, name, kwargs["model_name"]), flush=True)
            return model
        return measure

    def logged_trade(**kwargs):
        if saved and not kwargs["initial"] and len(kwargs["last_state"]) == 0:
            kwargs["last_state"] = saved[-1]["last_state"]
        last = raw_trade(**kwargs)
        it = kwargs["iter_num"]
        fi = it // 63 - 1
        trained = state["trained"]
        winner = next(k for k in algs if trained[k][0] is kwargs["model"])
        trade_dates = state["trade_days"]
        nav = state["trade_nav"]
        with tempfile.TemporaryDirectory(prefix=".writing_", dir=str(root)) as tmp:
            block = Path(tmp) / ("fold_%02d" % fi)
            block.mkdir()
            selected = block / "selected.zip"
            try:
                os.link(str(trained[winner][1]), str(selected))
            except OSError:
                shutil.copyfile(str(trained[winner][1]), str(selected))
            path = block / "path.npz"
            curves = {"validation_nav_" + k: v for k, v in zip(algs, state["valid"])}
            np.savez_compressed(str(path), trade_actions=state["actions"], **curves)
            record = dict(iteration=it, winner=winner,
                          scores={k: float(v) if np.isfinite(v) else None for k, v in zip(algs, state["scores"])},
                          train_dates=state["train_dates"], validation_dates=state["validation_days"],
                          trade_dates=trade_dates, nav=nav, last_state=last, selected_sha256=digest(selected),
                          path_sha256=digest(path), training_steps={k:int(trained[k][0].num_timesteps) for k in algs},
                          turbulence_threshold=kwargs["turbulence_threshold"])
            rng = np.random.get_state()
            assert len(last) == state_dim
            record["numpy_rng"] = [rng[0], rng[1].tolist(), int(rng[2]), int(rng[3]), float(rng[4])]
            record["python_rng"] = random.getstate()
            assert len(state["valid"]) == len(state["scores"]) == 3 and len(nav) == len(trade_dates) == 63
            (block / "fold.json").write_text(json.dumps(record, allow_nan=False), encoding="utf-8")
            block.rename(root / block.name)
        append_daily(fi, winner, trade_dates, nav)
        print("run={} fold={}/18 winner={} NAV={:.3f}".format(run, fi, winner, nav[-1]), flush=True)
        for model, _ in trained.values():
            model.sess.close()
        state["trained"], state["scores"], state["valid"] = {}, [], []
        return last

    for alg in algs:
        ns["train_" + alg] = logged_train(alg, ns["train_" + alg])
    ns["DRL_prediction"] = logged_trade
    ns["get_validation_sharpe"] = logged_score
    with log.open("a" if resume else "x", buffering=1) as out, contextlib.redirect_stdout(out):
        strategy = tf.distribute.MirroredStrategy()
        metadata = dict(source_revision=REV, source_blobs=SOURCES, data_sha256=digest(DATA),
                        env_sha256=digest(PAPER / "restore_env.py"), adapter_sha256=digest(HERE / "run_author_driver.py"),
                        runtime=versions, seeds=None, replicas=int(strategy.num_replicas_in_sync),
                        rcall_num_cpu=os.getenv("RCALL_NUM_CPU"), cuda_build=tf.test.is_built_with_cuda())
        metadata.update(feature=feature, state_dim=state_dim, **feature_metadata)
        if meta_path.exists():
            first = json.loads(meta_path.read_text(encoding="utf-8"))
            for key in ("source_revision", "source_blobs", "data_sha256", "env_sha256", "runtime",
                        "replicas", "rcall_num_cpu", "cuda_build"):
                assert first[key] == metadata[key], key
            for key in feature_metadata:
                assert first[key] == metadata[key], key
        else:
            meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        if attempt != root:
            metadata.update(resume_after_folds=len(saved), rng_restored=bool(saved and "numpy_rng" in saved[-1]))
            (attempt / "resume.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            print("Resuming after {} completed trading windows".format(len(saved)), flush=True)
        if saved:
            # The unmodified ensemble body creates fresh learners in each fold.
            # Skip completed iterations only; keep native one-argument ranges.
            def remaining_range(*args):
                if args == (126, len(all_dates), 63):
                    return range(*args)[len(saved):]
                return range(*args)
            ns["range"] = remaining_range
            if "numpy_rng" in saved[-1]:
                nr = saved[-1]["numpy_rng"]
                np.random.set_state((nr[0], np.asarray(nr[1], dtype=np.uint32), nr[2], nr[3], nr[4]))
                pr = saved[-1]["python_rng"]
                random.setstate((pr[0], tuple(pr[1]), pr[2]))
        with strategy.scope():
            ns["run_ensemble_strategy"](df=df, unique_trade_date=all_dates, rebalance_window=63, validation_window=63)
    assert len(state["daily"]) == 1134
    with (root / "daily.tmp").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(("trade_date", "mark_date", "fold", "model", "equity"))
        out.writerows(state["daily"])
    (root / "daily.tmp").replace(root / "daily.csv")
    return run, 100 * (state["daily"][-1][-1] / 1e9 - 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--tensorflow-version", choices=("1.15.4", "1.15.0"), default="1.15.4")
    p.add_argument("--feature", choices=("baseline", "gap", "rank", "volume", "high52"), default="baseline")
    p.add_argument("--resume", action="store_true", help="verify and preserve complete trading windows")
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    if args.feature != "baseline" and args.output is None:
        p.error("Provide --output for a feature experiment")
    source_files()
    if args.prepare:
        return
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    # Restrict parallelism across five independent replicas; none of the
    # algorithm constructors in the fetched author functions are edited.
    for key in ("RCALL_NUM_CPU", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = "1"
    output = args.output or HERE / ("author_results" if args.tensorflow_version == "1.15.4" else "author_results_tf150")
    output.mkdir(parents=True, exist_ok=True)
    tasks = [(i, str(output.resolve()), args.tensorflow_version, args.resume, args.feature) for i in range(1, 6)]
    with multiprocessing.get_context("spawn").Pool(5) as workers:
        for result in workers.imap_unordered(run_one, tasks):
            print("Finished run {}: {:+.6f}%".format(*result), flush=True)


if __name__ == "__main__":
    main()
