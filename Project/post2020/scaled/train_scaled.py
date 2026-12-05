"""Retrain the five matched single-policy streams with fold-local input scaling."""
import argparse
import fcntl
import functools
import json
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train as baseline

ROOT = HERE / "runs"
STREAMS = (1, 4, 7, 10, 13)
MATCH_FIELDS = ("stream", "fold", "training", "train_dates", "validation_dates",
                "trade_dates", "turbulence_threshold", "panel_sha256")


def read_record(folder):
    return json.loads((folder / "fold.json").read_text())


def check_matched(folder, original, scale):
    rec = read_record(folder)
    for field in MATCH_FIELDS:
        if rec[field] != original[field]:
            raise ValueError("Unmatched {} in {}".format(field, folder))
    if (rec["scale_sha256"] != scale.sha256
            or rec["scale_fit_dates"] != [scale.first_date, scale.last_date]
            or rec["scale_fit_count"] != scale.fit_count
            or rec["selected_sha256"] != baseline.digest(folder / "selected.zip")):
        raise ValueError("Invalid scale or model for {}".format(folder))
    return rec


def init_worker():
    baseline.worker_init()
    baseline.load_panel()


def train_one(task):
    from scaled_observation import FoldScale, ScaledEnv
    stream, fold = task
    name = "fold_%02d" % fold
    bank = "stream_%02d" % stream
    parent = ROOT / bank
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent / name
    original = read_record(baseline.ROOT / bank / name)
    valid_start, trade_start, trade_stop = baseline.FOLDS[fold - 1]
    dates = baseline.MARKET.dates
    assert original["trade_dates"] == dates[trade_start:trade_stop].tolist()
    assert original["validation_dates"] == dates[valid_start:trade_start].tolist()
    assert original["train_dates"] == [int(dates[1]), int(dates[valid_start - 1])]
    scale = FoldScale.fit(baseline.MARKET, valid_start)
    assert scale.last_date < original["validation_dates"][0]
    # Both the training constructor and score() resolve this same factory in
    # the original module. The cash accounting and action processing stay raw.
    baseline.ENV = functools.partial(ScaledEnv, scale=scale)
    with (parent / (name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            check_matched(dest, original, scale)
            return stream, fold, "verified", 0
        with tempfile.TemporaryDirectory(dir=str(parent), prefix=".staging_") as tmp:
            staged = Path(tmp) / name
            result = baseline.train_locked(stream, fold, staged)
            rec = read_record(staged)
            rec.update(scale_sha256=scale.sha256, scale_fit_count=int(scale.fit_count),
                       scale_fit_dates=[int(scale.first_date), int(scale.last_date)])
            (staged / "fold.json").write_text(json.dumps(rec, indent=2, allow_nan=False))
            check_matched(staged, original, scale)
            staged.rename(dest)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.workers <= 15:
        parser.error("use 1 through 15 workers")
    os.environ.update(TF_CPP_MIN_LOG_LEVEL="3", CUDA_VISIBLE_DEVICES="-1", PYTHONHASHSEED="0")
    for key in ("RCALL_NUM_CPU", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[key] = "1"
    original_config = json.loads((baseline.ROOT / "config.json").read_text())
    assert original_config["train_sha256"] == baseline.digest(Path(baseline.__file__))
    assert original_config["env_sha256"] == baseline.digest(HERE.parent / "market_env.py")
    assert original_config["panel_sha256"] == baseline.digest(baseline.PANEL)
    assert list(STREAMS) == [triple[0] for triple in original_config["triple_members"]]
    config = {k: v for k, v in original_config.items() if k not in ("streams", "triple_members")}
    config.update(streams=list(STREAMS), scale_sha256=baseline.digest(HERE / "scaled_observation.py"),
                  driver_sha256=baseline.digest(Path(__file__)), treatment="fold_local_scaled_181")
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "controller.lock").open("a") as controller:
        fcntl.flock(controller, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = ROOT / "config.json"
        if path.exists() and json.loads(path.read_text()) != config:
            raise ValueError("Incompatible scaled run configuration")
        if not path.exists():
            staging = path.with_suffix(".tmp")
            staging.write_text(json.dumps(config, indent=2))
            staging.replace(path)
        baseline.source_files()
        tasks = [(stream, fold) for fold in range(1, config["folds"] + 1) for stream in STREAMS]
        print("Training {} matched fold-streams, {} workers".format(len(tasks), args.workers), flush=True)
        with multiprocessing.get_context("spawn").Pool(args.workers, initializer=init_worker) as pool:
            for i, (stream, fold, winner, secs) in enumerate(pool.imap_unordered(train_one, tasks), 1):
                print("{}/{} stream={:02d} fold={:02d} winner={} seconds={}".format(
                    i, len(tasks), stream, fold, winner, secs), flush=True)


if __name__ == "__main__":
    main()
