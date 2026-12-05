"""Train each five-year account and compare with its saved expanding-window account."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "paired_training"))
from train import SEEDS


def train_seed(seed):
    folder = HERE / "runs" / "won" / ("seed_%d" % seed)
    folder.mkdir(exist_ok=True, parents=True)
    environment = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONUNBUFFERED="1")
    with (folder / "worker.log").open("a", buffering=1) as log:
        print("Start", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), file=log, flush=True)
        subprocess.run([sys.executable, str(HERE / "train_window.py"), "--seed", str(seed)],
                       stdout=log, stderr=subprocess.STDOUT, env=environment, check=True)
    print("Finished five-year training for", seed, flush=True)


if __name__ == "__main__":
    with (HERE / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
            list(pool.map(train_seed, SEEDS))
        subprocess.run([sys.executable, str(HERE / "evaluate_window.py"), "--workers", "5"], check=True)
