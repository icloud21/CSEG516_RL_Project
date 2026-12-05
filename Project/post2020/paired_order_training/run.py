"""Train ten accounts and evaluate them under the same later-period execution rules."""
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "half_risk" / "paper" / "paired_training"))
from train import SEEDS


def train_account(arm, seed):
    folder = HERE / "runs" / arm / ("seed_%d" % seed)
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONUNBUFFERED="1")
    with (folder / "worker.log").open("a") as log:
        subprocess.run([sys.executable, str(HERE / "train_late.py"),
                        "--arm", arm, "--seed", str(seed)],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print("Completed training", arm, seed, flush=True)


if __name__ == "__main__":
    with (HERE / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with ThreadPoolExecutor(max_workers=2 * len(SEEDS)) as pool:
            futures = [pool.submit(train_account, arm, seed)
                       for seed in SEEDS for arm in ("share", "won")]
            for future in as_completed(futures):
                future.result()
        subprocess.run([sys.executable, str(HERE / "evaluate_late.py"), "--workers", "5"], check=True)
