"""Run the ten fixed-seed training accounts and evaluate the completed pairs."""
import concurrent.futures
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SEEDS = (84217, 156419, 237467, 318721, 409261)


def train_account(account):
    arm, seed = account
    env = os.environ.copy()
    env.update(PYTHONHASHSEED=str(seed), PYTHONUNBUFFERED="1")
    log_path = HERE / "runs" / arm / ("seed_%d" % seed) / "worker.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("Starting {} {}".format(arm, seed), flush=True)
    with log_path.open("a", buffering=1) as log:
        print("\nRun started {}".format(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
              file=log, flush=True)
        subprocess.run([sys.executable, str(HERE / "train.py"), "--arm", arm,
                        "--seed", str(seed)], stdout=log, stderr=subprocess.STDOUT,
                       env=env, check=True)
    print("Finished training {} {}".format(arm, seed), flush=True)


def main():
    with (HERE / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        accounts = [(arm, seed) for seed in SEEDS for arm in ("share", "won")]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(accounts)) as pool:
            for future in concurrent.futures.as_completed(
                    [pool.submit(train_account, account) for account in accounts]):
                future.result()
        subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--workers", "5"], check=True)


if __name__ == "__main__":
    main()
