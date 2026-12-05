"""Repeat the same 63-day validation on frozen candidates, changing only policy draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import sys
import warnings

from compare_baselines import candidate_files

for name in ("RCALL_NUM_CPU", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[name] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.simplefilter("ignore", FutureWarning)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
SAMPLES = 16
ALGOS = ("PPO", "A2C", "DDPG")


def select(ppo, a2c, ddpg):
    if ppo >= a2c and ppo >= ddpg:
        return "PPO"
    if a2c > ppo and a2c > ddpg:
        return "A2C"
    return "DDPG"


def check_run(job):
    from restore_env import MarketData, PaperEnv
    from run_historical import DATA
    from verify_results import sharpe
    import numpy as np
    import pandas as pd
    from stable_baselines import A2C, DDPG, PPO2
    import tensorflow as tf

    root, version, run_id = job
    assert tf.__version__ == version
    tf.logging.set_verbosity(tf.logging.ERROR)
    classes = {"PPO": PPO2, "A2C": A2C, "DDPG": DDPG}
    run = root / ("run_%02d" % run_id)
    market = MarketData(DATA)
    panel = pd.read_csv(DATA, index_col=0).sort_values(["datadate", "tic"])
    market.turbulence = panel.turbulence.to_numpy().reshape(len(market.dates), -1)[:, 0]
    windows = []
    for fold in range(1, 19):
        folder = run / ("fold_%02d" % fold)
        record = json.loads((folder / "fold.json").read_text())
        weights = candidate_files(run, record)
        dates = record["validation_dates"]
        start, stop = market.index(dates[0]), market.index(dates[-1]) + 1
        assert market.dates[start:stop].tolist() == dates and len(dates) == 63
        scores = {}
        original = []
        with np.load(str(folder / "path.npz"), allow_pickle=False) as paths:
            for k, alg in enumerate(ALGOS):
                reference = paths["validation_nav_" + alg]
                original.append(sharpe(reference))
                seed = 700000 + 10000 * run_id + 100 * fold + k
                model = classes[alg].load(str(weights[alg]), seed=seed, n_cpu_tf_sess=1)
                try:
                    scores[alg] = []
                    for _ in range(1 if alg == "DDPG" else SAMPLES):
                        env = PaperEnv(market, start, stop, record["turbulence_threshold"])
                        obs = env.reset()
                        for i in range(63):
                            action, _state = model.predict(obs[None, :])
                            obs, _, done, _ = env.step(action[0])
                            assert done == (i == 62)
                        nav = np.asarray(env.asset_memory)
                        if alg == "DDPG":
                            np.testing.assert_array_equal(nav, reference)
                        scores[alg].append(sharpe(nav))
                finally:
                    model.sess.close()
        assert select(*original) == record["winner"]
        picks = [select(scores["PPO"][i], scores["A2C"][i], scores["DDPG"][0]) for i in range(SAMPLES)]
        windows.append({"run": run_id, "fold": fold, "recorded_winner": record["winner"],
                        "selection_counts": {alg: picks.count(alg) for alg in ALGOS},
                        "changed": sum(p != record["winner"] for p in picks)})
    return windows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("1.15.4", "1.15.0"))
    args = parser.parse_args()
    root = HERE / ("author_results" if args.version == "1.15.4" else "author_results_tf150")
    jobs = [(root, args.version, i) for i in range(1, 6)]
    with ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context("spawn")) as pool:
        windows = [w for run in pool.map(check_run, jobs) for w in run]
    changed = sum(w["changed"] for w in windows)
    summary = dict(version=args.version, samples_per_window=SAMPLES, windows_tested=len(windows),
                   comparisons=len(windows)*SAMPLES, winner_changed=changed,
                   windows_with_a_changed_winner=sum(w["changed"] > 0 for w in windows),
                   deterministic_ddpg_daily_marks_reproduced=len(windows)*63)
    path = HERE / ("selection_diagnosis_tf" + args.version.replace(".", "") + ".json")
    path.write_text(json.dumps(dict(summary=summary, windows=windows), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
