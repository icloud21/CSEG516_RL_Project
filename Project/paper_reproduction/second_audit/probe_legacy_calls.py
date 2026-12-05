"""Fixed-seed diagnostic for TF1 scope, per-model saving and session defaults.

Each branch runs in a fresh Python 3.7 process on the same restored KOSPI data.
The deliberately short budgets and explicit seed apply only to this audit.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DATA = BASE.parents[1] / "data" / "eaastudrl" / "kospi30_done_data.csv"
BRANCHES = ["reproduction", "scope_save", "author_session"]
ALGOS = ["A2C", "PPO", "DDPG"]
SEED = 76213


def audit_validation_roundtrip():
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(BASE))
    from run_historical import select_winner, validation_sharpe

    checked, max_error, smallest_gap = 0, 0.0, float("inf")
    winners = dict.fromkeys(ALGOS, 0)
    for folder in sorted((BASE / "results").glob("run_*/fold_*")):
        expected = json.loads((folder / "fold.json").read_text())
        scores = {}
        with np.load(str(folder / "path.npz")) as paths:
            for algo in ALGOS:
                nav = paths["validation_nav_" + algo]
                val_csv = io.StringIO()
                pd.DataFrame(nav).to_csv(val_csv)
                val_csv.seek(0)
                vals = pd.read_csv(val_csv, index_col=0)
                returns = vals.iloc[:, 0].pct_change(1)
                scores[algo] = 2 * returns.mean() / returns.std()
                current = validation_sharpe(nav)
                if np.isfinite(scores[algo]):
                    max_error = max(max_error, abs(scores[algo] - current))
                else:
                    assert np.isnan(scores[algo]) and np.isnan(current)
                checked += 1
        winner = select_winner(scores)
        assert winner == expected["winner"]
        winners[winner] += 1
        finite = sorted([v for v in scores.values() if np.isfinite(v)], reverse=True)
        if len(finite) > 1:
            smallest_gap = min(smallest_gap, finite[0] - finite[1])
    assert checked == 270
    return dict(checked_scores=checked, largest_score_delta=max_error, smallest_winner_margin=smallest_gap,
                unchanged_winners=winners)


def array_digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def run_branch(branch, out):
    import warnings
    warnings.filterwarnings("ignore")
    import numpy as np
    import tensorflow as tf
    tf.logging.set_verbosity(tf.logging.ERROR)
    from stable_baselines import A2C, PPO2, DDPG
    from stable_baselines.common.noise import OrnsteinUhlenbeckActionNoise
    from stable_baselines.common.vec_env import DummyVecEnv
    sys.path.insert(0, str(BASE))
    from restore_env import MarketData, PaperEnv
    from run_historical import split_dates, rollout

    data = MarketData(DATA)
    _, valid, test, stop, cutoff = split_dates(data)[0]
    scope = contextlib.nullcontext() if branch == "reproduction" else tf.distribute.MirroredStrategy().scope()
    result = {}
    with scope, tempfile.TemporaryDirectory() as scratch:
        env = DummyVecEnv([lambda: PaperEnv(data, 0, valid)])
        validating = DummyVecEnv([lambda: PaperEnv(data, valid, test, cutoff)])
        initial_validation = validating.reset()
        for name, cls, steps in zip(ALGOS, (A2C, PPO2, DDPG), (1000, 1024, 1000)):
            params = dict(seed=SEED)
            if branch != "author_session":
                params["n_cpu_tf_sess"] = 1
            if name == "PPO":
                params.update(ent_coef=.005, nminibatches=8)
            if name == "DDPG":
                size = env.action_space.shape[-1]
                params.update(param_noise=None, action_noise=OrnsteinUhlenbeckActionNoise(
                    mean=np.zeros(size), sigma=.5 * np.ones(size)))
            model = cls("MlpPolicy", env, **params)
            try:
                model.learn(total_timesteps=steps)
                if branch != "reproduction":
                    model.save(str(Path(scratch) / name))
                nav, _, actions = rollout(model, validating, initial_validation, test - valid, True)
                arrays = list(model.get_parameters().values())
                result[name] = {
                    "learned_parameter_sha256": hashlib.sha256(b"".join(a.tobytes() for a in arrays)).hexdigest(),
                    "validation_order_sha256": array_digest(actions),
                    "validation_nav_sha256": array_digest(nav),
                    "final_validation_nav": nav[-1],
                    "default_intra_threads": int(model.sess._config.intra_op_parallelism_threads),
                    "steps": int(model.num_timesteps),
                }
            finally:
                model.sess.close()
        validating.close()
        env.close()
    out.write_text(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=BRANCHES)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.branch:
        run_branch(args.branch, args.out)
        return
    # Keep the machine/device and BLAS fixed; the final branch tests SB's
    # unmodified session constructor, including its explicit thread count.
    child_env = dict(os.environ, PYTHONHASHSEED="0", OPENBLAS_NUM_THREADS="1",
                     MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1",
                     TF_CPP_MIN_LOG_LEVEL="3")
    with tempfile.TemporaryDirectory() as scratch:
        records = {}
        for branch in BRANCHES:
            path = Path(scratch) / (branch + ".json")
            subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--branch", branch,
                            "--out", str(path)], env=child_env, check=True)
            records[branch] = json.loads(path.read_text())
    output = {"diagnostic_seed": SEED, "branches": records, "validation_csv_check": audit_validation_roundtrip()}
    target = args.out or HERE / "legacy_call_probe.json"
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    for b in BRANCHES:
        print(b, [(n, records[b][n]["default_intra_threads"], records[b][n]["final_validation_nav"],
                   records[b][n]["learned_parameter_sha256"] == records["reproduction"][n]["learned_parameter_sha256"])
                  for n in ALGOS], flush=True)


if __name__ == "__main__":
    main()
