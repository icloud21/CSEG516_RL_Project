"""Compare the notebook's outer MirroredStrategy with plain SB2 on this CPU."""
import argparse
import contextlib
import hashlib
import inspect
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "TF_NUM_INTEROP_THREADS", "TF_NUM_INTRAOP_THREADS", "RCALL_NUM_CPU"):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


def checksum(values):
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.tobytes())
    return digest.hexdigest()


def probe(mode):
    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    import tensorflow as tf
    import numpy as np
    tf.logging.set_verbosity(tf.logging.ERROR)
    from stable_baselines import A2C, PPO2, DDPG
    from stable_baselines.common.noise import OrnsteinUhlenbeckActionNoise
    from stable_baselines.common.vec_env import DummyVecEnv
    from run_historical import DATA, split_dates
    from restore_env import PaperEnv, MarketData
    market = MarketData(DATA)
    _, v, s, stop, threshold = split_dates(market)[0]
    strategy = tf.distribute.MirroredStrategy() if mode == "mirrored" else None
    scope = strategy.scope() if strategy else contextlib.nullcontext()
    report = {"cuda_built": tf.test.is_built_with_cuda(), "replicas": strategy.num_replicas_in_sync if strategy else 1,
              "models": {}}
    with scope:
        report["outer_has_strategy"] = bool(tf.distribute.has_strategy())
        for name, cls, budget in (("A2C", A2C, 250), ("PPO", PPO2, 256), ("DDPG", DDPG, 500)):
            env = DummyVecEnv([lambda: PaperEnv(market, 0, v)])
            validation = DummyVecEnv([lambda: PaperEnv(market, v, s, threshold)])
            kw = {"seed": 901707, "verbose": 0}
            if name == "PPO":
                kw.update(ent_coef=.005, nminibatches=8)
            if name == "DDPG":
                kw["action_noise"] = OrnsteinUhlenbeckActionNoise(np.zeros(30), .5 * np.ones(30))
            model = cls("MlpPolicy", env, **kw)
            model.learn(budget)
            actions = []
            obs = validation.reset()
            for _ in range(63):
                action, _ = model.predict(obs)
                actions.append(action)
                obs, _, _, _ = validation.step(action)
            with model.graph.as_default():
                graph_has_strategy = bool(tf.distribute.has_strategy())
            cfg = model.sess._config
            report["models"][name] = {
                "steps": int(model.num_timesteps), "parameter_sha256": checksum(model.get_parameters().values()),
                "63_validation_actions_sha256": checksum(actions),
                "graph_has_strategy": graph_has_strategy,
                "tf_threads": [cfg.intra_op_parallelism_threads, cfg.inter_op_parallelism_threads],
                "sb2_default_n_cpu_tf_sess": inspect.signature(cls.__init__).parameters["n_cpu_tf_sess"].default,
            }
            model.sess.close()
            env.close()
            validation.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plain", "mirrored"))
    parser.add_argument("--report", type=Path, default=HERE / "scope_check.json")
    args = parser.parse_args()
    if args.mode:
        args.report.write_text(json.dumps(probe(args.mode), indent=2) + "\n")
        return
    with tempfile.TemporaryDirectory() as tmp:
        runs = {}
        for mode in ("plain", "mirrored"):
            path = Path(tmp) / (mode + ".json")
            subprocess.run([sys.executable, "-B", __file__, "--mode", mode, "--report", str(path)], check=True)
            runs[mode] = json.loads(path.read_text())
    equal = {name: {key: runs["plain"]["models"][name][key] == runs["mirrored"]["models"][name][key]
                    for key in ("parameter_sha256", "63_validation_actions_sha256")}
             for name in runs["plain"]["models"]}
    report = {"fixed_seed_for_diagnostic_only": 901707, "scope_match": equal, "configurations": runs}
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(equal))


if __name__ == "__main__":
    main()
