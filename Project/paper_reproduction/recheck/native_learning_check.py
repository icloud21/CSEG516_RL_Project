"""Compare fresh SB2 learning on literal public Gym classes versus the restored adapter."""
import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from scope_check import checksum


def train(backend, source_dir, scratch):
    import numpy as np
    import pandas as pd
    import tensorflow as tf
    tf.logging.set_verbosity(tf.logging.ERROR)
    from stable_baselines import A2C, DDPG, PPO2
    from stable_baselines.common.noise import OrnsteinUhlenbeckActionNoise
    from stable_baselines.common.vec_env import DummyVecEnv
    from native_env_check import author_classes
    from run_historical import DATA, split_dates
    from restore_env import MarketData, PaperEnv
    classes = author_classes(source_dir, scratch)
    market = MarketData(DATA)
    _, v, s, _, thr = split_dates(market)[0]
    df = pd.read_csv(str(DATA), index_col=0).sort_values(["datadate", "tic"])
    df.index = df.datadate.factorize()[0]
    train_df = df.loc[:v-1].copy()
    val_df = df.loc[v:s-1].copy()
    val_df.index = val_df.index - v
    if backend == "native":
        training = DummyVecEnv([lambda: classes["train"](train_df)])
        validation = DummyVecEnv([lambda: classes["validation"](val_df, turbulence_threshold=thr)])
    else:
        training = DummyVecEnv([lambda: PaperEnv(market, 0, v)])
        validation = DummyVecEnv([lambda: PaperEnv(market, v, s, thr)])
    report = {}
    # Each learner necessarily crosses at least one original-length episode end.
    for name, cls, steps in (("A2C", A2C, 2050), ("PPO", PPO2, 2048), ("DDPG", DDPG, 2100)):
        kw = dict(seed=901707, verbose=0)
        if name == "PPO":
            kw.update(ent_coef=.005, nminibatches=8)
        if name == "DDPG":
            kw["action_noise"] = OrnsteinUhlenbeckActionNoise(np.zeros(30), .5 * np.ones(30))
        model = cls("MlpPolicy", training, **kw)
        with contextlib.redirect_stdout(io.StringIO()):
            model.learn(total_timesteps=steps)
            # Match save-before-validation in the historical train_* bodies.
            model.save(str(scratch / ("candidate_" + name + ".zip")))
            x = validation.reset()
            actions, rewards, nav = [], [], [1e9]
            for i in range(63):
                a, _ = model.predict(x)
                x, r, done, _ = validation.step(a)
                actions.append(a.copy())
                rewards.append(r.copy())
                if i != 62:
                    nav.append(validation.envs[0].asset_memory[-1])
        report[name] = {"steps": int(model.num_timesteps),
                        "weights": checksum(model.get_parameters().values()),
                        "actions": checksum(actions), "rewards": checksum(rewards),
                        "nav_krw": checksum([np.asarray(nav, dtype=np.float64)])}
        model.sess.close()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["native", "restored"])
    p.add_argument("--source-dir", type=Path)
    p.add_argument("--report", type=Path, default=Path(__file__).with_suffix(".json"))
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as t:
        scratch = Path(t)
        if args.backend:
            args.report.write_text(json.dumps(train(args.backend, args.source_dir, scratch), indent=2) + "\n")
            return
        reports = {}
        for mode in ("native", "restored"):
            path = scratch / (mode + ".json")
            cmd = [sys.executable, "-Bu", __file__, "--backend", mode, "--report", str(path)]
            if args.source_dir:
                cmd.extend(["--source-dir", str(args.source_dir)])
            subprocess.run(cmd, check=True)
            reports[mode] = json.loads(path.read_text())
    equal = {name: reports["native"][name] == reports["restored"][name] for name in reports["native"]}
    result = dict(seed_diagnostic=901707, match=equal, backends=reports)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(equal))
    if not all(equal.values()):
        raise ValueError("A learning comparison differed; inspect the written diagnostics.")


if __name__ == "__main__":
    main()
