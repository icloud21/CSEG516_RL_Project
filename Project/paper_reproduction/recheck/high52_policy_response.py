"""Frozen-policy sensitivity at actual decision states in all high52 trading windows."""
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[key] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import tensorflow as tf
from stable_baselines import A2C, DDPG, PPO2

from verify_feature_inputs import FeatureEnv, market_from_published_panel
from high52_inputs import append_high52_inputs


def signal(actions):
    counts = (np.clip(actions, -1, 1) * 10).astype(int)
    return np.where((counts < 0) | (counts > 3), counts, 0)


def response(model, group, states):
    if group == "DDPG":
        return model.predict(states, deterministic=True)[0]
    policy = model.step.__self__
    return model.sess.run(policy.proba_distribution.mean, {policy.obs_ph: states})


def main():
    tf.logging.set_verbosity(tf.logging.ERROR)
    market = market_from_published_panel()
    append_high52_inputs(market)
    bank = Path(__file__).resolve().parent / "features_tf154" / "high52"
    records = []
    for run in sorted(bank.glob("run_*")):
        for fold in range(1, 19):
            folder = run / ("fold_%02d" % fold)
            meta = json.loads((folder / "fold.json").read_text())
            prev = None
            if fold > 1:
                prev = json.loads((run / ("fold_%02d" % (fold - 1)) / "fold.json").read_text())["last_state"]
            start = market.index(meta["trade_dates"][0])
            env = FeatureEnv(market, start, start + 63, meta["turbulence_threshold"], prev)
            obs = env.reset()
            with np.load(str(folder / "path.npz")) as path:
                actions = path["trade_actions"]
            states = []
            for action in actions:
                states.append(obs)
                obs, _, _, _ = env.step(action)
            np.testing.assert_array_equal(env.asset_memory, meta["nav"])
            states = np.array(states[:-1])  # last step saves NAV without executing a decision
            group = meta["winner"]
            model = {"DDPG": DDPG, "A2C": A2C, "PPO": PPO2}[group].load(str(folder / "selected.zip"), n_cpu_tf_sess=1)
            try:
                original = response(model, group, states)
                deterministic, _ = model.predict(states, deterministic=True)
                np.testing.assert_allclose(np.clip(original, -1, 1), deterministic, atol=2e-5, rtol=0)
                if group == "DDPG":
                    np.testing.assert_allclose(original, actions[:-1], atol=2e-5, rtol=0)
                numbers = {"run": run.name, "fold": fold, "model": group,
                           "start": meta["trade_dates"][0], "end": meta["trade_dates"][-2],
                           "states": len(states), "action_values": int(original.size)}
                for field, block in (("cash", states[:, 0]), ("prices", states[:, 1:31]),
                                     ("high52", states[:, 181:])):
                    numbers[field + "_range"] = [float(block.min()), float(block.max())]
                if group != "DDPG":
                    params = model.get_parameters()
                    pre = states @ params["model/pi_fc0/w:0"] + params["model/pi_fc0/b:0"]
                    numbers["saturated_first_units_abs_tanh_gt_0.999"] = int((abs(np.tanh(pre)) > .999).sum())
                    numbers["first_units"] = int(pre.size)
                else:
                    numbers["normalize_observations"] = bool(model.normalize_observations)
                    numbers["clip_bounds"] = list(model.observation_range)
                lagged = market.observations[start - 21:start - 21 + len(states)]
                for name in ("identity", "lag_high52", "lag_prices_indicators", "zero_all_control"):
                    modified = states.copy()
                    if name == "lag_high52":
                        modified[:, 181:] = lagged[:, 181:]
                        assert np.all(np.any(modified != states, axis=1))
                    elif name == "lag_prices_indicators":
                        modified[:, 1:31] = lagged[:, 1:31]
                        modified[:, 61:] = lagged[:, 61:]
                    elif name == "zero_all_control":
                        modified[:] = 0
                    altered = response(model, group, modified)
                    changed = abs(altered - original)
                    if name == "identity":
                        assert not np.any(changed)
                    numbers[name] = dict(max_abs_mean_change=float(changed.max()),
                                         states_mean_change_over_1e_minus_6=int(np.any(changed > 1e-6, axis=1).sum()),
                                         integer_order_values_changed=int(np.sum(signal(altered) != signal(original))))
                records.append(numbers)
            finally:
                model.sess.close()
    out = bank / "policy_response.json"
    out.write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    for name in ("A2C","PPO","DDPG"):
        group = [r for r in records if r["model"] == name]
        print(name, len(group), sum(r["states"] for r in group),
              {c: (sum(r[c]["states_mean_change_over_1e_minus_6"] for r in group),
                   sum(r[c]["integer_order_values_changed"] for r in group),
                   max(r[c]["max_abs_mean_change"] for r in group))
               for c in ("lag_high52","lag_prices_indicators","zero_all_control")},
              sum(r.get("saturated_first_units_abs_tanh_gt_0.999",0) for r in group),
              sum(r.get("first_units",0) for r in group))


if __name__ == "__main__":
    main()
