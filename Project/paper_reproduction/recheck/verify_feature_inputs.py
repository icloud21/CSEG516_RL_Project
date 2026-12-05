"""Audit state extensions against the author's raw KOSPI tape and saved SB2 weights."""
import argparse
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from compare_baselines import candidate_files

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from restore_env import MarketData, PaperEnv
from run_historical import DATA
from feature_inputs import FeatureEnv, append_feature_inputs


def independent_features(market):
    raw = pd.read_csv(DATA.with_name("kospi_30_2009_2020.csv"))
    raw = raw.set_index(["datadate", "tic"]).sort_index()
    assert raw.index.is_unique and len(raw) == len(market.dates) * len(market.tickers)
    close = (raw.prccd / raw.ajexdi).unstack()
    opening = (raw.prcod / raw.ajexdi).unstack()
    volume = raw.cshtrd.unstack()
    np.testing.assert_array_equal(close.index.to_numpy(), market.dates)
    np.testing.assert_array_equal(close.columns.to_numpy(), market.tickers)
    np.testing.assert_array_equal(close.values, market.prices)
    assert close.notna().all().all() and close.gt(0).all().all()

    usable_open = opening.gt(0) & np.isfinite(opening) & close.shift(1).notna()
    gap = (100 * (opening / close.shift(1) - 1)).where(usable_open, 0)

    # On decision date t, only the closes and volumes at t-1 and t-2 may be used.
    eligible = volume.shift(1).gt(0) & volume.shift(2).gt(0)
    prior_return = ((close.shift(1) - close.shift(2)) / close.shift(2)).where(eligible)
    ranks = prior_return.rank(axis=1, method="average", na_option="keep")
    count = prior_return.count(axis=1)
    rank = (2 * (ranks - 1)).div((count - 1).where(count >= 2), axis="index").sub(1).fillna(0)
    return {"gap": gap.to_numpy(dtype=np.float32), "rank": rank.to_numpy(dtype=np.float32)}, {
        "source": "kospi_30_2009_2020.csv",
        "stock_sessions": int(close.size),
        "open_unavailable_or_nonpositive_excluding_first_date": int((~usable_open.iloc[1:]).sum().sum()),
        "rank_ineligible_stock_sessions_excluding_first_two_dates": int((~eligible.iloc[2:]).sum().sum()),
    }


def market_from_published_panel():
    market = MarketData(DATA)
    panel = pd.read_csv(DATA, index_col=0).sort_values(["datadate", "tic"])
    shape = market.prices.shape
    market.indicators = np.concatenate([panel[k].values.reshape(shape)
                                        for k in ("macd", "rsi", "cci", "adx")], axis=1)
    market.turbulence = panel.turbulence.values.reshape(shape)[:, 0].copy()
    return market


def replay_identical_actions(baseline, augmented, expected):
    # Use real baseline orders spanning cash limits, forced liquidation and all 17 rollovers.
    run = HERE / "author_results_tf154_cpu_repeat" / "run_01"
    prior = expanded_prior = None
    transitions = 0
    for fold in range(1, 19):
        block = run / ("fold_%02d" % fold)
        info = json.loads((block / "fold.json").read_text())
        start = baseline.index(info["trade_dates"][0])
        stop = baseline.index(info["trade_dates"][-1]) + 1
        base_env = PaperEnv(baseline, start, stop, info["turbulence_threshold"], prior)
        ext_env = FeatureEnv(augmented, start, stop, info["turbulence_threshold"], expanded_prior)
        assert ext_env.observation_space.shape == (211,) and ext_env.action_space.shape == (30,)
        np.testing.assert_array_equal(base_env.reset(), ext_env.reset()[:181])
        with np.load(str(block / "path.npz"), allow_pickle=False) as archive:
            actions = archive["trade_actions"]
        for action in actions:
            obs, reward, done, _ = base_env.step(action)
            expanded, reward2, done2, _ = ext_env.step(action)
            np.testing.assert_array_equal(obs, expanded[:181])
            np.testing.assert_array_equal(expanded[181:], expected[base_env.day])
            assert reward == reward2 and done == done2 and base_env.value == ext_env.value
            transitions += 1
        np.testing.assert_array_equal(ext_env.asset_memory, info["nav"])
        prior, expanded_prior = base_env.render(), ext_env.render()
        np.testing.assert_array_equal(prior, expanded_prior[:181])
        assert len(expanded_prior) == 211
    assert transitions == 1134
    return transitions


def check_policy_weights(file, model):
    with ZipFile(str(file)) as archive:
        meta = json.loads(archive.read("data"))
        assert meta["observation_space"]["shape"] == [211] and meta["action_space"]["shape"] == [30]
        with np.load(io.BytesIO(archive.read("parameters")), allow_pickle=False) as weights:
            if model == "DDPG":
                kernels = ["model/pi/fc0/kernel:0", "model/qf/fc0/kernel:0",
                           "target/pi/fc0/kernel:0", "target/qf/fc0/kernel:0"]
                actor_head = "model/pi/pi/kernel:0"
            else:
                kernels = ["model/pi_fc0/w:0", "model/vf_fc0/w:0"]
                actor_head = "model/pi/w:0"
            for key in kernels:
                assert weights[key].shape == (211, 64), (file, key, weights[key].shape)
            assert weights[actor_head].shape == (64, 30)


def check_saved_runs(group, market, expected, through_fold):
    runs = sorted(group.glob("run_*"))
    assert len(runs) == 5
    checked = 0
    for run in runs:
        for fold in range(1, through_fold + 1):
            block = run / ("fold_%02d" % fold)
            record = json.loads((block / "fold.json").read_text())
            last = np.asarray(record["last_state"])
            day = market.index(record["trade_dates"][-1])
            assert last.shape == (211,)
            np.testing.assert_array_equal(last[1:31], market.prices[day])
            np.testing.assert_array_equal(last[61:181], market.indicators[day, :120])
            np.testing.assert_array_equal(last[181:].astype(np.float32), expected[day])
            for model, file in candidate_files(run, record).items():
                check_policy_weights(file, model)
                checked += 1
    assert checked == len(runs) * through_fold * 3
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "features_tf154")
    parser.add_argument("--through-fold", type=int, choices=range(19), default=0,
                        help="also check all saved candidate weights and last states through this fold")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    baseline = market_from_published_panel()
    features, summary = independent_features(baseline)
    summary["through_fold"] = args.through_fold
    for name, expected in features.items():
        augmented = market_from_published_panel()
        append_feature_inputs(augmented, name)
        np.testing.assert_array_equal(augmented.observations[:, :181], baseline.observations)
        np.testing.assert_array_equal(augmented.indicators[:, :120], baseline.indicators)
        np.testing.assert_array_equal(augmented.observations[:, 181:], expected)
        np.testing.assert_array_equal(augmented.indicators[:, 120:].astype(np.float32), expected)
        tested = replay_identical_actions(baseline, augmented, expected)
        checked = (check_saved_runs(args.root / name, augmented, expected, args.through_fold)
                   if args.through_fold else 0)
        summary[name] = {"verified_additional_values": int(expected.size),
                         "max_abs_input_difference": 0, "unchanged_prefix_features": 181,
                         "identical_order_replay_marks_and_rewards": tested,
                         "candidates_with_verified_input_and_output_layers": checked}
    if args.report:
        args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
