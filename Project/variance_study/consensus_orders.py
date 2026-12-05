"""Replay every three-run combination with one shared account and median orders."""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "paper_reproduction"
sys.path.insert(0, str(PAPER))
from run_historical import DATA, digest, split_dates
from restore_env import INITIAL_CASH, MarketData, PaperEnv
import numpy as np
from stable_baselines import A2C, DDPG, PPO2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", choices=("author_results", "author_results_tf154_cpu_repeat"))
    args = parser.parse_args()
    if args.cohort:
        sys.path.insert(0, str(PAPER / "recheck"))
        from verify_feature_inputs import market_from_published_panel
        market = market_from_published_panel()
        bank = PAPER / "recheck" / args.cohort
        destination = PAPER / "recheck" / "order_consensus" / args.cohort
        destination.mkdir(parents=True, exist_ok=True)
    else:
        bank, destination = PAPER / "results", HERE
        market = MarketData(DATA)
    runs = (1, 2, 3, 4, 5)
    groups = [(member,) for member in runs] + list(itertools.combinations(runs, 3))
    last_states = {group: None for group in groups}
    histories = {group: [] for group in groups}
    dates = []
    classes = {"A2C": A2C, "PPO": PPO2, "DDPG": DDPG}
    for fi, (_, _, start, stop, threshold) in enumerate(split_dates(market), 1):
        dates.extend(market.dates[start:stop].tolist())
        models = {}
        try:
            for member in runs:
                folder = bank / ("run_%02d" % member) / ("fold_%02d" % fi)
                info = json.loads((folder / "fold.json").read_text())
                assert info["trade_dates"] == dates[-63:]
                if args.cohort:
                    if member == runs[0]:
                        threshold = info["turbulence_threshold"]
                    assert threshold == info["turbulence_threshold"]
                weights = folder / "selected.zip"
                assert digest(weights) == info["selected_sha256"]
                models[member] = classes[info["winner"]].load(str(weights), n_cpu_tf_sess=1)
            for group in groups:
                env = PaperEnv(market, start, stop, threshold, last_states[group])
                obs = env.reset()
                for _ in range(start, stop - 1):
                    votes = [models[k].predict(obs, deterministic=True)[0] for k in group]
                    action = votes[0] if len(group) == 1 else np.median(np.stack(votes), axis=0)
                    obs, _, done, _ = env.step(action)
                    assert not done
                last_states[group] = env.render()
                if histories[group]:
                    assert abs(histories[group][-1] - env.asset_memory[0]) < 1e-5
                histories[group].extend(env.asset_memory)
        finally:
            for model in models.values():
                model.sess.close()
        print("Completed block {}/18".format(fi), flush=True)

    labels = ["-".join(str(k) for k in g) for g in groups]
    with (destination / "consensus_daily.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["date"] + labels)
        out.writerows(zip(dates, *(histories[group] for group in groups)))
    with (destination / "consensus_returns.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["runs", "group_size", "cumulative_return_pct", "max_drawdown_pct"])
        for label, group in zip(labels, groups):
            equity = np.asarray(histories[group])
            assert len(equity) == 1134 and equity[0] == INITIAL_CASH
            cumulative = (equity[-1] / INITIAL_CASH - 1) * 100
            drawdown = np.min(equity / np.maximum.accumulate(equity) - 1) * 100
            out.writerow([label, len(group), cumulative, drawdown])


if __name__ == "__main__":
    main()
