"""Rebuild ten independent replication accounts from archived orders and the price panel."""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "Project/paper_reproduction"
CHECK = PAPER / "recheck"
sys.path[:0] = [str(CHECK), str(PAPER)]
from restore_env import PaperEnv
from compare_baselines import candidate_files
from run_author_driver import digest
from selection_diagnosis import select
from verify_feature_inputs import market_from_published_panel
from verify_results import sharpe


def main():
    market = market_from_published_panel()
    with gzip.open(str(ROOT / "evidence/data/independent_close.csv.gz"), "rt") as stream:
        report = list(csv.DictReader(stream))
    returns = []
    for batch, bank in enumerate(("author_results", "author_results_tf154_cpu_repeat"), 1):
        for run in range(1, 6):
            previous, dates, nav = None, [], []
            for fold in range(1, 19):
                directory = CHECK / bank / ("run_%02d" % run) / ("fold_%02d" % fold)
                record = json.loads((directory / "fold.json").read_text())
                files = candidate_files(directory.parent, record)
                if (digest(files[record["winner"]]) != digest(directory / "selected.zip") or
                        digest(directory / "path.npz") != record["path_sha256"]):
                    raise ValueError("The saved model or action file differs at " + str(directory))
                days = record["trade_dates"]
                env = PaperEnv(market, market.index(days[0]), market.index(days[-1]) + 1,
                               record["turbulence_threshold"], previous_state=previous)
                with np.load(str(directory / "path.npz"), allow_pickle=False) as tape:
                    scores = [sharpe(tape["validation_nav_" + m]) for m in ("PPO", "A2C", "DDPG")]
                    if select(*scores) != record["winner"]:
                        raise ValueError("Selection differs at " + str(directory))
                    for action in tape["trade_actions"]:
                        env.step(action)
                np.testing.assert_array_equal(env.asset_memory, record["nav"])
                previous = env.render()
                np.testing.assert_array_equal(previous, record["last_state"])
                dates.extend(days)
                nav.extend(env.asset_memory)
            label = "batch%d_run%d" % (batch, run)
            np.testing.assert_array_equal(dates, [int(row["date"]) for row in report])
            np.testing.assert_allclose(nav, [float(row[label]) for row in report], rtol=0, atol=0.01)
            returns.append(100 * (nav[-1] / nav[0] - 1))
    print("10 accounts x 1,134 dates verified from archived actions. Mean return %+.2f%%" % np.mean(returns))


if __name__ == "__main__":
    main()
