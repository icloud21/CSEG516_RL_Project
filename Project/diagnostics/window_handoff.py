"""Measure trading calendar and 63-day hand-off effects with the same 90 actors.

The switches mirror the Korean public notebook and its model/stock environment
at kongminseok/EAASTUDRL revision 4cb678f18a0bf100436dd058f51b663e481e75b4.
Training, actor selection, seeded learned weights, deterministic action inference
and the Table 4 order settings are held fixed. This is a conditional replay.
"""

import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from rl_models import load_policy
from trading_env import INITIAL_CASH, TradingData, TradingEnv


@dataclass(frozen=True)
class Replay:
    label: str
    shift: int = 0
    skip_boundary_order: bool = False
    reset_first_turbulence: bool = False
    redate_threshold: bool = False
    copy_previous_block_mark: bool = False


SCENARIOS = (
    Replay("project_reference"),
    Replay("skip_boundary_only", skip_boundary_order=True),
    Replay("first_day_risk_reset_only", reset_first_turbulence=True),
    Replay("calendar_shift_only", shift=1),
    Replay("public_handoff_same_dates", skip_boundary_order=True, reset_first_turbulence=True,
           copy_previous_block_mark=True),
    Replay("public_handoff_shifted_dates", shift=1, skip_boundary_order=True,
           reset_first_turbulence=True, redate_threshold=True, copy_previous_block_mark=True),
)


def replay(data, policies, thresholds, scenario):
    account = None
    daily_equity = []
    fills = 0
    first_day_triggers = 0
    largest_mark_difference = 0.0
    for i, fold in enumerate(data.folds()):
        start, end = fold.test_start + scenario.shift, fold.test_end + scenario.shift
        threshold = data.threshold(fold.val_start + scenario.shift) if scenario.redate_threshold else thresholds[i]
        env = TradingEnv(data, start, end, account=account, turbulence_threshold=threshold)
        obs = env.reset()
        # In a noninitial block the authors' reset reports the previous block's
        # last price in asset_memory[0], but uses the new block's actual price
        # in the policy observation and in accounting for the next transition.
        first_record = daily_equity[-1] if i and scenario.copy_previous_block_mark else env.asset_value
        largest_mark_difference = max(largest_mark_difference, abs(first_record - env.asset_value))
        daily_equity.append(first_record)
        first_day_triggers += int(data.turbulence[start] >= threshold)
        for day in range(start, end):
            # Upstream initializes turbulence to zero on the first trade of each block.
            env.turbulence_threshold = None if day == start and scenario.reset_first_turbulence else threshold
            obs, _, _, stats = env.step(policies[i].predict(obs))
            fills += stats["buy_orders"] + stats["sell_orders"]
            daily_equity.append(env.asset_value)
        if i < len(policies) - 1 and not scenario.skip_boundary_order:
            stats = env.trade_at_close(policies[i].predict(obs))
            fills += stats["buy_orders"] + stats["sell_orders"]
        account = env.account
    return np.array(daily_equity), fills, first_day_triggers, largest_mark_difference


def main():
    data = TradingData()
    output = []
    for seed in range(42, 47):
        run = PROJECT / "results" / f"seed_{seed}" / "baseline"
        with (run / "daily.csv").open(encoding="utf-8-sig", newline="") as stream:
            expected = np.array([float(row["equity"]) for row in csv.DictReader(stream)])
        policies, thresholds = [], []
        for number in range(1, 19):
            folder = run / "checkpoints" / f"fold_{number:02d}"
            policies.append(load_policy(folder / "selected.npz"))
            record = json.loads((folder / "validation.json").read_text(encoding="utf-8"))
            thresholds.append(record["threshold"])
        for scenario in SCENARIOS:
            curve, fills, triggers, mark_difference = replay(data, policies, thresholds, scenario)
            if curve.size != 1134:
                raise ValueError("Wrong number of valuation dates")
            if scenario.label == "project_reference":
                np.testing.assert_allclose(curve, expected, rtol=0, atol=0.00001)
            if scenario.copy_previous_block_mark:
                np.testing.assert_array_equal(curve[63::63], curve[62:-1:63])
            output.append({
                "seed": seed, "scenario": scenario.label,
                "return_pct": 100 * (curve[-1] / INITIAL_CASH - 1),
                "difference_from_reference_pp": 100 * (curve[-1] - expected[-1]) / INITIAL_CASH,
                "first_date": int(data.dates[data.folds()[0].test_start+scenario.shift]),
                "last_date": int(data.dates[data.folds()[-1].test_end+scenario.shift]),
                "filled_stock_orders": fills, "first_days_at_or_above_threshold": triggers,
                "largest_block_start_recording_difference_krw": mark_difference,
            })
    path = Path(__file__).with_suffix(".csv")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    for scenario in SCENARIOS:
        values = [row["return_pct"] for row in output if row["scenario"] == scenario.label]
        print(scenario.label, " ".join(f"{v:.5f}" for v in values), f"mean {np.mean(values):.5f}")


if __name__ == "__main__":
    main()
