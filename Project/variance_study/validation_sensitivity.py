"""Resample aligned validation returns to measure sensitivity of the Sharpe winner.

For each market window, all three candidates see the same circular blocks of
observed daily returns. This measures sensitivity to the composition of that
validation period, conditional on its recorded trades and weights.
"""
import csv
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "paper_reproduction" / "results"
MODELS = ("PPO", "A2C", "DDPG")
BLOCK_LENGTHS = (3, 5, 10)
BOOTSTRAPS = 2000
SEED = 3617


def sharpe_winners(returns):
    """Input shape is (replications, dates, candidates); emit historical tie/NaN result."""
    with np.errstate(divide="ignore", invalid="ignore"):
        scores = 2 * returns.mean(axis=1) / returns.std(axis=1, ddof=1)
    ppo, a2c, ddpg = scores.T
    picks = np.full(len(scores), MODELS.index("DDPG"), dtype=np.int8)
    picks[(a2c > ppo) & (a2c > ddpg)] = MODELS.index("A2C")
    picks[(ppo >= a2c) & (ppo >= ddpg)] = MODELS.index("PPO")
    return picks


def validation_windows():
    windows = []
    for fold_file in sorted(RESULTS.glob("run_*/fold_*/fold.json")):
        recorded = json.loads(fold_file.read_text(encoding="utf-8"))
        original_winner = MODELS.index(recorded["winner"])
        with np.load(fold_file.with_name("path.npz"), allow_pickle=False) as paths:
            nav = np.column_stack([paths["validation_nav_" + model] for model in MODELS])
        if nav.shape != (63, 3) or not np.isfinite(nav).all() or (nav <= 0).any():
            raise ValueError("Invalid validation NAV: {}".format(fold_file))
        returns = nav[1:] / nav[:-1] - 1
        if sharpe_winners(returns[None])[0] != original_winner:
            raise ValueError("Unresampled result differs from saved winner: {}".format(fold_file))
        windows.append((returns, original_winner))
    if len(windows) != 90:
        raise ValueError("Expected 5 training runs and 18 validation windows each")
    return windows


def summarize(windows, block_days, rng):
    retain = []
    for returns, historical_winner in windows:
        n = len(returns)
        nblocks = (n + block_days - 1) // block_days
        starts = rng.integers(n, size=(BOOTSTRAPS, nblocks, 1))
        # Wrap at the end of the period, then truncate the final block to 62 days.
        blocks = (starts + np.arange(block_days)) % n
        indices = blocks.reshape(BOOTSTRAPS, -1)[:, :n]
        winners = sharpe_winners(returns[indices])
        retain.append(np.mean(winners == historical_winner))
    retain = np.array(retain)
    return {
        "block_trading_days": block_days, "windows": len(windows),
        "bootstrap_samples_per_window": BOOTSTRAPS, "rng_seed": SEED,
        "median_winner_retention_pct": float(100 * np.median(retain)),
        "mean_winner_retention_pct": float(100 * retain.mean()),
        "windows_below_75pct_retention": int(np.sum(retain < .75)),
        "windows_below_60pct_retention": int(np.sum(retain < .60)),
    }


if __name__ == "__main__":
    windows = validation_windows()
    rng = np.random.Generator(np.random.PCG64(SEED))
    summary = [summarize(windows, length, rng) for length in BLOCK_LENGTHS]
    output = HERE / "validation_sensitivity.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
