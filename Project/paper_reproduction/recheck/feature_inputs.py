"""Append one existing KOSPI feature block to the raw 181-input paper market."""
import hashlib
from pathlib import Path
import sys

import numpy as np
from gym import spaces

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
import trading_env
from restore_env import PaperEnv


class FeatureEnv(PaperEnv):
    """Use the original order and accounting rules with a 211-input observation."""

    def __init__(self, market, start, stop, turbulence_threshold=None, previous_state=None):
        if market.observations.shape[1] != 211 or market.indicators.shape[1] != 150:
            raise ValueError("Expected 181 paper inputs and one 30-stock feature")
        if previous_state is not None:
            if np.shape(previous_state) != (211,):
                raise ValueError("A feature run must carry a 211-entry state across windows")
            # PaperEnv carries only cash, prior prices and quantities into the
            # next day; all market indicators come from the new day's panel.
            previous_state = previous_state[:181]
        super().__init__(market, start, stop, turbulence_threshold, previous_state)
        low = np.concatenate((self.observation_space.low, np.full(30, -np.inf, dtype=np.float32)))
        self.observation_space = spaces.Box(low=low, high=np.full_like(low, np.inf), dtype=np.float32)


def previous_volume_signal(volume):
    """Compare yesterday's print with 50 earlier positive sessions of the same ticker."""
    import pandas as pd

    signal = np.zeros(volume.shape, dtype=np.float32)
    for column, series in enumerate(volume.T):
        # Drop inactive days from the reference sample, but keep the original
        # calendar when assigning information to tomorrow's observation.
        days = np.flatnonzero(np.isfinite(series[:-1]) & (series[:-1] > 0))
        values = pd.Series(series[days])
        history = values.shift(1).rolling(50, min_periods=50)
        upper = history.quantile(0.9).to_numpy()
        lower = history.quantile(0.1).to_numpy()
        signal[days[values.to_numpy() > upper] + 1, column] = 1
        signal[days[values.to_numpy() < lower] + 1, column] = -1
    return signal


def append_feature_inputs(market, feature):
    """Append the chosen 30 values in market ticker order and return their provenance."""
    if feature not in ("gap", "rank", "volume"):
        raise ValueError("Select exactly one extra input: gap, rank or volume")
    if market.observations.shape != (len(market.dates), 181) or market.indicators.shape != (len(market.dates), 120):
        raise ValueError("Expected a market prepared with exactly the original 181 inputs")

    # Use only the extra block from the earlier experiments. Their normalization
    # of the original 181 inputs is specific to the NumPy models.
    legacy = trading_env.TradingData()
    np.testing.assert_array_equal(market.dates, legacy.dates)
    np.testing.assert_array_equal(market.tickers, np.asarray(legacy.tickers, dtype=np.int32))
    np.testing.assert_array_equal(market.prices, legacy.prices)
    if feature == "gap":
        block = legacy.open_gap
        formula = "100 * (adjusted open[t] / adjusted close[t-1] - 1), in percentage points"
        missing = "0 for the first day or a missing/nonpositive open; no volume filter"
    elif feature == "rank":
        block = legacy.return_rank
        formula = ("Cross-sectional average-tie rank of (close[t-1] - close[t-2]) / close[t-2]; "
                   "2 * (rank - 1) / (n - 1) - 1")
        missing = "0 on the first two days, for volume <= 0 on either prior day, or fewer than two eligible stocks"
    else:
        block = previous_volume_signal(legacy.volume)
        formula = ("For each stock, volume[t-1] > prior 50 positive sessions' linear 90th percentile: +1; "
                   "< their 10th percentile: -1; otherwise 0. Reference excludes t-1. "
                   "As-published share volume, no extra split adjustment.")
        missing = "0 if t-1 is absent/inactive, if fewer than 50 prior positive sessions, or at a cutoff tie"
    if block.shape != market.prices.shape or block.dtype != np.float32 or not np.isfinite(block).all():
        raise ValueError("Invalid extra KOSPI observation block")
    market.observations = np.concatenate((market.observations, block), axis=1)
    market.indicators = np.concatenate((market.indicators, block), axis=1)
    return dict(name=feature, shape=list(block.shape), columns=[181, 211],
                formula=formula, missing=missing, tickers=list(legacy.tickers),
                data_sha256=hashlib.sha256(legacy.path.read_bytes()).hexdigest(),
                calculation_sha256=hashlib.sha256(Path(__file__ if feature == "volume" else trading_env.__file__).read_bytes()).hexdigest(),
                block_float32_le_sha256=hashlib.sha256(block.astype("<f4", copy=False).tobytes()).hexdigest())
