"""52-week closing-high proximity for the paper's 30-stock KOSPI panel."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from feature_inputs import trading_env


def previous_close_to_52week_high(prices, volume):
    """Use up to yesterday's close, taking the maximum within 252 market sessions."""
    window = 252
    signal = np.zeros(prices.shape, dtype=np.float32)
    for column, series in enumerate(prices.T):
        traded = np.isfinite(series) & (series > 0) & (volume[:, column] > 0)
        trade_days = np.flatnonzero(traded)
        if trade_days.size == 0:
            continue
        closes = pd.Series(series).where(traded)
        highest = closes.rolling(window, min_periods=1).max().to_numpy()
        eligible = trade_days[(trade_days >= trade_days[0] + window - 1) &
                              (trade_days < len(series) - 1)]
        signal[eligible + 1, column] = series[eligible] / highest[eligible]
    return signal


def append_high52_inputs(market):
    prices = trading_env.TradingData()
    np.testing.assert_array_equal(market.dates, prices.dates)
    np.testing.assert_array_equal(market.tickers, np.asarray(prices.tickers, dtype=np.int32))
    np.testing.assert_array_equal(market.prices, prices.prices)
    if market.observations.shape[1] != 181 or market.indicators.shape[1] != 120:
        raise ValueError("Expected exactly the original 181 paper inputs")
    block = previous_close_to_52week_high(prices.prices, prices.volume)
    market.observations = np.concatenate((market.observations, block), axis=1)
    market.indicators = np.concatenate((market.indicators, block), axis=1)
    return dict(
        name="high52", shape=list(block.shape), columns=[181, 211], tickers=list(prices.tickers),
        formula="Adjusted close[t-1] / highest traded adjusted close over sessions t-252 through t-1 (inclusive)",
        missing=("0 if t-1 is inactive or fewer than 252 exchange sessions have elapsed including the first "
                 "observed trade and t-1. Inactive prices are excluded from the maximum."),
        data_sha256=hashlib.sha256(prices.path.read_bytes()).hexdigest(),
        calculation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        block_float32_le_sha256=hashlib.sha256(block.astype("<f4", copy=False).tobytes()).hexdigest(),
    )
