"""KOSPI 181-input environment: signal at close, execution the next opening.

Indices passed to OpenEnv refer to dates on which orders can fill, including
start and excluding stop. The initial observation belongs to start - 1.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from gym import spaces

PAPER = Path(__file__).resolve().parents[1] / "paper_reproduction"
sys.path.insert(0, str(PAPER))
from restore_env import FEE, INITIAL_CASH, N_STOCKS, PaperEnv


class OpenMarket:
    def __init__(self, csv_path):
        required = ["datadate", "tic", "adjcp", "open", "volume", "turbulence",
                    "macd", "rsi", "cci", "adx"]
        panel = pd.read_csv(csv_path, usecols=required,
                            dtype={"datadate": np.int32, "tic": np.int32})
        panel.sort_values(["datadate", "tic"], inplace=True)
        self.dates = panel.datadate.unique()
        self.tickers = np.sort(panel.tic.unique())
        n = len(self.dates)
        if (len(self.tickers) != N_STOCKS or len(panel) != n * N_STOCKS
                or not np.array_equal(panel.datadate.values, np.repeat(self.dates, N_STOCKS))
                or not np.array_equal(panel.tic.values, np.tile(self.tickers, n))):
            raise ValueError("Expected a single row for each of 30 stocks on each date")

        def matrix(name):
            return np.ascontiguousarray(panel[name].values.reshape(n, N_STOCKS), dtype=np.float64)

        self.prices = matrix("adjcp")
        self.opens = matrix("open")
        volume = matrix("volume")
        self.tradable = np.isfinite(self.opens) & (self.opens > 0) & (volume > 0)
        # Closed or suspended listings may have zero/NaN opens. Store a finite
        # sentinel for vector accounting. The boolean mask precludes any fill.
        self.opens[~self.tradable] = 0.0
        turbulence = matrix("turbulence")
        if not np.all(turbulence == turbulence[:, :1]):
            raise ValueError("Daily turbulence must agree across stocks")
        self.turbulence = turbulence[:, 0].copy()
        self.indicators = np.concatenate([matrix(c) for c in ("macd", "rsi", "cci", "adx")], axis=1)
        if not (np.isfinite(self.prices).all() and (self.prices > 0).all()
                and np.isfinite(self.indicators).all() and np.isfinite(self.turbulence).all()):
            raise ValueError("Expected finite marked closes, indicators and turbulence")
        self.observations = np.zeros((n, 181), dtype=np.float32)
        self.observations[:, 1:31] = self.prices
        self.observations[:, 61:] = self.indicators

    def index(self, date):
        i = int(np.searchsorted(self.dates, int(date)))
        if i == len(self.dates) or self.dates[i] != int(date):
            raise ValueError("Unknown trading date: {}".format(date))
        return i


class OpenEnv(PaperEnv):
    """Long-only cash portfolio with 181 raw inputs, max 10 and 0.1% fees."""

    def __init__(self, market, start, stop, turbulence_threshold=None, previous_state=None):
        if not 1 <= start < stop <= len(market.dates):
            raise ValueError("Execution range needs a prior close and at least one date")
        super().__init__(market, start, stop, turbulence_threshold, previous_state)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(181,), dtype=np.float32)

    def reset(self):
        self.day = self.start - 1
        self.cash = INITIAL_CASH if self.previous is None else float(self.previous[0])
        self.shares = (np.zeros(N_STOCKS, dtype=np.int64) if self.previous is None
                       else self.previous[31:61].astype(np.int64))
        if self.previous is not None and not np.array_equal(self.previous[31:61], self.shares):
            raise ValueError("Expected integer holdings")
        self.value = self.cash + np.dot(self.shares, self.market.prices[self.day])
        self.asset_memory = [self.value]
        self.reward = 0.
        self.liquidate = False
        return self._observation()

    def step(self, actions):
        if self.day >= self.stop - 1:
            raise RuntimeError("Portfolio episode has ended")
        market = self.market
        self.liquidate = self.threshold is not None and market.turbulence[self.day] >= self.threshold
        self.day += 1
        prices, tradable = market.opens[self.day], market.tradable[self.day]
        if self.liquidate:
            sells = self.shares * tradable
            self.cash += np.dot(sells, prices) * (1.0 - FEE)
            self.shares -= sells
        else:
            signals = (np.asarray(actions) * 10).astype(np.int64)
            sells = np.minimum(np.maximum(-signals, 0), self.shares) * tradable
            self.cash += np.dot(sells, prices) * (1.0 - FEE)
            self.shares -= sells
            buys = np.where((signals > 3) & tradable, signals, 0)
            requested = np.dot(buys, prices) * (1.0 + FEE)
            if requested <= self.cash:
                self.cash -= requested
                self.shares += buys
            else:
                # Match the published priority (including tie order). A more
                # expensive order can leave enough cash for a cheaper one.
                for k in np.argsort(signals)[::-1]:
                    if signals[k] <= 3:
                        break
                    if buys[k] > 0:
                        price_with_fee = prices[k] * (1.0 + FEE)
                        count = min(int(self.cash // price_with_fee), buys[k])
                        self.cash -= count * price_with_fee
                        self.shares[k] += count
        value = self.cash + np.dot(self.shares, market.prices[self.day])
        self.reward = (value - self.value) * 1e-4
        self.value = value
        self.asset_memory.append(value)
        done = self.day == self.stop - 1
        info = {"equity_history": self.asset_memory.copy()} if done else {}
        return self._observation(), self.reward, done, info
