"""KOSPI stock environment reconstructed for Table 4, with the Gym 0.15 API.

The later published train, validation and trade environments (EAASTUDRL
4cb678f18a0bf100436dd058f51b663e481e75b4, envs/*_kospi.py) supply
the state, accounting, risk rules and episode boundaries. Their defaults
describe the original fractional strategy. Section 6 of Kong and So (2023)
supplies the changed strategy: integer signals, h_max=10 and thresholds 3/0.
Integer truncation before the strict thresholds follows the position of the
commented actions.astype(int) in all three published environments.
"""
import csv

import gym
import numpy as np
from gym import spaces
from gym.utils import seeding


INITIAL_CASH = 1_000_000_000.0
N_STOCKS = 30
FEE = 0.001


class MarketData:
    """Read the authors' frozen panel in their data_split(date, ticker) order."""

    def __init__(self, csv_path):
        cols = ("adjcp", "macd", "rsi", "cci", "adx", "turbulence")
        with open(csv_path, newline="", encoding="utf-8-sig") as handle:
            rows = [(int(row["datadate"]), int(row["tic"]),
                     *(float(row[k]) for k in cols)) for row in csv.DictReader(handle)]
        a = np.asarray(sorted(rows, key=lambda row: row[:2]), dtype=np.float64)
        self.dates = np.unique(a[:, 0]).astype(np.int32)
        self.tickers = np.unique(a[:, 1]).astype(np.int32)
        if self.tickers.size != N_STOCKS or len(a) != self.dates.size * N_STOCKS:
            raise ValueError("Expected 30 prices on each Korean trading date")
        panel = a.reshape(self.dates.size, N_STOCKS, -1)
        if not (np.all(panel[:, :, 0] == self.dates[:, None])
                and np.all(panel[:, :, 1] == self.tickers[None, :])):
            raise ValueError("Missing or duplicate trading date/ticker")
        if not (np.isfinite(panel).all() and np.all(panel[:, :, 2] > 0)
                and np.all(panel[:, :, -1] == panel[:, :1, -1])):
            raise ValueError("Invalid KOSPI state or risk indicator")
        self.prices = np.ascontiguousarray(panel[:, :, 2])
        self.turbulence = np.ascontiguousarray(panel[:, 0, -1])
        self.observations = np.zeros((len(self.dates), 181), dtype=np.float32)
        self.observations[:, 1:31] = self.prices
        self.indicators = np.concatenate([panel[:, :, j] for j in range(3, 7)], axis=1)
        self.observations[:, 61:] = self.indicators

    def index(self, date):
        day = int(np.searchsorted(self.dates, int(date)))
        if day == len(self.dates) or self.dates[day] != int(date):
            raise ValueError("Not a trading date: {}".format(date))
        return day


class PaperEnv(gym.Env):
    """One trajectory. start is inclusive and stop is exclusive (panel indices)."""

    metadata = {"render.modes": ["human"]}

    def __init__(self, market, start, stop, turbulence_threshold=None, previous_state=None):
        if not 0 <= start < stop <= len(market.dates):
            raise ValueError("Invalid trading date range")
        self.market = market
        self.start, self.stop = int(start), int(stop)
        self.threshold = turbulence_threshold
        self.previous = None if previous_state is None else np.asarray(previous_state, dtype=np.float64).copy()
        if self.previous is not None and self.previous.shape != (181,):
            raise ValueError("The previous KOSPI state must contain 181 entries")
        self.action_space = spaces.Box(-1.0, 1.0, shape=(N_STOCKS,), dtype=np.float32)
        # Upstream declared low=0 even though MACD/CCI can be negative.
        self.observation_space = spaces.Box(0.0, np.inf, shape=(181,), dtype=np.float32)
        self.reward = 0.0
        self.seed()
        self.reset()

    def seed(self, seed=None):
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    def _observation(self):
        obs = self.market.observations[self.day].copy()
        obs[0] = self.cash
        obs[31:61] = self.shares
        return obs

    def render(self, mode="human", close=False):
        # DummyVecEnv casts model inputs to float32. The code separately calls
        # render() for the unrounded cash and prices passed to the next block.
        return np.concatenate(([self.cash], self.market.prices[self.day], self.shares,
                               self.market.indicators[self.day])).tolist()

    def reset(self):
        self.day = self.start
        self.turbulence = 0.0
        if self.previous is None:
            self.cash = INITIAL_CASH
            self.shares = np.zeros(N_STOCKS, dtype=np.float64)
            first_mark = INITIAL_CASH
        else:
            self.cash = self.previous[0]
            self.shares = self.previous[31:61].copy()
            first_mark = self.cash + sum(self.previous[1:31] * self.shares)
        self.asset_memory = [first_mark]
        # Subsequent blocks report the previous close for their first row,
        # but mark the same holdings at today's prices before today's trades.
        self.value = self.cash + sum(self.market.prices[self.day] * self.shares)
        return self._observation()

    def _trade(self, actions, prices):
        signals = (np.asarray(actions) * 10).astype(np.int64)
        liquidate = self.threshold is not None and self.turbulence >= self.threshold
        if liquidate:
            signals = np.full(N_STOCKS, -10, dtype=np.int64)
        order = np.argsort(signals)
        for k in order[:np.count_nonzero(signals < 0)]:
            if self.shares[k] > 0:
                count = self.shares[k] if liquidate else min(abs(signals[k]), self.shares[k])
                self.cash += prices[k] * count * (1.0 - FEE)
                self.shares[k] -= count
        for k in order[::-1][:np.count_nonzero(signals > 3)]:
            # The public environment uses cash // unadjusted execution price
            # before applying the fee. Preserve its small possible overdraft
            # and its subsequent behavior for negative cash.
            count = min(self.cash // prices[k], signals[k])
            self.cash -= prices[k] * count * (1.0 + FEE)
            self.shares[k] += count

    def step(self, actions):
        if self.day == self.stop - 1:
            # The original step at the last date repeats the prior reward and
            # does not place an order. DummyVecEnv resets after receiving done.
            return self._observation(), self.reward, True, {"equity_history": self.asset_memory.copy()}
        begin = self.value
        self._trade(actions, self.market.prices[self.day])
        self.day += 1
        self.turbulence = self.market.turbulence[self.day]
        self.value = self.cash + sum(self.market.prices[self.day] * self.shares)
        self.asset_memory.append(self.value)
        self.reward = (self.value - begin) * 1e-4
        return self._observation(), self.reward, False, {}
