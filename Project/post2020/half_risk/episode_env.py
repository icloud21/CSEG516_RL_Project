"""Sell half of the opening inventory once per consecutive turbulence episode."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from market_env import FEE, N_STOCKS, OpenEnv


class HalfEnv(OpenEnv):
    def __init__(self, market, start, stop, turbulence_threshold=None,
                 previous_state=None, *, previous_episode=None):
        self.previous_episode = previous_episode
        super().__init__(market, start, stop, turbulence_threshold, previous_state)

    def reset(self):
        obs = super().reset()
        self.first_alert = False
        if self.previous_episode is None:
            self.pending = np.zeros(N_STOCKS, dtype=np.int64)
        else:
            active, pending = self.previous_episode
            self.liquidate = bool(active)
            self.pending = np.asarray(pending, dtype=np.int64).copy()
            if (self.pending.shape != (N_STOCKS,) or np.any(self.pending < 0)
                    or np.any(self.pending > self.shares)
                    or (not self.liquidate and np.any(self.pending))):
                raise ValueError("Invalid risk episode carried from preceding fold")
        return obs

    def episode_state(self):
        return self.liquidate, self.pending.copy()

    def step(self, actions):
        if self.day >= self.stop - 1:
            raise RuntimeError("Portfolio episode has ended")
        risk = self.threshold is not None and self.market.turbulence[self.day] >= self.threshold
        self.first_alert = bool(risk and not self.liquidate)
        if not risk:
            self.pending.fill(0)
            return super().step(actions)

        if self.first_alert:
            self.pending = self.shares // 2
        self.liquidate = True
        self.day += 1
        filled = self.pending * self.market.tradable[self.day]
        self.cash += np.dot(filled, self.market.opens[self.day]) * (1.0 - FEE)
        self.shares -= filled
        self.pending -= filled
        value = self.cash + np.dot(self.shares, self.market.prices[self.day])
        self.reward = (value - self.value) * 1e-4
        self.value = value
        self.asset_memory.append(value)
        done = self.day == self.stop - 1
        info = {"equity_history": self.asset_memory.copy()} if done else {}
        return self._observation(), self.reward, done, info
