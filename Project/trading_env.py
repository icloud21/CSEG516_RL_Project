"""KOSPI30 daily trading environment for the Kong–So ensemble experiment.

Indices in this module are inclusive valuation dates. A step at close t executes
at that close and marks at t+1; state contains the paper's t-close features.
Optional inputs are the previous session's return rank or today's opening gap.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


INITIAL_CASH = 1_000_000_000.0
FEE_RATE = 0.001
MAX_SHARES = 10
BUY_THRESHOLD = 3
REWARD_SCALE = 1e-4
WINDOW = 63
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / 'data' / 'eaastudrl' / 'kospi30_done_data.csv'


@dataclass(frozen=True)
class Fold:
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int


class TradingData:
    """Load the frozen author CSV and compute the observation blocks once."""

    def __init__(self, path=None):
        self.path = Path(path) if path is not None else DEFAULT_CSV
        columns = ('adjcp', 'volume', 'macd', 'rsi', 'cci', 'adx', 'turbulence')
        rows = []
        with self.path.open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                rows.append((int(row['datadate']), int(row['tic']),
                             *(float(row[key]) for key in columns),
                             float((row.get('open') or '').strip() or 'nan')))
        if not rows:
            raise ValueError('The Korean market CSV is empty.')
        array = np.asarray(rows, dtype=np.float64)
        order = np.lexsort((array[:, 1], array[:, 0]))
        array = array[order]
        self.dates = np.unique(array[:, 0]).astype(np.int32)
        codes = np.unique(array[:, 1]).astype(int)
        self.tickers = tuple(f'{code:06d}' for code in codes)
        self.action_dim = n = len(codes)
        if n != 30 or len(array) != len(self.dates) * n:
            raise ValueError('Expected a rectangular panel of 30 stocks per session.')
        panel = array.reshape(len(self.dates), n, -1)
        if not np.all(panel[:, :, 0] == self.dates[:, None]) or not np.all(panel[:, :, 1] == codes):
            raise ValueError('Missing or duplicate stock/date records.')
        if not np.isfinite(panel[:, :, :-1]).all() or np.any(panel[:, :, 2] <= 0):
            raise ValueError('Non-finite market data or non-positive valuation price.')
        self.prices = np.ascontiguousarray(panel[:, :, 2]); self.volume = panel[:, :, 3].copy()
        self.turbulence = panel[:, 0, 8].copy()
        if not np.all(panel[:, :, 8] == self.turbulence[:, None]):
            raise ValueError('Unexpected stock-specific turbulence values.')

        # These fixed unit conversions use only the very first available close.
        # All legacy features undergo the same transform in both experiments.
        reference = self.prices[0]
        self.holding_scale = reference / INITIAL_CASH
        self.price_obs = np.asarray(self.prices / reference, dtype=np.float32)
        self.indicators = np.concatenate((panel[:, :, 4] / reference,
                                          panel[:, :, 5] / 100.0,
                                          panel[:, :, 6] / 100.0,
                                          panel[:, :, 7] / 100.0), axis=1).astype(np.float32)
        self.return_rank = np.zeros_like(self.price_obs)
        returns = np.diff(self.prices, axis=0) / self.prices[:-1]
        for t in range(1, len(self.dates) - 1):
            eligible = (self.volume[t] > 0) & (self.volume[t - 1] > 0)
            values = returns[t - 1, eligible]
            if values.size < 2:
                continue
            # Tie-averaged ranks, [-1, 1]. Unobserved or inactive names are neutral.
            sorted_values = np.sort(values)
            left = np.searchsorted(sorted_values, values, side='left')
            right = np.searchsorted(sorted_values, values, side='right')
            self.return_rank[t + 1, eligible] = (left + right - 1) / (values.size - 1) - 1
        self.ranked_indicators = np.concatenate((self.indicators, self.return_rank), axis=1)
        # The adjusted opening price is known before today's closing decision.
        # Store percentage points (+3% = 3.0); unknown opening quotes are neutral.
        self.open_gap = np.zeros_like(self.price_obs)
        opens = panel[1:, :, -1]
        known_open = np.isfinite(opens) & (opens > 0)
        self.open_gap[1:] = np.where(known_open, 100 * (opens / self.prices[:-1] - 1), 0)
        self.gap_indicators = np.concatenate((self.indicators, self.open_gap), axis=1)

    def index(self, date):
        i = int(np.searchsorted(self.dates, int(date)))
        if i >= len(self.dates) or self.dates[i] != int(date):
            raise ValueError(f'{date} is not in the trading calendar.')
        return i

    def folds(self):
        first = self.index(20160104)
        last = self.index(20200813)
        if first - self.index(20151001) != WINDOW or last + 1 - first != 18 * WINDOW:
            raise ValueError('Korean trading calendar does not match the paper windows.')
        return [Fold(0, t - WINDOW - 1, t - WINDOW, t - 1, t, t + WINDOW - 1)
                for t in range(first, last + 1, WINDOW)]

    def threshold(self, val_start):
        # Author code: initial sample before Oct 2015; trailing mean ends at
        # validation start. The threshold is frozen for validation and trading.
        initial = self.turbulence[:self.index(20151001)]
        q90 = np.quantile(initial, 0.9)
        mean = self.turbulence[max(0, val_start - WINDOW + 1):val_start + 1].mean()
        return float(q90 if mean > q90 else initial.max())

    def indicator_block(self, with_rank, with_gap):
        if with_gap:
            if with_rank:
                raise ValueError('Select return rank or opening gap for a single-feature experiment.')
            return self.gap_indicators
        return self.ranked_indicators if with_rank else self.indicators

    def observation(self, days, cash, shares, with_rank=False, *, with_gap=False):
        b = len(days)
        n = self.action_dim
        indicators = self.indicator_block(with_rank, with_gap)
        result = np.empty((b, 1 + 2 * n + indicators.shape[1]), dtype=np.float32)
        result[:, 0] = cash / INITIAL_CASH
        result[:, 1:1 + n] = self.price_obs[days]
        result[:, 1 + n:1 + 2 * n] = shares * self.holding_scale
        result[:, 1 + 2 * n:] = indicators[days]
        return result


def _fill_buys(requested, prices, cash):
    """Honor integer size and buy priority while accounting for the fee in cash."""
    costs = prices * (1 + FEE_RATE)
    limited = np.sum(requested * costs, axis=1) > cash
    if not limited.any():
        return requested
    desired = requested[limited]
    order = np.argsort(desired, axis=1)[:, ::-1]
    q = np.take_along_axis(desired, order, axis=1)
    c = np.take_along_axis(costs[limited], order, axis=1)
    available = cash[limited].copy()
    # Fill all leading orders that fit, then skip unaffordable names, preserving
    # priority for any cheaper shares the residual balance can still buy.
    fill = q * (np.cumsum(q * c, axis=1) <= available[:, None])
    available -= np.sum(fill * c, axis=1)
    pending = q - fill
    while True:
        possible = (pending > 0) & (c <= available[:, None])
        batch = np.flatnonzero(possible.any(axis=1))
        if not len(batch):
            break
        j = np.argmax(possible[batch], axis=1)
        count = np.minimum(pending[batch, j], np.floor(available[batch] / c[batch, j]).astype(int))
        fill[batch, j] += count
        available[batch] -= count * c[batch, j]
        pending[batch, j] = 0
    restored = np.empty_like(fill)
    np.put_along_axis(restored, order, fill, axis=1)
    requested[limited] = restored
    return requested


def _execute(actions, prices, cash, shares, force_sell=None):
    orders = (np.clip(actions, -1, 1) * MAX_SHARES).astype(np.int32)
    qty_sell = np.minimum(np.maximum(-orders, 0), shares)
    qty_buy = np.where(orders > BUY_THRESHOLD, orders, 0)
    if force_sell is not None:
        qty_sell[force_sell] = shares[force_sell]
        qty_buy[force_sell] = 0
    sold = (qty_sell * prices).sum(axis=1)
    after_sales = cash + sold * (1 - FEE_RATE)
    qty_buy = _fill_buys(qty_buy, prices, after_sales)
    bought = (qty_buy * prices).sum(axis=1)
    fees = (sold + bought) * FEE_RATE
    cash[:] = np.maximum(0, after_sales - bought * (1 + FEE_RATE))
    shares += qty_buy - qty_sell
    return bought, sold, fees, qty_buy, qty_sell


class BatchTradingEnv:
    """Independent training portfolios, staggered at reset and then auto-reset."""

    def __init__(self, data, start, end, with_rank=False, n_envs=16, *, with_gap=False):
        if not 0 <= start < end < len(data.dates) or n_envs < 1:
            raise ValueError('Invalid training interval or batch size.')
        self.data, self.start, self.end = data, start, end
        self.with_rank, self.with_gap = with_rank, with_gap
        self.n_envs = int(n_envs)
        self.action_dim = n = data.action_dim
        self.obs_dim = 1 + 2 * n + data.indicator_block(with_rank, with_gap).shape[1]
        self.cash = np.full(self.n_envs, INITIAL_CASH)
        self.shares = np.zeros((self.n_envs, n), dtype=np.int32)
        self.days = np.full(self.n_envs, start, dtype=np.int32)

    def reset(self, rng=None):
        self.cash.fill(INITIAL_CASH)
        self.shares.fill(0)
        if rng is None:
            self.days.fill(self.start)
        else:
            self.days[:] = rng.integers(self.start, self.end, size=self.n_envs)
            self.days[0] = self.start
        return self.data.observation(self.days, self.cash, self.shares, self.with_rank, with_gap=self.with_gap)

    def step(self, actions):
        prices = self.data.prices[self.days]
        _, _, fees, _, _ = _execute(actions, prices, self.cash, self.shares)
        self.days += 1
        price_change = self.data.prices[self.days] - prices
        rewards = ((self.shares * price_change).sum(axis=1) - fees) * REWARD_SCALE
        done = self.days == self.end
        if done.any():
            self.days[done] = self.start
            self.cash[done] = INITIAL_CASH
            self.shares[done] = 0
        obs = self.data.observation(self.days, self.cash, self.shares, self.with_rank, with_gap=self.with_gap)
        return obs, rewards.astype(np.float32), done


class TradingEnv:
    """Evaluation with deterministic accounting and optional turbulence liquidation."""

    def __init__(self, data, start, end, with_rank=False, account=None, turbulence_threshold=None, *, with_gap=False):
        if not 0 <= start <= end < len(data.dates):
            raise ValueError('Invalid evaluation interval.')
        self.data, self.start, self.end = data, start, end
        self.with_rank, self.with_gap = with_rank, with_gap
        self.action_dim = n = data.action_dim
        self.obs_dim = 1 + 2 * n + data.indicator_block(with_rank, with_gap).shape[1]
        self.turbulence_threshold = turbulence_threshold
        if account is None:
            account = (INITIAL_CASH, np.zeros(n, dtype=np.int32))
        self.initial_account = (float(account[0]), np.asarray(account[1], dtype=np.int32).copy())
        self.reset()

    @property
    def cash(self):
        return float(self._cash[0])

    @property
    def shares(self):
        return self._shares[0]

    @property
    def account(self):
        return self.cash, self.shares.copy()

    @property
    def asset_value(self):
        return self.cash + float(self.data.prices[self.day] @ self.shares)

    def observation(self):
        return self.data.observation([self.day], self._cash, self._shares, self.with_rank, with_gap=self.with_gap)[0]

    def reset(self):
        self.day = self.start
        self._cash = np.array([self.initial_account[0]], dtype=np.float64)
        self._shares = self.initial_account[1][None, :].copy()
        self.total_fees = self.total_buy = self.total_sell = 0.0
        self.buy_orders = self.sell_orders = 0
        self._last_execution_day = None
        return self.observation()

    def trade_at_close(self, action):
        if self._last_execution_day == self.day:
            raise RuntimeError('This portfolio has already traded at this close.')
        actions = np.asarray(action).reshape(1, self.action_dim)
        if not np.isfinite(actions).all():
            raise ValueError('Policy supplied non-finite actions.')
        stop = (self.turbulence_threshold is not None
                and self.data.turbulence[self.day] >= self.turbulence_threshold)
        buy, sell, fees, buys, sells = _execute(actions, self.data.prices[self.day][None, :],
                                                 self._cash, self._shares, np.array([stop]))
        b, s, f = float(buy[0]), float(sell[0]), float(fees[0])
        nb, ns = int(np.count_nonzero(buys)), int(np.count_nonzero(sells))
        self.total_fees += f
        self.total_buy += b
        self.total_sell += s
        self.buy_orders += nb
        self.sell_orders += ns
        self._last_execution_day = self.day
        return {'date': int(self.data.dates[self.day]), 'value': self.asset_value, 'cash': self.cash,
                'fee': f, 'buy_value': b, 'sell_value': s, 'buy_orders': nb, 'sell_orders': ns}

    def step(self, action):
        if self.day >= self.end:
            raise RuntimeError('No later valuation date in this interval.')
        before = self.asset_value
        info = self.trade_at_close(action)
        self.day += 1
        after = self.asset_value
        info.update(date=int(self.data.dates[self.day]), value=after)
        return self.observation(), (after - before) * REWARD_SCALE, self.day == self.end, info
