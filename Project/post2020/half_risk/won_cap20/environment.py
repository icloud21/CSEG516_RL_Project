"""Apply the existing per-name purchase ceiling to the won-sized, half-sale strategy."""
import numpy as np

from cap_overlay import CappedHalfEnv, FEE, WonHalfEnv


class CappedWonHalfEnv(WonHalfEnv):
    def step(self, actions):
        if self.day >= self.stop - 1:
            raise RuntimeError("Portfolio episode has ended")
        self.last_uncapped_buys = np.zeros_like(self.shares)
        self.last_buy_reduction = np.zeros_like(self.shares)
        if self.threshold is not None and self.market.turbulence[self.day] >= self.threshold:
            return super().step(actions)

        prev_close = self.market.prices[self.day]
        prices = self.market.opens[self.day+1]
        tradable = self.market.tradable[self.day+1]
        opening_marks = np.where(tradable, prices, prev_close)
        signals = (actions*10).astype(np.int64)
        desired = np.floor(np.maximum(signals, 0)*prev_close.mean()/prev_close).astype(np.int64)
        desired = np.where((signals > 3) & tradable, desired, 0)
        allowed = CappedHalfEnv.permitted_buys(self, desired, opening_marks)

        old_shares, old_cash, old_value = self.shares.copy(), self.cash, self.value
        result = super().step(actions)
        fills = self.shares-old_shares
        self.last_uncapped_buys = np.maximum(fills, 0)
        if np.all(self.last_uncapped_buys <= allowed):
            return result

        # The ceiling bound a purchase the uncapped policy could actually fill.
        # Keep its sales, then reallocate available cash among its buy orders.
        sold = np.maximum(-fills, 0)
        cash = old_cash + np.dot(sold, prices)*(1-FEE)
        total = np.dot(allowed, prices)*(1+FEE)
        if total <= cash:
            purchased = allowed
            cash -= total
        else:
            purchased = np.zeros_like(self.shares)
            for j in np.argsort(signals)[::-1]:
                if signals[j] <= 3:
                    break
                if allowed[j]:
                    price_with_fee = prices[j]*(1+FEE)
                    purchased[j] = min(int(cash // price_with_fee), allowed[j])
                    cash -= purchased[j]*price_with_fee

        self.shares = old_shares - sold + purchased
        self.cash = cash
        self.last_buy_reduction = np.maximum(self.last_uncapped_buys-purchased, 0)
        self.value = cash + np.dot(self.shares, self.market.prices[self.day])
        self.reward = (self.value-old_value)*1e-4
        self.asset_memory[-1] = self.value
        done = result[2]
        info = {"equity_history":self.asset_memory.copy()} if done else {}
        return self._observation(), self.reward, done, info
