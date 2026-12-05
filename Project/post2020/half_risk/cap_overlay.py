"""Evaluate separately specified purchase overlays on the frozen half-sale accounts."""
import argparse
import json
from pathlib import Path

from evaluate_half import (DEFAULT_PANEL, FEE, FIELDS, INITIAL_CASH, OUT, POST, STREAMS,
                           HalfEnv, OpenMarket, account, metrics, np, replay_fold, save_npz, sha)
from market_env import OpenEnv


class CappedHalfEnv(HalfEnv):
    def permitted_buys(self, req, marks):
        opening_nav = self.cash + np.dot(self.shares,marks)
        capacity = np.maximum(0, np.floor(.20*opening_nav/marks).astype(np.int64)-self.shares)
        return np.minimum(req, capacity)

    def step(self, actions):
        risk = self.threshold is not None and self.market.turbulence[self.day] >= self.threshold
        if risk:
            return super().step(actions)
        next_day = self.day+1
        prices = self.market.opens[next_day]
        tradable = self.market.tradable[next_day]
        marks = np.where(tradable,prices,self.market.prices[self.day])
        signals = (actions*10).astype(np.int64)
        req = np.where((signals>3) & tradable, signals, 0)
        buys = self.permitted_buys(req,marks)
        if np.array_equal(req, buys):
            return super().step(actions)

        self.first_alert = self.liquidate = False
        self.pending.fill(0)
        self.day = next_day
        sells = np.minimum(np.maximum(-signals,0),self.shares)*tradable
        self.cash += np.dot(sells,prices)*(1-FEE)
        self.shares -= sells
        total = np.dot(buys,prices)*(1+FEE)
        if total <= self.cash:
            self.cash -= total
            self.shares += buys
        else:
            for j in np.argsort(signals)[::-1]:
                if signals[j] <= 3:
                    break
                if buys[j] > 0:
                    price = prices[j]*(1+FEE)
                    filled = min(int(self.cash//price),buys[j])
                    self.cash -= filled*price
                    self.shares[j] += filled
        value = self.cash + np.dot(self.shares,self.market.prices[self.day])
        self.reward = (value-self.value)*1e-4
        self.value = value
        self.asset_memory.append(value)
        done = self.day == self.stop-1
        return self._observation(),self.reward,done,{'equity_history':self.asset_memory.copy()} if done else {}


class TrendHalfEnv(CappedHalfEnv):
    def permitted_buys(self, req, marks):
        assert self.day >= 199
        closes = self.market.prices[self.day-199:self.day+1]
        return np.where(closes[-1] >= closes.mean(axis=0), req, 0)


class WonHalfEnv(HalfEnv):
    def step(self, actions):
        if self.threshold is not None and self.market.turbulence[self.day] >= self.threshold:
            return super().step(actions)
        signals = (actions*10).astype(np.int64)
        prev_close = self.market.prices[self.day]
        unit = prev_close.mean()
        sizes = np.floor(np.abs(signals)*unit/prev_close).astype(np.int64)
        self.pending.fill(0)
        self.first_alert = self.liquidate = False
        self.day += 1
        prices = self.market.opens[self.day]
        tradable = self.market.tradable[self.day]
        sells = np.minimum(np.where(signals<0,sizes,0),self.shares)*tradable
        self.cash += np.dot(sells,prices)*(1-FEE)
        self.shares -= sells
        buys = np.where((signals>3) & tradable,sizes,0)
        total = np.dot(buys,prices)*(1+FEE)
        if total <= self.cash:
            self.cash -= total
            self.shares += buys
        else:
            for j in np.argsort(signals)[::-1]:
                if signals[j] <= 3:
                    break
                if buys[j] > 0:
                    price = prices[j]*(1+FEE)
                    count = min(int(self.cash//price),buys[j])
                    self.cash -= count*price
                    self.shares[j] += count
        value = self.cash + np.dot(self.shares,self.market.prices[self.day])
        self.reward = (value-self.value)*1e-4
        self.value = value
        self.asset_memory.append(value)
        done = self.day == self.stop-1
        return self._observation(), self.reward, done, {'equity_history':self.asset_memory.copy()} if done else {}


class FullGateControl(HalfEnv):
    def step(self,actions):
        risk = self.threshold is not None and self.market.turbulence[self.day] >= self.threshold
        self.first_alert = bool(risk and not self.liquidate)
        self.pending.fill(0)
        return OpenEnv.step(self,actions)


class WonFullEnv(WonHalfEnv):
    def step(self,actions):
        if self.threshold is not None and self.market.turbulence[self.day] >= self.threshold:
            return FullGateControl.step(self,actions)
        return super().step(actions)


class TrendFullEnv(TrendHalfEnv):
    def step(self,actions):
        if self.threshold is not None and self.market.turbulence[self.day] >= self.threshold:
            return FullGateControl.step(self,actions)
        return super().step(actions)


def check_original_control(market, stream, original):
    state, episode = None, None
    offset = 0
    for metadata in sorted((POST/'runs'/('stream_%02d'%stream)).glob('fold_*/fold.json')):
        meta=json.loads(metadata.read_text())
        days=meta['trade_dates']
        start=market.index(days[0])
        env=FullGateControl(market,start,start+len(days),meta['turbulence_threshold'],
                            previous_state=state,previous_episode=episode)
        env.reset()
        for _ in days:
            prior = env.shares.copy()
            env.step(original['votes'][offset,0])
            np.testing.assert_array_equal(env.shares-prior,original['fills'][offset])
            np.testing.assert_allclose(env.value,original['equity'][offset],rtol=0,atol=.001)
            assert abs(env.cash-original['cash'][offset]) < .001
            offset+=1
        state, episode = env.render(),env.episode_state()
    assert offset == len(original['date'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--trend',action='store_true',help='apply the 200-day buy filter instead of the 20% ceiling')
    group.add_argument('--won-orders',action='store_true',help='allocate equal KRW per unit of the original signal')
    group.add_argument('--full-won',action='store_true',help='same KRW orders with the original full liquidation')
    group.add_argument('--full-trend',action='store_true',help='same SMA200 buy filter with the original full liquidation')
    args=parser.parse_args()
    name='half_sma200' if args.trend else 'half_cap20'
    env_class=TrendHalfEnv if args.trend else CappedHalfEnv
    if args.won_orders:
        name,env_class='half_won_orders',WonHalfEnv
    if args.full_won:
        name,env_class='full_won_orders',WonFullEnv
    if args.full_trend:
        name,env_class='full_sma200',TrendFullEnv
    market = OpenMarket(DEFAULT_PANEL)
    panel_hash = sha(DEFAULT_PANEL)
    destination = OUT/('fixed_'+name)
    destination.mkdir(exist_ok=True)
    pairs = []
    for pair,stream in enumerate(STREAMS,1):
        state,episode = None,None
        parts=[]
        for fold in range(1,22):
            part,state,episode = replay_fold(market,POST/'runs',stream,fold,state,episode,panel_hash,
                                             env_class,won_orders=args.won_orders or args.full_won,
                                             full_gate=args.full_won or args.full_trend)
            parts.append(part)
        ledger = {key:np.concatenate([p[key] for p in parts]) for key in FIELDS}
        ledger['ticker'] = market.tickers
        opening = np.where(ledger['tradable'],ledger['open'],ledger['prev_close'])
        nav_prior = ledger['prior_cash'] + (opening*ledger['prior_shares']).sum(axis=1)
        if args.trend or args.full_trend:
            indices=np.searchsorted(market.dates,ledger['date'])-1
            trailing_mean=np.asarray([market.prices[j-199:j+1].mean(axis=0) for j in indices])
            assert not np.any((ledger['fills']>0) & (ledger['prev_close']<trailing_mean))
        elif not (args.won_orders or args.full_won):
            excess = ledger['shares']*opening - .2*nav_prior[:,None]
            assert np.all(excess[ledger['fills']>0] <= .001)
        ledger_path = destination/('pair_%02d.npz'%pair)
        save_npz(ledger_path,ledger)
        dates = ledger['date']
        _, half = account(OUT/('pair_%02d'%pair)/'fixed_half.npz',dates)
        _, full = account(POST/'results'/('pair_%02d'%pair)/'single.npz',dates)
        if args.full_won or args.full_trend:
            check_original_control(market,stream,full)
        _, capped = account(ledger_path,dates)
        row=dict(pair=pair, full=metrics(full), half=metrics(half))
        row[name]=metrics(capped)
        pairs.append(row)
        print(name,pair,row[name],flush=True)
    summary={}
    for arm in ('full','half',name):
        returns=[p[arm]['return_pct'] for p in pairs]
        summary[arm] = dict(mean_return_pct=np.mean(returns), sample_sd_pp=np.std(returns,ddof=1),
                            mean_mdd_pct=np.mean([p[arm]['mdd_pct'] for p in pairs]),
                            mean_cash_pct=np.mean([p[arm]['mean_cash_pct'] for p in pairs]))
    output=destination/'summary.json'
    output.write_text(json.dumps(dict(summary=summary,pairs=pairs),indent=2))
    print(summary,flush=True)


if __name__=='__main__':
    main()
