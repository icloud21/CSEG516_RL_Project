"""Regression checks for the opening purchase ceiling and unchanged risk episode."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cap_overlay import WonHalfEnv
from environment import CappedWonHalfEnv


def market(days):
    closes = np.full((days,30),100.)
    return SimpleNamespace(
        dates=np.arange(days), prices=closes, opens=closes.copy(),
        tradable=np.ones_like(closes,dtype=bool), turbulence=np.zeros(days),
        observations=np.zeros((days,181),dtype=np.float32), indicators=np.zeros((days,120)))


def state(cash, shares):
    previous = np.zeros(181)
    previous[0] = cash
    previous[31:61] = shares
    return previous


def main():
    # A long tape where the limit never binds must keep the original
    # float cash, reward, holdings, and terminal history exactly unchanged.
    rng = np.random.RandomState(23)
    m = market(65)
    m.prices[:] = rng.uniform(50,150,size=m.prices.shape)
    m.opens[:] = rng.uniform(50,150,size=m.opens.shape)
    controls = [cls(m,1,65,1.) for cls in (WonHalfEnv,CappedWonHalfEnv)]
    for vote in rng.uniform(-1,1,size=(64,30)):
        first, second = [env.step(vote) for env in controls]
        np.testing.assert_array_equal(first[0],second[0])
        assert first[1:] == second[1:]
        assert controls[0].cash == controls[1].cash
        np.testing.assert_array_equal(controls[0].shares,controls[1].shares)

    # Capital 10,005 gives 20 shares per name at the 100-won open. Even
    # an untradeable 65-share holding must count toward this opening NAV.
    m = market(5)
    m.opens[1:3,3] = 0.
    m.tradable[1:3,3] = False
    m.turbulence[1:3] = 1.
    owned = np.zeros(30,dtype=np.int64)
    owned[[0,3]] = [20,65]
    vote = np.zeros(30)
    vote[:3] = [1.,.9,.8]
    position = state(1505.,owned)
    env = CappedWonHalfEnv(m,1,3,1.,position)
    env.step(vote)
    np.testing.assert_array_equal(env.shares[:4],[20,9,6,65])
    np.testing.assert_array_equal(env.last_uncapped_buys[:4],[10,5,0,0])
    np.testing.assert_array_equal(env.last_buy_reduction[:4],[10,0,0,0])
    np.testing.assert_allclose(env.cash,3.5)
    np.testing.assert_allclose(env.value,10003.5)
    assert env.reward == (env.value-10005)*1e-4
    _,_,done,info = env.step(vote)
    assert done and info['equity_history'][-1] == env.value
    np.testing.assert_array_equal(env.shares[:4],[10,5,3,65])
    np.testing.assert_array_equal(env.pending[:4],[0,0,0,32])
    nxt = CappedWonHalfEnv(m,3,5,1.,env.render(),previous_episode=env.episode_state())
    nxt.step(vote)
    assert not nxt.first_alert
    np.testing.assert_array_equal(nxt.shares[:4],[10,5,3,33])
    assert not nxt.pending.any()
    nxt.step(np.zeros(30))
    assert not nxt.liquidate
    np.testing.assert_array_equal(nxt.shares[:4],[10,5,3,33])

    # If the price gaps up, even a position below 20% at yesterday's
    # close can already exceed the limit at this opening. Do not liquidate it.
    m = market(2)
    m.opens[1,0] = 200.
    m.prices[1,0] = 200.
    position = state(8100.,np.r_[19,np.zeros(29)])
    env = CappedWonHalfEnv(m,1,2,2.,position)
    env.step(np.r_[1.,np.zeros(29)])
    assert env.shares[0] == 19 and env.cash == 8100.
    assert env.asset_memory == [10000.,11900.]
    assert env.last_buy_reduction[0] == 10

    # A normal sell funds two buy orders. One has room for only two
    # shares, and the remainder of the released cash goes to the next signal.
    m = market(2)
    owned = np.zeros(30)
    owned[[0,2,3]] = [18,10,72]
    env = CappedWonHalfEnv(m,1,2,2.,state(2.,owned))
    vote = np.zeros(30)
    vote[:3] = [1.,.9,-1.]
    env.step(vote)
    np.testing.assert_array_equal(env.shares[:4],[20,8,0,72])
    np.testing.assert_allclose(env.cash,0.,atol=1e-10)
    print("Passed uncapped parity, affordability, halted-price valuation, opening gap, and cross-fold risk checks.")


if __name__ == '__main__':
    main()
