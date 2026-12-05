"""Evaluate frozen share- and won-order agents using previous-close observations and opening fills."""
import argparse
import copy
import json
import multiprocessing
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = Path(__file__).resolve().parent
POST = HERE.parents[1]
HALF = POST / "half_risk"
sys.path[:0] = [str(POST), str(HALF), str(HALF / "paper")]
import paper_comparison as paper
from paper_comparison import np
from market_env import OpenMarket, OpenEnv
from cap_overlay import WonFullEnv
from stable_baselines import A2C, DDPG, PPO2

PANEL = POST.parents[1] / "data" / "post2020" / "panel.csv"
OLD = POST.parents[1] / "data" / "eaastudrl" / "kospi30_done_data.csv"
BANK = {"early": Path(os.environ.get("KOSPI_EARLY_BANK", HALF / "paper" / "paired_training" / "runs")),
        "late": Path(os.environ.get("KOSPI_LATE_BANK", HERE.parent / "runs"))}
PERIODS = {"early": (20160104, 20200813, 18), "late": (20200901, 20251230, 21)}
SEEDS = (84217, 156419, 237467, 318721, 409261)
CLASSES = dict(A2C=A2C, DDPG=DDPG, PPO=PPO2)
OUT = HERE / "results"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def initialize():
    global MARKETS, DIGESTS
    import pandas as pd
    import tensorflow as tf
    assert tf.__version__ == "1.15.4" and not tf.test.is_gpu_available()
    tf.logging.set_verbosity(tf.logging.ERROR)
    strict = OpenMarket(PANEL)
    alt = copy.copy(strict)
    alt.opens = strict.opens.copy()
    alt.tradable = strict.tradable.copy()
    frame = pd.read_csv(PANEL, usecols=["datadate","tic","open","high","low","volume"])
    c = frame[frame.tic == 68270].sort_values("datadate")
    np.testing.assert_array_equal(c.datadate, strict.dates)
    proof = read(HERE / "celltrion_tradability.json")
    confirmed = np.asarray(proof["confirmed_dates"], dtype=np.int32)
    assert len(confirmed) == len(np.unique(confirmed)) == 579
    suspect = np.isin(strict.dates, confirmed)
    assert int(suspect.sum()) == len(confirmed)
    assert np.all(((c.volume == 0) & (c.open > 0) & (c.high > c.low)).values[suspect])
    column = strict.tickers.tolist().index(68270)
    alt.tradable[suspect, column] = True
    alt.opens[suspect, column] = c.open.values[suspect]
    MARKETS = {"strict": strict, "sensitivity": alt}
    DIGESTS = {"early": paper.digest(OLD), "late": paper.digest(PANEL)}
    assert DIGESTS["late"] == read(PANEL.with_name("metadata.json"))["panel_sha256"]


def trajectory(env, model, name, noise, pending, ledger=None):
    market = env.market
    obs = env.reset()
    width = 3 if ledger is not None else 2
    for i in range(env.stop - env.start):
        prior = env.day
        day = prior + 1
        assert day == env.start+i
        assert np.array_equal(obs[1:31], market.prices[prior].astype(np.float32))
        act = paper.policy_actions(model, name, [obs] * width, noise[i])[-1]
        old_shares, old_cash = env.shares.copy(), float(env.cash)
        tradable = market.tradable[day]
        risk = market.turbulence[prior] >= env.threshold
        delayed = tradable & pending
        if not risk and delayed.any():
            # A previous risk sale is still outstanding. Fill it ahead of ordinary orders,
            # and do not re-enter that instrument at the same opening.
            env.cash += np.dot(env.shares[delayed], market.opens[day, delayed]) * (1-paper.FEE)
            env.shares[delayed] = 0
            act[delayed] = 0
        if risk:
            pending |= (old_shares > 0) & ~tradable
        obs, _, done, _ = env.step(act)
        assert env.day == day and done == (day == env.stop-1)
        fills = env.shares - old_shares
        assert np.all(fills[~tradable] == 0) and np.all(env.shares >= 0) and env.cash >= -.00002
        assert np.all(env.shares[delayed] == 0)
        pending[delayed] = False
        if risk:
            assert np.all(env.shares[tradable] == 0)
        if ledger is not None:
            gross_cash = np.dot(fills, market.opens[day])
            fees = paper.FEE * np.dot(np.abs(fills), market.opens[day])
            assert abs(old_cash - gross_cash - fees - env.cash) < .0001
            assert abs(env.cash + np.dot(env.shares, market.prices[day]) - env.value) < .0001
            for key, value in (("dates",int(market.dates[day])), ("nav",env.value), ("cash",env.cash),
                               ("shares",env.shares.copy()), ("fills",fills), ("fees",fees), ("tradable",tradable),
                               ("risk",risk), ("delayed",int(delayed.sum())),
                               ("delayed_after_clear",int(delayed.sum()) if not risk else 0)):
                ledger[key].append(value)
    return env.render()


def run_task(task):
    period, scenario, arm, seed = task
    run = SEEDS.index(seed) + 1
    market = MARKETS[scenario]
    start_date, end_date, folds = PERIODS[period]
    expected = market.dates[market.index(start_date):market.index(end_date)+1]
    ledger = {k: [] for k in ("dates","nav","cash","shares","fills","fees","tradable","risk","delayed","delayed_after_clear")}
    if period == "early":
        for key, value in dict(dates=start_date, nav=paper.INITIAL_CASH, cash=paper.INITIAL_CASH,
                               shares=np.zeros(30,int), fills=np.zeros(30,int), fees=0.,
                               tradable=market.tradable[market.index(start_date)],risk=False,
                               delayed=0,delayed_after_clear=0).items():
            ledger[key].append(value)
    history = []
    previous = None
    pending = np.zeros(30, dtype=bool)
    env_class = OpenEnv if arm == "share" else WonFullEnv
    for fold in range(1, folds+1):
        folder = BANK[period] / arm / ("seed_%d" % seed) / ("fold_%02d" % fold)
        r = read(folder / "fold.json")
        assert (r["arm"],r["seed"],r["fold"]) == (arm,seed,fold)
        assert r["panel_sha256"] == DIGESTS[period] and r["state_dim"] == 181
        assert r["train_dates"][0] == 20090102 and r["training_risk_threshold"] is None
        assert r["training_steps"] == dict(A2C=30000,PPO=99968,DDPG=10000)
        assert r["training_seeds"] == {n: seed+fold*10+j for j,n in enumerate(("A2C","PPO","DDPG"))}
        val = r["validation_dates"]
        days = [d for d in r["trade_dates"] if d <= end_date]
        v, t = market.index(val[0]), market.index(days[0])
        stop = t+len(days)
        assert len(val) == 63 and val == market.dates[v:t].tolist() and days == market.dates[t:stop].tolist()
        assert market.dates[v-1] == r["train_dates"][-1] and days[0] == expected[len(ledger["dates"])]
        reference = market.turbulence[market.dates<20151000]
        assert market.dates[market.dates<20151000][-1] <= market.dates[v-1]
        q90 = np.quantile(reference, .90)
        threshold = float(q90 if market.turbulence[v-63:v].mean() > q90 else reference.max())
        assert abs(threshold-r["turbulence_threshold"]) < 1e-9
        models, scores = {}, {}
        try:
            for idx, name in enumerate(paper.NAMES):
                path = folder / (name + ".zip")
                assert paper.digest(path) == r["model_sha256"][name]
                models[name] = CLASSES[name].load(str(path),n_cpu_tf_sess=1)
                valid_env = env_class(market, v, t, threshold)
                trajectory(valid_env, models[name], name, paper.noise_for(run,fold,idx), np.zeros(30,bool))
                scores[name] = paper.sharpe(np.asarray(valid_env.asset_memory))
                assert len(valid_env.asset_memory) == 64
            winner = paper.select(*(scores[n] for n in paper.NAMES))
            env = env_class(market,t,stop,threshold,previous_state=previous)
            assert abs(env.value - (ledger["nav"][-1] if ledger["nav"] else paper.INITIAL_CASH)) < .0001
            previous = trajectory(env,models[winner],winner,paper.noise_for(run,fold,4),pending,ledger)
            history.append(dict(fold=fold,winner=winner,validation_start=val[0],validation_end=val[-1],
                                trade_start=days[0],trade_end=days[-1],threshold=threshold,
                                model_sha256=r["model_sha256"],training_seeds=r["training_seeds"],
                                scores={n: float(scores[n]) if np.isfinite(scores[n]) else None for n in paper.NAMES}))
        finally:
            for model in models.values():
                model.sess.close()
    np.testing.assert_array_equal(ledger["dates"],expected)
    nav = np.r_[paper.INITIAL_CASH, ledger["nav"]]
    assert np.isfinite(nav).all() and nav.min()>0
    output = OUT / (period+"_"+scenario) / arm
    output.mkdir(exist_ok=True,parents=True)
    stem = output / ("seed_%d" % seed)
    temp = stem.with_suffix(".tmp.npz")
    np.savez_compressed(str(temp), **ledger)
    temp.replace(stem.with_suffix(".npz"))
    result = dict(period=period,scenario=scenario,arm=arm,seed=seed,folds=history,
                  metrics=paper.summary_metrics(nav),initial_cash=paper.INITIAL_CASH,
                  trade_risk_days=int(sum(ledger["risk"])),delayed_forced_exits=int(sum(ledger["delayed"])),
                  delayed_after_risk_cleared=int(sum(ledger["delayed_after_clear"])),
                  market_sha256=DIGESTS["late"],daily_sha256=paper.digest(stem.with_suffix(".npz")))
    tmp = stem.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False))
    tmp.replace(stem.with_suffix(".json"))
    print(period,scenario,arm,seed,result["metrics"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=5)
    args = parser.parse_args()
    tasks = [(p,s,a,seed) for p,s in (("early","strict"),("late","strict"),("early","sensitivity"))
             for seed in SEEDS for a in ("share","won")]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize) as pool:
        list(pool.map(run_task,tasks))
