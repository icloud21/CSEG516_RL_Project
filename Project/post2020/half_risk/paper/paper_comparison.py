"""Compare full and one-time 50% risk sales on the original KOSPI trading calendar."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor

for var in ("RCALL_NUM_CPU", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
PAPER = PROJECT / "paper_reproduction"
RECHECK = PAPER / "recheck"
sys.path[:0] = [str(RECHECK), str(PAPER)]
from compare_baselines import candidate_files
from restore_env import FEE, INITIAL_CASH, PaperEnv
from run_historical import digest
from selection_diagnosis import select
from verify_results import sharpe
from verify_feature_inputs import market_from_published_panel


class HalfEnv(PaperEnv):
    """Block new trades until risk clears. Half-sale quantity rounds down."""
    def reset(self):
        self.risk_episode = False
        return super().reset()

    def _trade(self, actions, prices):
        if self.threshold is None or self.turbulence < self.threshold:
            self.risk_episode = False
            return super()._trade(actions, prices)
        if not self.risk_episode:
            sell = np.floor(np.maximum(self.shares, 0) / 2)
            self.cash += (1-FEE)*np.dot(sell, prices)
            self.shares -= sell
        self.risk_episode = True


NAMES = ("PPO", "A2C", "DDPG")
RESULT_FOLDERS = {"half": "results", "half_cap": "results_cap",
                  "half_trend": "results_trend", "full_trend": "results_full_trend", "half_notional": "results_notional",
                  "full_notional": "results_full_notional"}
PRIMARY_BANK = "author_results_tf154_cpu_repeat"
SECONDARY_BANK = "author_results"


def output_folder(candidate, bank_name):
    base = HERE if bank_name == PRIMARY_BANK else HERE/bank_name
    return base/RESULT_FOLDERS[candidate]


def prior_200day_uptrend(prices):
    """For date t use only the 200 close observations ending at t-1."""
    allowed = np.zeros(prices.shape, dtype=bool)
    if len(prices) <= 200:
        return allowed
    history = np.vstack([np.zeros(prices.shape[1]), np.cumsum(prices, axis=0, dtype=np.float64)])
    allowed[200:] = prices[199:-1] >= (history[200:-1] - history[:-201]) / 200
    for day in (200, max(200, len(prices)//2), len(prices)-1):
        np.testing.assert_array_equal(allowed[day], prices[day-1] >= prices[day-200:day].mean(axis=0))
    return allowed


class TrendPurchaseEnv(PaperEnv):
    """Use the original ordering even when a higher-priority buy is ineligible."""
    def _trade(self, actions, prices):
        signals = (np.asarray(actions) * 10).astype(np.int64)
        order = np.argsort(signals)
        for k in order[:np.count_nonzero(signals < 0)]:
            if self.shares[k] > 0:
                count = min(-signals[k], self.shares[k])
                self.cash += prices[k] * count * (1-FEE)
                self.shares[k] -= count
        allowed = self.market.prior_trend[self.day]
        for k in order[::-1][:np.count_nonzero(signals > 3)]:
            if allowed[k]:
                count = min(self.cash // prices[k], signals[k])
                self.cash -= prices[k] * count * (1+FEE)
                self.shares[k] += count


class HalfTrendEnv(HalfEnv, TrendPurchaseEnv):
    """The predeclared half-sale rule takes precedence over the buy filter."""


class FullTrendEnv(TrendPurchaseEnv):
    def _trade(self, actions, prices):
        if self.threshold is not None and self.turbulence >= self.threshold:
            return PaperEnv._trade(self, actions, prices)
        return super()._trade(actions, prices)


class WonOrderEnv(PaperEnv):
    """Scale normal buy and sell quantities by relative nominal share prices."""
    def _trade(self, actions, prices):
        if self.day == 0:
            raise ValueError("The won order rule requires one prior trading day")
        prior = self.market.prices[self.day - 1]
        signals = (np.asarray(actions) * 10).astype(np.int64)
        quantities = np.floor(np.abs(signals) * prior.mean() / prior).astype(np.int64)
        order = np.argsort(signals)
        for k in order[:np.count_nonzero(signals < 0)]:
            if self.shares[k] > 0:
                count = min(quantities[k], self.shares[k])
                self.cash += prices[k] * count * (1-FEE)
                self.shares[k] -= count
        for k in order[::-1][:np.count_nonzero(signals > 3)]:
            if quantities[k] == 0:
                continue
            count = min(self.cash // prices[k], quantities[k])
            self.cash -= prices[k] * count * (1+FEE)
            self.shares[k] += count


class HalfWonOrderEnv(HalfEnv, WonOrderEnv):
    """Replace ordinary order sizing; keep the share-based half risk sale."""


class FullWonOrderEnv(WonOrderEnv):
    def _trade(self, actions, prices):
        if self.threshold is not None and self.turbulence >= self.threshold:
            return PaperEnv._trade(self, actions, prices)
        return super()._trade(actions, prices)


def policy_actions(model, algorithm, observations, noise):
    obs = np.asarray(observations)
    if algorithm == "DDPG":
        return model.predict(obs, deterministic=True)[0]
    policy = model.step.__self__
    distribution = policy.proba_distribution
    mean, std = model.sess.run([distribution.mean, distribution.std], {policy.obs_ph: obs})
    return np.clip(mean + std*noise, -1, 1)


def noise_for(run, fold, phase):
    return np.random.RandomState(530000 + run*1000 + fold*10 + phase).standard_normal((63,30)).astype(np.float32)


def risk_days(market, dates, threshold):
    # Episode construction in legacy PaperEnv resets turbulence at each fold
    # and has no trading step on its last row. Both arms keep that behavior.
    start = market.index(dates[0])
    stop = market.index(dates[-1]) + 1
    risk = np.zeros(stop - start, dtype=bool)
    risk[1:-1] = market.turbulence[start+1:stop-1] >= threshold
    return risk


def validation(model, name, settings, noise, alternative_env):
    envs = [cls(*settings) for cls in (PaperEnv, alternative_env)]
    obs = [env.reset() for env in envs]
    for day in range(len(noise)-1):
        actions = policy_actions(model, name, obs, noise[day])
        obs = [env.step(action)[0] for env, action in zip(envs, actions)]
    return [sharpe(np.asarray(env.asset_memory)) for env in envs]


def execute(models, selections, settings, noise, previous, alternative_env):
    market, start, stop, threshold = settings
    environments = (PaperEnv, alternative_env, alternative_env)
    envs = [cls(*settings, previous_state=s) for cls, s in zip(environments,previous)]
    obs = [env.reset() for env in envs]
    nav = np.zeros((3,stop-start))
    gross = np.zeros((3,stop-start,30))
    fees = np.zeros((3,stop-start))
    positions = np.zeros((3,stop-start,30))
    for i,env in enumerate(envs):
        nav[i,0] = env.asset_memory[0]
        positions[i,0] = env.shares
    for j, day in enumerate(range(start,stop-1)):
        for name in set(selections):
            indices = [i for i,winner in enumerate(selections) if winner == name]
            # TF 1.x uses distinct matrix kernels for one and several rows.
            # Keep the batch width fixed for a bit-for-bit identical control
            # when a variant selects a different candidate for this fold.
            actions = policy_actions(models[name], name, obs, noise[j])
            for i in indices:
                action = actions[i]
                env = envs[i]
                old_mark = previous[i][1:31] if j==0 and previous[i] is not None else market.prices[day]
                old_shares, old_cash = env.shares.copy(), env.cash
                obs[i], _, done, _ = env.step(action)
                assert not done
                price = market.prices[day]
                gross[i,j+1] = old_shares*(price-old_mark) + env.shares*(market.prices[day+1]-price)
                fees[i,j+1] = old_cash-env.cash-np.dot(env.shares-old_shares,price)
                nav[i,j+1] = env.value
                positions[i,j+1] = env.shares
                assert abs(nav[i,j+1]-nav[i,j]-gross[i,j+1].sum()+fees[i,j+1]) < .00001
    return [e.render() for e in envs], nav, gross, fees, positions


def summary_metrics(nav):
    return dict(return_pct=100*(nav[-1]/INITIAL_CASH-1),
                mdd_pct=100*(nav/np.maximum.accumulate(nav)-1).min())


def run_one(task):
    run, candidate, bank_name = task
    import tensorflow as tf
    from stable_baselines import A2C, DDPG, PPO2
    assert tf.__version__ == "1.15.4"
    tf.logging.set_verbosity(tf.logging.ERROR)
    classes = dict(A2C=A2C,DDPG=DDPG,PPO=PPO2)
    alternatives = {}
    if candidate == "half_cap":
        sys.path.insert(0, str(PROJECT / "variance_study"))
        from cap20 import BuyingLimitEnv
        class HalfCapEnv(HalfEnv, BuyingLimitEnv):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, limit=.20, fee_inclusive=False, **kwargs)
        alternatives[candidate] = HalfCapEnv
    elif candidate == "half_trend":
        alternatives[candidate] = HalfTrendEnv
    elif candidate == "full_trend":
        alternatives[candidate] = FullTrendEnv
    elif candidate == "half_notional":
        alternatives.update(half_notional=HalfWonOrderEnv, full_notional=FullWonOrderEnv)
    elif candidate == "full_notional":
        alternatives[candidate] = FullWonOrderEnv
    else:
        alternatives[candidate] = HalfEnv
    bank = RECHECK / bank_name / ("run_%02d"%run)
    market = market_from_published_panel()
    if candidate in ("half_trend","full_trend"):
        market.prior_trend = prior_200day_uptrend(market.prices)
    previous = {key:[None]*3 for key in alternatives}
    reference_state = None
    outputs = {key:[] for key in alternatives}
    receipts = {key:[] for key in alternatives}
    for fold in range(1,19):
        path = bank/("fold_%02d"%fold)
        record = json.loads((path/"fold.json").read_text())
        files = candidate_files(bank,record)
        val_days, trade_days = record["validation_dates"],record["trade_dates"]
        cutoff = record["turbulence_threshold"]
        def bounds(days):
            start = market.index(days[0])
            stop = market.index(days[-1])+1
            np.testing.assert_array_equal(days,market.dates[start:stop])
            return market,start,stop,cutoff
        valid,trade = bounds(val_days),bounds(trade_days)
        assert len(val_days)==len(trade_days)==63 and val_days[-1]<trade_days[0]
        with np.load(str(path/"path.npz")) as f:
            recorded_actions = f["trade_actions"].copy()
        assert digest(path/"path.npz")==record["path_sha256"]
        reference = PaperEnv(*trade,previous_state=reference_state)
        for action in recorded_actions:
            reference.step(action)
        np.testing.assert_array_equal(reference.asset_memory,record["nav"])
        reference_state=reference.render()
        np.testing.assert_array_equal(reference_state,record["last_state"])
        models={}
        try:
            for name in NAMES:
                models[name] = classes[name].load(str(files[name]),n_cpu_tf_sess=1)
            for key, alternative_env in alternatives.items():
                scores = {name:validation(models[name],name,valid,noise_for(run,fold,n),alternative_env)
                          for n,name in enumerate(NAMES)}
                full,change = [select(*(scores[n][i] for n in NAMES)) for i in range(2)]
                choices = (full,full,change)
                previous[key],nav,gross,fees,positions = execute(models,choices,trade,noise_for(run,fold,4),
                                                                 previous[key],alternative_env)
                outputs[key].append((trade_days,nav,gross,fees,positions,risk_days(market,trade_days,cutoff)))
                receipts[key].append(dict(fold=fold,archive=record["winner"],full=full,half=change,
                                          validation_risk_days=int(risk_days(market,val_days,cutoff).sum()),
                                          scores={k:[float(x) if np.isfinite(x) else None for x in v]
                                                  for k,v in scores.items()}))
        finally:
            for model in models.values():
                model.sess.close()
    return {key:save_run(run,key,market,outputs[key],receipts[key],bank_name) for key in alternatives}


def save_run(run,candidate,market,outputs,receipts,bank_name):
    arms = ("full",candidate+"_fixed_full_winner",candidate)
    dates = np.concatenate([b[0] for b in outputs])
    nav,gross,fees,positions = [np.concatenate([b[i] for b in outputs],axis=1) for i in range(1,5)]
    flags = np.concatenate([b[5] for b in outputs])
    np.testing.assert_allclose(nav[:,-1]-INITIAL_CASH,(gross.sum(axis=2)-fees).sum(axis=1),atol=.01,rtol=0)
    output = output_folder(candidate,bank_name)
    output.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(str(output/("paper_run_%02d.npz"%run)),dates=dates,tickers=market.tickers,nav=nav,
                        gross_pnl=gross,fees=fees,posttrade_positions=positions,risk=flags)
    metrics = {arm:summary_metrics(nav[i]) for i,arm in enumerate(arms)}
    print(run, metrics, flush=True)
    return dict(run=run,folds=receipts,metrics=metrics,risk_days=int(flags.sum()),
                episodes=int(np.count_nonzero(flags & ~np.r_[False,flags[:-1]])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--candidate",choices=sorted(RESULT_FOLDERS),default="half")
    parser.add_argument("--bank", choices=(PRIMARY_BANK,SECONDARY_BANK), default=PRIMARY_BANK)
    args=parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        by_bank=list(pool.map(run_one,[(i,args.candidate,args.bank) for i in range(1,6)]))
    for key in by_bank[0]:
        summarize(key,[bank[key] for bank in by_bank],args.bank)


def summarize(candidate,runs,bank_name):
    summary={}
    arms = list(runs[0]["metrics"])
    for arm in arms:
        returns=[r["metrics"][arm]["return_pct"] for r in runs]
        summary[arm]=dict(mean_return_pct=np.mean(returns),sample_sd_pp=np.std(returns,ddof=1),
                          mean_mdd_pct=np.mean([r["metrics"][arm]["mdd_pct"] for r in runs]))
    with (PROJECT/"diagnostics"/"author_kospi_ensemble_nav.csv").open() as f:
        rows=list(csv.DictReader(f))
    author=[summary_metrics(np.array([float(r["run_%d_krw"%i]) for r in rows])) for i in range(1,6)]
    summary["author_archives"] = dict(mean_return_pct=np.mean([a["return_pct"] for a in author]),
                                      mean_mdd_pct=np.mean([a["mdd_pct"] for a in author]),
                                      sample_sd_pp=np.std([a["return_pct"] for a in author],ddof=1))
    result=dict(arms=arms,bank=bank_name,model_training_seeds=None,
                common_noise_seed_formula="530000 + run*1000 + fold*10 + phase; validation PPO/A2C/DDPG: 0/1/2; trade: 4",
                original_paper_mean_pct=84.725,original_caption_dates=[20160104,20200813],
                notebook_execution_dates=[20160105,20200814],archived_reproduction_nav_marks_verified=5670,
                summary=summary,runs=runs)
    output = output_folder(candidate,bank_name)
    (output/"paper.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
