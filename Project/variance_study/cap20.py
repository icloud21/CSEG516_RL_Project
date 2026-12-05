"""Paired fixed-winner evaluation of a 20% per-name purchase ceiling.

Run with the historical SB2 Python. Default affordability is identical to
PaperEnv; --fee-inclusive switches both arms to fee-inclusive affordability.
Risk overrides, ordering, sell signals and block handoffs match PaperEnv.
Every pair uses identical Gaussian innovations, conditional on its own state.
"""
import argparse
import csv
import gc
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor

import replay_order_sampling as order
from run_historical import DATA, digest

import numpy as np
from restore_env import PaperEnv, MarketData, INITIAL_CASH, FEE, N_STOCKS


OUT = order.HERE / "cap20"
HISTORICAL_OUT = order.HERE / "cap20_historical"
N_DRAWS = 16
POLICIES = ("unlimited", "cap20")


class BuyingLimitEnv(PaperEnv):
    def __init__(self, *args, limit=None, fee_inclusive=True, **kwargs):
        self.limit = limit
        self.fee_inclusive = fee_inclusive
        self.hit_orders = self.hit_days = self.rejected_shares = 0
        super().__init__(*args, **kwargs)

    def _trade(self, actions, prices):
        # Fixed intraday denominator; overnight moves may raise an existing
        # position above the limit without causing a forced sell.
        equity_before = self.cash + sum(prices * self.shares)
        signals = (actions * 10).astype(np.int64)
        liquidate = self.threshold is not None and self.turbulence >= self.threshold
        if liquidate:
            signals = np.full(N_STOCKS, -10, dtype=np.int64)
        idx = np.argsort(signals)
        for j in idx[:np.count_nonzero(signals < 0)]:
            if self.shares[j] > 0:
                n = self.shares[j] if liquidate else min(-signals[j], self.shares[j])
                self.cash += prices[j] * n * (1 - FEE)
                self.shares[j] -= n
        hits_today = 0
        for j in idx[::-1][:np.count_nonzero(signals > 3)]:
            if self.fee_inclusive:
                affordable = max(0, int(self.cash // (prices[j] * (1 + FEE))))
            else:
                # The paper code floors before charging the fee and preserves
                # its occasional overdraft. This keeps the control exact.
                affordable = self.cash // prices[j]
            intended = min(affordable, signals[j])
            n = intended
            if self.limit is not None and n > 0:
                max_holding = int(np.floor(self.limit * equity_before / prices[j]))
                n = min(n, max(0, max_holding - int(self.shares[j])))
                if n < intended:
                    hits_today += 1
                    self.rejected_shares += int(intended - n)
            self.cash -= prices[j] * n * (1 + FEE)
            self.shares[j] += n
            if self.limit is not None and n > 0:
                assert prices[j] * self.shares[j] <= self.limit * equity_before + 1e-5
            if self.fee_inclusive:
                assert self.cash > -1e-5
        self.hit_orders += hits_today
        self.hit_days += int(hits_today > 0)


def evaluate_bank(task):
    run, fee_inclusive, output = task
    order.clear_tf_logging()
    from stable_baselines import A2C, PPO2, DDPG
    algos = {"A2C": A2C, "PPO": PPO2, "DDPG": DDPG}
    data = MarketData(DATA)
    histories = [[], []]
    previous = [[None] * N_DRAWS for _ in POLICIES]
    hits = np.zeros((N_DRAWS, 3), dtype=np.int64)
    all_dates = []
    for fold in range(1, 19):
        src = order.PAPER / "results" / "run_{:02d}".format(run) / "fold_{:02d}".format(fold)
        rec = json.loads((src / "fold.json").read_text(encoding="utf-8"))
        weights = src / "selected.zip"
        assert digest(weights) == rec["selected_sha256"]
        days = rec["trade_dates"]
        all_dates.extend(days)
        settings = data, data.index(days[0]), data.index(days[-1]) + 1, rec["turbulence_threshold"]
        envs = [[BuyingLimitEnv(*settings, previous_state=z, limit=limit, fee_inclusive=fee_inclusive) for z in prior]
                for limit, prior in zip((None, .20), previous)]
        obs = [[e.reset() for e in branch] for branch in envs]
        if fold > 1:
            for branch, history in zip(envs, histories):
                np.testing.assert_array_equal([e.asset_memory[0] for e in branch], history[-1][-1])
        name = rec["winner"]
        model = algos[name].load(str(weights), n_cpu_tf_sess=1)
        try:
            if name != "DDPG":
                obs_ph, mean, draws = order.sample_ops(model, run, fold)
                dist = model.step.__self__.proba_distribution
                # Each draw is mean + std * eps. Fetch the same eps used by
                # TensorFlow's native expression and apply it to the cap arm.
                noise = [d.op.inputs[1].op.inputs[1] for d in draws[:N_DRAWS]]
            for day in range(63):
                for i in range(N_DRAWS):
                    if name == "DDPG":
                        actions = [model.predict(branch[i], deterministic=True)[0] for branch in obs]
                    else:
                        action, mu, scale, eps = model.sess.run(
                            (draws[i], mean, dist.std, noise[i]), {obs_ph: obs[0][i][None, :]})
                        np.testing.assert_array_equal(action, mu + scale * eps)
                        mu2, scale2 = model.sess.run((mean, dist.std), {obs_ph: obs[1][i][None, :]})
                        actions = [np.clip(raw[0], -1, 1) for raw in (action, mu2 + scale2 * eps)]
                    for b, a in enumerate(actions):
                        obs[b][i], _, done, _ = envs[b][i].step(a)
                        assert done == (day == 62)
            for b, branch in enumerate(envs):
                histories[b].append(np.array([e.asset_memory for e in branch]).T)
                previous[b] = [e.render() for e in branch]
                for i, e in enumerate(branch):
                    assert e.asset_memory[-1] == e.value
                    if b:
                        hits[i] += [e.hit_orders, e.hit_days, e.rejected_shares]
        finally:
            model.sess.close()
        del model
        gc.collect()
    path = np.array([np.concatenate(h) for h in histories])
    assert path.shape == (2, 1134, N_DRAWS) and np.all(path[:, 0] == INITIAL_CASH)
    np.savez_compressed(str(output / "run_{:02d}.npz".format(run)), dates=all_dates,
                        unlimited=path[0], cap20=path[1], cap_hit_counts=hits)
    print("completed bank {}".format(run), flush=True)


def summarize(output, fee_inclusive):
    rows = []
    by_arm = {}
    reference_error = []
    baseline_return_changes = []
    for b, arm in enumerate(POLICIES):
        returns, risk = [], []
        for bank in range(1, 6):
            with np.load(str(output / "run_{:02d}.npz".format(bank))) as z:
                nav = z[arm]
                gains = 100 * (nav[-1] / INITIAL_CASH - 1)
                drawdowns = 100 * (nav / np.maximum.accumulate(nav, axis=0) - 1).min(axis=0)
                hits = z["cap_hit_counts"] if b else np.zeros((N_DRAWS, 3), dtype=int)
                rows.extend((arm, bank, i+1, gains[i], drawdowns[i]) + tuple(hits[i]) for i in range(N_DRAWS))
                returns.append(gains)
                risk.append(drawdowns)
                if not b:
                    ref_path = order.OUTPUT / "run_{:02d}_daily.csv".format(bank)
                    reference = np.loadtxt(str(ref_path), delimiter=",", skiprows=1,
                                           usecols=tuple(range(2, 2 + N_DRAWS)))
                    assert nav.shape == reference.shape
                    reference_error.append(float(np.max(np.abs(nav-reference))))
                    baseline_return_changes.extend((100*(nav[-1]-reference[-1])/INITIAL_CASH).tolist())
                    if not fee_inclusive:
                        np.testing.assert_array_equal(nav, reference)
        returns = np.array(returns)
        within = returns.var(axis=1, ddof=1).mean()
        across = returns.mean(axis=1).var(ddof=1)
        by_arm[arm] = dict(mean_return_pct=returns.mean(), bank_means_pct=returns.mean(axis=1).tolist(),
                           sd_of_five_bank_means_pp=np.sqrt(across), within_bank_rms_sd_pp=np.sqrt(within),
                           single_execution_sd_estimate_pp=np.sqrt(across + (1-1/N_DRAWS)*within),
                           mean_mdd_pct=np.mean(risk))
    with (output / "paths.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("rule","bank","draw","return_pct","max_drawdown_pct","cap_limited_orders","cap_active_days",
                    "shares_prevented"))
        w.writerows(rows)
    hits = np.array([row[5:] for row in rows if row[0] == "cap20"])
    report = dict(draws_per_bank=N_DRAWS, policies=by_arm, fee=FEE, cap_fraction=.20,
                  mean_cap_limited_orders=hits[:,0].mean(), mean_cap_active_days=hits[:,1].mean(),
                  mean_shares_prevented=hits[:,2].mean(), min_cap_limited_orders=int(hits[:,0].min()),
                  fee_inclusive_affordability=fee_inclusive,
                  max_uncapped_nav_difference_from_paper_krw=max(reference_error),
                  mean_uncapped_terminal_return_difference_from_paper_pp=np.mean(baseline_return_changes))
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fee-inclusive", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    output = OUT if args.fee_inclusive else HISTORICAL_OUT
    output.mkdir(exist_ok=True)
    if args.summarize_only:
        summarize(output, args.fee_inclusive)
        sys.exit(0)
    with ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(evaluate_bank, [(j, args.fee_inclusive, output) for j in range(1, 6)]))
    summarize(output, args.fee_inclusive)
