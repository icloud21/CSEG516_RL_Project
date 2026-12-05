"""Reconcile the earlier two deterministic replay banks against realized positions."""
import argparse
import csv
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / 'paper_reproduction'
sys.path[:0] = [str(PAPER), str(PAPER / 'recheck')]
from restore_env import FEE, INITIAL_CASH, PaperEnv
from run_historical import digest, split_dates
from verify_feature_inputs import market_from_published_panel
from stable_baselines import A2C, DDPG, PPO2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('cohort', choices=['author_results', 'author_results_tf154_cpu_repeat'])
    args = p.parse_args()
    bank = PAPER / 'recheck' / args.cohort
    archived = PAPER / 'recheck' / 'order_consensus' / args.cohort / 'consensus_daily.csv'
    with archived.open() as f:
        expected = list(csv.DictReader(f))
    m = market_from_published_panel()
    members = range(1, 6)
    groups = [(i,) for i in members] + list(itertools.combinations(members, 3))
    results = {}
    previous = {g: None for g in groups}
    for group in groups:
        results[group] = dict(gross=np.zeros(30), fees=np.zeros(30), position_days=np.zeros(30),
                              daily_cash=0., fills=0, changed_vs_member1=0, order_slots=0,
                              common_cash_signals=0, trade_days=0)
    offset = 0
    classes = dict(A2C=A2C, PPO=PPO2, DDPG=DDPG)
    for fi, (_, _, start, stop, _) in enumerate(split_dates(m), 1):
        models = {}
        try:
            for member in members:
                folder = bank / ('run_%02d' % member) / ('fold_%02d' % fi)
                info = json.loads((folder / 'fold.json').read_text())
                assert info['trade_dates'] == m.dates[start:stop].tolist()
                if member == 1:
                    threshold = info['turbulence_threshold']
                assert threshold == info['turbulence_threshold'] and digest(folder / 'selected.zip') == info['selected_sha256']
                models[member] = classes[info['winner']].load(str(folder / 'selected.zip'), n_cpu_tf_sess=1)
            for g in groups:
                key = '-'.join(str(k) for k in g)
                prior = previous[g]
                env = PaperEnv(m, start, stop, threshold, prior)
                obs = env.reset()
                rec = results[g]
                if prior is not None:
                    rec['gross'] += env.shares * (m.prices[start] - np.asarray(prior[1:31]))
                for j in range(start, stop-1):
                    votes = np.stack([models[k].predict(obs, deterministic=True)[0] for k in g])
                    action = votes[0] if len(g) == 1 else np.median(votes, axis=0)
                    signals = (10 * action).astype(int)
                    first = (10 * votes[0]).astype(int)
                    for signal in (signals, first):
                        signal[(signal >= 0) & (signal <= 3)] = 0
                    forced_sale = env.turbulence >= threshold
                    if not forced_sale:
                        rec['changed_vs_member1'] += int(np.count_nonzero(signals != first))
                        rec['common_cash_signals'] += int(np.count_nonzero((first != 0) & (signals == 0)))
                        rec['order_slots'] += 30
                    old = env.shares.copy()
                    obs, _, _, _ = env.step(action)
                    trade = env.shares - old
                    rec['gross'] += env.shares * (m.prices[j+1] - m.prices[j])
                    # The archived engine floors cash by the price before fees. A
                    # negative cash remainder can create a signed negative buy;
                    # preserve its actual cash entry to reconcile the old NAV.
                    sell = np.ones(30, dtype=bool) if forced_sale else (signals < 0)
                    rec['fees'] += FEE * np.where(sell, -trade, trade) * m.prices[j]
                    rec['fills'] += int(np.count_nonzero(trade))
                    rec['position_days'] += env.shares * m.prices[j+1] / env.value
                    rec['daily_cash'] += env.cash / env.value
                    rec['trade_days'] += 1
                previous[g] = env.render()
                np.testing.assert_allclose(env.asset_memory, [float(e[key]) for e in expected[offset:offset+stop-start]], rtol=0, atol=.01)
                residual = sum(rec['gross']-rec['fees']) - (env.value-INITIAL_CASH)
                assert abs(residual) < .01, (fi, key, residual)
        finally:
            for model in models.values():
                model.sess.close()
        offset += stop - start
        print('Archived fold {} reconciled'.format(fi), flush=True)
    out = HERE / 'results'
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for g in groups:
        r = results[g]
        for key in ('gross', 'fees', 'position_days'):
            r[key] = r[key].tolist()
        records.append(dict(group=g, **r))
    (out / ('old_' + args.cohort + '.json')).write_text(json.dumps(dict(tickers=m.tickers.tolist(), records=records)))


if __name__ == '__main__':
    main()
