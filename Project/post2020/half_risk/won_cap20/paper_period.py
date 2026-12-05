"""Repeat the purchase-cap comparison on the original paper's five matched accounts."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'paper'))
import paper_comparison as paper
from paper_comparison import np

OUT = HERE / 'paper_results'
ARMS = ('baseline', 'won_half', 'cap_fixed', 'cap_selected')


class PaperCappedWonHalf(paper.HalfWonOrderEnv):
    """Use the paper's close as fill price and retain its original cash convention."""
    def _trade(self, actions, prices):
        if self.threshold is not None and self.turbulence >= self.threshold:
            return super()._trade(actions, prices)
        self.risk_episode = False
        open_budget = self.cash + np.dot(prices, self.shares)
        limit = np.floor(.20 * open_budget / prices)
        prior = self.market.prices[self.day - 1]
        signals = (np.asarray(actions) * 10).astype(np.int64)
        sizes = np.floor(np.abs(signals) * prior.mean() / prior).astype(np.int64)
        priority = np.argsort(signals)
        for k in priority[:np.count_nonzero(signals < 0)]:
            if self.shares[k] > 0:
                count = min(sizes[k], self.shares[k])
                self.cash += prices[k] * count * (1 - paper.FEE)
                self.shares[k] -= count
        for k in priority[::-1][:np.count_nonzero(signals > 3)]:
            if sizes[k] == 0:
                continue
            count = min(self.cash // prices[k], sizes[k])
            if count > 0:
                count = min(count, max(0, limit[k] - self.shares[k]))
            self.cash -= prices[k] * count * (1 + paper.FEE)
            self.shares[k] += count
            if count > 0:
                assert self.shares[k] * prices[k] <= .20 * open_budget + 1e-5


def run_pair(run):
    import tensorflow as tf
    from stable_baselines import A2C, DDPG, PPO2
    assert tf.__version__ == '1.15.4'
    tf.logging.set_verbosity(tf.logging.ERROR)
    algos = dict(A2C=A2C, DDPG=DDPG, PPO=PPO2)
    market = paper.market_from_published_panel()
    bank = paper.RECHECK / paper.PRIMARY_BANK / ('run_%02d' % run)
    reference = paper.output_folder('half_notional', paper.PRIMARY_BANK)
    old = json.loads((reference/'paper.json').read_text())['runs'][run - 1]
    previous = {key: [None]*3 for key in ('uncapped', 'capped')}
    records, blocks, dates = [], [], []
    for fold, old_fold in enumerate(old['folds'], 1):
        rec = json.loads((bank/('fold_%02d'%fold)/'fold.json').read_text())
        files = paper.candidate_files(bank, rec)
        def settings(days):
            start, stop = market.index(days[0]), market.index(days[-1]) + 1
            np.testing.assert_array_equal(days, market.dates[start:stop])
            return market, start, stop, rec['turbulence_threshold']
        valid, trade = settings(rec['validation_dates']), settings(rec['trade_dates'])
        assert valid[2] <= trade[1] and len(rec['validation_dates']) == 63
        models = {}
        try:
            scores = {}
            for i, name in enumerate(paper.NAMES):
                model = algos[name].load(str(files[name]), n_cpu_tf_sess=1)
                models[name] = model
                noise = paper.noise_for(run, fold, i)
                full, won = paper.validation(model, name, valid, noise, paper.HalfWonOrderEnv)
                check, capped = paper.validation(model, name, valid, noise, PaperCappedWonHalf)
                np.testing.assert_equal(check, full)
                scores[name] = [full, won, capped]
                values = [v if v is not None else float('nan') for v in old_fold['scores'][name]]
                np.testing.assert_equal(values, scores[name][:2])
            full, won, cap = [paper.select(*(scores[n][i] for n in paper.NAMES)) for i in range(3)]
            assert (full, won) == (old_fold['full'], old_fold['half'])
            noise = paper.noise_for(run, fold, 4)
            previous['uncapped'], uncapped, _, _, _ = paper.execute(
                models, (full, full, won), trade, noise, previous['uncapped'], paper.HalfWonOrderEnv)
            previous['capped'], capped, _, _, _ = paper.execute(
                models, (full, won, cap), trade, noise, previous['capped'], PaperCappedWonHalf)
            np.testing.assert_array_equal(uncapped[0], capped[0])
            blocks.append(np.stack([uncapped[0], uncapped[2], capped[1], capped[2]]))
            dates.extend(rec['trade_dates'])
            records.append(dict(fold=fold, winners=[full, won, cap],
                scores={k:[v if np.isfinite(v) else None for v in s] for k,s in scores.items()}))
        finally:
            for model in models.values():
                model.sess.close()
    nav = np.concatenate(blocks, axis=1)
    assert nav.shape == (4,1134)
    with np.load(str(reference/('paper_run_%02d.npz'%run))) as saved:
        np.testing.assert_array_equal(dates, saved['dates'])
        np.testing.assert_array_equal(nav[[0,1]], saved['nav'][[0,2]])
    receipt = dict(pair=run, folds=records,
                   metrics={name:paper.summary_metrics(row) for name,row in zip(ARMS,nav)})
    np.savez_compressed(str(OUT/('pair_%02d.npz'%run)), date=dates, nav=nav, arms=ARMS)
    return receipt


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(run_pair, range(1, 6)))
    summary = {}
    for name in ARMS:
        metrics = [r['metrics'][name] for r in results]
        returns = [v['return_pct'] for v in metrics]
        summary[name] = dict(mean_return_pct=np.mean(returns), sample_sd_pp=np.std(returns, ddof=1),
                             mean_mdd_pct=np.mean([v['mdd_pct'] for v in metrics]))
    output = dict(bank=paper.PRIMARY_BANK, training_seeds=None, matched_eval_noise='paper_comparison.noise_for',
                  first=20160105, last=20200814, sessions=1134,
                  changed_selectors=sum(f['winners'][1]!=f['winners'][2] for r in results for f in r['folds']),
                  summary=summary, runs=results)
    (OUT/'summary.json').write_text(json.dumps(output, indent=2, allow_nan=False), encoding='utf-8')
    with (OUT/'paired.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['pair','arm','return_pct','mdd_pct'])
        for record in results:
            for key, item in record['metrics'].items():
                writer.writerow([record['pair'], key, item['return_pct'], item['mdd_pct']])
    print(summary)
