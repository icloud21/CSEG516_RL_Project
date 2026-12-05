"""Trade the paper's calendar with the archived selection schedule and a hard August 13 cutoff."""
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
import paper_comparison as paper
from paper_comparison import np

START, END = 20160104, 20200813
ARMS = ('share_full', 'won_full', 'won_half')
ALTERNATIVES = (('won_full','full_notional',paper.FullWonOrderEnv),
                ('won_half','half_notional',paper.HalfWonOrderEnv))


def dated_bounds(market, days, threshold):
    start, stop = market.index(days[0]), market.index(days[-1]) + 1
    np.testing.assert_array_equal(days, market.dates[start:stop])
    return market, start, stop, threshold


def replay(run):
    import tensorflow as tf
    from stable_baselines import A2C, DDPG, PPO2
    assert tf.__version__ == '1.15.4'
    tf.logging.set_verbosity(tf.logging.ERROR)
    algos = dict(PPO=PPO2, A2C=A2C, DDPG=DDPG)
    market = paper.market_from_published_panel()
    cutoff = market.index(END) + 1
    for attr in ('dates','observations','prices','indicators','turbulence'):
        setattr(market, attr, getattr(market, attr)[:cutoff])
    assert market.dates[-1] == END

    bank = paper.RECHECK / paper.PRIMARY_BANK / ('run_%02d'%run)
    reference = {}
    previous = {}
    paths = {name:[np.array([paper.INITIAL_CASH])] for name in ARMS}
    for name, archive, _ in ALTERNATIVES:
        folder = paper.output_folder(archive, paper.PRIMARY_BANK)
        reference[name] = json.loads((folder/'paper.json').read_text())['runs'][run-1]
        previous[name] = [None]*3
    dates, audit = [START], []
    for fold in range(1,19):
        record = json.loads((bank/('fold_%02d'%fold)/'fold.json').read_text())
        val = record['validation_dates']
        days = [d for d in record['trade_dates'] if d <= END]
        assert record['train_dates'][-1] < val[0] and len(val) == 63 and val[-1] < days[0]
        assert len(days) == (62 if fold == 18 else 63)
        if fold == 1:
            assert val[-1] == START and days[0] == 20160105
        threshold = record['turbulence_threshold']
        valid, trade = dated_bounds(market,val,threshold), dated_bounds(market,days,threshold)
        weights = paper.candidate_files(bank,record)
        models = {}
        try:
            for name in paper.NAMES:
                models[name] = algos[name].load(str(weights[name]), n_cpu_tf_sess=1)
            day_audit = {}
            for name, _, env in ALTERNATIVES:
                scores = {a:paper.validation(models[a], a, valid, paper.noise_for(run,fold,n), env)
                          for n,a in enumerate(paper.NAMES)}
                original, winner = [paper.select(*(scores[a][i] for a in paper.NAMES)) for i in range(2)]
                prior = reference[name]['folds'][fold-1]
                assert (original,winner) == (prior['full'],prior['half'])
                for algo in paper.NAMES:
                    saved_scores = [s if s is not None else np.nan for s in prior['scores'][algo]]
                    np.testing.assert_equal(scores[algo],saved_scores)
                previous[name], nav, gross, fees, _ = paper.execute(
                    models,(original,original,winner),trade,paper.noise_for(run,fold,4),previous[name],env)
                np.testing.assert_allclose((gross.sum(axis=2)-fees).sum(axis=1),
                                           nav[:,-1]-nav[:,0],rtol=0,atol=0.01)
                paths[name].append(nav[2])
                if name == 'won_full':
                    paths['share_full'].append(nav[0])
                else:
                    np.testing.assert_array_equal(paths['share_full'][-1],nav[0])
                day_audit[name] = winner
                day_audit['share_full'] = original
            audit.append(dict(fold=fold,validation_end=val[-1],trade_start=days[0],
                              trade_end=days[-1],winners=day_audit))
            dates.extend(days)
        finally:
            for model in models.values():
                model.sess.close()

    np.testing.assert_array_equal(dates, market.dates[market.index(START):])
    nav = np.stack([np.concatenate(paths[name]) for name in ARMS])
    assert nav.shape == (3,1134) and np.all(nav[:,0] == paper.INITIAL_CASH)
    for i,(name,archive,_) in enumerate(ALTERNATIVES, 1):
        path = paper.output_folder(archive,paper.PRIMARY_BANK)/('paper_run_%02d.npz'%run)
        with np.load(str(path)) as ref:
            allowed = ref['dates']<=END
            np.testing.assert_array_equal(ref['dates'][allowed],dates[1:])
            np.testing.assert_array_equal(nav[0,1:],ref['nav'][0,allowed])
            np.testing.assert_array_equal(nav[i,1:],ref['nav'][2,allowed])
    np.savez_compressed(str(HERE/('run_%02d.npz'%run)), date=dates, arms=ARMS, nav=nav)
    return dict(run=run,folds=audit,metrics={arm:paper.summary_metrics(nav[i]) for i,arm in enumerate(ARMS)})


if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=5) as pool:
        runs = list(pool.map(replay,range(1,6)))
    author_path = paper.PROJECT/'diagnostics'/'author_kospi_ensemble_nav.csv'
    with author_path.open() as handle:
        author_rows = [row for row in csv.DictReader(handle) if START <= int(row['notebook_trade_date']) <= END]
    assert len(author_rows) == 1133 and int(author_rows[-1]['notebook_trade_date']) == END
    authors = [paper.summary_metrics(np.r_[paper.INITIAL_CASH,
               [float(r['run_%d_krw'%i]) for r in author_rows]]) for i in range(1,6)]
    summary = {}
    for arm in ARMS+('author_archive',):
        ms = authors if arm=='author_archive' else [r['metrics'][arm] for r in runs]
        gains = [m['return_pct'] for m in ms]
        summary[arm] = dict(mean_return_pct=np.mean(gains),sample_sd_pp=np.std(gains,ddof=1),
                            mean_mdd_pct=np.mean([m['mdd_pct'] for m in ms]),returns_pct=gains)
    (HERE/'summary.json').write_text(json.dumps(dict(first=START, last=END, sessions=1134,
        first_eligible_trade=20160105, initial_cash=paper.INITIAL_CASH, bank=paper.PRIMARY_BANK,
        common_noise_seed='paper_comparison.noise_for', verified_navs_per_arm=5665,
        summary=summary,runs=runs),indent=2,allow_nan=False), encoding='utf-8')
    with (HERE/'paired.csv').open('w',newline='',encoding='utf-8-sig') as handle:
        writer = csv.writer(handle)
        writer.writerow(['run','strategy','return_pct','mdd_pct'])
        for i,run in enumerate(runs):
            for arm,m in list(run['metrics'].items()) + [('author_archive',authors[i])]:
                writer.writerow([i+1,arm,m['return_pct'],m['mdd_pct']])
    print(summary)
