"""Validate and trade newly trained portfolios with the existing won/full rule."""
import argparse
import csv
import json
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import paper_comparison as paper
from paper_comparison import np
from period_rerun.literal.replay import START, END, dated_bounds
from train import ROOT as RUNS, SEEDS

ARMS = ('share', 'won')
RESULTS = HERE / 'results'
ARCHIVE = paper.RECHECK / paper.PRIMARY_BANK / 'run_01'


def write_json(path, value):
    temp = path.with_name(path.name + '.%d.tmp' % os.getpid())
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def evaluate_fold(classes, files, market, record, fold, run, previous):
    val = record['validation_dates']
    days = [d for d in record['trade_dates'] if d <= END]
    assert record['train_dates'][-1] < val[0] and len(val) == 63 and val[-1] < days[0]
    assert len(days) == (62 if fold == 18 else 63)
    if fold == 1:
        assert val[-1] == START and days[0] == 20160105
    threshold = record['turbulence_threshold']
    valid = dated_bounds(market, val, threshold)
    trade = dated_bounds(market, days, threshold)
    models = {}
    try:
        for name in paper.NAMES:
            models[name] = classes[name].load(str(files[name]), n_cpu_tf_sess=1)
            assert models[name].observation_space.shape == (181,)
        # Keep the same inference batch widths as the archived backtest.
        scores = {name: paper.validation(models[name], name, valid,
                                         paper.noise_for(run, fold, n), paper.FullWonOrderEnv)
                  for n, name in enumerate(paper.NAMES)}
        share_ref, won_winner = [paper.select(*(scores[name][i] for name in paper.NAMES))
                                 for i in range(2)]
        previous, nav, gross, fees, positions = paper.execute(
            models, (share_ref, share_ref, won_winner), trade, paper.noise_for(run, fold, 4),
            previous, paper.FullWonOrderEnv)
        np.testing.assert_allclose((gross[2].sum(axis=1) - fees[2]).sum(),
                                   nav[2, -1] - nav[2, 0], rtol=0, atol=0.01)
        risk = paper.risk_days(market, days, threshold)
        # Positions are recorded in the next row, immediately after execution.
        assert not np.any(positions[2, 1:][risk[:-1]] > 0)
        audit = dict(fold=fold, winner=won_winner, validation_start=val[0], validation_end=val[-1],
                     trade_start=days[0], trade_end=days[-1], turbulence_threshold=threshold,
                     risk_sessions=int(risk.sum()),
                     validation_sharpe={k: float(v[1]) if np.isfinite(v[1]) else None
                                        for k, v in scores.items()})
        return previous, days, nav[2], audit
    finally:
        for model in models.values():
            model.sess.close()


def evaluate(task):
    arm, seed = task
    import tensorflow as tf
    from stable_baselines import A2C, DDPG, PPO2
    assert tf.__version__ == '1.15.4'
    tf.logging.set_verbosity(tf.logging.ERROR)
    classes = dict(PPO=PPO2, A2C=A2C, DDPG=DDPG)
    run = SEEDS.index(seed) + 1
    bank = RUNS / arm / ('seed_%d' % seed)
    market = paper.market_from_published_panel()
    previous = [None] * 3
    dates, equity, audit = [START], [paper.INITIAL_CASH], []
    for fold in range(1, 19):
        folder = bank / ('fold_%02d' % fold)
        record = json.loads((folder / 'fold.json').read_text())
        assert (record['arm'], record['seed'], record['fold']) == (arm, seed, fold)
        ref = json.loads((ARCHIVE / folder.name / 'fold.json').read_text())
        for key in ('validation_dates', 'trade_dates', 'turbulence_threshold', 'training_steps'):
            assert record[key] == ref[key], (folder, key)
        assert record['train_dates'][-1] == ref['train_dates'][-1]
        files = {name: folder / (name + '.zip') for name in paper.NAMES}
        assert all(paper.digest(path) == record['model_sha256'][name] for name, path in files.items())
        previous, days, nav, details = evaluate_fold(classes, files, market, record, fold, run, previous)
        assert abs(equity[-1] - nav[0]) < 0.00001
        dates.extend(days)
        equity.extend(nav)
        details.update(model_sha256=record['model_sha256'], training_seeds=record['training_seeds'],
                       train_dates=record['train_dates'], first_order_date=record['first_order_date'])
        audit.append(details)
    dates, equity = np.asarray(dates), np.asarray(equity)
    np.testing.assert_array_equal(dates, market.dates[market.index(START):market.index(END) + 1])
    assert dates.size == 1134 and equity.shape == dates.shape and np.isfinite(equity).all()
    result = dict(arm=arm, seed=seed, run=run, metrics=paper.summary_metrics(equity), folds=audit)
    RESULTS.mkdir(exist_ok=True)
    base = '%s_%d' % (arm, seed)
    path = RESULTS / (base + '.npz')
    temp = RESULTS / (base + '.%d.npz' % os.getpid())
    np.savez_compressed(str(temp), dates=dates, nav=equity)
    temp.replace(path)
    result['daily_nav_sha256'] = paper.digest(path)
    write_json(RESULTS / (base + '.json'), result)
    print('%s seed %d: %s' % (arm, seed, result['metrics']), flush=True)
    return result


def aggregate():
    records = {}
    for arm in ARMS:
        for seed in SEEDS:
            base = RESULTS / ('%s_%d' % (arm, seed))
            row = json.loads(base.with_suffix('.json').read_text())
            assert (row['arm'], row['seed'], row['run']) == (arm, seed, SEEDS.index(seed) + 1)
            npz = base.with_suffix('.npz')
            assert row['daily_nav_sha256'] == paper.digest(npz)
            with np.load(str(npz), allow_pickle=False) as data:
                nav, dates = data['nav'], data['dates']
            assert nav.size == dates.size == 1134 and nav[0] == paper.INITIAL_CASH
            assert (dates[0], dates[-1]) == (START, END) and np.all(np.diff(dates) > 0)
            assert row['metrics'] == paper.summary_metrics(nav)
            records[arm, seed] = row
    pairs = []
    for seed in SEEDS:
        a, b = (records[arm, seed] for arm in ARMS)
        assert len(a['folds']) == len(b['folds']) == 18
        for first, second in zip(a['folds'], b['folds']):
            for key in ('fold', 'training_seeds', 'train_dates', 'first_order_date', 'validation_start',
                        'validation_end', 'trade_start', 'trade_end', 'turbulence_threshold', 'risk_sessions'):
                assert first[key] == second[key], (seed, key)
        x, y = a['metrics'], b['metrics']
        pairs.append(dict(seed=seed, share_return_pct=x['return_pct'], won_return_pct=y['return_pct'],
                          change_pp=y['return_pct'] - x['return_pct'],
                          share_mdd_pct=x['mdd_pct'], won_mdd_pct=y['mdd_pct']))
    summary = {}
    for arm in ARMS:
        gains = [r[arm + '_return_pct'] for r in pairs]
        summary[arm] = dict(mean_return_pct=np.mean(gains), sample_sd_pp=np.std(gains, ddof=1),
                            mean_mdd_pct=np.mean([r[arm + '_mdd_pct'] for r in pairs]))
    result = dict(first=START, last=END, sessions=1134, first_eligible_trade=20160105,
                  seeds=SEEDS, selection='63-session validation Sharpe', validation_and_trade='won_full',
                  common_noise='paper.noise_for(seed ordinal 1..5, fold 1..18, phase)',
                  execution_sd_ddof=1, summary=summary, pairs=pairs,
                  improved_pairs=sum(row['change_pp'] > 0 for row in pairs),
                  tied_pairs=sum(row['change_pp'] == 0 for row in pairs))
    csv_path = RESULTS / 'paired.csv'
    temp = RESULTS / ('paired.%d.tmp' % os.getpid())
    with temp.open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    temp.replace(csv_path)
    write_json(RESULTS / 'summary.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--aggregate-only', action='store_true')
    args = parser.parse_args()
    if args.workers < 1 or args.aggregate_only and (args.arm or args.seed):
        parser.error('Use positive worker count. Aggregation requires both complete arms and all seeds.')
    if not args.aggregate_only:
        tasks = [(arm, seed) for seed in SEEDS for arm in ARMS
                 if (not args.seed or args.seed == seed) and (not args.arm or args.arm == arm)]
        if args.workers == 1:
            for task in tasks:
                evaluate(task)
        else:
            with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                list(pool.map(evaluate, tasks))
    if not args.arm and not args.seed:
        aggregate()
