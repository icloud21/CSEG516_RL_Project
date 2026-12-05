"""Re-select frozen models and replay the 1,134 daily observations of the authors' notebook."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import multiprocessing
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
EARLY = HERE.parent / 'half_risk' / 'paper'
sys.path.insert(0,str(EARLY))
import paper_comparison as paper
from paper_comparison import np

SEEDS = (84217,156419,237467,318721,409261)
BANK = Path(os.environ.get('KOSPI_EARLY_BANK', EARLY / 'paired_training' / 'runs'))
OUT = HERE / 'results'

def settings(market, days, threshold):
    start, stop = market.index(days[0]), market.index(days[-1]) + 1
    np.testing.assert_array_equal(market.dates[start:stop],days)
    return market,start,stop,threshold

def replay(task):
    import tensorflow as tf
    from stable_baselines import A2C, DDPG, PPO2
    assert tf.__version__ == '1.15.4' and not tf.test.is_gpu_available()
    tf.logging.set_verbosity(tf.logging.ERROR)
    classes = dict(A2C=A2C,PPO=PPO2,DDPG=DDPG)
    arm, seed = task
    run = SEEDS.index(seed)+1
    market = paper.market_from_published_panel()
    previous, dates, values, winners = None, [], [], []
    for fold in range(1,19):
        bank = BANK / arm / ('seed_%d' % seed) / ('fold_%02d' % fold)
        record = json.loads((bank/'fold.json').read_text())
        assert (record['seed'], record['arm'], record['fold']) == (seed,arm,fold)
        valid, trade = record['validation_dates'],record['trade_dates']
        threshold = record['turbulence_threshold']
        assert len(valid) == len(trade) == 63 and valid[-1] < trade[0]
        models, scores = {}, {}
        try:
            for index,name in enumerate(paper.NAMES):
                file = bank / (name+'.zip')
                assert paper.digest(file) == record['model_sha256'][name]
                model = classes[name].load(str(file), n_cpu_tf_sess=1)
                models[name] = model
                sharpe = paper.validation(model,name,settings(market,valid,threshold),
                                          paper.noise_for(run,fold,index),paper.FullWonOrderEnv)
                scores[name] = sharpe[0 if arm=='share' else 1]
            winner = paper.select(*(scores[name] for name in paper.NAMES))
            winners.append(winner)
            env_type = paper.PaperEnv if arm=='share' else paper.FullWonOrderEnv
            env = env_type(*settings(market,trade,threshold),previous_state=previous)
            obs = env.reset()
            noise = paper.noise_for(run,fold,4)
            for step in range(len(trade)-1):
                action = paper.policy_actions(models[winner],winner,[obs]*3,noise[step])[0 if arm=='share' else 2]
                obs,_,done,_ = env.step(action)
                assert not done
            if values:
                assert abs(values[-1]-env.asset_memory[0]) < 1e-5
            previous = env.render()
            values.extend(env.asset_memory)
            dates.extend(trade)
        finally:
            for model in models.values():
                model.sess.close()
    nav = np.asarray(values)
    assert len(dates)==1134 and dates[0]==20160105 and dates[-1]==20200814 and nav[0]==paper.INITIAL_CASH
    daily = OUT/'close_nav'
    daily.mkdir(parents=True,exist_ok=True)
    with (daily/('%s_%d.csv' % task)).open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['date','equity_krw'])
        writer.writerows(zip(dates,nav))
    metrics = paper.summary_metrics(nav)
    print(arm,seed,metrics,flush=True)
    return arm,seed,metrics,winners

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--seed',type=int,choices=SEEDS)
    args = p.parse_args()
    seeds = [args.seed] if args.seed else SEEDS
    tasks = [(arm,seed) for seed in seeds for arm in ('share','won')]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        trials = list(pool.map(replay,tasks))
    runs = {(arm,seed):metrics for arm,seed,metrics,_ in trials}
    summary = {}
    for arm in ('share','won'):
        gains = [runs[arm,s]['return_pct'] for s in seeds]
        summary[arm] = dict(mean_return_pct=float(np.mean(gains)),
                            sample_sd_pp=float(np.std(gains,ddof=1)) if len(gains)>1 else None,
                            mean_mdd_pct=float(np.mean([runs[arm,s]['mdd_pct'] for s in seeds])))
    pairs = [dict(seed=s,share=runs['share',s],won=runs['won',s],
                  delta_pp=runs['won',s]['return_pct']-runs['share',s]['return_pct']) for s in seeds]
    result = dict(start=20160105,end=20200814,rows=1134,folds=18,days_per_fold=63,summary=summary,
                  pairs=pairs,improved_pairs=int(sum(p['delta_pp']>0 for p in pairs)),
                  mean_delta_pp=float(np.mean([p['delta_pp'] for p in pairs])),
                  winners=[dict(arm=a,seed=s,models=w) for a,s,_,w in trials])
    path = OUT / ('notebook_calendar.json' if not args.seed else 'notebook_calendar_%d.json' % args.seed)
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(path,summary)

if __name__ == '__main__':
    main()
