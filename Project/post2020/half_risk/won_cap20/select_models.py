"""Re-select among the original three policies using the 20% purchase cap."""
import argparse
from collections import Counter
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RISK = HERE.parent
sys.path.insert(0, str(RISK))
from train_overlays import CANDIDATES, MATCH, STREAMS, action_with_noise, base, gaussian_op, read, sharpe

RUNS = HERE / 'runs'


def worker_init():
    global market, policy_classes, rules
    from cap_overlay import WonHalfEnv
    from environment import CappedWonHalfEnv
    from evaluate import DEFAULT_PANEL, MODELS, OpenMarket
    from market_env import OpenEnv
    import tensorflow as tf
    import stable_baselines
    import numpy as np
    import pandas as pd
    import gym

    versions = [sys.version.split()[0], tf.__version__, stable_baselines.__version__,
                np.__version__, pd.__version__, gym.__version__]
    assert versions == json.loads((CANDIDATES/'config.json').read_text())['versions']
    tf.logging.set_verbosity(tf.logging.ERROR)
    market = OpenMarket(DEFAULT_PANEL)
    policy_classes = MODELS
    rules = {'full': OpenEnv, 'won': WonHalfEnv, 'won_cap20': CappedWonHalfEnv}


def evaluate(model, algorithm, draws, start, stop, threshold):
    import numpy as np
    envs = {key:cls(market, start, stop, threshold) for key,cls in rules.items()}
    observations = {key:env.reset() for key,env in envs.items()}
    normal = None if algorithm == 'DDPG' else gaussian_op(model.step.__self__)
    assert len(draws) == stop-start == base.WINDOW
    clipped_purchases, differing_days, largest_buy_weight = 0, 0, 0.
    for i,noise in enumerate(draws):
        uncapped, capped = envs['won'], envs['won_cap20']
        previous_shares, previous_cash = uncapped.shares.copy(), uncapped.cash
        for key,env in envs.items():
            action = action_with_noise(model, algorithm, observations[key], noise, normal)
            observations[key], _, done, _ = env.step(action)
            assert done == (i+1 == len(draws))
        clipped_purchases += int(np.count_nonzero(capped.last_buy_reduction))
        differing_days += int(uncapped.cash != capped.cash or not np.array_equal(uncapped.shares,capped.shares))
        bought = uncapped.shares > previous_shares
        if np.any(bought):
            day = uncapped.day
            marks = np.where(market.tradable[day], market.opens[day], market.prices[day-1])
            nav = previous_cash + np.dot(previous_shares, marks)
            largest_buy_weight = max(largest_buy_weight, float(np.max((uncapped.shares*marks)[bought]/nav)))
    return ({key:sharpe(env.asset_memory) for key,env in envs.items()},
            clipped_purchases, differing_days, largest_buy_weight)


def winner(scores):
    return base.selected({k:float('nan') if v is None else v for k,v in scores.items()})


def run(task):
    import numpy as np
    stream, fold = task
    rel = Path('stream_%02d' % stream) / ('fold_%02d' % fold)
    source, dest = CANDIDATES/rel, RUNS/rel
    meta = read(source)
    full = read(base.ROOT/rel)
    unbounded = read(RISK/'won_runs'/rel)
    assert all(meta[k] == full[k] == unbounded[k] for k in MATCH)
    dates = meta['validation_dates']
    start = market.index(dates[0])
    stop = market.index(meta['trade_dates'][0])
    assert market.dates[start:stop].tolist() == dates
    tape = source/'validation_noise.npz'
    assert base.digest(tape) == meta['validation_noise_sha256']
    scores = {key:{} for key in rules}
    clipped, different, peak = 0, 0, 0.
    with np.load(str(tape),allow_pickle=False) as draws:
        for algorithm in base.ALGORITHMS:
            model_path = source/(algorithm+'.zip')
            assert base.digest(model_path) == meta['hashes'][algorithm]
            model = policy_classes[algorithm].load(str(model_path), n_cpu_tf_sess=1)
            try:
                results, count, days, high = evaluate(model, algorithm, draws[algorithm], start, stop, meta['turbulence_threshold'])
                clipped += count
                different += days
                peak = max(peak, high)
            finally:
                model.sess.close()
            for key,score in results.items():
                scores[key][algorithm] = score
    assert scores['full'] == full['scores'] == meta['validation_scores']['full']
    assert scores['won'] == unbounded['scores'] == meta['validation_scores']['won']
    assert winner(scores['full']) == full['winner']
    assert winner(scores['won']) == unbounded['winner']
    best = winner(scores['won_cap20'])
    record = {k:meta[k] for k in MATCH}
    record.update(winner=best, scores=scores['won_cap20'], selected_sha256=meta['hashes'][best],
                  control_winner=full['winner'], uncapped_winner=unbounded['winner'],
                  control_scores=scores['full'], uncapped_scores=scores['won'],
                  validation_noise_sha256=meta['validation_noise_sha256'])
    if dest.exists():
        assert read(dest) == record and base.digest(dest/'selected.zip') == record['selected_sha256']
    else:
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(dest.parent),prefix='.staging_') as tmp:
            staged = Path(tmp)/dest.name
            staged.mkdir()
            shutil.copyfile(str(source/(best+'.zip')),str(staged/'selected.zip'))
            (staged/'fold.json').write_text(json.dumps(record,indent=2,allow_nan=False))
            staged.rename(dest)
    return dict(record, clipped_validation_purchases=clipped,
                differing_validation_account_days=different, largest_buy_weight=peak)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    options = parser.parse_args()
    os.environ.update(TF_CPP_MIN_LOG_LEVEL='3', CUDA_VISIBLE_DEVICES='-1', PYTHONHASHSEED='0')
    for key in ('RCALL_NUM_CPU','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                'TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
        os.environ[key]='1'
    cfg = json.loads((CANDIDATES/'config.json').read_text())
    assert list(STREAMS) == cfg['streams'] and cfg['folds'] == 21
    assert base.digest(base.PANEL) == cfg['panel_sha256']
    RUNS.mkdir(parents=True,exist_ok=True)
    with (RUNS/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tasks = [(s,f) for f in range(1,cfg['folds']+1) for s in STREAMS]
        records = []
        with multiprocessing.get_context('spawn').Pool(options.workers,initializer=worker_init) as pool:
            for record in pool.imap_unordered(run,tasks):
                records.append(record)
                if len(records)%15 == 0:
                    print('Verified and selected %d/%d folds' % (len(records),len(tasks)),flush=True)
        rows = sorted(records,key=lambda r:(r['stream'],r['fold']))
        changed = [r for r in rows if r['winner'] != r['uncapped_winner']]
        audit = dict(folds=len(rows), verified_candidate_weights=3*len(rows),
                     verified_original_scores=3*len(rows), verified_uncapped_scores=3*len(rows),
                     changed_from_uncapped=len(changed),
                     validation_account_days=len(rows)*len(base.ALGORITHMS)*base.WINDOW,
                     clipped_validation_purchases=sum(r['clipped_validation_purchases'] for r in rows),
                     differing_validation_account_days=sum(r['differing_validation_account_days'] for r in rows),
                     highest_validation_uncapped_bought_name_weight_pct=100*max(r['largest_buy_weight'] for r in rows),
                     compared_validation_scores_changed=sum(
                         r['scores'][a]!=r['uncapped_scores'][a] for r in rows for a in base.ALGORITHMS),
                     winner_counts=dict(Counter(r['winner'] for r in rows)),
                     uncapped_winner_counts=dict(Counter(r['uncapped_winner'] for r in rows)),
                     changed_folds=[{k:r[k] for k in ('stream','fold','uncapped_winner','winner')} for r in changed],
                     panel_sha256=cfg['panel_sha256'],environment_sha256=base.digest(HERE/'environment.py'),
                     selector_sha256=base.digest(Path(__file__)),candidate_config_sha256=base.digest(CANDIDATES/'config.json'))
        tmp = RUNS/'audit.tmp'
        tmp.write_text(json.dumps(audit,indent=2))
        tmp.replace(RUNS/'audit.json')
        print(json.dumps(audit),flush=True)


if __name__ == '__main__':
    main()
