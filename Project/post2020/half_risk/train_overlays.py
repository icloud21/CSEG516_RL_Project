"""Select risk and order-rule combinations from one bank of identical seeded candidates."""
import argparse
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import tempfile

from train_half import HERE, MATCH, STREAMS, base, init_worker, param_digest, read

OVERLAYS = ('sma200', 'won', 'full_sma200', 'full_won')
NAMES = ('full', 'half') + OVERLAYS
CANDIDATES = HERE/'candidates'


def sharpe(nav):
    import numpy as np
    nav = np.asarray(nav)
    change = nav[1:]/nav[:-1] - 1
    sd = change.std(ddof=1)
    return float(2*change.mean()/sd) if sd else None


def gaussian_op(policy):
    queue = [policy.action.op]
    visited, found = set(), []
    while queue:
        op = queue.pop()
        if op not in visited:
            visited.add(op)
            if op.type == 'RandomStandardNormal':
                found.append(op.outputs[0])
            else:
                queue.extend(t.op for t in op.inputs)
    assert len(found) == 1
    return found[0]


def action_with_noise(model, algorithm, observation, noise, gaussian=None):
    """Use the trained policy's own action distribution with a recorded draw."""
    import numpy as np
    if algorithm == 'DDPG':
        from stable_baselines.common.math_util import unscale_action
        action, _ = model._policy(observation, apply_noise=False, compute_q=False)
        action += noise
        return unscale_action(model.action_space, np.clip(action, -1, 1))
    policy = model.step.__self__
    raw = policy.sess.run(policy.action, {policy.obs_ph:observation[None], gaussian:noise})
    return np.clip(raw[0], -1, 1)


class CaptureCandidates:
    def __init__(self, output):
        self.output = output
        self.scores = {key:{} for key in NAMES}
        self.noises = {}

    def __call__(self, model, valid_start, trade_start, threshold):
        import numpy as np
        from cap_overlay import TrendHalfEnv, WonHalfEnv, TrendFullEnv, WonFullEnv
        from market_env import OpenEnv
        from episode_env import HalfEnv
        algorithm = next(key for key, cls in base.MODELS.items() if isinstance(model,cls))
        source = Path(base.NS['config_kospi'].TRAINED_MODEL_DIR)/('kospi_%s.zip'%algorithm)
        shutil.copyfile(str(source), str(self.output/(algorithm+'.zip')))
        envs = dict(zip(NAMES, [cls(base.MARKET,valid_start,trade_start,threshold)
                                for cls in (OpenEnv, HalfEnv, TrendHalfEnv, WonHalfEnv,
                                            TrendFullEnv, WonFullEnv)]))
        obs = {key:env.reset() for key,env in envs.items()}
        gaussian = None if algorithm == 'DDPG' else gaussian_op(model.step.__self__)
        noise_tape = []
        for day in range(valid_start,trade_start):
            if algorithm == 'DDPG':
                assert model.param_noise is None and model.action_noise is not None
                action = model.predict(obs['full'], deterministic=False)[0]
                noise = model.action_noise.noise_prev.copy()
            else:
                policy = model.step.__self__
                raw, noise = policy.sess.run([policy.action,gaussian],{policy.obs_ph:obs['full'][None]})
                action = np.clip(raw[0],-1,1)
            noise_tape.append(noise)
            for key, env in envs.items():
                chosen = action if key == 'full' else action_with_noise(model,algorithm,obs[key],noise,gaussian)
                obs[key], _, done, _ = env.step(chosen)
                assert done == (day+1 == trade_start)
        for key, env in envs.items():
            self.scores[key][algorithm] = sharpe(env.asset_memory)
        self.noises[algorithm] = np.asarray(noise_tape)
        original = self.scores['full'][algorithm]
        return float('nan') if original is None else original


def publish(cache, folder, name, metadata):
    scores = metadata['validation_scores'][name]
    winner = base.selected({k:float('nan') if v is None else v for k,v in scores.items()})
    root = HERE/(name+'_runs')/folder.parent
    root.mkdir(parents=True,exist_ok=True)
    dest = root/folder.name
    record = {k:metadata[k] for k in MATCH}
    record.update(winner=winner,scores=scores,selected_sha256=metadata['hashes'][winner],
                  overlay=name, original_rule_replayed_scores=metadata['validation_scores']['full'],
                  original_winner_parameters_match=metadata['original_winner_parameters_match'])
    if dest.is_dir():
        assert read(dest) == record and base.digest(dest/'selected.zip') == record['selected_sha256']
        return
    with tempfile.TemporaryDirectory(dir=str(root),prefix='.writing_') as tmp:
        block = Path(tmp)/folder.name
        block.mkdir()
        shutil.copyfile(str(cache/(winner+'.zip')),str(block/'selected.zip'))
        (block/'fold.json').write_text(json.dumps(record,indent=2,allow_nan=False))
        block.rename(dest)


def job(task):
    import numpy as np
    stream, fold = task
    rel = Path('stream_%02d'%stream)/('fold_%02d'%fold)
    cache = CANDIDATES/rel
    original_dir = base.ROOT/rel
    ref = read(original_dir)
    half = read(HERE/'runs'/rel)
    assert all(half[k]==ref[k] for k in MATCH)
    assert ref['panel_sha256']==base.DATA_HASH
    cache.parent.mkdir(parents=True,exist_ok=True)
    with (cache.parent/(rel.name+'.lock')).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not cache.is_dir():
            with tempfile.TemporaryDirectory(dir=str(cache.parent),prefix='.writing_') as tmp:
                block = Path(tmp)/rel.name
                block.mkdir()
                captured = CaptureCandidates(block)
                base.score = captured
                control = Path(tmp)/'control'
                base.train_locked(stream,fold,control)
                meta = read(control)
                assert all(meta[k]==ref[k] for k in MATCH)
                assert captured.scores['full'] == ref['scores']
                assert captured.scores['half'] == half['scores']
                assert meta['winner'] == ref['winner']
                parity = param_digest(block/(ref['winner']+'.zip')) == param_digest(original_dir/'selected.zip')
                assert parity
                draws = block/'validation_noise.npz'
                np.savez_compressed(str(draws),**captured.noises)
                metadata = {k:meta[k] for k in MATCH}
                hashes = {alg:base.digest(block/(alg+'.zip')) for alg in base.ALGORITHMS}
                metadata.update(validation_scores=captured.scores,hashes=hashes,seconds=meta['seconds'],
                                validation_noise_sha256=base.digest(draws),original_winner_parameters_match=parity)
                (block/'fold.json').write_text(json.dumps(metadata,indent=2,allow_nan=False))
                block.rename(cache)
        meta = read(cache)
        assert all(meta[k]==ref[k] for k in MATCH)
        assert meta['validation_scores']['full'] == ref['scores'] and meta['validation_scores']['half'] == half['scores']
        assert all(base.digest(cache/(alg+'.zip'))==meta['hashes'][alg] for alg in base.ALGORITHMS)
        assert base.digest(cache/'validation_noise.npz')==meta['validation_noise_sha256']
        for name in OVERLAYS:
            publish(cache,rel,name,meta)
    return stream,fold,meta['seconds']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=15)
    args = parser.parse_args()
    if not 1 <= args.workers <= 15:
        parser.error('Use 1–15 workers')
    os.environ.update(TF_CPP_MIN_LOG_LEVEL='3', CUDA_VISIBLE_DEVICES='-1', PYTHONHASHSEED='0')
    for key in ('RCALL_NUM_CPU','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
                'TF_NUM_INTRAOP_THREADS','TF_NUM_INTEROP_THREADS'):
        os.environ[key]='1'
    # The half-rule arm is an independently checked validation control. Wait
    # for all its checkpoints before competing for the CPU pool.
    with (HERE/'runs'/'controller.lock').open('a') as half_lock:
        fcntl.flock(half_lock,fcntl.LOCK_SH)
        assert all((HERE/'runs'/('stream_%02d'%s)/('fold_%02d'%f)/'fold.json').is_file()
                   for s in STREAMS for f in range(1,22))
    config = json.loads((base.ROOT/'config.json').read_text())
    assert config['train_sha256']==base.digest(Path(base.__file__))
    assert config['env_sha256']==base.digest(HERE.parent/'market_env.py')
    assert config['panel_sha256']==base.digest(base.PANEL)
    config.pop('triple_members')
    config.update(streams=list(STREAMS),reselect=list(OVERLAYS),
                  half_env_sha256=base.digest(HERE/'episode_env.py'), overlay_sha256=base.digest(HERE/'cap_overlay.py'),
                  driver_sha256=base.digest(Path(__file__)))
    CANDIDATES.mkdir(parents=True,exist_ok=True)
    with (CANDIDATES/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f=CANDIDATES/'config.json'
        if f.exists():
            assert json.loads(f.read_text())==config
        else:
            tmp=f.with_suffix('.tmp')
            tmp.write_text(json.dumps(config,indent=2))
            tmp.replace(f)
        base.source_files()
        tasks=[(stream,fold) for fold in range(1,config['folds']+1) for stream in STREAMS]
        print('Rebuilding {} independent candidate sets, {} workers'.format(len(tasks),args.workers),flush=True)
        with multiprocessing.get_context('spawn').Pool(args.workers,initializer=init_worker) as pool:
            for i,res in enumerate(pool.imap_unordered(job,tasks),1):
                print('{}/{} {}'.format(i,len(tasks),res),flush=True)


if __name__=='__main__':
    main()
