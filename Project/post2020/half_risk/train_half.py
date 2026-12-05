"""Reconstruct the same seeded candidates when half sales can affect validation."""
import argparse
import fcntl
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import tempfile
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import train as base

STREAMS = (1, 4, 7, 10, 13)
ROOT = HERE / 'runs'
MATCH = ('stream', 'fold', 'training', 'train_dates', 'validation_dates', 'trade_dates',
         'turbulence_threshold', 'panel_sha256')


def read(folder):
    return json.loads((folder/'fold.json').read_text())


def check(folder, ref):
    meta = read(folder)
    assert all(meta[key] == ref[key] for key in MATCH)
    assert base.digest(folder/'selected.zip') == meta['selected_sha256']
    assert meta['winner'] == base.selected({a: float('nan') if s is None else s for a,s in meta['scores'].items()})
    return meta


def param_digest(path):
    import numpy as np
    digest = hashlib.sha256()
    with ZipFile(str(path)) as z, np.load(io.BytesIO(z.read('parameters')), allow_pickle=False) as data:
        for name in sorted(data.files):
            param = data[name]
            digest.update(name.encode('utf-8'))
            digest.update(str(param.shape).encode('ascii'))
            digest.update(str(param.dtype).encode('ascii'))
            digest.update(param.tobytes(order='C'))
    return digest.hexdigest()


class PairedScore:
    """Use the same validation randomness for both rules and audit against stored scores."""
    def __init__(self, original):
        self.original = original
        self.full_scores = {}
        self.weight_parity = None

    def __call__(self, model, valid_start, trade_start, threshold):
        import numpy as np
        from episode_env import HalfEnv
        from market_env import OpenEnv
        alg = next(a for a, cls in base.MODELS.items() if isinstance(model, cls))
        if alg == self.original['winner']:
            weight_dir = Path(base.NS['config_kospi'].TRAINED_MODEL_DIR)
            original_dir = base.ROOT/('stream_%02d' % self.original['stream'])/('fold_%02d' % self.original['fold'])
            self.weight_parity = (param_digest(weight_dir/('kospi_%s.zip' % alg)) ==
                                  param_digest(original_dir/'selected.zip'))
        full = OpenEnv(base.MARKET, valid_start, trade_start, threshold)
        half = HalfEnv(base.MARKET, valid_start, trade_start, threshold)
        obs_full, obs_half = full.reset(), half.reset()
        if alg != 'DDPG':
            policy = model.step.__self__
            ancestors = [policy.action.op]
            visited, normal = set(), []
            while ancestors:
                op = ancestors.pop()
                if op in visited:
                    continue
                visited.add(op)
                if op.type == 'RandomStandardNormal':
                    normal.append(op.outputs[0])
                else:
                    ancestors.extend(t.op for t in op.inputs)
            assert len(normal) == 1, (alg, [x.name for x in normal])
            gaussian = normal[0]
        for day in range(valid_start, trade_start):
            if alg == 'DDPG':
                assert model.param_noise is None and model.action_noise is not None
                rng = np.random.get_state()
                ou_state = model.action_noise.noise_prev.copy()
                a_full = model.predict(obs_full, deterministic=False)[0]
                np.random.set_state(rng)
                model.action_noise.noise_prev = ou_state
                a_half = model.predict(obs_half, deterministic=False)[0]
            else:
                # This is SB2's sampling op. Feed its realized Normal innovation
                # for the second account, allowing the policy mean to respond to
                # that account's own state without advancing the generator twice.
                raw_full, noise = policy.sess.run([policy.action, gaussian], {policy.obs_ph: obs_full[None]})
                raw_half = policy.sess.run(policy.action, {policy.obs_ph:obs_half[None], gaussian:noise})
                a_full = np.clip(raw_full[0], -1, 1)
                a_half = np.clip(raw_half[0], -1, 1)
            obs_full, _, end_full, _ = full.step(a_full)
            obs_half, _, end_half, _ = half.step(a_half)
            assert end_half == end_full == (day + 1 == trade_start)

        def sharpe(env):
            nav = np.asarray(env.asset_memory)
            assert len(nav) == base.WINDOW + 1
            daily = nav[1:] / nav[:-1] - 1
            sd = daily.std(ddof=1)
            return float(2*daily.mean()/sd) if sd else float('nan')
        score = sharpe(full)
        self.full_scores[alg] = score if np.isfinite(score) else None
        return sharpe(half)


def init_worker():
    base.worker_init()
    base.load_panel()


def run(task):
    import numpy as np
    stream, fold = task
    stream_name, fold_name = 'stream_%02d' % stream, 'fold_%02d' % fold
    ref_dir = base.ROOT/stream_name/fold_name
    ref = read(ref_dir)
    assert base.digest(ref_dir/'selected.zip') == ref['selected_sha256']
    assert base.DATA_HASH == ref['panel_sha256']
    parent = ROOT/stream_name
    dest = parent/fold_name
    parent.mkdir(parents=True, exist_ok=True)
    valid, start, stop = base.FOLDS[fold-1]
    assert base.MARKET.dates[valid:start].tolist() == ref['validation_dates']
    assert base.MARKET.dates[start:stop].tolist() == ref['trade_dates']
    flagged = int(np.count_nonzero(base.MARKET.turbulence[valid-1:start-1] >= ref['turbulence_threshold']))
    with (parent/(fold_name+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if dest.exists():
            return stream, fold, check(dest, ref)['winner'], 'verified'
        with tempfile.TemporaryDirectory(dir=str(parent), prefix='.staging_') as tmp:
            block = Path(tmp)/fold_name
            if not flagged:
                # The training environment has no risk gate. Without a validation
                # trigger every candidate sees the exact original path as well.
                block.mkdir()
                shutil.copyfile(str(ref_dir/'selected.zip'), str(block/'selected.zip'))
                meta = ref.copy()
                control_scores = ref['scores'].copy()
                equal_weights = True
            else:
                scoring = PairedScore(ref)
                base.score = scoring
                base.train_locked(stream, fold, block)
                meta = read(block)
                control_scores = scoring.full_scores
                equal_weights = scoring.weight_parity
            meta.update(validation_alert_days=flagged, reused_unaffected_validation=(flagged == 0),
                        original_rule_replayed_scores=control_scores,
                        original_winner_parameters_match=equal_weights)
            (block/'fold.json').write_text(json.dumps(meta, indent=2, allow_nan=False))
            check(block, ref)
            block.rename(dest)
    return stream, fold, meta['winner'], ('copied' if not flagged else 'rebuilt')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=12)
    opt = p.parse_args()
    if not 1 <= opt.workers <= 15:
        p.error('use 1–15 workers')
    os.environ.update(TF_CPP_MIN_LOG_LEVEL='3', CUDA_VISIBLE_DEVICES='-1', PYTHONHASHSEED='0')
    for k in ('RCALL_NUM_CPU', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
              'TF_NUM_INTRAOP_THREADS', 'TF_NUM_INTEROP_THREADS'):
        os.environ[k] = '1'
    config = json.loads((base.ROOT/'config.json').read_text())
    assert base.digest(base.PANEL) == config['panel_sha256']
    assert base.digest(Path(base.__file__)) == config['train_sha256']
    assert base.digest(HERE.parent/'market_env.py') == config['env_sha256']
    assert [x[0] for x in config['triple_members']] == list(STREAMS)
    config.pop('triple_members')
    config.update(streams=list(STREAMS), rule='first_risk_half_floor_hold_pending_during_episode',
                  half_env_sha256=base.digest(HERE/'episode_env.py'), driver_sha256=base.digest(Path(__file__)))
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        f = ROOT/'config.json'
        if f.is_file():
            assert json.loads(f.read_text()) == config
        else:
            tmp = f.with_suffix('.tmp')
            tmp.write_text(json.dumps(config, indent=2))
            tmp.replace(f)
        base.source_files()
        tasks = [(stream, fold) for fold in range(1, config['folds']+1) for stream in STREAMS]
        print('Validating {} matched folds with {} workers'.format(len(tasks),opt.workers), flush=True)
        with multiprocessing.get_context('spawn').Pool(opt.workers, initializer=init_worker) as pool:
            for i,res in enumerate(pool.imap_unordered(run,tasks),1):
                print('{}/{} {}'.format(i,len(tasks),res),flush=True)


if __name__ == '__main__':
    main()
