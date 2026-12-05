"""Re-train matched three-policy candidates from scratch into a separate local bank."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'Project/post2020'
DRIVER = ROOT / 'Project/paper_reproduction/recheck/run_author_driver.py'
TRAIN = {'early': BASE/'half_risk/paper/paired_training/train.py',
         'late': BASE/'paired_order_training/train_late.py'}
SEEDS = (84217,156419,237467,318721,409261)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--period', choices=('early','late','all'), default='all')
    p.add_argument('--arm', choices=('share','won','both'), default='both')
    p.add_argument('--seed', type=int, choices=SEEDS)
    p.add_argument('--fold', type=int, help='Train one numbered 63-session walk-forward interval')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--output', type=Path, default=ROOT/'training-output')
    args = p.parse_args()
    periods = list(TRAIN) if args.period=='all' else [args.period]
    if args.workers < 1 or (args.fold is not None and not 1 <= args.fold <= (18 if 'early' in periods else 21)):
        p.error('Use positive workers and a fold in 1..18 for early or 1..21 for late.')
    seeds = [args.seed] if args.seed else SEEDS
    arms = ('share','won') if args.arm=='both' else [args.arm]
    output = args.output.resolve()
    for period, shipped in [('early',BASE/'half_risk/paper/paired_training/runs'),
                            ('late',BASE/'paired_order_training/runs')]:
        if (output/period).resolve() == shipped.resolve():
            p.error('Choose a fresh training directory outside the published model bank.')
    subprocess.run([sys.executable,str(DRIVER),'--prepare'],cwd=str(ROOT),check=True)
    def run(task):
        period,arm,seed = task
        env = os.environ.copy()
        env.update(PYTHONHASHSEED=str(seed),PYTHONUNBUFFERED='1',
                   KOSPI_EARLY_BANK=str(output/'early'),KOSPI_LATE_BANK=str(output/'late'))
        command = [sys.executable,str(TRAIN[period]),'--arm',arm,'--seed',str(seed)]
        if args.fold:
            command += ['--fold',str(args.fold)]
        print('Training',period,arm,seed,flush=True)
        subprocess.run(command,cwd=str(ROOT),env=env,check=True)
    tasks = [(period,arm,seed) for period in periods for seed in seeds for arm in arms]
    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run,tasks))
    print('Candidate weights and manifests:', output)

if __name__ == '__main__':
    main()
