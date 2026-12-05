"""Run the report's frozen policy evaluations. Use the pinned Python 3.7 CPU runtime."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'Project/post2020/paired_order_training'

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=('close','open','cost','all'), default='all')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, help='Run just one matched pair with --stage close')
    args = p.parse_args()
    if args.workers < 1 or (args.seed and args.stage!='close'):
        p.error('Use positive workers; a single seed is supported only for close.')
    def run(path,*options):
        command = [sys.executable,str(BASE/path)] + list(options)
        print('Running',path, *options, flush=True)
        subprocess.run(command,cwd=str(ROOT),check=True)
    workers = str(args.workers)
    os.environ['KOSPI_REPLAY_WORKERS'] = workers
    if args.stage in ('close','all'):
        opts = ['--workers',workers]
        if args.seed:
            opts += ['--seed',str(args.seed)]
        run('notebook_calendar.py', *opts)
    if args.stage in ('open','all'):
        run('next_open/check_celltrion.py')
        run('next_open/replay.py','--workers',workers)
        run('next_open/summarize.py')
        run('next_open/market_robustness.py')
    if args.stage in ('cost','all'):
        if not (BASE/'next_open/results/summary.json').exists():
            p.error('Run --stage open first to produce the reference ledgers.')
        run('cost_sensitivity/analyze.py')
        run('cost_sensitivity/replay_high_cost.py')

if __name__ == '__main__':
    main()
