"""Verify the fixed-policy daily accounts against the published selector and summarize paired effects.

Run with a modern Python and NumPy after the TF 1.15 policy replay. Use --write
to create results/summary.csv; the default compares it to the calculated table.
All return differences are the tested strategy minus the published Sharpe selector.
"""
import argparse
import csv
import gzip
import io
from pathlib import Path
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[4] / 'evidence'
sys.path.insert(0, str(PUBLIC))
from verify_report import market_time_interval


START = 1_000_000_000
SEEDS = (84217, 156419, 237467, 318721, 409261)
STRATEGIES = ('sharpe', 'a2c', 'ppo2', 'ddpg', 'return_select')
T_DF4 = 2.7764451051977987


def daily_table(path):
    with gzip.open(path, 'rt', encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        entries = np.asarray(list(reader), dtype=np.float64)
    if len(set(header)) != len(header) or entries.shape[1] != len(header):
        raise ValueError(f'Unexpected columns in {path}')
    if not np.all(np.isfinite(entries)) or not np.all(entries > 0):
        raise ValueError(f'Nonpositive or nonfinite entries in {path}')
    return {key: entries[:, i] for i, key in enumerate(header)}


def metric_arrays(nav):
    nav = np.vstack([np.full(nav.shape[1], START), nav])
    gains = (nav[-1] / START - 1) * 100
    drawdowns = (nav / np.maximum.accumulate(nav, axis=0) - 1).min(axis=0) * 100
    daily = nav[1:] / nav[:-1] - 1
    sharpe = daily.mean(axis=0) / daily.std(axis=0, ddof=1) * np.sqrt(252)
    return gains, drawdowns, sharpe


def check_daily_replay(generated, published):
    """Verify every day and seed against the versioned next-open accounts."""
    for period in ('early', 'late'):
        name = f'{period}_daily.csv.gz'
        actual, expected = daily_table(generated / name), daily_table(published / name)
        if actual.keys() != expected.keys():
            raise ValueError(f'Unexpected account columns in {generated / name}')
        np.testing.assert_array_equal(actual['date'], expected['date'])
        for account in expected.keys() - {'date'}:
            np.testing.assert_allclose(actual[account], expected[account], rtol=0, atol=0.0001,
                                       err_msg=f'{period} {account}')


def verify_picks(results):
    def windows(path):
        with path.open(encoding='utf-8-sig', newline='') as stream:
            rows = list(csv.DictReader(stream))
        keyed = {(r['period'], int(r['seed']), int(r['fold'])): r for r in rows}
        if len(rows) != len(keyed):
            raise ValueError(f'Duplicate selection row in {path}')
        return keyed

    ref = windows(PUBLIC / 'data/next_open_policy_selections.csv')
    actual = windows(results / 'selections.csv')
    if set(ref) != set(actual) or len(actual) != 195:
        raise ValueError('Unexpected validation windows')
    changed = {'early': 0, 'late': 0}
    for key, r in actual.items():
        if r['sharpe'] != ref[key]['won_winner'].lower():
            raise ValueError(f'Sharpe winner differs from published baseline in {key}')
        for col in ('validation_start', 'validation_end', 'trade_start', 'trade_end'):
            if r[col] != ref[key][col]:
                raise ValueError(f'Dates differ for {key}')
        # Equal finite values use the published PPO, DDPG, A2C tie priority.
        tie_order = ('ppo2', 'ddpg', 'a2c')
        vals = {name: float(r[f'validation_return_pct_{name}']) for name in tie_order}
        if not np.isfinite(list(vals.values())).all() or r['return_select'] != max(tie_order, key=vals.get):
            raise ValueError(f'Selected policy did not maximize validation return in {key}')
        changed[key[0]] += int(r['sharpe'] != r['return_select'])
    return changed


def summary(results):
    changed = verify_picks(results)
    print(f"Return and Sharpe winners differed in {changed['early']}/90 early and {changed['late']}/105 later windows.")
    with (results / 'by_seed.csv').open(encoding='utf-8-sig', newline='') as stream:
        records = list(csv.DictReader(stream))
    source = {(r['period'], r['strategy'].lower(), int(r['seed'])): r for r in records}
    expected_keys = {(period, strategy, seed) for period in ('early', 'late')
                     for strategy in STRATEGIES for seed in SEEDS}
    if set(source) != expected_keys or len(source) != len(records):
        raise ValueError('Missing, repeated or unexpected seed-level data')

    out = io.StringIO()
    writer = csv.writer(out, lineterminator='\n')
    writer.writerow(('period', 'strategy', 'sessions', 'mean_return_pct', 'sample_sd_return_pp',
                     'mean_mdd_pct', 'mean_annual_sharpe', 'mean_difference_vs_selector_pp',
                     'higher_return_pairs', 'total_pairs', 'paired_seed_95_low_pp',
                     'paired_seed_95_high_pp', 'paired_block20_95_low_pp', 'paired_block20_95_high_pp'))
    for period in ('early', 'late'):
        daily = daily_table(results / f'{period}_daily.csv.gz')
        reference = daily_table(PUBLIC / 'data' / f'open_{period}_10bp.csv.gz')
        expected = {'date'} | {f'{strategy}_{seed}' for strategy in STRATEGIES for seed in SEEDS}
        if set(daily) != expected or not np.all(np.diff(daily['date']) > 0):
            raise ValueError(f'Invalid daily account layout: {period}')
        np.testing.assert_array_equal(daily['date'], reference['date'])
        controls = np.column_stack([reference[f'won_{seed}'] for seed in SEEDS])
        control_returns = metric_arrays(controls)[0]
        for strategy in STRATEGIES:
            nav = np.column_stack([daily[f'{strategy}_{seed}'] for seed in SEEDS])
            if strategy == 'sharpe':
                np.testing.assert_allclose(nav, controls, rtol=0, atol=0.0001)
            gains, mdd, sharpe = metric_arrays(nav)
            for i, seed in enumerate(SEEDS):
                record = source[period, strategy, seed]
                np.testing.assert_allclose([gains[i], mdd[i]], [float(record['return_pct']), float(record['mdd_pct'])],
                                           rtol=0, atol=1e-7)
            row = [period, strategy, len(nav), gains.mean(), gains.std(ddof=1), mdd.mean(), sharpe.mean()]
            if strategy == 'sharpe':
                row += ['', '', '', '', '', '', '']
            else:
                diffs = gains - control_returns
                margin = T_DF4 * diffs.std(ddof=1) / np.sqrt(len(SEEDS))
                all_nav = np.column_stack([controls, nav])
                logs = np.diff(np.log(np.vstack([np.full(all_nav.shape[1], START), all_nav])), axis=0)
                low, high = market_time_interval(logs, block=20, draws=20000)
                row += [diffs.mean(), int((diffs > 0).sum()), len(SEEDS), diffs.mean()-margin,
                        diffs.mean()+margin, low, high]
            writer.writerow([f'{v:.8f}' if isinstance(v, (float, np.floating)) else v for v in row])
    return out.getvalue()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=HERE / 'results')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    published = HERE / 'results'
    if args.results.resolve() != published.resolve():
        check_daily_replay(args.results, published)
    calculated = summary(args.results)
    path = args.results / 'summary.csv'
    if args.write:
        with path.open('w', encoding='utf-8', newline='') as stream:
            stream.write(calculated)
    elif (published / 'summary.csv').read_text(encoding='utf-8') != calculated:
        raise ValueError(f'{path} differs from the independently calculated results')
    print(calculated, end='')
