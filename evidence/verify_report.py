"""Recompute the numbers in the KOSPI RL project report from the archived accounts.

Run without arguments for the offline check. --check-author-files additionally
checks all 90 account files at the original authors' pinned Git revision.
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
ROOT = DATA.parents[1]
REV = "7f34003a422470140d7ba94b474bde7ecaae6879"
SEEDS = [84217, 156419, 237467, 318721, 409261]
START = 1e9
T_DF4 = 2.7764451051977987
DATES = {"notebook": (20160105, 20200814, 1134), "early": (20160104, 20200813, 1134),
         "late": (20200901, 20251230, 1307)}
PAIR_COLS = ["%s_%d" % (arm, seed) for arm in ("share", "won") for seed in SEEDS]


def check(test, message):
    if not test:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def trajectories(name, period, columns):
    with gzip.open(DATA / (name + ".csv.gz"), "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        check(next(reader) == ["date"] + columns, "Unexpected columns in " + name)
        values = np.array(list(reader), dtype=np.float64)
    days = values[:, 0].astype(int)
    check((days[0], days[-1], len(days)) == DATES[period], "Wrong calendar in " + name)
    check(np.all(np.diff(days) > 0) and np.array_equal(days, values[:, 0]), "Invalid dates in " + name)
    nav = values[:, 1:]
    check(nav.shape == (len(days), len(columns)), "Invalid shape in " + name)
    check(np.isfinite(nav).all() and (nav > 0).all(), "Invalid equity in " + name)
    return days, nav


def account_metrics(nav):
    levels = np.vstack([np.full(nav.shape[1], START), nav])
    gains = 100 * (levels[-1] / START - 1)
    drawdown = 100 * (levels / np.maximum.accumulate(levels, axis=0) - 1).min(axis=0)
    return gains, drawdown


def expectation(label, observed, reported, digits=2):
    observed = np.atleast_1d(observed).astype(float)
    expected = np.atleast_1d(reported)
    check(observed.shape == expected.shape, "Wrong shape for " + label)
    tol = .5 * 10 ** (-digits) + 1e-8
    check(np.isfinite(observed).all() and np.all(np.abs(observed - expected) <= tol),
          "%s: calculated %s; reported %s" % (label, observed, expected))
    print("%-50s %s" % (label, ", ".join(("%.*f" % (digits, n)) for n in observed)))


def check_integrity():
    hashes = json.loads((DATA / "checksums.json").read_text(encoding="utf-8"))
    for name, expected in hashes.items():
        actual = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        check(actual == expected, "SHA-256 mismatch: " + name)


def author_endpoints(online):
    ref = rows(DATA / "author_endpoints.csv")
    check([int(row["run"]) for row in ref] == list(range(1, 6)), "Missing author run")
    nav = np.array([[float(r[k]) for r in ref] for k in ("first_20160105", "previous_20200813", "last_20200814")])
    check(np.all(nav[0] == START), "Wrong starting NAV for the authors")
    gains = 100 * (nav[2]/nav[0] - 1)
    expectation("Paper Table 4 author runs (%)", gains, [57.216, 99.814, 93.249, 76.005, 97.341], 3)
    expectation("Paper Table 4 author mean (%)", gains.mean(), 84.725, 3)
    expectation("Authors: sample SD (pp)", gains.std(ddof=1), 17.97)
    expectation("Authors: previous day mean (%)", 100 * (nav[1] / START - 1).mean(), 87.54)
    if not online:
        return
    manifest = rows(DATA / "author_blob_ids.csv")
    check(len(manifest) == 90, "Expected 5 trials x 18 author files")

    def fetch(r):
        run, fold, iteration = (int(r[k]) for k in ("run", "fold", "iterations"))
        check(iteration == 63*(fold+1), "Invalid author file index")
        name = ("resultss/result_kospi_ensemble_HMAX_NORMALIZE10_hold0to3_%d/"
                "kospi_account_value_trade_ensemble_%d.csv") % (run, iteration)
        url = "https://raw.githubusercontent.com/kongminseok/EAASTUDRL/%s/%s" % (REV, name)
        req = Request(url, headers={"User-Agent": "kospi-order-sizing-report-check/1"})
        with urlopen(req, timeout=40) as response:
            content = response.read()
        obj_id = hashlib.sha1(("blob %d\0" % len(content)).encode("ascii") + content).hexdigest()
        check(obj_id == r["git_blob_sha1"], "Different upstream Git object for " + name)
        records = list(csv.reader(io.StringIO(content.decode("utf-8-sig"))))
        # The historical files are a dataframe written without index suppression.
        values = [float(x[-1]) for x in records if x and x[0].strip().isdigit()]
        check(len(values) == 63 and np.isfinite(values).all(), "Malformed account file " + name)
        return (run, fold), values

    with ThreadPoolExecutor(max_workers=4) as pool:
        accounts = dict(pool.map(fetch, manifest))
    totals = []
    for run in range(1, 6):
        series = np.array([accounts[run, k] for k in range(1, 19)])
        check(np.array_equal(series[:-1, -1], series[1:, 0]), "Discontinuous author folds")
        totals.append([series[0, 0], series[-1, -2], series[-1, -1]])
    np.testing.assert_allclose(np.array(totals).T, nav, rtol=0, atol=1e-5)
    print("Verified all 90 upstream Git blobs and all five endpoint triplets.")


def seed_statistics(nav, label, report):
    returns, mdd = account_metrics(nav[:, :10])
    shares, won = returns[:5], returns[5:]
    diffs = won - shares
    expectation(label + " means (%)", [shares.mean(), won.mean()], report["mean"])
    expectation(label + " paired difference (pp)", diffs.mean(), report["gain"])
    check(np.count_nonzero(diffs > 0) == 5, "A matched pair did not improve: " + label)
    if "mdd" in report:
        expectation(label + " mean maximum drawdowns (%)", [mdd[:5].mean(), mdd[5:].mean()], report["mdd"])
    if "sd" in report:
        expectation(label + " between-run SD (pp)", [shares.std(ddof=1), won.std(ddof=1)], report["sd"])
    if "ci" in report:
        radius = T_DF4 * diffs.std(ddof=1) / np.sqrt(5)
        expectation(label + " paired t 95% CI (pp)", [diffs.mean()-radius, diffs.mean()+radius], report["ci"])


def check_celltrion_sensitivity():
    accounts = rows(DATA / "early_strict_endpoints.csv")
    check([int(row["seed"]) for row in accounts] == SEEDS, "Missing Celltrion sensitivity seed")
    columns = ("initial_nav_krw", "share_final_nav_krw", "won_final_nav_krw")
    initial, shares, won = np.array([[float(row[column]) for column in columns] for row in accounts]).T
    check((initial == START).all() and (shares > 0).all() and (won > 0).all(), "Invalid strict account endpoints")
    differences = 100 * (won - shares) / initial
    expectation("Celltrion raw-volume rule: paired difference (pp)", differences.mean(), 48.10)
    wins = np.count_nonzero(differences > 0)
    check(wins == 5, "Unexpected win count under the raw-volume rule")
    print("Celltrion raw-volume rule: improved pairs          %d/%d" % (wins, len(accounts)))


def check_policy_selections(records, period, days, expected):
    group = [r for r in records if r["period"] == period]
    # The first date in the original-period ledger records the initial cash balance.
    trade_dates = days[1:] if period == "early" else days
    blocks = [trade_dates[i:i + 63] for i in range(0, len(trade_dates), 63)]
    windows = [(int(block[0]), int(block[-1])) for block in blocks]
    expected_keys = [(seed, i + 1, start, end) for seed in SEEDS for i, (start, end) in enumerate(windows)]
    recorded_keys = [tuple(int(r[k]) for k in ("seed", "fold", "trade_start", "trade_end")) for r in group]
    check(recorded_keys == expected_keys, f"Next-open selection windows differ from account dates: {period}")
    check(all(int(r["validation_start"]) <= int(r["validation_end"]) < int(r["trade_start"]) for r in group),
          f"Validation overlaps trading: {period}")
    for arm in ("share", "won"):
        choices = [r[arm + "_winner"] for r in group]
        counts = [choices.count(name) for name in ("A2C", "PPO2", "DDPG")]
        expectation(f"Next open / {period} {arm} selections (A2C/PPO2/DDPG)", counts, expected[arm], digits=0)
    mismatches = sum(r["share_winner"] != r["won_winner"] for r in group)
    expectation(f"Next open / {period} different algorithms", mismatches, expected["different"], digits=0)


def market_time_interval(log_returns, block=20, draws=20000):
    """Collect a full date-path of synchronous circular blocks for all ten arms."""
    n, k = log_returns.shape
    tiled = np.vstack([log_returns, log_returns[:block]])
    prefix = np.vstack([np.zeros(k), np.cumsum(tiled, axis=0)])
    full, remainder = divmod(n, block)
    rng = np.random.default_rng(20261205 + block)
    differences = np.empty(draws)
    for i in range(0, draws, 250):
        batch = min(250, draws-i)
        starts = rng.integers(n, size=(batch, full + int(remainder > 0)))
        groups = starts[:, :full]
        totals = (prefix[groups+block] - prefix[groups]).sum(axis=1)
        if remainder:
            last = starts[:, -1]
            totals += prefix[last+remainder] - prefix[last]
        performance = np.expm1(totals)
        differences[i:i+batch] = 100 * (performance[:, 5:10] - performance[:, :5]).mean(axis=1)
    return np.quantile(differences, [.025, .975])


def check_close_order_stages():
    path = ROOT / 'Project/post2020/paired_order_training/results/order_pipeline_comparison.json'
    periods = json.loads(path.read_text(encoding='utf-8'))
    arms = ('share_everywhere', 'won_validation_trading', 'won_everywhere')
    for period, published_changes in [('early', [7.95, 38.16]), ('late', [31.86, 1.12])]:
        experiment = periods[period]
        records = experiment['pairs']
        check([r['seed'] for r in records] == SEEDS, 'Unexpected supplementary close-price seed order')
        returns = np.array([[r[a] for a in arms] for r in records])
        means = [experiment['mean_returns_pct'][a] for a in arms]
        np.testing.assert_allclose(returns.mean(axis=0), means, rtol=0, atol=1e-9)
        changes = np.diff(returns, axis=1)
        expectation('Supplementary close / ' + period + ' adjacent changes (pp)', changes.mean(axis=0), published_changes)
        for values, effect in zip(changes.T, ('execution_and_selection_pp', 'training_only_pp')):
            reported = experiment['effects'][effect]
            margin = T_DF4 * values.std(ddof=1) / np.sqrt(len(values))
            np.testing.assert_allclose(values.mean() + np.array([-margin, margin]), reported['ci95_pp'], rtol=0, atol=1e-9)
            check(int((values > 0).sum()) == reported['improved_pairs'], 'Incorrect close-price pair count')


def check_open_order_stages(period, dates, base_nav, old_picks):
    arms = ('share', 'fixed', 'reselected', 'won')
    columns = [f'{stage}_{seed}' for seed in SEEDS for stage in arms[1:3]]
    new_dates, new_nav = trajectories('open_cross_' + period, period, columns)
    np.testing.assert_array_equal(new_dates, dates)
    accounts = [base_nav[:, :5], new_nav[:, 0::2], new_nav[:, 1::2], base_nav[:, 5:10]]
    records = [r for r in rows(ROOT / 'reports/next-open-crossover-by-seed.csv') if r['period'] == period]
    check([int(r['seed']) for r in records] == SEEDS, 'Unexpected crossover seed order: ' + period)
    stage_returns = []
    for arm, nav in zip(arms, accounts):
        returns, drawdowns = account_metrics(nav)
        stage_returns.append(returns)
        for metric, actual in [('return_pct', returns), ('mdd_pct', drawdowns)]:
            published = [float(r[f'{arm}_{metric}']) for r in records]
            np.testing.assert_allclose(actual, published, rtol=0, atol=1e-8)
    adjacent = np.diff(stage_returns, axis=0)
    np.testing.assert_allclose(adjacent.sum(axis=0), stage_returns[-1] - stage_returns[0], rtol=0, atol=1e-9)
    if period == 'early':
        endpoints, effects, different = [60.49, 56.50, 66.90, 107.25], [-3.99, 10.41, 40.35], 37
    else:
        endpoints, effects, different = [10.72, 49.31, 40.84, 38.41], [38.59, -8.47, -2.43], 40
    expectation(f'Next-open crossover / {period} mean returns (%)', np.mean(stage_returns, axis=1), endpoints)
    expectation(f'Next-open crossover / {period} adjacent changes (pp)', adjacent.mean(axis=1), effects)
    for label, gains in zip(('new order rule', 'new validation', 'new training'), adjacent):
        mean = gains.mean()
        margin = T_DF4 * gains.std(ddof=1) / np.sqrt(len(gains))
        print(f'Next-open crossover / {period} / {label}: {mean:+.2f} pp '
              f'[{mean-margin:+.2f}, {mean+margin:+.2f}], {np.count_nonzero(gains > 0)}/5')

    published = [r for r in old_picks if r['period'] == period]
    picks = [r for r in rows(DATA / 'open_cross_selections.csv') if r['period'] == period]
    check(len(picks) == len(published), 'Missing crossover selection windows: ' + period)
    keys = ('seed', 'fold', 'validation_start', 'validation_end', 'trade_start', 'trade_end')
    for base, cross in zip(published, picks):
        check(all(base[k] == cross[k] for k in keys), 'Crossover validation/trading calendar mismatch')
        for old_name, new_name in [('share_winner', 'fixed_winner'), ('won_winner', 'won_winner')]:
            check(base[old_name].replace('PPO2', 'PPO') == cross[new_name], 'Frozen control policy mismatch')
        # Mirror the published Sharpe selection rule, including ties and undefined scores.
        ppo, a2c, ddpg = [float(cross['validation_score_' + name]) for name in ('PPO', 'A2C', 'DDPG')]
        winner = 'DDPG'
        if ppo >= a2c and ppo >= ddpg:
            winner = 'PPO'
        elif a2c > ppo and a2c > ddpg:
            winner = 'A2C'
        check(cross['reselected_winner'] == winner, 'Reselected policy differs from archived validation scores')
    check(sum(p['fixed_winner'] != p['reselected_winner'] for p in picks) == different,
          'Unexpected number of changes from KRW revalidation: ' + period)
    print(f'Next-open crossover / {period}: checked {len(picks)} selections and all 20 accounts')


def run_tests(online):
    check_integrity()
    author_endpoints(online)
    check_close_order_stages()
    _, independent = trajectories("independent_close", "notebook", ["batch%d_run%d" % (g, r)
        for g in (1, 2) for r in range(1, 6)])
    independent_gains, _ = account_metrics(independent)
    expectation("Independent TF runs: 2 groups and combined mean (%)",
                [independent_gains[:5].mean(), independent_gains[5:].mean(), independent_gains.mean()],
                [58.38, 74.25, 66.31])
    expectation("Independent TF groups: sample SD (pp)",
                [independent_gains[:5].std(ddof=1), independent_gains[5:].std(ddof=1)], [34.68, 7.06])
    expectation("Independent TF runs: ten-run sample SD (pp)", independent_gains.std(ddof=1), 25.04)
    _, close_nav = trajectories("notebook_close", "notebook", PAIR_COLS)
    seed_statistics(close_nav, "Notebook close", dict(mean=[58.41,104.36], gain=45.95,
                    mdd=[-33.24,-34.72], sd=[14.09,20.84], ci=[7.32,84.58]))

    reference = {
        "early": dict(mean=[60.49,107.25], gain=46.76, sd=[19.84,21.79], ci=[1.93,91.60], mdd=[-33.20,-34.96],
                      hold=67.61, sharpe=[0.66,1.06], yearly=(5,5), time=[-21.10,150.98],
                      high=[73.62,31.50], fee=dict(mean=[51.69,91.45], gain=39.76),
                      selections=dict(share=[29,30,31], won=[32,31,27], different=57)),
        "late": dict(mean=[10.72,38.41], gain=27.70, sd=[17.58,10.99], ci=[5.56,49.83], mdd=[-29.51,-23.62],
                     hold=90.04, sharpe=[0.20,0.52], yearly=(5,6), time=[-9.82,73.09],
                     high=[68.47,30.42], fee=dict(mean=[7.96,34.51], gain=26.55),
                     selections=dict(share=[36,28,41], won=[31,31,43], different=58))
    }
    notionals = rows(DATA / "purchase_krw_by_price_group.csv")
    check(len(notionals) == 20, "Expected two periods x two arms x five purchase totals")
    selections = rows(DATA / "next_open_policy_selections.csv")
    check(len(selections) == len(SEEDS) * (18 + 21), "Expected 195 matched next-open policy selections")
    for period, ref in reference.items():
        days, nav = trajectories("open_" + period + "_10bp", period, PAIR_COLS + ["hold"])
        check_policy_selections(selections, period, days, ref["selections"])
        check_open_order_stages(period, days, nav, selections)
        label = "Next open / " + period
        seed_statistics(nav, label, ref)
        expectation(label + " hold (%)", account_metrics(nav[:, -1:])[0], ref["hold"])
        daily = np.diff(np.log(np.vstack([np.full(nav.shape[1], START), nav])), axis=0)
        simple = np.expm1(daily)
        sharpe = simple.mean(axis=0) / simple.std(axis=0, ddof=1) * np.sqrt(252)
        expectation(label + " annual Sharpe (zero rate)", [sharpe[:5].mean(), sharpe[5:10].mean()], ref["sharpe"])
        years = days // 10000
        diff_by_year = {}
        for year in np.unique(years):
            annual = 100 * np.expm1(daily[years == year].sum(axis=0))
            diff_by_year[int(year)] = annual[5:10].mean() - annual[:5].mean()
        check((sum(n>0 for n in diff_by_year.values()),len(diff_by_year)) == ref["yearly"], "Annual tally: " + period)
        print(label + " years with gains: %s/%s" % ref["yearly"])
        if period == "late":
            expectation("Calendar 2022 difference (pp)", diff_by_year[2022], -4.14)
        expectation(label + " 20-day block 95% CI (pp)", market_time_interval(daily[:, :10]), ref["time"])
        high = []
        for arm in ("share", "won"):
            group = [r for r in notionals if r["period"] == period and r["arm"] == arm]
            check([int(r["seed"]) for r in group] == SEEDS, "Missing purchase-notional seed")
            sums = np.array([[float(r[k]) for k in ("low_10","middle_10","high_10")] for r in group])
            check((sums >= 0).all() and (sums.sum(axis=1) > 0).all(), "Malformed buy totals")
            high.append(np.mean(100 * sums[:, 2] / sums.sum(axis=1)))
        expectation(label + " highest 10 buy shares (%)", high, ref["high"])
        _, fee_nav = trajectories("open_" + period + "_30bp", period, PAIR_COLS)
        seed_statistics(fee_nav, label + " fee 0.30%", ref["fee"])
    check_celltrion_sensitivity()
    from export_next_open_diagnostics import year_ends
    check((ROOT / 'reports/next-open-year-ends.csv').read_text(encoding='utf-8') == year_ends(),
          'Calendar-year table differs from the archived daily accounts')
    print('Verified all calendar-year rows from the daily next-open accounts.')
    sys.path.insert(0, str(ROOT / "scripts"))
    from summarize_open_crossover import verify_intervals
    verify_intervals()
    paired = ROOT / "Project/post2020/paired_order_training"
    for label, script in (
        ("Fixed algorithms and validation selection", paired / "next_open/single_policy_ablation/check_results.py"),
        ("PPO2 discount comparison", paired / "ppo_discount/check_summary.py"),
    ):
        subprocess.run([sys.executable, str(script)], check=True, stdout=subprocess.DEVNULL)
        print(f"{label}: verified from the published daily accounts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-author-files", action="store_true",
                        help="also retrieve and verify all 90 public author CSV blobs")
    args = parser.parse_args()
    try:
        run_tests(args.check_author_files)
    except (OSError, ValueError, KeyError, AssertionError) as error:
        sys.exit("Verification failed: " + str(error))
    print("All report checks passed.")
