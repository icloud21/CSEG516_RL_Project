"""Resample common dates across matched net-equity series and audit calendar-year gains."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from summarize import FEE, INITIAL, RESULTS, SEEDS, read, reference_prices


BLOCKS = (10, 20, 60)
DRAWS = 20000
RNG_SEED = 20261205


def daily_ledger(case, arm, seed, dates):
    stem = RESULTS / case / arm / ("seed_%d" % seed)
    expected = read(stem.with_suffix(".json"))
    ledger = stem.with_suffix(".npz")
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == expected["daily_sha256"]
    with np.load(ledger, allow_pickle=False) as data:
        np.testing.assert_array_equal(dates, data["dates"])
        nav = data["nav"]
    log_daily = np.diff(np.log(np.r_[INITIAL, nav]))
    np.testing.assert_allclose(100 * np.expm1(log_daily.sum()), expected["metrics"]["return_pct"])
    return log_daily


def passive(tape, date):
    dates, opens, closes, tradable = tape
    i = np.flatnonzero(dates == date).item()
    assert tradable[i].all()
    units = np.floor(INITIAL / opens.shape[1] / (opens[i] * (1 + FEE)))
    cash = INITIAL - opens[i] @ units * (1 + FEE)
    nav = np.r_[np.full(i + 1, INITIAL), cash + closes[i:] @ units]
    assert len(nav) == 1 + len(dates)
    return np.diff(np.log(nav))


def effect(wealth_logs):
    # Columns are the five share series, the corresponding won series, then passive holding.
    s, w, b = wealth_logs[..., :5], wealth_logs[..., 5:10], wealth_logs[..., 10]
    return np.stack([100 * (np.expm1(w) - np.expm1(s)).mean(axis=-1),
                     100 * (np.expm1(w).mean(axis=-1) - np.expm1(b)),
                     100 * (w-s).mean(axis=-1)], axis=-1)


def bootstrap(daily, block):
    n, k = daily.shape
    # The prefix sums allow exact synchronous sampling in blocks without materializing all days.
    prefix = np.vstack([np.zeros(k), np.cumsum(np.vstack([daily, daily[:block]]), axis=0)])
    full, short = divmod(n, block)
    rng = np.random.default_rng(RNG_SEED + block)
    draws = np.empty((DRAWS, 3))
    for i in range(0, DRAWS, 250):
        start = rng.integers(0, n, size=(min(250, DRAWS - i), full + int(short > 0)))
        complete = start[:, :full]
        total = (prefix[complete+block] - prefix[complete]).sum(axis=1)
        if short:
            total += prefix[start[:, -1]+short] - prefix[start[:, -1]]
        if i == 0:
            index = ((start[0, :, None] + np.arange(block)) % n).ravel()[:n]
            np.testing.assert_allclose(total[0], daily[index].sum(axis=0), atol=1e-10)
        draws[i:i+len(start)] = effect(total)
    draws[:, 2] *= 252/n
    ci = np.quantile(draws, [.025, .975], axis=0).T
    return dict(won_minus_share_return_pp=ci[0].tolist(),
                won_minus_hold_return_pp=ci[1].tolist(),
                annualized_log_difference=ci[2].tolist())


def summarize_case(case, tape, ref):
    dates = tape[0]
    daily = np.column_stack([daily_ledger(case, arm, seed, dates)
                             for arm in ("share","won") for seed in SEEDS]
                            + [passive(tape, ref["equal_initial_won_buy_and_hold"]["first_buy_date"])])
    wealth = daily.sum(axis=0)
    cumulative = 100 * np.expm1(wealth)
    observed = effect(wealth)
    seed_differences = cumulative[5:10] - cumulative[:5]
    nonzero_signs = np.sign(seed_differences[seed_differences != 0])
    null_sign_sums = [abs(sum(signs)) for signs in itertools.product((-1, 1), repeat=len(nonzero_signs))]
    sign_p = np.mean(np.asarray(null_sign_sums) >= abs(nonzero_signs.sum()))
    np.testing.assert_allclose([cumulative[:5].mean(), cumulative[5:10].mean(), cumulative[10]],
                               [ref["arms"]["share"]["mean_return_pct"], ref["arms"]["won"]["mean_return_pct"],
                                ref["equal_initial_won_buy_and_hold"]["return_pct"]])
    years = dates//10000
    by_year = []
    for year in np.unique(years):
        included = years == year
        annual_logs = daily[included].sum(axis=0)
        ret = 100*np.expm1(annual_logs)
        remaining = effect(wealth - annual_logs)[0]
        by_year.append(dict(year=int(year), first=int(dates[included][0]), last=int(dates[included][-1]),
                            sessions=int(included.sum()), share_return_pct=float(ret[:5].mean()),
                            won_return_pct=float(ret[5:10].mean()), hold_return_pct=float(ret[10]),
                            mean_diff_pp=float(effect(annual_logs)[0]),
                            average_log_wealth_contribution=float(effect(annual_logs)[2]),
                            leave_this_year_out_cumulative_diff_pp=float(remaining)))
    np.testing.assert_allclose(sum(y["average_log_wealth_contribution"] for y in by_year), observed[2])
    simple_daily = np.expm1(daily)
    sharpes = simple_daily.mean(axis=0) / simple_daily.std(axis=0, ddof=1) * np.sqrt(252)
    vols = simple_daily.std(axis=0, ddof=1) * np.sqrt(252)*100
    return dict(sessions=len(dates), first=int(dates[0]), last=int(dates[-1]),
                won_minus_share_return_pp=float(observed[0]), won_minus_hold_return_pp=float(observed[1]),
                annualized_log_difference=float(observed[2]*252/len(dates)),
                fixed_dates_seed_pairs=dict(positive=int(sum(nonzero_signs > 0)),
                     negative=int(sum(nonzero_signs < 0)), two_sided_exact_sign_p=float(sign_p),
                     min_mean_difference_omitting_one_seed_pp=float(np.min(
                         (seed_differences.sum()-seed_differences)/(len(SEEDS)-1)))),
                risk=dict(mean_sharpe_no_rf={k:float(v) for k,v in
                          zip(("share","won","hold"), (sharpes[:5].mean(),sharpes[5:10].mean(),sharpes[10]))},
                          mean_annualized_volatility_pct={k:float(v) for k,v in
                          zip(("share","won","hold"), (vols[:5].mean(),vols[5:10].mean(),vols[10]))}),
                calendar_years=by_year, time_ci95={b:bootstrap(daily, b) for b in BLOCKS})


if __name__ == "__main__":
    source = read(RESULTS / "summary.json")
    tapes = reference_prices()
    cases = {case:summarize_case(case, tapes[case], source["cases"][case])
             for case in source["primary_cases"].values()}
    output = dict(seed=RNG_SEED, bootstrap_draws=DRAWS, block_lengths=BLOCKS,
                  method="Circular fixed-length blocks of paired dates; percentile 95% interval. "
                         "Fixed five seed pairs; resampling tests sensitivity to the observed daily path. "
                         "The daily paths are not refit and historical market regimes need not recur.",
                  annualized_log_difference="100 x 252 x mean of daily won minus share log returns across all seeds and dates.",
                  calendar_years="Calendar-year own-account returns from the previous close, including partial boundary years. "
                                 "Omission compounds recorded daily returns outside that year; models are not refit.",
                  sign_test="Conditional on the fixed market path; null assumes independent five seed pairs with win probability 1/2. "
                            "Two-sided exact sign test, with zero differences omitted.",
                  source="https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data",
                  cases=cases)
    target = RESULTS / "market_robustness.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(output, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(target)
    for case, values in cases.items():
        print(case, values)
