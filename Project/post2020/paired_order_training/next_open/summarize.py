"""Independently reconcile next-opening trades, then compare matched portfolio returns."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PANEL = HERE.parents[3] / "data" / "post2020" / "panel.csv"
SEEDS = (84217, 156419, 237467, 318721, 409261)
CASES = ("early_strict", "early_sensitivity", "late_strict")
DATES = {"early": (20160104, 20200813, 1134), "late": (20200901, 20251230, 1307)}
INITIAL = 1e9
FEE = .001
T_975_DF4 = 2.7764451051977987


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reference_prices():
    prices = {}
    with PANEL.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            date = int(row["datadate"])
            if any(lo <= date <= hi for lo, hi, _ in DATES.values()):
                price = float(row["open"] or "nan")
                prices.setdefault(date, []).append(
                    (int(row["tic"]), price if np.isfinite(price) else 0., float(row["adjcp"]), float(row["volume"])))
    dates = np.array(sorted(prices))
    panel = np.array([sorted(prices[d]) for d in dates])
    assert panel.shape == (len(dates), 30, 4)
    assert np.all(panel[:, :, 0] == panel[0, :, 0])
    verified = ast.literal_eval((HERE / "celltrion_naver_20150901_20180209.txt").read_bytes()
                                .decode("euc-kr", errors="replace").strip())
    verified_dates = {int(row[0]) for row in verified[1:] if row and row[1] > 0 and row[5] > 0}
    assert verified_dates
    strict = (panel[:, :, 1] > 0) & (panel[:, :, 3] > 0)
    corrected = strict.copy()
    col = np.flatnonzero(panel[0, :, 0] == 68270).item()
    corrected[:, col] |= np.isin(dates, list(verified_dates)) & (panel[:, col, 1] > 0)
    tape = {}
    for period, (lo, hi, _) in DATES.items():
        mask = (dates >= lo) & (dates <= hi)
        for mode, allowed in (("strict", strict), ("sensitivity", corrected)):
            tape[period + "_" + mode] = dates[mask], panel[mask, :, 1], panel[mask, :, 2], allowed[mask]
    return tape


def summarize_five(values):
    assert len(values) == 5
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half_width = T_975_DF4 * sd / len(values)**.5
    return dict(mean=mean, sample_sd=sd, ci95=[mean-half_width, mean+half_width])


def buy_and_hold(tape, entry_date):
    dates, opens, closes, tradable = tape
    entry = np.flatnonzero(dates == entry_date).item()
    assert tradable[entry].all()
    units = np.floor(INITIAL / opens.shape[1] / (opens[entry] * (1 + FEE)))
    cash = INITIAL - np.dot(units, opens[entry]) * (1 + FEE)
    assert cash >= 0
    nav = np.r_[INITIAL, np.full(entry, INITIAL), cash + np.dot(closes[entry:], units)]
    return dict(first_buy_date=entry_date, return_pct=float(100 * (nav[-1] / INITIAL - 1)),
                mdd_pct=float(100 * (nav / np.maximum.accumulate(nav) - 1).min()))


def verify_account(case, arm, seed, tape):
    stem = RESULTS / case / arm / ("seed_%d" % seed)
    record = read(stem.with_suffix(".json"))
    period, scenario = case.split("_")
    assert (record["period"], record["scenario"], record["arm"], record["seed"]) == (period, scenario, arm, seed)
    dates, opens, closes, allowed = tape
    lo, hi, count = DATES[period]
    assert (dates[0], dates[-1], len(dates)) == (lo, hi, count)
    ledger = stem.with_suffix(".npz")
    assert hashlib.sha256(ledger.read_bytes()).hexdigest() == record["daily_sha256"]
    with np.load(str(ledger), allow_pickle=False) as data:
        np.testing.assert_array_equal(dates, data["dates"])
        nav, cash, shares = data["nav"], data["cash"], data["shares"]
        fills, fees, risk, tradable = data["fills"], data["fees"], data["risk"].astype(bool), data["tradable"].astype(bool)
    assert nav.shape == cash.shape == risk.shape == fees.shape == (count,)
    assert shares.shape == fills.shape == tradable.shape == opens.shape
    np.testing.assert_array_equal(tradable, allowed)
    assert np.isfinite(nav).all() and (nav > 0).all() and (cash >= -.01).all()
    assert np.all(shares >= 0) and np.all(fills == np.rint(fills))
    assert not np.any(fills[~tradable])
    assert not np.any(shares[risk][tradable[risk]])
    if period == "early":
        assert nav[0] == INITIAL and not np.any(fills[0])
    np.testing.assert_array_equal(shares, np.cumsum(fills, axis=0))
    settled = fills * opens
    np.testing.assert_allclose(fees, np.abs(settled).sum(axis=1) * FEE, rtol=0, atol=.01)
    np.testing.assert_allclose(cash, INITIAL - np.cumsum(settled.sum(axis=1) + fees), rtol=0, atol=.03)
    np.testing.assert_allclose(nav, cash + np.einsum("ij,ij->i", shares, closes), rtol=0, atol=.01)
    with_initial = np.r_[INITIAL, nav]
    returns = 100 * (nav[-1] / INITIAL - 1)
    drawdown = 100 * np.min(with_initial / np.maximum.accumulate(with_initial) - 1)
    np.testing.assert_allclose((returns, drawdown), [record["metrics"][k] for k in ("return_pct", "mdd_pct")],
                               rtol=0, atol=1e-9)
    return float(returns), float(drawdown)


def aggregate():
    tape = reference_prices()
    prior = read(HERE.parent / "results" / "order_pipeline_comparison.json")
    summary = dict(seeds=SEEDS, initial_equity_krw=INITIAL, commission_each_side=FEE,
                   primary_cases={"early": "early_sensitivity", "late": "late_strict"},
                   tradability="early_sensitivity uses the published panel with the Celltrion mask corrected "
                               "using independently sourced positive Naver opening and volume. early_strict "
                               "is the raw-volume robustness check. Both use published panel execution prices.",
                   early_volume_source="https://api.finance.naver.com/siseJson.naver?symbol=068270&requestType=1&startTime=20150901&endTime=20180209&timeframe=day",
                   interval="Two-sided paired Student t interval (df=4) across seeds on each fixed market path.",
                   standard_deviation="Sample standard deviation of final cumulative returns across five seeds.",
                   cases={})
    all_pairs = []
    for case in CASES:
        period, _ = case.split("_")
        rows = []
        for seed in SEEDS:
            share, share_mdd = verify_account(case, "share", seed, tape[case])
            won, won_mdd = verify_account(case, "won", seed, tape[case])
            rows.append(dict(case=case, seed=seed, share_return_pct=share, won_return_pct=won,
                             change_pp=won-share, share_mdd_pct=share_mdd, won_mdd_pct=won_mdd))
        arms = {}
        for arm in ("share", "won"):
            gains = summarize_five([row[arm + "_return_pct"] for row in rows])
            arms[arm] = dict(mean_return_pct=gains["mean"], sample_sd_pp=gains["sample_sd"],
                             mean_return_ci95_pct=gains["ci95"],
                             mean_mdd_pct=statistics.mean(row[arm + "_mdd_pct"] for row in rows))
        diffs = [row["change_pp"] for row in rows]
        effect = summarize_five(diffs)
        lo, hi, days = DATES[period]
        summary["cases"][case] = dict(first=lo, last=hi, sessions=days, arms=arms,
            delta={k: arms["won"][k]-arms["share"][k] for k in ("mean_return_pct","sample_sd_pp","mean_mdd_pct")},
            paired_return_difference_ci95_pp=effect["ci95"], improved_pairs=sum(x > 0 for x in diffs),
            tied_pairs=sum(x == 0 for x in diffs), original_close_paired_effect=prior[period]["effects"]["entire_protocol_pp"],
            pairs=rows)
        if case == summary["primary_cases"][period]:
            first_buy = 20160105 if period == "early" else 20200901
            summary["cases"][case]["equal_initial_won_buy_and_hold"] = buy_and_hold(tape[case], first_buy)
        all_pairs.extend(rows)
    temp = RESULTS / "paired.csv.tmp"
    with temp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_pairs[0]))
        writer.writeheader()
        writer.writerows(all_pairs)
    temp.replace(RESULTS / "paired.csv")
    temp = RESULTS / "summary.json.tmp"
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(RESULTS / "summary.json")
    return summary


if __name__ == "__main__":
    for case, values in aggregate()["cases"].items():
        print(case, values["arms"], values["delta"], values["paired_return_difference_ci95_pp"], values["improved_pairs"])
