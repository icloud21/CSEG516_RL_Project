"""Calendar-year returns, the first differing fill, and the 2025 equity exposure.

The year-end table uses only the public daily NAV files. To also check the order
and exposure evidence, first replay the saved models, then run with --replayed.
Use --write to regenerate the released tables instead of checking them.
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from verify_report import PAIR_COLS, SEEDS, START, check_integrity, trajectories

REPO = Path(__file__).resolve().parents[1]
REPORTS = REPO / "reports"
N = len(SEEDS)
FEE = 0.001


def year_ends():
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["period", "first_session", "last_session", "sessions",
                     "share_year_return_pct", "won_year_return_pct", "hold_year_return_pct",
                     "share_cumulative_pct", "won_cumulative_pct", "hold_cumulative_pct",
                     "cumulative_won_minus_hold_pp", "change_in_cumulative_gap_pp"])
    for period in ("early", "late"):
        days, nav = trajectories(f"open_{period}_10bp", period, PAIR_COLS + ["hold"])
        previous = np.full(nav.shape[1], START)
        previous_gap = 0.0
        for year in np.unique(days // 10000):
            idx = np.flatnonzero(days // 10000 == year)
            end = nav[idx[-1]]
            annual = 100 * (end / previous - 1)
            total = 100 * (end / START - 1)
            gap = total[N:2*N].mean() - total[-1]
            values = [annual[:N].mean(), annual[N:2*N].mean(), annual[-1],
                      total[:N].mean(), total[N:2*N].mean(), total[-1], gap, gap - previous_gap]
            writer.writerow([period, days[idx[0]], days[idx[-1]], len(idx),
                             *[f"{x:.6f}" for x in values]])
            previous, previous_gap = end, gap
    return output.getvalue()


def panel_quotes(panel, trading_day, expected_sha):
    if hashlib.sha256(panel.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("Adjusted-price panel differs from the replay inputs")
    # Only two dates are needed. Keep the previous record per stock as we read.
    quotes = {}
    with panel.open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src):
            day = int(row["datadate"])
            if day > trading_day:
                break
            ticker = int(row["tic"])
            if day < trading_day:
                quotes[ticker] = [day, float(row["adjcp"])]
            else:
                quotes[ticker].append(float(row["open"]))
    tickers = sorted(quotes)
    if len(tickers) != 30 or any(len(quotes[t]) != 3 for t in tickers):
        raise ValueError("Incomplete prior closes or opening prices")
    prior, closes, opens = np.array([quotes[t] for t in tickers]).T
    if len(set(prior)) != 1:
        raise ValueError("Mismatched decision dates across stocks")
    return int(prior[0]), tickers, closes, opens


def replay_diagnostics(results, panel):
    dates, reference = trajectories("open_late_10bp", "late", PAIR_COLS + ["hold"])
    final_year = dates // 10000 == 2025
    first_fills, winners, cash, exposure = {}, {}, {}, {}
    panel_hash = json.loads((REPO / "data/post2020/metadata.json").read_text())["panel_sha256"]
    for column, label in enumerate(PAIR_COLS):
        arm, seed = label.split("_")
        path = results / "late_strict" / arm / f"seed_{seed}.npz"
        meta = json.loads(path.with_suffix(".json").read_text())
        if (meta["market_sha256"] != panel_hash or
                hashlib.sha256(path.read_bytes()).hexdigest() != meta["daily_sha256"]):
            raise ValueError(f"Market or account checksum differs for {label}")
        with np.load(path, allow_pickle=False) as daily:
            np.testing.assert_array_equal(daily["dates"], dates)
            np.testing.assert_allclose(daily["nav"], reference[:, column], rtol=0, atol=0.01)
            invested = 100 * (1 - daily["cash"][final_year] / daily["nav"][final_year])
            empty = np.all(daily["shares"][final_year] == 0, axis=1)
            exposure[label] = dict(mean_closing_invested_pct=round(float(invested.mean()), 6),
                                   full_cash_days=int(empty.sum()),
                                   risk_days=int(daily["risk"][final_year].sum()),
                                   full_cash_and_risk_days=int(np.sum(empty & daily["risk"][final_year])))
            if int(seed) == min(SEEDS):
                if daily["risk"][0] or not np.array_equal(daily["fills"][0], daily["shares"][0]):
                    raise ValueError("Expected a cash-only start and regular first opening")
                first_fills[arm] = daily["fills"][0].copy()
                winners[arm] = meta["folds"][0]["winner"]
                cash[arm] = float(daily["cash"][0])
    trading_day = int(dates[0])
    prior, tickers, closes, opens = panel_quotes(panel, trading_day, panel_hash)
    index = int(np.flatnonzero(first_fills["share"] != first_fills["won"])[0])
    mean_close = np.mean(closes)
    filled = {arm: int(q[index]) for arm, q in first_fills.items()}
    # Both first-day accounts can afford even the maximum possible buy in all 30 names.
    for sizes in (np.full(len(opens), 10), np.floor(10 * mean_close / closes)):
        if (sizes @ opens) * (1 + FEE) >= START:
            raise ValueError("First-day buy sizes could have been constrained by available cash")
    for arm, quantities in first_fills.items():
        np.testing.assert_allclose(START - (quantities @ opens) * (1 + FEE),
                                   cash[arm], rtol=0, atol=0.01)
    possible = [s for s in range(4, 11) if int(np.floor(s * mean_close / closes[index])) == filled["won"]]
    if possible != [filled["share"]]:
        raise ValueError("The two integer signals cannot uniquely be inferred to agree")
    ledger = {}
    for arm, n in filled.items():
        gross = n * opens[index]
        ledger[arm] = dict(policy=winners[arm], inferred_integer_signal=possible[0],
                           filled_adjusted_units=n, gross_krw=round(gross, 2),
                           fee_krw=round(gross * FEE, 2), all_orders_ending_cash_krw=round(cash[arm], 2))
    return dict(
        case_selection="Lowest follow-up seed, first opening, lowest ticker with different filled quantities.",
        seed=min(SEEDS), decision_date=prior, fill_date=trading_day,
        ticker=f"{tickers[index]:06d}", prior_close_krw=round(closes[index], 6),
        prior_market_mean_close_krw=round(mean_close, 6), opening_price_krw=round(opens[index], 6),
        fee_per_side=FEE, first_fill=ledger, calendar_year=2025,
        trading_days=int(final_year.sum()), closing_exposure_by_seed=exposure)


def check_or_write(path, text, write):
    if write:
        with path.open("w", encoding="utf-8", newline="") as dst:
            dst.write(text)
    elif path.read_text(encoding="utf-8") != text:
        raise ValueError(f"Recomputed values differ from {path.name}.")
    print(("Wrote " if write else "Verified ") + path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--replayed", action="store_true", help="Inspect first-day fills and 2025 holdings.")
    parser.add_argument("--results", type=Path, default=REPO / "Project/post2020/paired_order_training/next_open/results")
    parser.add_argument("--panel", type=Path, default=REPO / "data/post2020/panel.csv")
    args = parser.parse_args()
    check_integrity()
    check_or_write(REPORTS / "next-open-year-ends.csv", year_ends(), args.write)
    if args.replayed:
        findings = replay_diagnostics(args.results, args.panel)
        check_or_write(REPORTS / "next-open-replay-diagnostics.json",
                       json.dumps(findings, indent=2, allow_nan=False) + "\n", args.write)
