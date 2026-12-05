"""Decompose two paired next-open tests using their original fills and adjusted prices."""
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NEXT_OPEN = HERE.parent / "next_open"
sys.path.insert(0, str(NEXT_OPEN))
import summarize as original

FEE = original.FEE
INITIAL = original.INITIAL
RATES = (.001, .002, .003)


def stock_ledger(case, arm, seed, tape):
    # This includes hash, price eligibility, fill/cash balance, NAV and fee reconciliation.
    base_return, _ = original.verify_account(case, arm, seed, tape)
    path = original.RESULTS / case / arm / ("seed_%d.npz" % seed)
    with np.load(path, allow_pickle=False) as data:
        _, opens, closes, _ = tape
        trades = data["fills"] * opens
        # The first evaluation date has no preceding close in this sliced tape.
        # Price-rank the 30 stocks at t-1. The stable sorted ticker order resolves ties.
        price_order = np.argsort(closes[:-1], axis=1, kind="mergesort")
        acquisitions = np.maximum(trades[1:], 0)
        sorted_buys = np.take_along_axis(acquisitions, price_order, axis=1)
        thirds = sorted_buys.reshape(len(sorted_buys), 3, 10).sum(axis=(0, 2))
        np.testing.assert_allclose(thirds.sum(), acquisitions.sum(), rtol=1e-12)
        daily_turnover = np.abs(trades).sum(axis=1)
        turnover = np.abs(trades).sum(axis=0)
        gross = data["shares"][-1] * closes[-1] - trades.sum(axis=0)
        net = gross - turnover * FEE
        np.testing.assert_allclose(net.sum(), data["nav"][-1] - INITIAL, rtol=0, atol=.05)
        np.testing.assert_allclose(100 * net.sum() / INITIAL, base_return, rtol=0, atol=1e-7)
        settings = {}
        for rate in RATES:
            surcharge = (rate - FEE) * np.cumsum(daily_turnover)
            nav = np.r_[INITIAL, data["nav"] - surcharge]
            cash = data["cash"] - surcharge
            settings[str(rate)] = dict(return_pct=float(100 * (nav[-1] / INITIAL - 1)),
                                       days_cash_would_be_negative=int((cash < -.01).sum()))
    return net * 100 / INITIAL, turnover.sum() / INITIAL, settings, 100 * thirds / thirds.sum()


def inspect_case(case, tape, tickers):
    pairs = []
    for seed in original.SEEDS:
        pair = {arm: stock_ledger(case, arm, seed, tape) for arm in ("share", "won")}
        pairs.append(pair)
    accounted = np.array([p["won"][0] - p["share"][0] for p in pairs])
    effects = np.mean(accounted, axis=0)
    ranking = np.argsort(effects)[::-1]
    removed = {}
    for count in (1, 3):
        remaining = accounted[:, ranking[count:]].sum(axis=1)
        removed[str(count)] = dict(mean_residual_difference_pp=float(remaining.mean()),
                                   positive_seed_pairs=int((remaining > 0).sum()))
    rate_out = {}
    for rate in RATES:
        arms = {arm: np.array([p[arm][2][str(rate)]["return_pct"] for p in pairs])
                for arm in ("share", "won")}
        delta = arms["won"] - arms["share"]
        if rate == FEE:
            np.testing.assert_allclose(delta, accounted.sum(axis=1), rtol=0, atol=1e-7)
        rate_out[str(rate)] = dict(share_mean_return_pct=float(arms["share"].mean()),
                                   won_mean_return_pct=float(arms["won"].mean()),
                                   mean_paired_gain_pp=float(delta.mean()),
                                   positive_pairs=int((delta > 0).sum()),
                                   gains_by_seed_pp=delta.tolist(),
                                   trials_with_any_negative_cash={
                                       arm: sum(p[arm][2][str(rate)]["days_cash_would_be_negative"] > 0
                                                for p in pairs) for arm in arms})
    return dict(mean_gross_turnover_as_multiple_of_initial={
                    arm: float(np.mean([p[arm][1] for p in pairs])) for arm in ("share", "won")},
                purchase_notional_pct_by_prev_close_tercile={
                    arm: dict(zip(("lowest_10", "middle_10", "highest_10"), np.mean(
                        [p[arm][3] for p in pairs], axis=0).tolist())) for arm in ("share", "won")},
                fixed_fills_cost_scenarios=rate_out,
                positive_stock_contributions=int((effects > 0).sum()),
                signed_stock_contributions_pp=[
                    dict(ticker=tickers[j]["ticker"], name=tickers[j]["name"], gain_pp=float(effects[j]))
                    for j in ranking],
                excluding_observed_top_contributors=removed)


def main():
    tape = original.reference_prices()
    meta = original.read(original.PANEL.with_name("metadata.json"))
    tickers = sorted(meta["tickers"], key=lambda stock: int(stock["ticker"]))
    assert len(tickers) == len({t["ticker"] for t in tickers}) == 30
    summary = original.read(original.RESULTS / "summary.json")
    cases = {case: inspect_case(case, tape[case], tickers) for case in
             (summary["primary_cases"]["early"], summary["primary_cases"]["late"])}
    result = dict(
        seeds=original.SEEDS, initial_krw=INITIAL, baseline_fee_each_side=FEE,
        interpretation={"cost_scenarios": "Each archived fill and model selection is held fixed. Extra costs "
                        "are debited arithmetically. There is no cash constraint re-optimization, policy feedback, "
                        "market impact, or re-selection. Negative imputed balances prevent interpretation "
                        "as self-financing strategy replays.",
                        "stock_contribution": "Terminal marked position minus signed open execution values minus "
                        "attributed fees, in percentage points of initial NAV; pair won minus share, mean "
                        "over five pairs. Excluding the largest contributions is an ex post decomposition, "
                        "without retraining, excluding a stock before trading, or reallocating cash.",
                        "purchase_terciles": "Daily ranking on prior adjusted close; groups of ten stocks. "
                        "Sum actual positive fills at the next open, divide by all purchases per seed, then "
                        "average five ratios. Omit the first date of each evaluation panel to retain a previous "
                        "close inside the slice. Prices are those of the adjusted simulation panel."},
        cases=cases)
    target = HERE / "results.json"
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                      encoding="utf-8")
    for case, info in cases.items():
        print(case, info["positive_stock_contributions"], info["signed_stock_contributions_pp"][:3],
              info["excluding_observed_top_contributors"], info["purchase_notional_pct_by_prev_close_tercile"],
              info["fixed_fills_cost_scenarios"])


if __name__ == "__main__":
    main()
