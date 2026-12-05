"""Cross-check the saved 2022 author's Table 4 states, orders, and daily P&L."""
import argparse
import collections
import csv
import io
import itertools
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "archive_checks"))
from check_orders import MARKET, REV, archive_values, directory, file_text


def load_inputs():
    prices, risk, last_features = {}, {}, []
    with MARKET.open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            d, ticker = int(row["datadate"]), int(row["tic"])
            prices.setdefault(d, {})[ticker] = int(float(row["adjcp"]))
            risk[d] = float(row["turbulence"])
            if d == 20200814:
                last_features.append((ticker, [float(row[key]) for key in ("macd", "rsi", "cci", "adx")]))
    features = np.asarray([r for _, r in sorted(last_features)]).T.flatten()
    with (PAPER.parent / "diagnostics" / "author_kospi_ensemble_nav.csv").open(encoding="utf-8-sig") as f:
        nav = list(csv.DictReader(f))
    return sorted(prices), prices, risk, features, nav


def read(checkout, run, name):
    return file_text(checkout, directory("table4", run) + name)


def cap_bound(coefficients, buys, target, minimum_positive):
    """Extrema at a fixed buy count bound the largest actual integer order."""
    for maximum in range(minimum_positive, 11):
        lo = sum(x * (maximum if x < 0 else minimum_positive) for x in coefficients[:buys])
        hi = sum(x * (maximum if x > 0 else minimum_positive) for x in coefficients[-buys:])
        if lo <= target <= hi:
            return maximum
    raise AssertionError("No fit for a ten-share maximum")


def enumerate_four_buys(ordered_days, prices, rows):
    # An especially sparse archived transition after liquidation, run 3.
    case = next(x for x in rows[2]["flat_start_orders"] if x["trade_date"] == 20180626)
    assert case["buys"] == 4
    d = case["trade_date"]
    next_day = ordered_days[ordered_days.index(d)+1]
    coefficients = {t:1000*prices[next_day][t] - 1001*p for t, p in prices[d].items()}
    target = case["net_pnl_milliwon"]
    pairs = collections.defaultdict(list)
    for i, j in itertools.combinations(sorted(coefficients), 2):
        for n, m in itertools.product(range(4, 11), repeat=2):
            pairs[n*coefficients[i] + m*coefficients[j]].append((i, j, n, m))
    sizes = collections.Counter()
    for price_move, first in pairs.items():
        for i, j, n, m in first:
            for k, l, a, b in pairs.get(target-price_move, ()):
                if j < k:
                    sizes[max(n, m, a, b)] += 1
    assert sum(sizes.values()) == 20
    return {"run": 3, "trade_date": d, "net_pnl_milliwon": target, "buy_count": 4,
            "quantity_bounds": [4, 10], "matching_portfolios_by_largest_order": dict(sorted(sizes.items()))}


def run_check(args):
    checkout, run, dates, prices, risk, features, nav_rows = args
    final = [float(r["last_state"]) for r in csv.DictReader(io.StringIO(read(checkout, run, "kospi_last_state_ensemble_62.csv")))]
    assert len(final) == 181
    expected_prices = [p for _, p in sorted(prices[20200814].items())]
    np.testing.assert_array_equal(final[1:31], expected_prices)
    np.testing.assert_array_equal(np.float32(final[61:]), np.float32(features))
    max_feature_error = float(np.max(np.abs(final[61:] - features)))
    np.testing.assert_array_equal(final[31:61], np.round(final[31:61]))
    equity = final[0] + sum(p * shares for p, shares in zip(expected_prices, final[31:61]))
    np.testing.assert_allclose(equity, float(nav_rows[-1]["run_{}_krw".format(run)]), atol=0.00001, rtol=0)
    trading = [d for d in dates if d > 20151001]
    ref = [risk[d] for d in dates if 20090000 <= d < 20151000]
    risk_q90 = np.quantile(ref, .9)
    stats = dict(dated_transitions=0, replayable_net_pnl=0, rollover_first_rewards=0,
                 distinct_rollover_overnight_marks=0, risk_triggered=0, forced_zero_buys=0,
                 repeated_risk_exact_flat=0, repeated_risk=0, nonrisk_no_trade_cash=0,
                 identifiable_unit_bound=0, bound_assuming_minimum_3=0,
                 bound_assuming_minimum_4=0, identified_flat_start_observations=0)
    flat_starts = []
    for j in range(18):
        iteration = 126 + 63 * j
        v = dates.index(trading[63 * j])
        limit = risk_q90 if np.mean([risk[d] for d in dates[v-62:v+1]]) > risk_q90 else max(ref)
        block = nav_rows[63 * j:63 * (j+1)]
        dd = [int(r["notebook_trade_date"]) for r in block]
        nav = np.asarray([float(r["run_{}_krw".format(run)]) for r in block])
        assert dd == trading[63*j+63:63*j+126]
        name = "kospi_account_{}_trade_ensemble_{}.csv"
        counts = list(csv.DictReader(io.StringIO(read(checkout, run, name.format("tradescnt", iteration)))))
        pnl = archive_values(read(checkout, run, name.format("rewards", iteration)))
        assert len(pnl) == len(counts) == 62
        np.testing.assert_array_equal([int(r["date"]) for r in counts], dd[1:])
        np.testing.assert_allclose(np.diff(nav)[int(j>0):], pnl[int(j>0):], atol=1e-5, rtol=0)
        stats["replayable_net_pnl"] += 62 - int(j > 0)
        if j > 0:
            stats["rollover_first_rewards"] += 1
            stats["distinct_rollover_overnight_marks"] += int(abs(nav[1]-nav[0]-pnl[0]) > 1e-5)
        prev_risk = False
        for i, row in enumerate(counts):
            buy, sell = int(row["buy"]), int(row["sell"])
            assert buy + sell == int(row["trade"])
            stats["dated_transitions"] += 1
            trigger = i != 0 and risk[dd[i]] >= limit
            if trigger:
                stats["risk_triggered"] += 1
                stats["forced_zero_buys"] += int(buy == 0)
                assert buy == 0
                if prev_risk:
                    stats["repeated_risk"] += 1
                    assert sell == 0 and abs(pnl[i]) < 1e-5 and abs(nav[i+1]-nav[i]) < 1e-5
                    stats["repeated_risk_exact_flat"] += 1
            if (j == 0 and i == 0) or prev_risk:
                assert sell == 0
                if buy:
                    stats["identified_flat_start_observations"] += 1
                    now, nxt = prices[dd[i]], prices[dd[i+1]]
                    deltas = sorted(1000*nxt[t] - 1001*now[t] for t in now)
                    target = round(1000*pnl[i])
                    # Each buy is at least one share at these fully cash-funded starts.
                    assert nav[i] > 10 * sum(now.values()) * 1.001
                    for minimum, key in ((1, "identifiable_unit_bound"), (3, "bound_assuming_minimum_3"),
                                         (4, "bound_assuming_minimum_4")):
                        bound = cap_bound(deltas, buy, target, minimum)
                        stats[key] = max(stats[key], bound)
                    flat_starts.append(dict(trade_date=dd[i], buys=buy, net_pnl_milliwon=target))
                elif not trigger:
                    stats["nonrisk_no_trade_cash"] += 1
                    assert abs(pnl[i]) < 1e-5
            prev_risk = trigger
    return dict(run=run, max_raw_feature_difference=max_feature_error, flat_start_orders=flat_starts, **stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path)
    args = parser.parse_args()
    inputs = load_inputs()
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(run_check, [(args.checkout, i, *inputs) for i in range(1, 6)]))
    summary = {"revision": REV, "results": rows, "four_buy_case": enumerate_four_buys(inputs[0], inputs[1], rows)}
    print(json.dumps(summary, indent=2))
    (HERE / "historical_account_checks.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
