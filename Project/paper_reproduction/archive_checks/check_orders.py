"""Check the authors' Table 4 train/validation account logs and first-day fills.

Run with Python 3.7+ and internet access, or pass --checkout to a checkout
of kongminseok/EAASTUDRL at REV. No third-party libraries are required.
"""
import argparse
import csv
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


REV = "7f34003a422470140d7ba94b474bde7ecaae6879"
URL = "https://raw.githubusercontent.com/kongminseok/EAASTUDRL/" + REV + "/"
MARKET = Path(__file__).resolve().parents[3] / "data" / "eaastudrl" / "kospi30_done_data.csv"
TOLERANCE_WON = 0.00001

# Two feasible first-day orders found by solving the one-day P&L equation.
# These exemplify nonuniqueness and do not describe the author's actual orders.
WITNESSES = [
    {810: 6, 90430: 8, 51900: 8, 3550: 4, 51910: 4, 68270: 8, 5935: 7,
     17670: 4, 15760: 5, 3490: 7, 96770: 4, 5380: 4, 660: 8, 10950: 6, 35720: 5},
    {810: 10, 90430: 10, 51900: 6, 3550: 7, 3490: 5, 5930: 5, 36570: 6,
     660: 4, 11200: 4, 12330: 4, 10950: 4, 17670: 7, 10130: 8, 5490: 6, 5380: 5},
]


def file_text(checkout, path):
    if checkout:
        return (checkout / path).read_text(encoding="utf-8-sig")
    request = Request(URL + path, headers={"User-Agent": "KOSPI-study-archive-verifier"})
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                return response.read().decode("utf-8-sig")
        except (HTTPError, URLError, TimeoutError) as exc:
            if (isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504)) or attempt == 3:
                raise
            time.sleep(2 ** attempt)


def directory(strategy, run):
    suffix = "HMAX_NORMALIZE10_hold0to3_" if strategy == "table4" else ""
    return "resultss/result_kospi_ensemble_{}{}/".format(suffix, run)


def archive_values(text):
    return [float(row["0"]) for row in csv.DictReader(io.StringIO(text))]


def grid_job(job):
    checkout, strategy, run, iteration = job
    if iteration is None:
        mode, name, expected_rows = "train", "kospi_account_value_train.csv", 2749
    else:
        mode, name, expected_rows = "validation", "kospi_account_value_validation_{}.csv".format(iteration), 63
    values = archive_values(file_text(checkout, directory(strategy, run) + name))
    if len(values) != expected_rows:
        raise ValueError("Unexpected valuation count for " + name)
    deltas = [b - a for a, b in zip(values, values[1:])]
    residuals = [abs(x - round(1000 * x) / 1000) for x in deltas]
    return (strategy + "_" + mode, sum(x <= TOLERANCE_WON for x in residuals),
            len(residuals), max(residuals))


def opening_orders(path, checkout):
    prices = {20160105: {}, 20160106: {}}
    all_prices = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            p = Decimal(row["adjcp"])
            if p != int(p):
                raise ValueError("Non-integer source price")
            all_prices.add(int(p))
            day = int(row["datadate"])
            if day in prices:
                prices[day][int(row["tic"])] = int(p)
    prior, following = prices[20160105], prices[20160106]
    folder = directory("table4", 1)
    nav = archive_values(file_text(checkout, folder + "kospi_account_value_trade_ensemble_126.csv"))
    trades = next(csv.DictReader(io.StringIO(file_text(checkout, folder + "kospi_account_tradescnt_trade_ensemble_126.csv"))))
    if int(trades["date"]) != 20160106 or nav[0] != 1e9 or int(trades["sell"]) != 0:
        raise ValueError("Unexpected first archived position")
    target = round(1000 * (nav[1] - nav[0]))
    buys = int(trades["buy"])
    # Milliwon P&L per share = 1000 * (next - buy price) - buy price.
    coefficients = {k: 1000 * following[k] - 1001 * p for k, p in prior.items()}
    unit_returns = sorted(coefficients.values())
    lower_bound = None
    for cap in range(1, 11):
        high = sum(x * (cap if x > 0 else 1) for x in unit_returns[-buys:])
        low = sum(x * (cap if x < 0 else 1) for x in unit_returns[:buys])
        if low <= target <= high:
            lower_bound = cap
            break
    for quantities in WITNESSES:
        if len(quantities) != buys or min(quantities.values()) <= 3:
            raise ValueError("Wrong witness order count or size")
        cost = sum(1001 * prior[k] * q for k, q in quantities.items())
        pnl = sum(coefficients[k] * q for k, q in quantities.items())
        if cost > 1000 * nav[0] or pnl != target:
            raise ValueError("Witness orders fail to produce the archived first change")
    last_orders = list(csv.DictReader(io.StringIO(file_text(checkout, folder + "kospi_account_tradescnt_trade_ensemble_1197.csv"))))
    return {"distinct_integer_KRW_quotes": len(all_prices), "first_buy_count": buys,
            "first_profit_milliwon": target, "first_cap_lower_bound_ignoring_buy_threshold": lower_bound,
            "first_order_witness_max_shares": [max(q.values()) for q in WITNESSES],
            "last_record_in_dated_order_log": last_orders[-1]["date"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market", type=Path, default=MARKET)
    parser.add_argument("--checkout", type=Path)
    args = parser.parse_args()
    results = {}
    jobs = [(args.checkout, version, run, fold) for version in ("table4", "fractional")
            for run in range(1, 6) for fold in [None] + list(range(126, 1198, 63))]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for key, passed, n, maximum in pool.map(grid_job, jobs):
            r = results.setdefault(key, {"files": 0, "on_grid": 0, "total": 0, "max_residual_won": 0.0})
            r["files"] += 1
            r["on_grid"] += passed
            r["total"] += n
            r["max_residual_won"] = max(r["max_residual_won"], maximum)
    print(json.dumps({"author_revision": REV, "tolerance_won": TOLERANCE_WON, "results": results,
                      "orders": opening_orders(args.market, args.checkout)}, indent=2))


if __name__ == "__main__":
    main()
