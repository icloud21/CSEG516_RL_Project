"""Locate the archived holdings and separate starting wealth from fold-16 returns."""
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from compare_baselines import HERE, INITIAL, PAPER, rows
sys.path.insert(0, str(PAPER / "archive_checks"))
from check_orders import MARKET, REV, URL, directory


def download(url):
    req = Request(url, headers={"User-Agent": "KOSPI-table4-holdings-audit"})
    with urlopen(req, timeout=45) as response:
        return response.read()


def published_state(items, run):
    prefix = directory("table4", run)
    files = {p: s for p, s in items.items() if p.startswith(prefix)}
    matching = [p for p in files if "state" in p[len(prefix):]]
    path = prefix + "kospi_last_state_ensemble_62.csv"
    assert matching == [path]
    data = download(URL + path)
    git_blob = b"blob %d\0" % len(data) + data
    assert hashlib.sha1(git_blob).hexdigest() == files[path]
    state = [float(r["last_state"]) for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig")))]
    return state, {"run": run, "archived_files": len(files), "holdings_file": path, "blob": files[path]}


def fund_summary(curves, states, quotes):
    # Ratios of equal-initial-capital group totals are portfolio returns.
    # The first displayed mark of fold 16 repeats the prior fold's ending NAV.
    start = 15 * 63
    assert all(c[start-1] == c[start] for c in curves)
    opening = statistics.mean(c[start] for c in curves) / INITIAL
    closing = statistics.mean(c[start+62] for c in curves) / INITIAL
    cash, stocks = [], []
    tickers = sorted(quotes)
    for curve, state in zip(curves, states):
        assert len(curve) == 1134 and len(state) == 181
        assert state[1:31] == [quotes[t] for t in tickers]
        assert all(n == int(n) and n >= 0 for n in state[31:61])
        stakes = [px * q for px, q in zip(state[1:31], state[31:61])]
        assert math.isclose(state[0] + sum(stakes), curve[-1], rel_tol=0, abs_tol=1e-5)
        cash.append(100 * state[0] / curve[-1])
        stocks.append([100 * x / curve[-1] for x in stakes])
    weights = {t: statistics.mean(w) for t, w in zip(tickers, zip(*stocks))}
    assert math.isclose(sum(weights.values()) + statistics.mean(cash), 100, abs_tol=1e-10)
    return dict(fold16_opening_wealth_multiple=opening, fold16_closing_wealth_multiple=closing,
                fold16_pooled_return_pct=100 * (closing / opening - 1),
                final_mean_cash_pct=statistics.mean(cash),
                final_mean_weight_pct={t: weights[t] for t in sorted(weights, key=weights.get, reverse=True)})


def main():
    listing = json.loads(download("https://api.github.com/repos/kongminseok/EAASTUDRL/git/trees/"
                                  + REV + "?recursive=1"))
    assert not listing["truncated"]
    items = {x["path"]: x["sha"] for x in listing["tree"] if x["type"] == "blob"}
    with ThreadPoolExecutor(5) as pool:
        archived = list(pool.map(lambda i: published_state(items, i), range(1, 6)))
    with MARKET.open(encoding="utf-8-sig", newline="") as source:
        quotes = {r["tic"].zfill(6): float(r["adjcp"]) for r in csv.DictReader(source) if r["datadate"] == "20200814"}
    assert len(quotes) == 30
    nav = rows(PAPER.parent / "diagnostics" / "author_kospi_ensemble_nav.csv")
    dates = [r["notebook_trade_date"] for r in nav]
    assert (dates[15*63], dates[16*63-1], dates[-1]) == ("20191113", "20200214", "20200814")
    authors = [[float(r["run_%d_krw" % i]) for r in nav] for i in range(1, 6)]
    original = fund_summary(authors, [s for s, _ in archived], quotes)
    results = {"published": original}
    for group in ["author_results", "author_results_tf150"]:
        curves, states = [], []
        for run in sorted((HERE / group).glob("run_*")):
            daily = rows(run / "daily.csv")
            assert [r["trade_date"] for r in daily] == dates
            curves.append([float(r["equity"]) for r in daily])
            states.append(json.loads((run / "fold_18" / "fold.json").read_text())["last_state"])
        assert len(states) == 5
        observed = fund_summary(curves, states, quotes)
        ow, nw = (g["fold16_opening_wealth_multiple"] for g in [original, observed])
        ore, nre = (g["fold16_pooled_return_pct"] for g in [original, observed])
        # Split the product difference symmetrically, averaging the two orders of substitution.
        wealth_part = (nw - ow) * (nre + ore) / 2
        return_part = (nre - ore) * (nw + ow) / 2
        gap = nw * nre - ow * ore
        assert math.isclose(wealth_part + return_part, gap, rel_tol=0, abs_tol=1e-10)
        observed["fold16_contribution_pp"] = dict(starting_wealth=wealth_part,
                                                realized_return=return_part, total=gap)
        results[group] = observed
    result = dict(revision=REV, archived_files=[meta for _, meta in archived], groups=results,
                  holdings_date=dates[-1], fold16_dates=[dates[15*63], dates[16*63-1]])
    (HERE / "historical_holdings_audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, r in results.items():
        print(name, r["fold16_pooled_return_pct"], r.get("fold16_contribution_pp"),
              "ending cash", r["final_mean_cash_pct"], "top3", list(r["final_mean_weight_pct"].items())[:3])


if __name__ == "__main__":
    main()
