"""Verify saved trades and Table 4 independently from the training environment."""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "eaastudrl" / "kospi30_done_data.csv"
AUTHOR = HERE.parent / "diagnostics" / "author_kospi_ensemble_nav.csv"
MODELS = ("A2C", "PPO", "DDPG")
INITIAL = 1_000_000_000.0
FEES = 0.001


def read_panel():
    panel = {}
    risk = {}
    with DATA.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            d = int(row["datadate"])
            panel.setdefault(d, []).append((int(row["tic"]), float(row["adjcp"])))
            risk[d] = float(row["turbulence"])
    prices = {d: np.array([p for _, p in sorted(v)]) for d, v in panel.items()}
    return prices, risk


def sharpe(nav):
    changes = np.diff(nav) / nav[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return 2 * changes.mean() / changes.std(ddof=1)


def trade_action(cash, shares, price, action, liquidate):
    # Recalculate each fill in priority order, independent of PaperEnv.
    signals = (action * 10).astype(int)
    sort_idx = np.argsort(signals)
    sell_order = np.argsort(np.full(len(signals), -10)) if liquidate else sort_idx
    for j in sell_order:
        if shares[j] > 0 and (liquidate or signals[j] < 0):
            n = shares[j] if liquidate else min(shares[j], -signals[j])
            cash += float(price[j] * n * (1 - FEES))
            shares[j] -= n
    if not liquidate:
        for j in sort_idx[::-1]:
            if signals[j] <= 3:
                break
            n = min(signals[j], cash // price[j])
            cash -= float(price[j] * n * (1 + FEES))
            shares[j] += n
    return cash


def audit_run(run, prices, risk, days, through_fold=18):
    cash, shares, prior_mark = INITIAL, np.zeros(30), INITIAL
    blocks = [run / "fold_{:02d}".format(i) / "fold.json" for i in range(1, through_fold + 1)]
    traded_since_october = [d for d in days if d > 20151001]
    in_sample = [risk[d] for d in days if 20090000 <= d < 20151000]
    maximum_error = 0.0
    all_marks = []
    for fold, artifact in enumerate(blocks):
        record = json.loads(artifact.read_text(encoding="utf-8"))
        folder = artifact.parent
        offset = fold * 63
        validation = traded_since_october[offset:offset + 63]
        trade = traded_since_october[offset + 63:offset + 126]
        assert record["trade_dates"] == trade and record["validation_dates"] == validation
        assert record["iteration"] == 126 + offset
        assert record["train_dates"] == [days[0], days[days.index(validation[0]) - 1]]
        assert record["training_steps"] == {"A2C": 30000, "PPO": 99968, "DDPG": 10000}
        start = days.index(validation[0])
        trailing = np.mean([risk[d] for d in days[start - 62:start + 1]])
        q90 = np.quantile(in_sample, 0.9)
        threshold = q90 if trailing > q90 else max(in_sample)
        np.testing.assert_allclose(record["turbulence_threshold"], threshold, atol=1e-9, rtol=0)
        assert hashlib.sha256((folder / "selected.zip").read_bytes()).hexdigest() == record["selected_sha256"]
        assert hashlib.sha256((folder / "path.npz").read_bytes()).hexdigest() == record["path_sha256"]
        nav = [prior_mark]
        with np.load(str(folder / "path.npz"), allow_pickle=False) as data:
            scores = {}
            for m in MODELS:
                series = data["validation_nav_" + m]
                assert series.shape == (63,) and series[0] == INITIAL
                scores[m] = sharpe(series)
                given = record["scores"][m]
                if given is None:
                    assert not np.isfinite(scores[m])
                else:
                    np.testing.assert_allclose(scores[m], given, atol=1e-9, rtol=1e-8)
            p, a, d = scores["PPO"], scores["A2C"], scores["DDPG"]
            winner = "PPO" if p >= a and p >= d else "A2C" if a > p and a > d else "DDPG"
            assert record["winner"] == winner
            actions = data["trade_actions"]
            assert actions.shape == (63, 30) and np.isfinite(actions).all()
            for i, day in enumerate(trade[:-1]):
                cash = trade_action(cash, shares, prices[day], actions[i], i > 0 and risk[day] >= threshold)
                nav.append(cash + np.dot(prices[trade[i + 1]], shares))
        prior_mark = nav[-1]
        last = record["last_state"]
        np.testing.assert_array_equal(prices[trade[-1]], last[1:31])
        np.testing.assert_array_equal(shares, last[31:61])
        np.testing.assert_allclose(cash, last[0], atol=0.02, rtol=0)
        error = np.abs(np.array(nav) - record["nav"]).max()
        maximum_error = max(maximum_error, error)
        np.testing.assert_allclose(nav, record["nav"], atol=0.02, rtol=0)
        all_marks.extend(zip(trade, record["nav"]))
    if through_fold == 18:
        with (run / "daily.csv").open(encoding="utf-8", newline="") as f:
            saved = [(int(row["trade_date"]), float(row["equity"])) for row in csv.DictReader(f)]
        assert saved == all_marks and len(saved) == 1134
    return (prior_mark / INITIAL - 1) * 100, maximum_error


def plot_verified_accounts(results, original, runs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    dates = [datetime.strptime(row["notebook_trade_date"], "%Y%m%d") for row in original]
    author = np.array([[float(row["run_{}_krw".format(i)]) for i in range(1, 6)] for row in original])
    fresh = []
    for run in runs:
        with (run / "daily.csv").open(encoding="utf-8", newline="") as f:
            daily = list(csv.DictReader(f))
        assert [d.strftime("%Y%m%d") for d in dates] == [x["trade_date"] for x in daily]
        fresh.append([float(x["equity"]) for x in daily])
    fig, axis = plt.subplots(figsize=(9.6, 4.5), constrained_layout=True)
    for series, label, color in [(author, "Published accounts", "#365b91"),
                                 (np.asarray(fresh).T, "Retrained accounts", "#a54d24")]:
        returns = (series / INITIAL - 1) * 100
        axis.fill_between(dates, returns.min(axis=1), returns.max(axis=1), color=color, alpha=0.10, linewidth=0)
        axis.plot(dates, returns.mean(axis=1), label=label, color=color, linewidth=1.9)
    axis.axhline(0, color="0.65", linewidth=0.7)
    axis.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axis.set_ylabel("Cumulative return")
    axis.set_xlim(dates[0], dates[-1])
    axis.grid(axis="y", alpha=0.20)
    axis.legend(loc="upper left", frameon=False)
    fig.savefig(str(results / "account_comparison.png"), dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    prices, risk = read_panel()
    dates = sorted(prices)
    with AUTHOR.open(encoding="utf-8-sig", newline="") as f:
        original = list(csv.DictReader(f))
    assert len(original) == 1134 and int(original[-1]["notebook_trade_date"]) == 20200814
    authors = [(float(original[-1]["run_{}_krw".format(i)]) / INITIAL - 1) * 100 for i in range(1, 6)]
    np.testing.assert_allclose(authors, [57.216, 99.814, 93.249, 76.005, 97.341], atol=0.00051, rtol=0)
    rows = [("author", i, r, "") for i, r in enumerate(authors, 1)]
    runs = sorted(args.results.glob("run_*"))
    assert len(runs) == 5
    for i, run in enumerate(runs, 1):
        ret, error = audit_run(run, prices, risk, dates)
        rows.append(("retrained", i, ret, error))
    with (args.results / "verified_returns.csv").open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(("source", "repeat", "cumulative_return_pct", "max_daily_nav_error_krw"))
        out.writerows(rows)
    for tag in ("author", "retrained"):
        returns = [row[2] for row in rows if row[0] == tag]
        print("{}: {}, mean {:.6f}%, sample SD {:.6f} pp".format(tag, returns, np.mean(returns), np.std(returns, ddof=1)))
    plot_verified_accounts(args.results, original, runs)


if __name__ == "__main__":
    main()
