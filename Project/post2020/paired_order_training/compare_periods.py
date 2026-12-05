"""Report paired seed effects and price-matched passive results in the two evaluation periods."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent / "half_risk" / "paper" / "paired_training" / "results"
LATE = HERE / "results"
DATA = HERE.parents[2] / "data"
INITIAL = 1e9
FEE = .001
SEEDS = (84217, 156419, 237467, 318721, 409261)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interval(values):
    values = np.asarray(values, dtype=float)
    assert values.shape == (len(SEEDS),) and np.isfinite(values).all()
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half_width = t.ppf(.975, len(values) - 1) * sd / np.sqrt(len(values))
    return dict(mean=mean, sample_sd=sd, ci95=[mean - half_width, mean + half_width])


def passive(panel, first, last, receipts, expected_dates):
    frame = pd.read_csv(panel, usecols=["datadate", "tic", "adjcp"])
    close = frame[frame.datadate.between(first, last)].pivot(
        index="datadate", columns="tic", values="adjcp").sort_index()
    np.testing.assert_array_equal(close.index.values, expected_dates)
    prices = close.values
    assert prices.shape[1] == 30 and np.isfinite(prices).all() and np.all(prices > 0)
    starts = close.index.get_indexer([fold["trade_start"] for fold in receipts])
    assert starts[0] in (0, 1) and np.all(np.diff(starts) == 63)
    entry = starts[0]
    units = np.floor((INITIAL / prices.shape[1]) / (prices[entry] * (1 + FEE)))
    principal = np.dot(units, prices[entry])
    cash = INITIAL - principal * (1 + FEE)
    nav = cash + np.dot(prices, units)
    # The first order's fee/P&L is first visible on the next mark. Later
    # folds repeat the previous fold's last mark before booking the new day.
    nav[:entry+1] = INITIAL
    nav[starts[1:]] = nav[starts[1:] - 1]
    low = (nav / np.maximum.accumulate(nav) - 1).min()
    summary = dict(return_pct=100*(nav[-1]/INITIAL-1), mdd_pct=100*low,
                   first_eligible_close=int(close.index[entry]), entry_fee_krw=principal*FEE)
    return summary, nav


def compare_period(folder, panel, paper_period):
    source = read(folder / "summary.json")
    pairs = source["pairs"]
    assert [pair["seed"] for pair in pairs] == source["seeds"] == list(SEEDS)
    summary = {}
    for arm in ("share", "won"):
        stats = interval([r[arm + "_return_pct"] for r in pairs])
        ref = source["summary"][arm]
        np.testing.assert_allclose([stats["mean"], stats["sample_sd"]],
                                   [ref["mean_return_pct"], ref["sample_sd_pp"]], rtol=0, atol=1e-10)
        summary[arm] = dict(mean_return_pct=stats["mean"], return_ci95_pct=stats["ci95"],
                            sample_sd_pp=stats["sample_sd"], mean_mdd_pct=ref["mean_mdd_pct"])
    diffs = [r["won_return_pct"] - r["share_return_pct"] for r in pairs]
    np.testing.assert_allclose(diffs, [r["change_pp"] for r in pairs], rtol=0, atol=1e-10)
    delta = interval(diffs)
    if paper_period:
        stem = "won_%d" % SEEDS[0]
        receipts = read(folder / (stem + ".json"))["folds"]
        history = folder / (stem + ".npz")
    else:
        account = folder / ("seed_%d" % SEEDS[0]) / "won"
        receipts = read(account / "account.json")["folds"]
        history = account / "daily.npz"
    with np.load(str(history), allow_pickle=False) as verified:
        dates = verified["dates"]
    reference, nav = passive(panel, source["first"], source["last"], receipts, dates)
    if not paper_period:
        with np.load(str(folder / "buy_hold.npz"), allow_pickle=False) as saved:
            np.testing.assert_array_equal(saved["dates"], dates)
            np.testing.assert_allclose(saved["nav"], nav, rtol=0, atol=1e-4)
        for key in ("return_pct", "mdd_pct"):
            np.testing.assert_allclose(reference[key], source["benchmark"][key], rtol=0, atol=1e-8)
    return dict(first=source["first"], last=source["last"], sessions=len(dates), arms=summary,
                paired_effect=dict(mean_pp=delta["mean"], sample_sd_pp=delta["sample_sd"],
                                   ci95_pp=delta["ci95"], improved_pairs=sum(x > 0 for x in diffs)),
                seed_differences_pp=dict(zip(SEEDS, diffs)), buy_and_hold=reference)


def draw(periods, destination):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.3), sharex=True, sharey=True)
    fig.subplots_adjust(left=.135, right=.975, bottom=.17, top=.74, wspace=.16)
    fig.text(.065, .93, "Does training with KRW-denominated orders improve returns?",
             fontsize=17, fontweight="bold", color="#1e2e3a")
    fig.text(.065, .865, "Cumulative return under KRW training minus cumulative return under share-count training",
             fontsize=11.5, color="#405465")
    values = [0]
    for period in periods:
        values.extend(period["paired_effect"]["ci95_pp"])
        values.extend(period["seed_differences_pp"].values())
    lo, hi = min(values), max(values)
    pad = max((hi-lo)*.18, 4)
    for ax, period in zip(axes, periods):
        start = pd.Timestamp(str(period["first"])).strftime("%Y-%m")
        end = pd.Timestamp(str(period["last"])).strftime("%Y-%m")
        ax.set_title(start + " to " + end, loc="left", fontweight="bold", color="#253947", pad=12)
        ax.axvline(0, lw=1.1, color="#68727b")
        ax.axhline(.4, lw=.8, color="#c3cbd0")
        ax.xaxis.grid(True, color="#e0e5e8", lw=.65)
        ax.set_axisbelow(True)
        ys = list(range(5, 0, -1))
        for y, seed in zip(ys, SEEDS):
            effect = period["seed_differences_pp"][seed]
            color = "#176b72" if effect >= 0 else "#a04730"
            ax.hlines(y, 0, effect, color=color, lw=1.5, alpha=.45)
            ax.plot(effect, y, "o", ms=6, color=color)
            offset = 6 if effect >= 0 else -6
            ax.annotate("{:+.1f}".format(effect), (effect, y), xytext=(offset, 0),
                        textcoords="offset points", ha="left" if effect >= 0 else "right",
                        va="center", color=color, fontsize=9)
        result = period["paired_effect"]
        ax.hlines(-.24, *result["ci95_pp"], lw=3.4, color="#243447")
        ax.plot(result["mean_pp"], -.24, "D", ms=6.8, color="#243447")
        ax.set_xlim(lo-pad, hi+pad)
        ax.set_ylim(-.82, 5.58)
        ax.set_yticks(ys + [-.24])
        ax.set_yticklabels([str(seed) for seed in SEEDS] + ["Mean (95% CI)"])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
        ax.tick_params(length=0, labelsize=10, pad=5, colors="#344b5a")
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("Percentage points", color="#415565", labelpad=9)
    fig.text(.065, .042, "Five matched seeds per period. Intervals describe variation across training seeds.",
             fontsize=9.5, color="#526674")
    fig.savefig(str(destination), dpi=180, format="png", facecolor="white")
    plt.close(fig)


def main():
    periods = [compare_period(PAPER, DATA / "eaastudrl/kospi30_done_data.csv", True),
               compare_period(LATE, DATA / "post2020/panel.csv", False)]
    result = dict(confidence_method="Two-sided Student t, df=4, sample SD across five seeds, "
                                    "separately per period. Effect = won minus share return within seed.",
                  benchmark_method="Equal initial KRW budgets in 30 stocks; integer adjusted units; "
                                   "0.1% entry fee at first eligible close. Residual cash and all units "
                                   "held through final close. Initial and fold boundary marks match the agents.",
                  original=periods[0], extension=periods[1])
    plot = LATE / "paired_effects.png"
    staging = plot.with_suffix(".tmp")
    draw(periods, staging)
    staging.replace(plot)
    output = LATE / "period_comparison.json"
    staging = output.with_suffix(".tmp")
    staging.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    staging.replace(output)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
