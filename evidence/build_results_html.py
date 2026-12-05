"""Build the offline HTML supplement from the archived daily account values."""
from html import escape
from pathlib import Path

import numpy as np

from verify_report import (
    DATA, PAIR_COLS, SEEDS, START, T_DF4, account_metrics, check_integrity,
    market_time_interval, rows, trajectories,
)


STYLE = """
:root { color-scheme: light; --ink: #172f35; --muted: #435c63; --line: #c7d5d4; }
* { box-sizing: border-box; }
body { margin: 0; background: #f5f7f4; color: var(--ink); font: 16px/1.65 "Malgun Gothic", sans-serif; word-break: keep-all; }
main { width: min(100%, 940px); margin: auto; padding: 44px 28px 60px; }
header { padding-bottom: 12px; border-bottom: 3px solid #176256; }
h1, h2 { margin: 0; line-height: 1.35; letter-spacing: -.035em; }
h1 { font-size: clamp(26px, 5vw, 38px); }
h2 { font-size: 23px; }
section { padding: 28px 0 8px; }
p { margin: 10px 0; }
.meta, .note { color: var(--muted); font-size: 14px; }
.table-wrap { overflow-x: auto; margin: 12px 0; }
table { width: 100%; border-collapse: collapse; font-size: 15px; font-variant-numeric: tabular-nums; }
caption { text-align: left; padding: 0 0 7px; font-weight: 700; }
th, td { text-align: right; padding: 8px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }
th:first-child { text-align: left; }
thead th { background: #e2ece7; font-weight: 600; }
tbody th { font-weight: 500; }
details { padding: 9px 12px; border: 1px solid var(--line); border-radius: 5px; background: #fff; }
summary { color: #14574f; font-weight: 700; cursor: pointer; }
footer { margin-top: 28px; border-top: 1px solid var(--line); padding-top: 10px; }
@media (max-width: 600px) { main { padding: 24px 14px 36px; } th, td { padding: 7px; } }
@media print { body { background: white; } main { width: 100%; padding: 0; } section { break-inside: avoid; } }
"""


def table(caption, headers, records):
    headings = "".join(f'<th scope="col">{escape(label)}</th>' for label in headers)
    body = []
    for label, *values in records:
        cells = "".join(f"<td>{escape(str(value))}</td>" for value in values)
        body.append(f'<tr><th scope="row">{escape(str(label))}</th>{cells}</tr>')
    return (f'<div class="table-wrap"><table><caption>{escape(caption)}</caption>'
            f'<thead><tr>{headings}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def signed(value, places=2):
    return f"{value:+.{places}f}".replace("-", "−")


def replication():
    authors = rows(DATA / "author_endpoints.csv")
    original = np.array([100 * (float(r["last_20200814"]) / float(r["first_20160105"]) - 1)
                         for r in authors])
    cols = [f"batch{batch}_run{run}" for batch in (1, 2) for run in range(1, 6)]
    _, independent = trajectories("independent_close", "notebook", cols)
    independent_returns, _ = account_metrics(independent)
    _, paired = trajectories("notebook_close", "notebook", PAIR_COLS)
    paired_shares, _ = account_metrics(paired[:, :len(SEEDS)])
    records = []
    for label, returns, precision in (("Authors’ published accounts", original, 3),
            ("Independent retraining runs", independent_returns, 2), ("Share-based orders in the paired experiment", paired_shares, 2)):
        records.append((label, len(returns), signed(returns.mean(), precision), f"{returns.std(ddof=1):.2f}"))
    return table("Cumulative returns with same-day close execution", ["Account group", "Runs", "Mean return (%)", "Sample SD (pp)"], records)


def scenario(title, archive, calendar, has_hold):
    cols = PAIR_COLS + (["hold"] if has_hold else [])
    days, nav = trajectories(archive, calendar, cols)
    gains, mdd = account_metrics(nav)
    n = len(SEEDS)
    differences = gains[n:2*n] - gains[:n]
    records = []
    for label, group in (("Share-based orders", slice(0, n)), ("KRW-based orders", slice(n, 2*n))):
        returns = gains[group]
        records.append((label, signed(returns.mean()), f"{returns.std(ddof=1):.2f}", signed(mdd[group].mean())))
    if has_hold:
        records.append(("Equal-weight buy and hold", signed(gains[-1]), "Single account", signed(mdd[-1])))
        log_returns = np.diff(np.log(np.vstack([np.full(2*n, START), nav[:, :2*n]])), axis=0)
        limits = market_time_interval(log_returns)
        interval_label = "resampling trading days in blocks of 20 with the same seeds held fixed"
    else:
        radius = T_DF4 * differences.std(ddof=1) / np.sqrt(n)
        limits = (differences.mean() - radius, differences.mean() + radius)
        interval_label = "using a paired t interval across the five seeds"
    paired_rows = []
    for i, seed in enumerate(SEEDS):
        paired_rows.append((seed, signed(gains[i]), signed(gains[n+i]), signed(differences[i]),
                            signed(mdd[i]), signed(mdd[n+i])))
    summary = table("Performance by strategy", ["Strategy", "Mean return (%)", "Sample SD (pp)", "Mean max. drawdown (%)"], records)
    pairs = table("Share-based and KRW-based orders at each training seed", ["Seed", "Share return (%)", "KRW return (%)",
                  "Difference (pp)", "Share max. drawdown (%)", "KRW max. drawdown (%)"], paired_rows)
    date_range = " – ".join(f"{str(day)[:4]}.{str(day)[4:6]}.{str(day)[6:]}" for day in (days[0], days[-1]))
    return f'''<section><h2>{escape(title)}</h2><p class="meta">{date_range} · {len(days):,} trading days</p>
{summary}<p>Across {n} paired seeds, KRW-based orders earned a higher return in <strong>{np.count_nonzero(differences > 0)} pairs</strong>.
The mean difference was <strong>{signed(differences.mean())} percentage points</strong>.</p>
<p class="note">The 95% confidence interval for the return difference was [{signed(limits[0])}, {signed(limits[1])}] pp, {interval_label}.</p>
<details open><summary>Returns and maximum drawdowns by seed</summary>{pairs}</details></section>'''


def main():
    check_integrity()
    comparisons = [
        scenario("Original study period · same-day close execution", "notebook_close", "notebook", False),
        scenario("Original study period · next-open execution", "open_early_10bp", "early", True),
        scenario("Follow-up period · next-open execution", "open_late_10bp", "late", True),
    ]
    document = f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Order sizing for 30 KOSPI stocks · Experimental results</title><style>{STYLE}</style></head>
<body><main><header><h1>Order sizing for 30 KOSPI stocks</h1>
<p>For signals of equal strength, one strategy ordered the same number of shares and the other targeted a similar amount in Korean won (KRW).
Each account started with KRW 1 billion and paid 0.10% of the transaction value on each purchase and sale.</p></header>
<section><h2>Replication of Table 4</h2><p>The authors’ published accounts cover 2016.01.05 through 2020.08.14 with trades at the closing price.
The public materials did not include the original model weights, initial random states, or complete Korean trading environment.
We used the published training functions and reconstructed the trading environment for the independent runs.
The order-sizing comparison used a separate set of five seeds shared by both strategies.</p>{replication()}</section>
{"".join(comparisons)}
<footer><p>Cumulative return (%) = (ending equity ÷ initial equity − 1) × 100. Sample standard deviation (SD) measures the spread of returns across seeds in percentage points (pp).
Mean maximum drawdown averages the largest peak-to-trough decline of each account. The equal-weight buy-and-hold benchmark holds the same 30 stocks in a single account.</p>
<p class="note">In the next-open simulations, the strategies chose orders using information available at the previous close. We used opening prices and full-day trading volumes to identify tradable dates retrospectively.
For Celltrion, we checked dates with zero volume in the original study data against a second daily price series. Actual fills at the open may differ.
Buy and hold outperformed KRW-based orders in the follow-up period. The block confidence intervals for both next-open periods included zero.</p>
</footer></main></body></html>
'''
    output = Path(__file__).resolve().parents[1] / "experiment_results.html"
    with output.open("w", encoding="utf-8", newline="\n") as file:
        file.write(document)
    print(f"Wrote {output.name}.")


if __name__ == "__main__":
    main()
