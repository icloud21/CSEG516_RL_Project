"""Build the offline HTML supplement from the archived daily account values."""
from html import escape
from pathlib import Path

import numpy as np

from verify_report import (
    DATA, PAIR_COLS, SEEDS, START, T_DF4, account_metrics, check_integrity,
    market_time_interval, rows, trajectories,
)

REPORTS = DATA.parents[1] / "reports"
PERIODS = {"early": "2016–2020", "late": "2020–2025"}
ARMS = {
    "share": ("Share baseline", "Shares", "Shares", "Shares"),
    "fixed": ("Execution changed", "Shares", "Shares", "KRW"),
    "reselected": ("Selection changed", "Shares", "KRW", "KRW"),
    "won": ("Training changed", "KRW", "KRW", "KRW"),
}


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


def crossover():
    seed_rows = rows(REPORTS / "next-open-crossover-by-seed.csv")
    accounts = []
    for arm, settings in ARMS.items():
        means = []
        for period in PERIODS:
            values = [float(r[arm + "_return_pct"]) for r in seed_rows if r["period"] == period]
            assert len(values) == len(SEEDS)
            means.append(signed(np.mean(values)))
        accounts.append((*settings, *means))
    result = table("Order units at each stage and mean cumulative return across five seeds",
                   ["Strategy", "Training", "Validation", "Execution", "2016–2020 (%)", "2020–2025 (%)"], accounts)
    contrasts = {("share", "fixed"): "Change execution to KRW",
                 ("fixed", "reselected"): "Also select under KRW orders",
                 ("reselected", "won"): "Also train under KRW orders",
                 ("share", "won"): "All three changes together"}
    distances = []
    for r in rows(REPORTS / "next-open-crossover-intervals.csv"):
        seed_ci, block_ci = ([signed(float(r[prefix + side + "_pp"])) for side in ("low", "high")]
                             for prefix in ("seed_ci_", "block20_ci_"))
        distances.append((PERIODS[r["period"]], contrasts[r["from_arm"], r["to_arm"]],
                          signed(float(r["mean_change_pp"])), r["seeds_improved"] + "/5",
                          " to ".join(seed_ci), " to ".join(block_ci)))
    intervals = table("Changes in return and paired 95% intervals (percentage points)",
                      ["Period", "Change", "Mean change", "Seeds improved", "Seed interval", "20-day block interval"],
                      distances)
    return f'''<section><h2>Which stage accounted for the return difference?</h2>
<p>All four strategies decided at the previous close and traded at the next open. First we kept the share-trained model chosen for each window
and changed only its order calculation. Then we selected among the same candidates using KRW orders in validation.
Finally we used KRW-trained candidates with the same selection and execution rules.</p>
{result}{intervals}
<p>In the first period the largest average gain came when training also used KRW orders. In the follow-up period the share-trained models
already gained when we changed only the execution rule. Each step measures a change in this sequence. Different fills also change the cash
and holdings the policy observes the next day.</p>
<p class="note">The seed interval uses five matched return differences on the observed market path.
The block interval resamples the same 20-trading-day blocks across accounts 20,000 times. The three stages were examined retrospectively.
<a href="reports/next-open-crossover-by-seed.csv">Returns by seed</a> · <a href="reports/next-open-crossover-intervals.csv">Interval data</a></p></section>'''


def followup_benchmark():
    records = {r["last_session"][:4]: r for r in rows(REPORTS / "next-open-year-ends.csv") if r["period"] == "late"}
    periods = [(f"Through year-end {year}", "cumulative", records[year]) for year in ("2024", "2025")]
    periods.insert(1, ("Calendar year 2025 only", "year_return", records["2025"]))
    values = []
    for label, basis, row in periods:
        won, hold = (float(row[f"{arm}_{basis}_pct"]) for arm in ("won", "hold"))
        values.append((label, signed(won), signed(hold), signed(won - hold)))
    benchmark = table("KRW-trained strategy and equal-weight buy and hold in the follow-up period",
                      ["Measurement period", "KRW return (%)", "Buy and hold (%)", "KRW minus hold (pp)"], values)
    return f'''<section><h2>How did the buy-and-hold gap change in 2025?</h2>
<p>The fully KRW-based strategy led at the end of 2024. Buy and hold gained more during 2025 and finished ahead.
Year-end cumulative returns start on 1 September 2020. Calendar-year returns use each account’s 2024 year-end value as the base.</p>
{benchmark}<p class="note"><a href="reports/next-open-year-ends.csv">Returns at every year-end</a></p></section>'''


def policy_experiments():
    paired = "Project/post2020/paired_order_training"
    experiments = [
        ("Fixed algorithms and selection measures", "next_open/single_policy_ablation",
         {"sharpe": "Validation Sharpe", "a2c": "A2C", "ppo2": "PPO2", "ddpg": "DDPG",
          "return_select": "Validation return"},
         "Each rule used KRW-sized orders and a new candidate bank every 63 trading days."),
        ("PPO2 discount factor", "ppo_discount",
         {"ppo099": "PPO2 only · 0.99", "ppo095": "PPO2 only · 0.95",
          "sharpe099": "Sharpe selection · 0.99", "sharpe095": "Sharpe selection · 0.95"},
         "Only PPO2 was retrained at 0.95. A2C and DDPG remained the same. The main strategy retains 0.99."),
    ]
    sections = []
    for title, folder, labels, note in experiments:
        path = f"{paired}/{folder}/results/summary.csv"
        records = []
        for row in rows(DATA.parents[1] / path):
            records.append((PERIODS[row["period"]], labels[row["strategy"]], signed(float(row["mean_return_pct"])),
                            f'{float(row["sample_sd_return_pp"]):.2f}', signed(float(row["mean_mdd_pct"]))))
        result = table("Net results across five matched seeds", ["Period", "Policy", "Mean return (%)",
                       "Sample SD (pp)", "Mean max. drawdown (%)"], records)
        sections.append(f'<section><h2>{title}</h2><p>{note}</p>{result}'
                        f'<p class="note"><a href="{path}">Paired differences and confidence intervals</a></p></section>')
    return "".join(sections)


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
Each account started with KRW 1 billion and paid 0.10% of the transaction value on each purchase and sale.
Orders used whole units of the adjusted price series. Around corporate actions these units can differ from historical exchange shares.</p></header>
{crossover()}
{policy_experiments()}
{followup_benchmark()}
<section><h2>Replication of Table 4</h2><p>The authors’ published accounts cover 2016.01.05 through 2020.08.14 with trades at the closing price.
The public materials did not include the original model weights, initial random states, or complete Korean trading environment.
We used the published training functions and reconstructed the trading environment for the independent runs.
The order-sizing comparison used a separate set of five seeds shared by both strategies.</p>{replication()}</section>
{"".join(comparisons)}
<footer><p>Cumulative return (%) = (ending equity ÷ initial equity − 1) × 100. Sample standard deviation (SD) measures the spread of returns across seeds in percentage points (pp).
Mean maximum drawdown averages the largest peak-to-trough decline of each account. The equal-weight buy-and-hold benchmark holds the same 30 stocks in a single account.</p>
<p class="note">In the next-open simulations, the strategies chose orders using information available at the previous close. We used opening prices and full-day trading volumes to identify tradable dates retrospectively.
For Celltrion, we checked dates with zero volume in the original study data against a second daily price series. Actual fills at the open may differ.
In both next-open periods the 20-day block interval for the total return difference between the fully KRW-based and fully share-based strategies included zero.</p>
</footer></main></body></html>
'''
    output = Path(__file__).resolve().parents[1] / "experiment_results.html"
    with output.open("w", encoding="utf-8", newline="\n") as file:
        file.write(document)
    print(f"Wrote {output.name}.")


if __name__ == "__main__":
    main()
