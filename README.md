# CSEG516 Term Project<br>Order Sizing for KOSPI Trading

Sogang University · Introduction to Reinforcement Learning · Fall 2026

[Final report (PDF, Korean)](CSEG516_Report.pdf) · [Editable slides (PPTX)](CSEG516_Report.pptx) · [Results by seed (CSV)](reports/paired-seed-results.csv) · [Download results tables (HTML)](https://github.com/icloud21/CSEG516_RL_Project/raw/refs/heads/main/experiment_results.html)

## Project goal

A trading signal gives a direction and a strength. Its effect on an account also depends on the amount traded. Buying ten shares can commit much more capital to a high-priced stock than to a low-priced stock with the same signal. This project tests whether using the signal to set a target amount in Korean won (KRW) changes allocation and improves cumulative return after trading costs on 30 KOSPI stocks.

## Baseline and experiment

The published Korean study used share-based orders and selected one of three trading policies every 63 trading days. Its five public account histories reproduce the paper’s mean cumulative return of +84.725%. The exact trading environment, trained weights and random seeds for those runs were unavailable. Rebuilding the environment and training ten times with the authors’ functions yielded +66.31% on average. The order-sizing comparison therefore uses two strategies trained here under matched conditions. [Original study](https://doi.org/10.3390/app13010633) · [Sources and reconstruction](Project/SOURCES.md) · [Replication accounts](evidence/README.md#data-sources)

| Component | Implementation |
|---|---|
| State and reward | The 181 inputs are cash plus six values for each stock (closing price, holdings, MACD, RSI, CCI and DX). The daily reward is the change in portfolio value after fees, scaled by 0.0001. |
| Order sizing | Each stock’s policy output is scaled to an integer from −10 to +10. Values above 3 signal a buy, values below 0 a sale, and 0–3 a hold. Share sizing requests the magnitude in shares. KRW sizing sets a budget equal to that magnitude times the 30-stock mean close, then divides by the stock’s close and rounds down. Next-open orders use the prior close and adjusted-price share units. [Two sizing rules](Project/post2020/half_risk/paper/paper_comparison.py) · [Worked example](reports/next-open-replay-diagnostics.json) |
| Training and selection | A2C, PPO2 and DDPG train in the close-price environment. For the main experiment, the trained candidates are evaluated again using previous-close decisions and next-open fills. The candidate with the best Sharpe ratio (average daily return relative to its volatility) over the 63-day validation window trades the following window. [Selection and execution code](Project/post2020/paired_order_training/next_open/replay.py) · [Window selections](evidence/data/next_open_policy_selections.csv) |
| Controls | The two strategies use the same five random seeds, training budgets, stocks, KRW 1 billion initial cash, 0.10% fee per side and risk-triggered liquidation rule. Cash and holdings carry forward. [Training settings](Project/post2020/half_risk/paper/paired_training/train.py) · [Price adjustments](data/post2020/) · [Training and evaluation diagram](diagram.png) |

## Main results

| Next-open evaluation | Share-sized orders | KRW-sized orders | Paired difference | Equal-weight buy and hold |
|---|---:|---:|---:|---:|
| 2016-01-04 to 2020-08-13 | +60.49% | +107.25% | +46.76 pp | +67.61% |
| 2020-09-01 to 2025-12-30 | +10.72% | +38.41% | +27.70 pp | +90.04% |

The trading columns show the five-seed mean cumulative net return. The paired difference is computed before rounding and expressed in percentage points (pp). Buy and hold invests equal amounts in the same 30 stocks at entry and keeps the positions. KRW sizing beat share sizing in all five pairs in both periods. Buy and hold outperformed both strategies in the follow-up. [Seed-level results and calculation example](evidence/README.md#results-by-seed) · [Year-end accounts](reports/next-open-year-ends.csv)

![Cumulative net returns for share-sized orders, KRW-sized orders and equal-weight buy and hold in both evaluation periods](reports/figures/next-open-returns.png)

Stocks in the daily top ten by previous closing price received 73.62% of purchase spending under share sizing and 31.50% under KRW sizing in the first period. The corresponding figures were 68.47% and 30.42% in the follow-up. Both 95% intervals for the return difference included zero when trading dates were resampled in 20-day blocks. The follow-up period also informed strategy development, so performance on an untouched period remains to be tested. [Purchase spending by price group](evidence/data/purchase_krw_by_price_group.csv) · [Return-difference intervals](reports/next-open-crossover-intervals.csv)

## Further experiments

| Report pages | Comparison and finding | Evidence |
|---|---|---|
| 15–18 | Swapped sizing first in execution, then in validation, then in training. The largest step in this sequence was training in the first period (+40.35 pp) and execution in the follow-up (+38.59 pp). | [Per-seed returns for all four accounts](reports/next-open-crossover-by-seed.csv) · [Model selections](evidence/data/open_cross_selections.csv) · [Supplementary close-price test](Project/post2020/paired_order_training/results/order_pipeline_comparison.json) |
| 19–20 | Compared selecting a policy every window with using one algorithm throughout. Sharpe selection led in the first period (+107.25%) and DDPG alone led in the follow-up (+47.71%). | [Policy results](Project/post2020/paired_order_training/next_open/single_policy_ablation/results/summary.csv) |
| 21–22 | Tested whether emphasizing near-term rewards helped by lowering PPO2’s discount from 0.99 to 0.95. Mean return with Sharpe selection fell in both periods, by 21.66 pp and 1.72 pp respectively. | [Discount results and intervals](Project/post2020/paired_order_training/ppo_discount/results/summary.csv) |
| 23–25 | Tested extra indicators before fixing the 181 inputs. Also checked purchase allocation, higher costs and uncertainty across market dates. | [Exploratory experiments](experiments/README.md) · [Daily accounts and metrics](evidence/README.md) |

## Reproduce the results

To recalculate the tables from the published daily accounts, use Python 3.10 or newer on Linux or Ubuntu under WSL2.

```bash
git clone https://github.com/icloud21/CSEG516_RL_Project.git
cd CSEG516_RL_Project
python3 -m venv .venv-check
.venv-check/bin/python -m pip install -r requirements.txt
.venv-check/bin/python evidence/verify_report.py
```

The check prints `All report checks passed.` To generate new trades, install the pinned CPU environment and use the replay guide. It downloads the prices and model weights and compares the resulting accounts by date. [Environment setup](scripts/README.md#install-the-training-environment) · [Replay saved models](scripts/README.md#replay-trades-with-saved-models) · [Replay the four sizing combinations](scripts/README.md#replay-the-four-order-sizing-combinations) · [Train from scratch](scripts/README.md#train-from-scratch)

## Download models

The original-period and follow-up archives contain all candidates used for the main comparison. The model installer checks each archive against the release manifest. [Model inventory and checksums](models/manifest.json)

[Original period · 540 models](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/paired-early.zip) · [Follow-up · 630 models](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/paired-late.zip) · [Independent replications](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/baseline-replications.zip) · [PPO2 discount models](https://github.com/icloud21/CSEG516_RL_Project/releases/download/ppo-discount-v1/ppo-discount-models.zip) · [Exploratory models](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/exploration-v1-models)

## References

- Replication study · Minseok Kong & Jungmin So (2023). [Empirical Analysis of Automated Stock Trading Using Deep Reinforcement Learning](https://doi.org/10.3390/app13010633) · [Authors’ code and data](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)
- Ensemble strategy · Hongyang Yang, Xiao-Yang Liu, Shan Zhong & Anwar Walid (2020). [Deep Reinforcement Learning for Automated Stock Trading: An Ensemble Strategy](https://doi.org/10.1145/3383455.3422540)
- Block resampling · Dimitris N. Politis & Joseph P. Romano (1992). [A Circular Block-Resampling Procedure for Stationary Data (1991 technical report)](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data)

<details>
<summary>Seven references for the exploratory experiments</summary>

| Feature or rule tested | Reference |
|---|---|
| Previous-day return rank | Ülkü & Onishchenko (2023). [Institutional Overcrowding Everyday](https://doi.org/10.1080/15427560.2021.1892678) |
| Opening price gap | Seok, Cho, Park & Ryu (2019). [Do Overnight Returns Truly Measure Firm-Specific Investor Sentiment in the KOSPI Market?](https://doi.org/10.3390/su11133718) |
| Previous-day trading volume | Chae & Kang (2019). [Low-volume return premium in the Korean stock market](https://doi.org/10.1016/j.pacfin.2019.101204) |
| Proximity to the 52-week high | George & Hwang (2004). [The 52-Week High and Momentum Investing](https://doi.org/10.1111/j.1540-6261.2004.00695.x) · Jung & Ryu (2021). [The 52-Week High Momentum Investment Strategies; Evidence in the Korean Stock Market](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART002750008) |
| Input scaling | Andrychowicz et al. (2020). [What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study](https://arxiv.org/abs/2006.05990) |
| 200-day moving-average buy filter | Brock, Lakonishok & LeBaron (1992). [Simple Technical Trading Rules and the Stochastic Properties of Stock Returns](https://doi.org/10.1111/j.1540-6261.1992.tb04681.x) |

</details>

[Sources and terms of use for code and data](Project/SOURCES.md)
