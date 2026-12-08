# CSEG516 Term Project<br>Order Sizing for KOSPI Trading

Sogang University · Introduction to Reinforcement Learning · Fall 2026

[Final report (PDF, Korean)](CSEG516_Report.pdf) · [Submission slides (PPTX, Korean)](CSEG516_Report.pptx) · [Results by seed (CSV)](reports/paired-seed-results.csv) · [Results tables (HTML)](https://github.com/icloud21/CSEG516_RL_Project/raw/refs/heads/main/experiment_results.html)

## Project Goal

When two KOSPI stocks receive the same buy signal, should a trading agent buy the same number of shares or spend roughly the same amount of Korean won (KRW)? We trained both order-sizing rules with the same five seeds on a fixed set of 30 stocks. Orders were decided at the previous close and filled at the next opening price.

![Cumulative net returns for share-sized orders, KRW-sized orders and equal-weight buy and hold in both evaluation periods](reports/figures/next-open-returns.png)

| Next-open evaluation | Share-sized orders | KRW-sized orders | Paired difference | Equal-weight buy and hold |
|---|---:|---:|---:|---:|
| 2016-01-04 to 2020-08-13 | +60.49% | +107.25% | +46.76 pp | +67.61% |
| 2020-09-01 to 2025-12-30 | +10.72% | +38.41% | +27.70 pp | +90.04% |

Differences use unrounded returns and are shown in percentage points (pp). KRW sizing earned a higher net return in all five seed pairs in each period. Its cumulative return was 2.16 pp ahead of buy and hold at the end of 2024 and 51.63 pp behind at the end of 2025. In 2025 alone, the KRW strategy gained 9.90% and buy and hold gained 53.35%. [Year-end accounts](reports/next-open-year-ends.csv)

Both 95% intervals obtained by resampling trading dates in 20-day blocks included zero for the KRW-minus-share difference. The follow-up period was also used in strategy development. [Daily accounts and confidence intervals](evidence/README.md)

## Which Stage Changed the Return?

Each column below adds one change to the previous one. The first switch keeps the same model and random draws for each window. Different fills change the cash and holdings available to the policy on later days. All four accounts trade at the next open.

| Mean cumulative return | Share sizing throughout | Execute in KRW | Also select in KRW | Also train in KRW |
|---|---:|---:|---:|---:|
| 2016–2020 | +60.49% | +56.50% | +66.90% | +107.25% |
| 2020–2025 | +10.72% | +49.31% | +40.84% | +38.41% |

In the first period, changing the training rule after switching execution and validation added 40.35 pp. In the follow-up, changing execution alone added 38.59 pp, and changing training last reduced the mean by 2.43 pp. These contrasts describe this order of changes on the two observed histories. [Results by seed](reports/next-open-crossover-by-seed.csv) · [Paired-seed and trading-date intervals](reports/next-open-crossover-intervals.csv) · [Validation selections](evidence/data/open_cross_selections.csv)

## Which Policy Traded the KRW Orders?

| Mean net return over five seeds | A2C only | PPO2 only | DDPG only | Select by validation Sharpe | Select by validation return |
|---|---:|---:|---:|---:|---:|
| 2016–2020 | +72.62% | +96.37% | +50.17% | +107.25% | +97.86% |
| 2020–2025 | +27.21% | +26.61% | +47.71% | +38.41% | +37.43% |

Every rule used fresh candidates each window and the same next-open execution. Sharpe selection led in the first period. In the follow-up, DDPG beat Sharpe selection in four of five seed pairs. The mean difference was +9.30 pp, with a paired-seed 95% interval of −8.64 to +27.23 pp. [Policy and selection results](Project/post2020/paired_order_training/next_open/single_policy_ablation/results/summary.csv)

The main strategy retains PPO2’s discount factor of 0.99. Retraining 195 PPO2 candidates at 0.95 changed standalone returns by −12.48 pp and +2.57 pp in the two periods. With A2C and DDPG held fixed and the winner reselected by validation Sharpe, the changes were −21.66 pp and −1.72 pp. [Discount experiment, drawdowns and intervals](Project/post2020/paired_order_training/ppo_discount/results/summary.csv)

## Experiment Design

- A2C, PPO2 and DDPG each map the same 181 inputs to 30 continuous order signals. Every 63 trading days the policy with the highest validation Sharpe ratio trades the following window. Both pipelines apply the same trading costs and risk-triggered liquidation. [Policy selections by window and seed](evidence/data/next_open_policy_selections.csv)
- The share rule takes the absolute integer signal as the order quantity. The KRW rule multiplies that quantity by the previous mean closing price of the 30 stocks and divides by the stock’s previous closing price, rounding down. Quantities are integer units at corporate-action-adjusted prices. [Order sizing](Project/post2020/half_risk/paper/paper_comparison.py) · [Price-unit definition](data/post2020/metadata.json)
- Recalculating the five published accounts reproduced their mean return of +84.725%. Ten independent runs with the authors’ training functions and our reconstruction of the environment averaged +66.31%. A separate five-seed pairwise comparison under same-close execution returned +58.41% for share sizing and +104.36% for KRW sizing. [Code and data attribution](Project/SOURCES.md) · [Replication evidence](evidence/)
- In a supplementary close-price experiment, validation and execution both used KRW orders. Switching training from share to KRW sizing added 38.16 pp in 2016–2020 and 1.12 pp in 2020–2025. This experiment used its own close-price trading calendar. [Supplementary results by seed](Project/post2020/paired_order_training/results/order_pipeline_comparison.json)

<details>
<summary>Training settings and replay checks</summary>

| Model | Steps per window | Settings |
|---|---:|---|
| A2C | 30,000 | 5-step rollouts, learning rate 0.0007 |
| PPO2 | 99,968 | 128-step rollouts, 8 minibatches, 4 epochs per update, entropy coefficient 0.005 |
| DDPG | 10,000 | Batch size 128, actor learning rate 0.0001, critic learning rate 0.001 |

Initial capital was KRW 1 billion. Each trade cost 0.10% of its value per side. The reward was the daily change in portfolio value multiplied by 0.0001, with a discount factor of 0.99. The next-open evaluation used the candidates trained with close-price execution. Tradable days were identified retrospectively from daily prices and volume. Six of the 1,170 candidate models were retrained in a fresh environment across two representative windows and their weights matched. [Training implementation](Project/post2020/half_risk/paper/paired_training/train.py)

![Training, validation and execution for the two order-sizing rules](diagram.png)

</details>

## Reproduce the Results

To recalculate the report tables from the published daily accounts, use Python 3.10 or newer on Linux or Ubuntu under WSL2.

```bash
git clone https://github.com/icloud21/CSEG516_RL_Project.git
cd CSEG516_RL_Project
python3 -m venv .venv-check
.venv-check/bin/python -m pip install -r requirements.txt
.venv-check/bin/python evidence/verify_report.py
```

A successful check ends with `All report checks passed.` It reads the published daily accounts. To generate new trades, [install the CPU environment](scripts/README.md#install-the-training-environment), then run the four commands under [Replay trades with saved models](scripts/README.md#replay-trades-with-saved-models). They fetch the original prices, the 30 follow-up Naver series and the trained models over the internet. [Algorithm and discount experiments](scripts/README.md#replay-the-algorithm-and-discount-experiments) · [Train from scratch](scripts/README.md#train-from-scratch)

To repeat the next-open crossover with the prepared prices and downloaded weights, use the training interpreter defined in the setup guide.

```bash
"$RL_PY" scripts/replay_open_crossover.py --workers 4 --output reproduction-output/open-crossover
```

| Repository files | Purpose |
|---|---|
| [Training](train.py) · [Evaluation](evaluate.py) · [Implementation](Project/) | Learn the policies and replay their orders |
| [Follow-up daily prices](data/post2020/) · [Model manifests](models/) | Naver source links for 30 securities, feature data, model inventory and SHA-256 checksums |
| [Reports and results](reports/) · [Daily accounts](evidence/) · [Exploratory experiments](experiments/README.md) | Verify the main comparisons and inspect alternative features, training windows and risk rules |

## Download Models

The algorithm comparison reuses the original and follow-up candidate archives below. The discount release adds 195 PPO2 models trained at 0.95 and two independently retrained 0.99 controls. Run `python3 scripts/download_models.py --group discount` to install and check the new archive. [PPO2 discount models (ZIP)](https://github.com/icloud21/CSEG516_RL_Project/releases/download/ppo-discount-v1/ppo-discount-models.zip)

[Original period · 540 candidate models](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/paired-early.zip) · [Follow-up · 630 candidate models](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/paired-late.zip) · [Independent replications · 540 models](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/baseline-replications.zip) · [Exploratory models](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/exploration-v1-models)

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
