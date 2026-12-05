# CSEG516 Term Project<br>Order Sizing for KOSPI Trading

Sogang University · Introduction to Reinforcement Learning · Fall 2026

[Final report (PDF, Korean)](CSEG516_Report.pdf) · [Submission slides (PPTX, Korean)](CSEG516_Report.pptx) · [Download the results tables (HTML)](https://github.com/icloud21/CSEG516_RL_Project/raw/refs/heads/main/experiment_results.html) · [Results by seed (CSV)](reports/paired-seed-results.csv)

## Project Overview

When two stocks receive buy signals of equal strength, should an agent buy the same number of shares or invest roughly the same amount of Korean won (KRW)? We compare the cumulative returns of these two rules on 30 KOSPI stocks.

| Experiment | Design or result |
|---|---|
| Replication | Recalculating the five published accounts gave a mean return of +84.725%. Ten independent runs using the authors’ training functions and our reconstructed environment averaged +66.31%. [Published accounts, p. 5](CSEG516_Report.pdf#page=5) · [Independent retraining, p. 8](CSEG516_Report.pdf#page=8) |
| Order sizing | We trained each rule separately using the same five seeds, 181 inputs and training budget. Both used the same risk-triggered liquidation rule during validation and trading. [Implementation and sources, p. 4](CSEG516_Report.pdf#page=4) |
| Model selection | Of A2C, PPO2, and DDPG, the model with the highest Sharpe ratio on the preceding 63 trading days traded the next window. [Selections by window and seed (CSV)](evidence/data/next_open_policy_selections.csv) |

![Separate training for the two order-sizing rules, model selection, and evaluation at the close or next open](diagram.png)

## Project Structure

| Purpose | Files |
|---|---|
| Train models and replay trades | [Training script](train.py) · [Evaluation script](evaluate.py) |
| Trading environment, data, and weights | [Implementation](Project/) · [Price data and preprocessing metadata](data/) · [Model files and checksums](models/) |
| Results and verification | [Reports and results](reports/) · [Exploratory experiments](experiments/README.md) · [Daily account records](evidence/) |

## Model Weights

[Original study period · 540 models](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/paired-early.zip) · [Follow-up period · 630 models](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/paired-late.zip) · [Independent replications · 540 models](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/baseline-replications.zip) · [Exploratory model releases](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/exploration-v1-models)

## Setup

To verify the report, use Python 3.10 or later on Linux or Ubuntu under WSL2.

```bash
git clone https://github.com/icloud21/CSEG516_RL_Project.git
cd CSEG516_RL_Project
python3 -m venv .venv-check
.venv-check/bin/python -m pip install -r requirements.txt
```

## Usage

```bash
.venv-check/bin/python evidence/verify_report.py
```

A successful run ends with `All report checks passed.` [Install the training environment](scripts/README.md#install-the-training-environment) · [Replay trades with saved models](scripts/README.md#replay-trades-with-saved-models) · [Train from scratch](scripts/README.md#train-from-scratch)

## Hyperparameters

| Model | Training steps per window | Settings |
|---|---:|---|
| A2C | 30,000 | 5-step rollouts, learning rate 0.0007 |
| PPO2 | 99,968 | 128-step rollouts, 8 minibatches, 4 epochs per update, entropy coefficient 0.005 |
| DDPG | 10,000 | Batch size 128, actor learning rate 0.0001, critic learning rate 0.001 |

Initial capital was KRW 1 billion. Each trade incurred a fee of 0.10% of its value. The discount factor was 0.99, and the reward was the daily change in portfolio value multiplied by 0.0001. [Training implementation](Project/post2020/half_risk/paper/paired_training/train.py)

## Evaluation Metrics

| Metric | Definition |
|---|---|
| Cumulative return and paired difference | Final gain or loss as a percentage of initial capital. For each seed, subtract the share-based return from the KRW-based return, in percentage points (pp). |
| Run-to-run variation and drawdown | Sample standard deviation of returns across five seeds, and the mean of the five accounts’ maximum peak-to-trough declines. |
| 95% confidence interval | A paired t interval across five seeds for each comparison. For next-open trades, a second interval uses 20,000 bootstrap samples of 20-trading-day blocks shared by both strategies. |

[Metric definitions and verification data](evidence/README.md)

## KRW-Based Order Sizing

| Rule | Number of shares requested |
|---|---|
| Share-based | Absolute value of the integer trading signal |
| KRW-based | Absolute signal × previous day's mean closing price across all 30 stocks ÷ the stock's previous closing price, rounded down to whole shares |

[Order-sizing implementation](Project/post2020/half_risk/paper/paper_comparison.py)

| Execution and period | Share-based | KRW-based | Mean difference | Equal-weight buy and hold |
|---|---:|---:|---:|---:|
| Same-day close · 2016-01-05 to 2020-08-14 | +58.41% | +104.36% | +45.95 pp | — |
| Next open · 2016-01-04 to 2020-08-13 | +60.49% | +107.25% | +46.76 pp | +67.61% |
| Next open · 2020-09-01 to 2025-12-30 | +10.72% | +38.41% | +27.70 pp | +90.04% |

- KRW-based orders outperformed share-based orders for all five seed pairs in each comparison. Buy and hold had the highest return in the follow-up period.
- In both next-open tests, the 95% block-bootstrap interval for the return difference included zero. We also used the follow-up period to develop the strategy. Its performance on a new period remains untested.

<details>
<summary>Execution and retraining checks</summary>

- Models trained with closing-price execution were evaluated using the previous close to decide and the next open to trade. Tradable days were identified retrospectively from daily market data.
- Saved models were replayed over both periods. In a fresh environment, six of the 1,170 candidate models were retrained across two representative windows and their weights matched.

</details>

![Cumulative returns for share-based orders, KRW-based orders, and buy and hold in both evaluation periods](reports/figures/next-open-returns.png)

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
