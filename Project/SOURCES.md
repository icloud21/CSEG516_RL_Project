# Code and data sources

The 30-stock Korean market baseline follows Table 4 of *Empirical Analysis of Automated Stock Trading Using Deep Reinforcement Learning* by Minseok Kong and Jungmin So (2023). We used the authors' notebooks, preprocessed data, training functions and account records. The report presents their published accounts, our independent retraining runs and our paired order-sizing runs as three separate comparisons. [Research paper](https://doi.org/10.3390/app13010633) · [Pinned author code and data](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)

| Component | Source and implementation |
|---|---|
| Baseline trading environment | `paper_reproduction/recheck/run_author_driver.py` fetches the authors' training functions and notebooks and checks their Git blob hashes. `paper_reproduction/restore_env.py` reconstructs the trading rules and account state. |
| Order-sizing experiment | `post2020/half_risk/paper/paired_training/train.py` and `post2020/paired_order_training/train_late.py` compare share-based and KRW-based orders using matched seeds and equal training budgets. `fold_calendar.json` records training windows, validation and trading dates, and risk thresholds so each run can use the same inputs independently. |
| Market data | `post2020/data_prep.py` contains the price and volume adjustments for Naver data and the technical-indicator and market-risk calculations. From the repository root, `scripts/prepare_data.py` fetches the authors' price CSV and Naver daily prices, combines them with features by date and stock, and verifies SHA-256 checksums for both panels. `data/post2020/report_features.csv.gz` contains the indicators and market-risk values calculated for the extended period. |
| Execution and trading costs | `post2020/paired_order_training/notebook_calendar.py` selects an A2C, PPO or DDPG policy by validation Sharpe ratio and marks the account at the same day's close on each of the authors' 1,134 observation dates. `next_open/replay.py` makes decisions at the prior close and fills at the next open. `cost_sensitivity/replay_high_cost.py` repeats policy selection and execution at the higher trading cost. |

Market data and preprocessing: [Authors' KOSPI preprocessing code](https://github.com/kongminseok/EAASTUDRL/blob/7f34003a422470140d7ba94b474bde7ecaae6879/preprocessing/preprocessors_kospi.py) · [Naver Finance](https://finance.naver.com/)

Stable Baselines and TensorFlow retain the license and attribution notices of their respective distributions. Model and data attribution follows the sources listed above. [Stable Baselines](https://github.com/hill-a/stable-baselines) · [TensorFlow](https://github.com/tensorflow/tensorflow)
