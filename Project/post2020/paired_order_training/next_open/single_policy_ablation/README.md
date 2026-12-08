# Algorithm and model-selection comparison

All accounts trade the same 30 stocks in KRW-sized orders at the next opening price, with a fee of 0.10% per side. Each account carries its own cash, positions and pending risk liquidations across trading windows. A fixed-algorithm account adopts the newly trained candidate of that algorithm in each window. The other two accounts select a candidate using the previous 63 trading days. All five use the original training budgets (A2C 30,000 steps, PPO2 99,968 and DDPG 10,000).

| Strategy | 2016–2020 mean cumulative return | 2020–2025 mean cumulative return |
|---|---:|---:|
| Highest validation Sharpe ratio | +107.25% | +38.41% |
| A2C | +72.62% | +27.21% |
| PPO2 | +96.37% | +26.61% |
| DDPG | +50.17% | +47.71% |
| Highest validation cumulative return | +97.86% | +37.43% |

Each period uses five paired seeds. DDPG exceeded Sharpe selection by 9.30 percentage points in the follow-up period and lagged by 57.08 points in the original period. The follow-up paired-seed 95% interval for that difference was −8.64 to +27.23 points. The best-validation-return and best-Sharpe rules selected different candidates in 24 of 90 original-period windows and 31 of 105 follow-up windows.

[Setup and replay commands](../../../../../scripts/README.md#replay-the-algorithm-and-discount-experiments) · [Daily-account statistics](results/summary.csv) · [Returns and drawdowns by seed](results/by_seed.csv) · [Validation scores and selections](results/selections.csv)

The two compressed daily CSVs contain all 50 accounts. The ten control ledgers in `controls/` preserve the original daily positions, fills and fees for the published Sharpe selector. Their JSON files include the corresponding checksums for the public model archives. The [replay](replay_single_policies.py) checks validation scores, candidate weights and every control NAV. The [standalone verifier](check_results.py) recomputes the results from the daily accounts.
