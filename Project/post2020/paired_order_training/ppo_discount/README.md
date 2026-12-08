# PPO2 training discount

This comparison changes PPO2's discount factor from 0.99 to 0.95. A portfolio reward 20 trading steps ahead receives a weight of about 0.818 or 0.358, respectively. The GAE parameter stays at 0.95 in both conditions. The original training function, seeds, inputs, training dates, KRW order-sizing rule and 99,968 PPO2 steps per window are shared. Each period uses the same five seeds.

| Evaluation | Trading policy | Return at γ = 0.99 | Return at γ = 0.95 | Change (pp) | Improved seeds |
|---|---|---:|---:|---:|---:|
| 2016–2020 | PPO2 | +96.37% | +83.89% | −12.48 | 2/5 |
| 2020–2025 | PPO2 | +26.61% | +29.19% | +2.57 | 3/5 |
| 2016–2020 | Validation Sharpe selection | +107.25% | +85.59% | −21.66 | 2/5 |
| 2020–2025 | Validation Sharpe selection | +38.41% | +36.69% | −1.72 | 3/5 |

The selector retains the original A2C and DDPG candidates, replaces only PPO2 and selects again on the previous 63 trading days. The winning algorithm changed in 24/90 original-period windows and 35/105 follow-up windows. All four paired-seed 95% intervals include zero. The main strategy retains γ = 0.99.

[Setup, model download and replay commands](../../../../scripts/README.md#replay-the-algorithm-and-discount-experiments) · [Uncertainty, drawdowns and seed variability](results/summary.csv) · [Returns by seed](results/by_seed.csv) · [Validation scores and selections](results/selections.csv) · [Account activity](results/account-activity.csv)

![Seed-paired return differences when changing gamma](results/discount-effects.png)

The two compressed CSVs and ten per-seed NPZ ledgers in `results/` cover all 40 accounts. The ledgers include cash, positions, fills, fees, tradability and forced exits. [Training](train_discount.py) · [Next-open policy replay](gamma_eval.py) · [Model and account verification](check_summary.py) · [Figure generator](plot_effects.py)
