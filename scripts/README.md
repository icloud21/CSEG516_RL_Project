<a name="실험-재현-방법"></a>

# Reproduce the experiments

Use Bash on x86-64 Linux or Ubuntu under WSL2. Run the commands from the repository root.

```bash
git clone https://github.com/icloud21/CSEG516_RL_Project.git
cd CSEG516_RL_Project
```

<a name="보고서-수치와-그래프"></a>

## Verify the report and regenerate the chart

Python 3.10 or newer and NumPy are sufficient to recompute returns, maximum drawdowns and confidence intervals from the daily account values. The final line reads `All report checks passed.` when the figures match. [Verification data and metric definitions](../evidence/README.md)

```bash
python3 -m venv .venv-check
.venv-check/bin/python -m pip install numpy
.venv-check/bin/python evidence/verify_report.py
```

Append `--check-author-files` to the last command to verify the Git hashes and ending account values of all 90 CSV files from the original study. To regenerate the return chart, add Matplotlib to the same environment.

```bash
.venv-check/bin/python -m pip install matplotlib
.venv-check/bin/python scripts/plot_next_open_returns.py
```

For the Korean chart on page 13 of the report, add `--language ko`. The script uses an installed Korean font, such as Noto Sans CJK KR on Linux or Malgun Gothic on Windows.

<a name="학습-환경-설치"></a>

## Install the training environment

The installer requires Git, curl and Python 3. It installs Python 3.7.11, TensorFlow 1.15.4 (CPU) and Stable Baselines 2.10.2 in the user cache. Run the subsequent commands in the same shell so that `RL_PY` stays set. [Pinned package versions](../Project/paper_reproduction/runtime/core-requirements.txt)

```bash
bash Project/paper_reproduction/runtime/install_author_stack.sh
RL_PY="${XDG_CACHE_HOME:-$HOME/.cache}/kospi-paper-sb2/author37/bin/python"
```

<a name="저장-모델로-거래-재현"></a>

## Replay trades with saved models

`prepare_data.py` builds and verifies the input files from the original study's prices and the follow-up Naver price series. `download_models.py` downloads the trained models and selection records and checks their SHA-256 hashes. [Code and data sources](../Project/SOURCES.md) · [Follow-up prices, source links and checksums](../data/post2020/) · [Download models](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/report-v1-models) · [Model checksums](../models/manifest.json)

Use `RL_PY` from the CPU setup above and `.venv-check` from [the report check](#verify-the-report-and-regenerate-the-chart). The final command compares every daily strategy account value against the archived records for both periods, including the next-open and higher-cost runs.

```bash
python3 scripts/prepare_data.py --period all
python3 scripts/download_models.py
"$RL_PY" evaluate.py --stage all --workers 4
.venv-check/bin/python evidence/verify_replay.py
```

On 8 December 2026 we tested the full two-period replay in a fresh clone on Ubuntu under WSL2 using the public sources and an empty package cache. All 30 Naver downloads matched their recorded SHA-256 hashes. The complete 2009–2025 price panel also matched the experiment snapshot. In the follow-up period, all 13,070 daily account values (two strategies × five seeds × 1,307 days) matched the published accounts exactly. Mean cumulative returns were +10.72% for share-sized orders and +38.41% for KRW-sized orders. [Data sources and panel checksum](../data/post2020/) · [Published follow-up accounts](../evidence/data/open_late_10bp.csv.gz)

To replay only the original study period at the closing price, run these four commands.

```bash
python3 scripts/prepare_data.py --period early
python3 scripts/download_models.py --group early
"$RL_PY" evaluate.py --stage close --workers 4
.venv-check/bin/python evidence/verify_replay.py --stage close
```

To check the ten independent retraining runs (mean return +66.31%), replay the model selections using their original validation records and execute the archived orders. The full model download above already includes the baseline group.

```bash
python3 scripts/prepare_data.py --period early
python3 scripts/download_models.py --group baseline
"$RL_PY" scripts/replay_baseline_actions.py
```

## Replay the four order-sizing combinations

After preparing the prices and the original-period and follow-up model archives above, run this command from the repository root. It keeps the trained candidates fixed for the execution and validation comparisons, then switches to the KRW-trained candidates for the final comparison.

```bash
"$RL_PY" scripts/replay_open_crossover.py --workers 4 --output reproduction-output/open-crossover
```

The output directory includes `next-open-crossover-by-seed.csv` (four accounts for each period and seed), daily account values for the two intermediate combinations, and the selected policies for each window. [Published per-seed results](../reports/next-open-crossover-by-seed.csv) · [Account definitions](../evidence/README.md#separating-execution-selection-and-training)

## Replay the algorithm and discount experiments

The policy comparison on report page 19 uses the original-period and follow-up model banks. The PPO2 discount study is a supplementary repository experiment. The daily accounts for both are included in Git. Run the checks from the repository root with Python 3.10+ and NumPy.

```bash
PAIRED=Project/post2020/paired_order_training
POLICIES="$PAIRED/next_open/single_policy_ablation"
DISCOUNT="$PAIRED/ppo_discount"
.venv-check/bin/python "$POLICIES/check_results.py"
.venv-check/bin/python "$DISCOUNT/check_summary.py"
```

To reproduce every policy decision, install the pinned training runtime above. The early and late downloads include the original candidate banks for both experiments. The discount download contains 195 PPO2 candidates trained at γ = 0.95 and two γ = 0.99 retraining controls. All three assets are verified against the [release manifest](../models/manifest.json).

```bash
python3 scripts/prepare_data.py --period all
python3 scripts/download_models.py --group early
python3 scripts/download_models.py --group late
python3 scripts/download_models.py --group discount
"$RL_PY" "$POLICIES/replay_single_policies.py" --workers 4
"$RL_PY" "$DISCOUNT/gamma_eval.py" --workers 4
.venv-check/bin/python "$POLICIES/check_results.py" --results reproduction-output/single-policy
.venv-check/bin/python "$DISCOUNT/check_summary.py" --results reproduction-output/ppo-discount --audit-models
```

The first replay builds 50 next-open accounts for three fixed algorithms and two model-selection rules. The second builds 40 accounts for PPO2 alone and the three-candidate Sharpe selector, each at two PPO2 discounts. Both checks compare every trading date and account against the published daily tables (tolerance KRW 0.0001). The discount check also compares daily cash, positions, fills and fees, along with all 195 sets of validation scores and selected policies. The model audit compares the 195 new candidates with their γ = 0.99 parents and checks the two reproducibility controls. [Algorithm results](../Project/post2020/paired_order_training/next_open/single_policy_ablation/README.md) · [Discount results](../Project/post2020/paired_order_training/ppo_discount/README.md)

To repeat one γ = 0.95 training window from scratch, run either of the first two commands below. Fresh weights are written to `training-output/ppo-discount/`. When the published discount bank is installed, the trainer compares each new parameter tensor with its released counterpart. The full training command runs all 195 windows, plus one γ = 0.99 control per period.

```bash
"$RL_PY" "$DISCOUNT/train_discount.py" --period early --seed 84217 --fold 1
"$RL_PY" "$DISCOUNT/train_discount.py" --period late --seed 84217 --fold 1
# Both periods and all seeds
"$RL_PY" "$DISCOUNT/train_discount.py" --workers 4
"$RL_PY" "$DISCOUNT/gamma_eval.py" --bank training-output/ppo-discount/gamma095 --output reproduction-output/retrained-discount --workers 4
.venv-check/bin/python "$DISCOUNT/check_summary.py" --results reproduction-output/retrained-discount
```

A separate checkout prepared both price panels and the Celltrion tradability record, verified their hashes and replayed both full periods using the release weights. All 61,025 daily account values in the algorithm comparison and all 48,820 in the discount comparison matched the archived values exactly. For each period, the first window with seed 84217 was also retrained from scratch at γ = 0.95. After 99,968 steps, all 35,611 parameter values in each model matched its release copy. The other γ = 0.95 candidates were verified by replay and model audit.

<a name="처음부터-학습"></a>

## Train from scratch

Install the training environment and run `python3 scripts/prepare_data.py --period all` to prepare prices for both periods. This example trains A2C, PPO and DDPG under the share-based rule for the first 63-trading-day evaluation window of the original study.

```bash
"$RL_PY" train.py --period early --arm share --seed 84217 --fold 1 --workers 1
```

The full comparison trains both order rules in both periods with seeds 84217, 156419, 237467, 318721 and 409261. It writes 1,170 candidate models to `training-output/`. The second command evaluates the new weights.

```bash
"$RL_PY" train.py --period all --workers 2
KOSPI_EARLY_BANK="$PWD/training-output/early" KOSPI_LATE_BANK="$PWD/training-output/late" \
  "$RL_PY" evaluate.py --stage all --workers 4
```

Outputs under `Project/post2020/paired_order_training/` are `results/notebook_calendar.json`, `next_open/results/summary.json` and `cost_sensitivity/replayed_30bp.json`. Use a separate clone to evaluate new weights if you also want to keep replay outputs from the published weights.

To repeat the independent retraining for Table 4, run both commands below. Each performs five training runs. Results can vary because the authors' training function leaves the initialization seed unset. [Original paper](https://doi.org/10.3390/app13010633) · [Authors' code at the pinned revision](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)

```bash
"$RL_PY" Project/paper_reproduction/recheck/run_author_driver.py --feature baseline --output training-output/author-set-1
"$RL_PY" Project/paper_reproduction/recheck/run_author_driver.py --feature baseline --output training-output/author-set-2
```
