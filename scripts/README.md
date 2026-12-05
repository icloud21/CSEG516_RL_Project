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

<a name="학습-환경-설치"></a>

## Install the training environment

The installer requires Git, curl and Python 3. It installs Python 3.7.11, TensorFlow 1.15.4 (CPU) and Stable Baselines 2.10.2 in the user cache. Run the subsequent commands in the same shell so that `RL_PY` stays set. [Pinned package versions](../Project/paper_reproduction/runtime/core-requirements.txt)

```bash
bash Project/paper_reproduction/runtime/install_author_stack.sh
RL_PY="${XDG_CACHE_HOME:-$HOME/.cache}/kospi-paper-sb2/author37/bin/python"
```

<a name="저장-모델로-거래-재현"></a>

## Replay trades with saved models

`prepare_data.py` builds and verifies the input files from the original study's prices and the follow-up Naver price series. `download_models.py` downloads the trained models and selection records and checks their SHA-256 hashes. [Code and data sources](../Project/SOURCES.md) · [Follow-up data preparation](../data/post2020/metadata.json) · [Download models](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/report-v1-models) · [Model checksums](../models/manifest.json)

For both evaluation periods, the final command checks daily account values for same-close execution, next-open execution and the higher-cost scenario against the archived records.

```bash
python3 scripts/prepare_data.py --period all
python3 scripts/download_models.py
"$RL_PY" evaluate.py --stage all --workers 4
.venv-check/bin/python evidence/verify_replay.py
```

To replay only the original study period at the closing price, run these four commands.

```bash
python3 scripts/prepare_data.py --period early
python3 scripts/download_models.py --group early
"$RL_PY" evaluate.py --stage close --workers 4
.venv-check/bin/python evidence/verify_replay.py --stage close
```

With seed 84217, `"$RL_PY" evaluate.py --stage close --seed 84217 --workers 2` repeated model selection and trading for both order rules. All 2,268 daily account values matched across 1,134 trading days and two accounts (maximum absolute error KRW 0). The share-based strategy returned +35.34% and the KRW-based strategy returned +131.45%. [Archived daily account values](../evidence/data/notebook_close.csv.gz)

To check the ten independent retraining runs (mean return +66.31%), replay the model selections using their original validation records and execute the archived orders. The full model download above already includes the baseline group.

```bash
python3 scripts/prepare_data.py --period early
python3 scripts/download_models.py --group baseline
"$RL_PY" scripts/replay_baseline_actions.py
```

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
