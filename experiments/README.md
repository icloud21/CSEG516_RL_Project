# Exploratory trading experiments

Before comparing order sizes, we tested changes to the state inputs, training window, and risk controls. [Run the main experiments](../scripts/README.md) · [Verify the reported results](../evidence/README.md)

| Experiment | Code | Data and comparison |
|---|---|---|
| Add one feature per stock | [Training](../Project/paper_reproduction/recheck/run_author_driver.py) · [Opening gap, prior return rank and volume](../Project/paper_reproduction/recheck/feature_inputs.py) · [Distance from the 52-week high](../Project/paper_reproduction/recheck/high52_inputs.py) | Adding one value for each of the original 30 KOSPI stocks increases the state from 181 to 211 inputs. |
| Scale inputs or rewards | [Rescale 181 inputs in the follow-up period](../Project/post2020/scaled/train_scaled.py) · [Separate input and reward scaling in the NumPy pilot](../Project/diagnostics/training_scale_check.py) | The follow-up comparison uses baseline runs with matching seeds. The pilot uses baseline accounts from the [NumPy implementation](../Project/run_experiments.py). |
| Select by Sharpe ratio or take the median order across three models | [Replay policy combinations in the original period](../Project/variance_study/consensus_orders.py) · [Compare individual policies in the follow-up period](../Project/post2020/member_control.py) | Both use the selected policies and trading dates for each window. The early follow-up experiment grouped orders from 15 independently run policies into sets of three. |
| Sell 50% on the first risk signal or cap purchases in one stock at 20% of assets | [Partial liquidation](../Project/post2020/half_risk/episode_env.py) · [KRW orders and the 20% cap](../Project/post2020/half_risk/won_cap20/environment.py) · [Compare capped and uncapped orders](../Project/post2020/half_risk/won_cap20/compare_cap.py) | The order rules can be tested on synthetic prices. Return comparisons require the selected policies and account trajectories for each strategy. |
| Train from 2009 or on the latest five years | [Train on five years](../Project/post2020/half_risk/paper/training_window/train_window.py) · [Evaluate both accounts](../Project/post2020/half_risk/paper/training_window/evaluate_window.py) | The five-year runs use the same seeds, trading dates and training budgets as the expanding-window runs. |
| Select after one validation run or ten runs with different order noise | [Compare single-run and mean Sharpe ratios](../Project/post2020/half_risk/paper/validation_repeats/run.py) · [Resample validation data](../Project/variance_study/validation_sensitivity.py) | The repeat-validation script uses three KRW-trained models and the per-seed JSON and NPZ files produced by the [evaluation script](../Project/post2020/half_risk/paper/paired_training/evaluate.py). |
| Compare the authors' accounts with the independently trained accounts | [Archived accounts and trades](../Project/paper_reproduction/archive_checks/check_orders.py) · [Orders and profit or loss](../Project/paper_reproduction/recheck/order_gap_diagnosis.py) · [Balances between windows](../Project/diagnostics/window_handoff.py) · [Validation scores and balances](../Project/paper_reproduction/recheck/check_validation_accounts.py) | Each script names the accounts and dates it checks against the authors' pinned revision and our training and selection records. |

## Evidence for the return-rank and opening-gap features

We tested the two features separately. Ülkü and Onishchenko studied short-term reversals among the highest- and lowest-return stocks in the KOSPI 200. Seok and colleagues studied overnight returns and subsequent short-term returns in Korea. The opening gap is the change from the previous close to the current open. [Institutional Overcrowding Everyday](https://doi.org/10.1080/15427560.2021.1892678) · [Do Overnight Returns Truly Measure Firm-Specific Investor Sentiment in the KOSPI Market?](https://doi.org/10.3390/su11133718)

| Inputs | Mean cumulative return over 5 runs at the daily close |
|---|---:|
| Original 181 inputs, most recent baseline batch | +74.25% |
| Add prior-day return rank | +68.14% |
| Add opening gap | +62.30% |

The return-rank result was 6.11 percentage points below the five-run baseline but 1.83 points above the ten-run baseline (+66.31%). These exploratory runs covered the authors' account period and used independent policy initializations. The final order-sizing comparison kept the original 181 inputs and paired the initialization seeds across strategies. [Feature comparison data](feature-comparison.csv)

## Run an experiment

Run the commands in Bash from the repository root on Linux or WSL2. The first check uses synthetic prices to test trading halts, opening gaps, fees, the 20% purchase cap and balances carried between windows. [Install the training environment](../scripts/README.md#install-the-training-environment)

```bash
RL_PY="${XDG_CACHE_HOME:-$HOME/.cache}/kospi-paper-sb2/author37/bin/python"
"$RL_PY" Project/post2020/half_risk/won_cap20/check_environment.py
```

The following commands train five runs from scratch with each stock's proximity to its 52-week closing high. To test another feature, replace both instances of `high52` with `gap`, `rank` or `volume`. Results go to `training-output`. The authors' training function does not set the initialization seed, so returns can vary between runs.

```bash
python3 scripts/prepare_data.py --period early
CHECK=Project/paper_reproduction/recheck
"$RL_PY" "$CHECK/run_author_driver.py" --feature high52 --output training-output/features/high52
```

To check the training inputs against raw closes, opens and trading volume, run `prepare_data.py --period early` first, then download the authors' raw CSV and verify its SHA-256 checksum. [Pinned source CSV](https://github.com/kongminseok/EAASTUDRL/blob/7f34003a422470140d7ba94b474bde7ecaae6879/data/kospi_30_2009_2020.csv)

```bash
curl -fL https://raw.githubusercontent.com/kongminseok/EAASTUDRL/7f34003a422470140d7ba94b474bde7ecaae6879/data/kospi_30_2009_2020.csv -o data/eaastudrl/kospi_30_2009_2020.csv
echo '089972b65d28911a22b3c28dd116b09be3bf0288cc456a16d0d7a4624995142b  data/eaastudrl/kospi_30_2009_2020.csv' | sha256sum -c -
```

Some comparison and plotting scripts read per-seed accounts, selection records or summary tables generated by earlier experiments. For example, `compare_volume.py` reads the baseline comparison in `features_tf154/comparison.json`.

## Download exploratory models

List the available groups, then download the experiment you need. Use `--group all` to download every group. [Exploratory model release](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/exploration-v1-models) · [File checksums and model counts](model-manifest.json)

```bash
python3 scripts/download_exploratory_models.py --list
python3 scripts/download_exploratory_models.py --group feature-high52
```

| Group | Archived weights |
|---|---|
| `feature-gap`, `feature-rank`, `feature-volume`, `feature-high52` | One feature per group. Each contains 5 runs × 18 windows × 3 candidates and the selected policy for each window. |
| `window5y` | Five-year training windows, 5 seeds × 18 windows × 3 candidates. |
| `stream-post2020`, `scale181` | Selected policies from 15 independent follow-up runs and 5 runs with rescaled inputs, respectively. |
| `risk-and-caps` | Candidates and selected policies for partial or full liquidation, trend filters, KRW orders and the 20% purchase cap in the follow-up period. |
| `legacy-tf150`, `legacy-table4` | Candidates and selected policies for the TensorFlow 1.15.0 comparison, and selected policies from the initial replication of Table 4, respectively. |
| `numpy-pilot` | Selected NumPy policies using the baseline inputs, return rank or opening gap. |

The downloader verifies SHA-256 checksums for each ZIP and each extracted file. It restores the window settings, selection criteria, results and model files where the scripts expect them. Some paths share identical weights, so the number of restored paths exceeds the number of distinct models. [Models for the final comparison and independent baseline runs](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/report-v1-models)

## Verification

We tested the purchase cap in a separate directory with the authors' preprocessed price panel and TensorFlow 1.15.4 on CPU. All four features produced 211 inputs for each of 2,876 trading days. For each feature, the checksum of the 30 added columns matched the training record. These checks covered feature construction and restoration of the archived weights. Use the training commands above to measure returns from new runs. [Pinned code and data from the baseline study](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)
