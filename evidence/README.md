<a name="일별-계좌로-보고서-수치-확인하기"></a>

# Verify the report against daily account values

The daily account values and purchase amounts by stock price group reproduce the mean return in Table 4 of the original study, our strategy returns and drawdowns, and the share of purchases allocated to each price group. [Replay trades with saved models](../scripts/README.md#replay-trades-with-saved-models)

<a name="실행"></a>

## Run the checks

From the repository root, use Python 3.10 or newer and NumPy. The script reads the archived accounts and reports independent retraining results, five-seed comparisons, returns under higher transaction costs, annualized Sharpe ratios, maximum drawdowns, years in which the KRW-based strategy led, and confidence intervals for return differences.

```bash
python -m pip install numpy
python evidence/verify_report.py
```

The optional command below downloads the authors' 90 account CSVs (5 runs × 18 windows) from their 2022 commit. It checks each file's Git hash, verifies continuity between the closing value of each window and the opening value of the next, and compares valuations on the first day and the final two days with the archived records.

```bash
python evidence/verify_report.py --check-author-files
```

The final line reads `All report checks passed.` if the figures match to the precision used in the report. A mismatch in the file hashes, trading-day counts, account columns or calculated figures stops the check and identifies the failed item.

<a name="시드별-결과표"></a>

## Results by seed

Each row compares share-based and KRW-based orders for one matching seed. There are five seed pairs for each of three scenarios (one same-close and two next-open). Returns and maximum drawdowns are percentages. `won_minus_share_pp` is the difference in cumulative return (KRW-based minus share-based) in percentage points. The dates are the actual first and last evaluation days. [Download the results by seed](../reports/paired-seed-results.csv)

To regenerate the table from the repository root, run `python evidence/export_seed_results.py`.

### Check one result by hand

For the follow-up period, open the daily accounts and find the last row (`20251230`). For seed `84217`, `share_84217` ends at KRW 1,022,436,004 and `won_84217` at KRW 1,484,241,817, rounded to whole won. Divide each by the initial KRW 1 billion, subtract one and multiply by 100. This gives +2.24% and +48.42%, an improvement of 46.18 percentage points for that seed. Repeat for the five matching pairs and average their unrounded differences to obtain the +27.70 pp reported on page 14. The first row is the account value after the first trading day, so use the initial capital as the denominator. [Follow-up daily accounts (CSV.gz)](data/open_late_10bp.csv.gz) · [Per-seed comparison (CSV)](../reports/paired-seed-results.csv)

## Separating execution, selection and training

The next-open crossover follows four accounts per seed. A uses share sizing throughout. B keeps A’s selected policy and inference random draws but executes in KRW. C uses the same share-trained candidates, selects them using KRW validation and executes in KRW. D uses KRW-trained candidates under the same validation and execution rules. Every account carries its own cash and positions forward. A different fill can therefore change the policy’s next input and order. [Crossover replay](../scripts/replay_open_crossover.py) · [Results by seed](../reports/next-open-crossover-by-seed.csv)

The original A and D daily values are in `data/open_{early,late}_10bp.csv.gz`. The added B and C accounts are the `fixed_<seed>` and `reselected_<seed>` columns in `data/open_cross_{early,late}.csv.gz`. Each row of the selection file gives the trading window, the three winners and the KRW validation scores of the share-trained candidates. [Window selections](data/open_cross_selections.csv)

Run `python scripts/summarize_open_crossover.py` to check the paired-seed and 20-trading-day block intervals for all four comparisons in each period. These exploratory intervals describe this order of changes. Run `python evidence/export_next_open_diagnostics.py` to verify the year-end returns. After replaying the original next-open accounts, add `--replayed` to check the first differing purchase and the 2025 stock exposure. [Confidence intervals](../reports/next-open-crossover-intervals.csv) · [Year-end returns](../reports/next-open-year-ends.csv) · [First fill and stock exposure](../reports/next-open-replay-diagnostics.json)

## Policies selected for next-open trading

Each row pairs the two order rules for the same seed and trading window. Five seeds and 18 original-period windows yield 90 pairs. The follow-up period has 21 windows and 105 pairs. For each rule, the model with the highest Sharpe ratio over the preceding 63 validation sessions traded that window. The last trading window in each period ends on the last available evaluation date. [Paired policy selections (CSV)](data/next_open_policy_selections.csv)

| Period | Order rule | A2C | PPO2 | DDPG |
|---|---|---:|---:|---:|
| Original | Share-based | 29 | 30 | 31 |
| Original | KRW-based | 32 | 31 | 27 |
| Follow-up | Share-based | 36 | 28 | 41 |
| Follow-up | KRW-based | 31 | 31 | 43 |

The selected algorithm differed in 57 of the 90 original-period pairs and 58 of the 105 follow-up pairs. The two order rules trained separate policies, including when the same algorithm was selected. Selection frequency describes how often each candidate won validation. It does not measure its individual contribution to trading returns.

To regenerate the CSV, [set up the saved models and replay runtime](../scripts/README.md#replay-trades-with-saved-models) and run `"$RL_PY" evaluate.py --stage open --workers 4`. Then run `python evidence/export_policy_selections.py` with the Python environment used for verification. The exporter reads `folds[].winner` from `next_open/results/{early_sensitivity,late_strict}/{share,won}/seed_<seed>.json`, checks each winner against all three validation scores, and labels the replay's `PPO` implementation as `PPO2`. It checks each paired ledger's SHA-256 hash and compares every daily account value with the published 0.10% cost accounts to within KRW 0.01. [Replay and policy selection code](../Project/post2020/paired_order_training/next_open/replay.py) · [CSV exporter](export_policy_selections.py)

<a name="자료의-출처"></a>

## Data sources

| File | Source | Observations |
|---|---|---|
| [author_endpoints.csv](data/author_endpoints.csv), [author_blob_ids.csv](data/author_blob_ids.csv) | [Table 4 of the original study](https://doi.org/10.3390/app13010633) and [the authors' account records](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879/resultss) | Starting value and values on August 13 and 14, 2020 for each of five runs, plus Git object IDs for the 90 original files. Run IDs 1–5 follow the authors' run order. |
| [independent_close.csv.gz](data/independent_close.csv.gz) | Per-run `daily.csv` from two independent batches of the authors' training function (`author_results` and `author_results_tf154_cpu_repeat`) | Daily values from two batches of five runs. The available records do not identify matching seeds for the authors' runs. |
| [notebook_close.csv.gz](data/notebook_close.csv.gz) | Accounts regenerated from the saved models using the [same-close replay script](../Project/post2020/paired_order_training/notebook_calendar.py) | Two order rules and five matching seeds over the authors' account period, 2016-01-05 to 2020-08-14 (1,134 rows). |
| `data/open_{early,late}_10bp.csv.gz` | `dates` and `nav` in each next-open replay's `seed_*.npz`, plus the account that initially invested equal amounts in each stock and held them | Original study period, 2016-01-04 to 2020-08-13 (1,134 trading days). Follow-up period, 2020-09-01 to 2025-12-30 (1,307 trading days). Trading cost is 0.10% on each buy and sell. |
| [early_strict_endpoints.csv](data/early_strict_endpoints.csv) | First and last `nav` values from the ten original-period `early_strict` replay accounts | One shared starting balance and two ending balances for each seed, in KRW. This check excludes a stock from fills when its recorded volume is zero, including Celltrion. |
| `data/open_{early,late}_30bp.csv.gz` | Accounts replayed at a 0.30% cost per side, with model selection repeated on validation data and subsequent trades based on updated cash and positions | Daily account values for both rules. Model weights are fixed at those trained for the 0.10% scenario. |
| [purchase_krw_by_price_group.csv](data/purchase_krw_by_price_group.csv) | Simulated quantities filled and opening prices in both periods | Total KRW spent by seed and strategy on the bottom, middle and top ten stocks ranked by the previous adjusted close. The first evaluation day is omitted because no previous-close rank was available. |

Each `.csv.gz` decompresses to a UTF-8 CSV. The `date` column is a trading day in YYYYMMDD format. All other columns are KRW account values. Columns `share_<seed>` and `won_<seed>` use the same initialization seed. Archived values retain fractional won so rounding to whole won does not affect cumulative return differences.

For next-open records, the extraction checked the trade files' SHA-256 hashes and verified that daily cash plus the closing value of stock holdings equaled the recorded net asset value. [Verification file checksums](data/checksums.json)

To reproduce the Celltrion sensitivity check, prepare the data and saved models, then run `"$RL_PY" evaluate.py --stage open --workers 4` from the repository root. Under `Project/post2020/paired_order_training/next_open/results/early_strict/`, each `{share,won}/seed_<seed>.npz` contains the daily account values. The CSV records `nav[0]` and `nav[-1]` for January 4, 2016 and August 13, 2020. The replay also writes both returns and their difference for each seed to `next_open/results/paired.csv`. The main original-period analysis allows fills on the Celltrion dates with independently confirmed trading. [Replay setup](../scripts/README.md#replay-trades-with-saved-models) · [Celltrion trading dates](../Project/post2020/paired_order_training/next_open/celltrion_tradability.json)

<a name="지표-정의와-비교-기준"></a>

## Metrics and comparisons

- Each account starts with KRW 1 billion. Cumulative return is ending value divided by starting value minus one. Maximum drawdown is the largest percentage decline from a prior account peak. Summary tables average the drawdowns across runs and report the sample standard deviation of cumulative returns (denominator `n − 1`).
- Recomputing the original paper's five accounts gives +84.725%. The ten independent retraining runs averaged +66.31% with a sample standard deviation of 25.04 percentage points across all ten runs. The separate five-seed share-based baseline averaged +58.41%. These groups differ in their samples and how their seeds were controlled.
- For both same-close and next-open execution, the paired t interval uses the five seed-matched return differences on a fixed market history. The next-open 95% intervals are [1.93, 91.60] percentage points for the original period and [5.56, 49.83] for the follow-up. A separate next-open check holds the models fixed and resamples 20-day blocks of trading days 20,000 times, drawing the same dates for both strategies. Its intervals span zero in both periods.
- For each run, the high-price purchase share is the amount spent on the ten stocks with the highest previous close divided by total purchases. The reported share is the mean across the five runs. The grouped totals are available here. Replaying the models yields individual stock prices and order quantities.
