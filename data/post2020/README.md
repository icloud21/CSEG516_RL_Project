# Follow-up KOSPI daily prices

The follow-up experiment extends the original study's daily panel with Naver Finance prices for the same 30 KOSPI securities. The index below links directly to each security's daily series at Naver, including Samsung Electronics' common and preferred shares as separate securities.

[30 Naver series and snapshot checksums (CSV)](sources.csv) · [Price adjustments and trading halts (JSON)](metadata.json) · [Frozen technical indicators and market-risk values (CSV.gz)](report_features.csv.gz)

| Series | Trading dates | Days | Stock-day rows |
|---|---|---:|---:|
| Captured Naver daily prices | 2019-07-01 to 2025-12-30 | 1,598 | 47,940 |
| Appended to the original panel | 2020-08-19 to 2025-12-30 | 1,316 | 39,480 |
| Follow-up evaluation | 2020-09-01 to 2025-12-30 | 1,307 | 39,210 |

The overlap with the original data provides a common price unit on 2020-08-18. For each security, open, high, low and close are multiplied by the ratio of the authors' closing price to Naver's adjusted closing price on that date. Volume is divided by the same ratio and rounded. The feature file contains one row per appended stock-day, keyed by `datadate` and `tic`. The exchange's market-data rules require a separate agreement for redistribution of portal quotes, including closing prices. This directory therefore links to the provider for OHLCV and hosts the project's calculated features. [KRX market-data usage guide](https://openapi.krx.co.kr/contents/OPP/DATA/OPPDATA003.jsp)

## Rebuild the experiment input

From the repository root, run:

```bash
python3 scripts/prepare_data.py --period all
```

The script fetches the [original study's CSV](https://github.com/kongminseok/EAASTUDRL/blob/7f34003a422470140d7ba94b474bde7ecaae6879/data/kospi30_done_data.csv) and the Naver daily series, joins the stored features, and writes `data/post2020/panel.csv`. It verifies the SHA-256 of the entire 2009–2025 input against the experiment snapshot:

```text
88c846ce8b999e62ea769558db068ccbe02560c317a50ee8e7e9c59f59c5346e
```

If you have the original 30 provider responses, pass `--raw-dir /path/to/responses` to use them. The `raw_sha256` column in the index identifies each archived response; a provider revision can change the bytes retrieved today. [Data preparation script](../../scripts/prepare_data.py) · [Indicator calculations](../../Project/post2020/data_prep.py) · [Replay the saved models](../../scripts/README.md#replay-trades-with-saved-models)
