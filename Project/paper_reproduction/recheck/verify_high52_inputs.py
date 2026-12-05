"""Independently reconstruct the 52-week closing-high ratio from the original tape."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from verify_feature_inputs import (DATA, HERE, check_saved_runs,
                                   market_from_published_panel, replay_identical_actions)
from high52_inputs import append_high52_inputs


def reconstruct(market):
    path = DATA.with_name("kospi_30_2009_2020.csv")
    raw = pd.read_csv(path, usecols=["datadate", "tic", "prccd", "ajexdi", "cshtrd"])
    raw = raw.set_index(["datadate", "tic"]).sort_index()
    assert raw.index.is_unique
    close_panel = (raw.prccd / raw.ajexdi).unstack()
    np.testing.assert_array_equal(close_panel.index.values, market.dates)
    np.testing.assert_array_equal(close_panel.columns.values, market.tickers)
    prices = close_panel.values
    np.testing.assert_array_equal(prices, market.prices)
    volumes = raw.cshtrd.unstack().values
    valid = np.isfinite(prices) & (prices > 0) & np.isfinite(volumes) & (volumes > 0)
    assert valid.any(axis=0).all()
    first_print = valid.argmax(axis=0)
    last_eligible = np.where(valid, prices, -np.inf)
    signals = np.zeros(prices.shape, dtype=np.float32)
    warmup = np.arange(len(prices))[:, None] < first_print[None, :] + 252
    for today in range(252, len(prices)):
        eligible = ~warmup[today] & valid[today - 1]
        # Explicit bounded slice includes t-1 and excludes all prices from t onward.
        maximum = last_eligible[today - 252:today, eligible].max(axis=0)
        signals[today, eligible] = prices[today - 1, eligible] / maximum
    assert np.isfinite(signals).all() and (signals >= 0).all() and (signals <= 1).all()

    def counts(mask):
        block = signals[mask]
        warm = int(warmup[mask].sum())
        return dict(stock_sessions=int(block.size), warmup_or_prelisting=warm,
                    inactive_previous_session_after_warmup=int((block == 0).sum()) - warm,
                    available=int((block > 0).sum()), at_52_week_high=int((block == 1).sum()))

    reference = HERE / "author_results_tf154_cpu_repeat" / "run_01" / "daily.csv"
    dates = pd.read_csv(reference).trade_date.values
    evaluation = np.isin(market.dates, dates)
    assert len(dates) == evaluation.sum() == 1134
    evaluation_counts = counts(evaluation)
    evaluation_counts["warmup_by_ticker"] = {
        "%06d" % ticker: {"stock_sessions": int(n), "first_observed_trade": int(market.dates[first])}
        for ticker, first, n in zip(market.tickers, first_print, warmup[evaluation].sum(axis=0)) if n
    }
    return signals, dict(raw_source=path.name, raw_source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         full_panel=counts(slice(None)), evaluation=evaluation_counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "features_tf154" / "high52")
    parser.add_argument("--through-fold", type=int, choices=range(19), default=0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    baseline = market_from_published_panel()
    expected, summary = reconstruct(baseline)
    market = market_from_published_panel()
    metadata = append_high52_inputs(market)
    np.testing.assert_array_equal(baseline.observations, market.observations[:, :181])
    np.testing.assert_array_equal(baseline.indicators, market.indicators[:, :120])
    np.testing.assert_array_equal(expected, market.observations[:, 181:])
    np.testing.assert_array_equal(expected, market.indicators[:, 120:])
    digest = hashlib.sha256(expected.astype("<f4", copy=False).tobytes()).hexdigest()
    assert digest == metadata["block_float32_le_sha256"]
    n_orders = replay_identical_actions(baseline, market, expected)
    candidates = 0
    if args.through_fold:
        for run in sorted(args.root.glob("run_*")):
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            assert config["feature"] == "high52" and config["feature_inputs"] == metadata
        candidates = check_saved_runs(args.root, market, expected, args.through_fold)
    summary.update(verified_extra_values=int(expected.size), max_abs_input_difference=0,
                   unchanged_prefix_features=181, signal_sha256=digest,
                   identical_order_replay_marks_and_rewards=n_orders, through_fold=args.through_fold,
                   verified_model_candidates=candidates)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
