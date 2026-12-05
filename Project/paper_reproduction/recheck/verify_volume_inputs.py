"""Reconstruct the prior-day volume signal from the unprocessed KOSPI panel."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from verify_feature_inputs import (HERE, DATA, append_feature_inputs, check_saved_runs,
                                   market_from_published_panel, replay_identical_actions)


def reference_signal(values):
    window = deque(maxlen=50)
    signals = np.zeros(len(values), dtype=np.float32)
    for day, event_volume in enumerate(values[:-1]):
        if not np.isfinite(event_volume) or event_volume <= 0:
            continue
        if len(window) == 50:
            ordered = sorted(window)
            # Linear 10th and 90th percentiles fall at indices 4.9 and 44.1.
            # Compare in tenths of a share to preserve exact integer ties.
            if event_volume * 10 > 9 * ordered[44] + ordered[45]:
                signals[day + 1] = 1
            elif event_volume * 10 < ordered[4] + 9 * ordered[5]:
                signals[day + 1] = -1
        window.append(event_volume)
    return signals


def independent_inputs(market):
    raw_path = DATA.with_name("kospi_30_2009_2020.csv")
    raw = pd.read_csv(raw_path, usecols=["datadate", "tic", "cshtrd", "ajexdi"])
    volume = raw.pivot(index="datadate", columns="tic", values="cshtrd").sort_index().sort_index(axis=1)
    prepared = pd.read_csv(DATA, usecols=["datadate", "tic", "volume"])
    volume2 = prepared.pivot(index="datadate", columns="tic", values="volume").sort_index().sort_index(axis=1)
    pd.testing.assert_frame_equal(volume, volume2, check_dtype=False)
    np.testing.assert_array_equal(volume.index.values, market.dates)
    np.testing.assert_array_equal(volume.columns.values, market.tickers)
    finite = volume.values[np.isfinite(volume.values)]
    assert (finite == np.floor(finite)).all()
    features = np.column_stack([reference_signal(volume[code].values) for code in volume])

    # The two Samsung share classes changed unit on the same trading day.
    # This sensitivity check does not change any training or reference inputs.
    split_counts = {}
    for code in (5930, 5935):
        adjusted = volume[code].copy()
        adjusted.loc[adjusted.index < 20180504] *= 50
        changes = features[:, volume.columns.get_loc(code)] != reference_signal(adjusted.values)
        dates = volume.index[changes]
        assert (dates > 20180504).all()
        split_counts["%06d" % code] = {
            "different_stock_days": int(changes.sum()),
            "first_different_decision_date": int(dates[0]) if len(dates) else None,
            "last_different_decision_date": int(dates[-1]) if len(dates) else None,
        }
    return features, {
        "raw_source": raw_path.name,
        "raw_source_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "raw_and_prepared_volume_values_compared": int(volume.size),
        "raw_nonpositive_or_unavailable_stock_days": int(volume.size - (finite > 0).sum()),
        "distinct_raw_price_adjustment_factors": sorted(float(v) for v in raw.ajexdi.unique()),
        "samsung_split_sensitivity_only": {
            "first_new_share_trading_date": 20180504,
            "pre_split_share_volume_multiplier": 50,
            "disclosure": "https://www.samsung.com/global/ir/reports-disclosures/public-disclosure-view.71265/",
            "changed_signals_vs_as_reported_volume": split_counts,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "features_tf154" / "volume")
    parser.add_argument("--through-fold", type=int, choices=range(19), default=0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    baseline = market_from_published_panel()
    expected, summary = independent_inputs(baseline)
    augmented = market_from_published_panel()
    metadata = append_feature_inputs(augmented, "volume")
    np.testing.assert_array_equal(augmented.observations[:, :181], baseline.observations)
    np.testing.assert_array_equal(augmented.indicators[:, :120], baseline.indicators)
    np.testing.assert_array_equal(augmented.observations[:, 181:], expected)
    np.testing.assert_array_equal(augmented.indicators[:, 120:], expected)
    digest = hashlib.sha256(expected.astype("<f4", copy=False).tobytes()).hexdigest()
    assert metadata["block_float32_le_sha256"] == digest
    transitions = replay_identical_actions(baseline, augmented, expected)
    checked = 0
    if args.through_fold:
        for run in sorted(args.root.glob("run_*")):
            config = json.loads((run / "config.json").read_text(encoding="utf-8"))
            assert config["feature"] == "volume" and config["feature_inputs"] == metadata
        checked = check_saved_runs(args.root, augmented, expected, args.through_fold)
    summary.update(verified_extra_values=int(expected.size), max_abs_input_difference=0,
                   unchanged_prefix_features=181, signal_sha256=digest,
                   signal_counts={str(s): int((expected == s).sum()) for s in (-1, 0, 1)},
                   identical_order_replay_marks_and_rewards=transitions,
                   through_fold=args.through_fold, verified_model_candidates=checked)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
