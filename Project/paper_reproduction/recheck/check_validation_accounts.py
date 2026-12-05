"""Compare per-quarter DDPG validation diagnostics without pairing independent runs."""
import argparse
import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER / "archive_checks"))
from check_orders import archive_values, directory, file_text

REFERENCE = HERE / "archive_validation_metrics.csv"
FIELDS = ("run", "fold", "cumulative_return_pct", "selection_sharpe", "unchanged_nav_days")


def metrics(run, fold, nav):
    nav = np.asarray(nav, dtype=np.float64)
    assert nav.shape == (63,) and nav[0] == 1e9 and np.all(nav > 0)
    ret = nav[1:] / nav[:-1] - 1.
    sd = ret.std(ddof=1)
    return dict(zip(FIELDS, (run, fold, 100 * (nav[-1]/nav[0] - 1), 2 * ret.mean()/sd if sd else np.nan,
                             int(np.count_nonzero(nav[1:] == nav[:-1])))))


def fetch(task):
    run, fold, checkout = task
    name = "kospi_account_value_validation_{}.csv".format((fold + 1) * 63)
    return metrics(run, fold, archive_values(file_text(checkout, directory("table4", run) + name)))


def compare(native_path, reference):
    observed = []
    for r in range(1, 6):
        for fold in range(1, 19):
            folder = native_path / ("run_%02d" % r) / ("fold_%02d" % fold)
            with np.load(str(folder / "path.npz")) as data:
                existing = metrics(r, fold, data["validation_nav_DDPG"])
            with (folder / "fold.json").open() as f:
                saved = json.load(f)
            score = saved["scores"]["DDPG"]
            np.testing.assert_allclose(existing["selection_sharpe"], np.nan if score is None else score,
                                       atol=1e-10, rtol=1e-8, equal_nan=True)
            observed.append(existing)
    rec = {"original_runs": 5, "retrained_runs": 5, "quarters": 18,
           "source": str(native_path.resolve().relative_to(PAPER.resolve())).replace("\\", "/"), "metrics": {}}
    for k in FIELDS[2:]:
        a, b = [np.array([float(r[k]) for r in group]).reshape(5,18) for group in [reference, observed]]
        aa, bb = np.nanmean(a, axis=0), np.nanmean(b, axis=0)
        mask = np.isfinite(aa) & np.isfinite(bb)
        correlation = None
        if mask.sum() > 1 and np.std(aa[mask]) and np.std(bb[mask]):
            correlation = float(np.corrcoef(aa[mask],bb[mask])[0,1])
        rec["metrics"][k] = {
            "historical_mean": float(np.nanmean(a)), "retrained_mean": float(np.nanmean(b)),
            "mean_absolute_difference_between_quarter_means": float(np.nanmean(abs(aa-bb))),
            "quarter_mean_correlation": correlation, "historical_nonfinite": int((~np.isfinite(a)).sum()),
            "retrained_nonfinite": int((~np.isfinite(b)).sum()),
        }
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=PAPER/"results")
    p.add_argument("--checkout", type=Path)
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    if args.refresh or not REFERENCE.is_file():
        items = [(run, fold, args.checkout) for run in range(1,6) for fold in range(1,19)]
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(fetch, items))
        with REFERENCE.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    with REFERENCE.open(encoding="utf-8") as f:
        ref = sorted(csv.DictReader(f), key=lambda r: (int(r["run"]),int(r["fold"])))
    assert [(int(r["run"]),int(r["fold"])) for r in ref] == [(r,f) for r in range(1,6) for f in range(1,19)]
    results = compare(args.results, ref)
    print(json.dumps(results, indent=2))
    path = HERE / ("ddpg_validation_{}.json".format(args.results.name))
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
