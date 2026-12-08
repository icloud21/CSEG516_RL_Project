"""Audit PPO discount changes, reproduce all eight result rows and compare the daily controls."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np


HERE = Path(__file__).resolve().parent
PAIRED = HERE.parent
ABLATION = PAIRED / "next_open/single_policy_ablation"
sys.path.insert(0, str(ABLATION))
from check_results import SEEDS, START, T_DF4, check_daily_replay, daily_table, market_time_interval, metric_arrays


BASE_BANK = {"early": PAIRED.parent / "half_risk/paper/paired_training/runs/won",
             "late": PAIRED / "runs/won"}
WINDOWS = {"early": 18, "late": 21}
MODES = ("ppo", "sharpe")
COLUMNS = ("period", "strategy", "sessions", "mean_return_pct", "sample_sd_return_pp", "mean_mdd_pct",
           "mean_annual_sharpe", "mean_diff_vs_099_pp", "higher_return_pairs", "total_pairs",
           "paired_seed_95_low_pp", "paired_seed_95_high_pp", "paired_block20_95_low_pp",
           "paired_block20_95_high_pp", "delta_sample_sd_pp", "delta_mean_mdd_pp")


def load_model(path):
    with zipfile.ZipFile(path) as archive:
        settings = json.loads(archive.read("data"))
        names = json.loads(archive.read("parameter_list"))
        with np.load(io.BytesIO(archive.read("parameters")), allow_pickle=False) as weights:
            if set(weights.files) != set(names):
                raise ValueError(f"Weight names differ from archive metadata in {path}")
            h = hashlib.sha256()
            for name in names:
                value = weights[name]
                if not np.isfinite(value).all():
                    raise ValueError(f"Nonfinite policy parameter in {path}")
                h.update(name.encode())
                h.update(str(value.shape).encode())
                h.update(value.dtype.str.encode())
                h.update(value.tobytes(order="C"))
    return settings, h.digest(), hashlib.sha256(path.read_bytes()).hexdigest()


def audit_models():
    # The original environment seeds, timeline and rollout count are immutable for each pair.
    metadata_keys = ("train_dates", "validation_dates", "trade_dates", "panel_sha256", "state_dim",
                     "training_seeds", "training_steps", "requested_steps", "turbulence_threshold", "arm")
    count = 0
    for period, folds in WINDOWS.items():
        sample = Path(f"seed_{SEEDS[0]}/fold_01")
        reproduced = HERE / "runs/gamma099" / period / sample
        replica, identical, digest = load_model(reproduced / "PPO.zip")
        reference, weights, _ = load_model(BASE_BANK[period] / sample / "PPO.zip")
        record = json.loads((reproduced / "fold.json").read_text(encoding="utf-8"))
        if (replica["gamma"] != 0.99 or replica["seed"] != reference["seed"] or identical != weights
                or digest != record["model_sha256"]["PPO"]):
            raise ValueError(f"Same-discount retraining changed the weights for {period}")
        for seed in SEEDS:
            for fold in range(1, folds + 1):
                sub = Path(f"seed_{seed}/fold_{fold:02d}")
                original = BASE_BANK[period] / sub
                new = HERE / "runs/gamma095" / period / sub
                meta0, meta1 = [json.loads((folder / "fold.json").read_text(encoding="utf-8"))
                                for folder in (original, new)]
                for key in metadata_keys:
                    if meta0[key] != meta1[key]:
                        raise ValueError(f"{new}: changed training field {key}")
                expected_seed = seed + 10 * fold + 1
                if (meta0["training_steps"]["PPO"] != 99968 or
                        meta1["training_seeds"]["PPO"] != expected_seed or meta1["gamma"] != 0.95):
                    raise ValueError(f"Wrong PPO step count, seed or discount in {new}")
                s0, weights0, hash0 = load_model(original / "PPO.zip")
                s1, weights1, hash1 = load_model(new / "PPO.zip")
                if not (hash0 == meta0["model_sha256"]["PPO"] == meta1["parent_ppo_sha256"] and
                        hash1 == meta1["model_sha256"]["PPO"] and weights0 != weights1):
                    raise ValueError(f"Unexpected model identity in {new}")
                if (s0["gamma"], s1["gamma"], s0["seed"], s0["lam"]) != (0.99, 0.95, expected_seed, 0.95):
                    raise ValueError(f"Unexpected serialized PPO configuration in {new}")
                # The extra human-readable policy fields include process-specific object
                # addresses; the serialized class itself is the portable identifier.
                if s0["policy"][":serialized:"] != s1["policy"][":serialized:"]:
                    raise ValueError(f"{new}: the policy class changed")
                for space in ("observation_space", "action_space"):
                    for key in (":type:", "dtype", "bounded_above", "bounded_below", "high", "low", "shape"):
                        if s0[space][key] != s1[space][key]:
                            raise ValueError(f"{new}: the {space} definition changed")
                for key in s0.keys() | s1.keys():
                    if key not in ("gamma", "policy", "observation_space", "action_space") and s0[key] != s1[key]:
                        raise ValueError(f"{new}: serialized model option {key} changed")
                count += 1
    print(f"Verified {count} matched PPO training/model pairs and two exact same-discount weight reproductions.")


def csv_index(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    keyed = {tuple(r[k] for k in fields): r for r in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate result in {path}")
    return keyed


def check_ledger_replay(results, published):
    for period in WINDOWS:
        for seed in SEEDS:
            name = Path(period) / f"seed_{seed}.npz"
            with np.load(results / name, allow_pickle=False) as actual, np.load(published / name, allow_pickle=False) as ref:
                if set(actual.files) != set(ref.files):
                    raise ValueError(f"{name}: ledger fields differ")
                for key in ref.files:
                    if key.endswith(("_nav", "_cash", "_fees")):
                        np.testing.assert_allclose(actual[key], ref[key], rtol=0, atol=0.0001, err_msg=f"{name}: {key}")
                    else:
                        np.testing.assert_array_equal(actual[key], ref[key], err_msg=f"{name}: {key}")
    keys = ("period", "seed", "fold")
    recorded = csv_index(published / "selections.csv", keys)
    replayed = csv_index(results / "selections.csv", keys)
    if recorded.keys() != replayed.keys():
        raise ValueError("Selection window keys differ")
    for key, row in recorded.items():
        if row.keys() != replayed[key].keys():
            raise ValueError(f"{key}: selection fields differ")
        for field, expected in row.items():
            if field.startswith("score_"):
                np.testing.assert_allclose(float(replayed[key][field]), float(expected), rtol=0,
                                           atol=1e-8, equal_nan=True, err_msg=f"{key}: {field}")
            elif replayed[key][field] != expected:
                raise ValueError(f"{key}: {field} differs")
    print("Matched all discount ledgers, validation scores and selected policies.")


def winner(ppo, a2c, ddpg):
    # The original source breaks ties in order PPO, DDPG, A2C and falls
    # through to DDPG if comparisons encounter an undefined Sharpe score.
    if ppo >= a2c and ppo >= ddpg:
        return "PPO"
    if a2c > ppo and a2c > ddpg:
        return "A2C"
    return "DDPG"


def check_selections(results):
    keys = ("period", "seed", "fold")
    original = csv_index(ABLATION / "results/selections.csv", keys)
    changed = csv_index(results / "selections.csv", keys)
    expected = {(p, str(s), str(f)) for p, n in WINDOWS.items() for s in SEEDS for f in range(1, n+1)}
    if set(original) != expected or set(changed) != expected:
        raise ValueError("Incorrect 63-session validation windows")
    switches = dict.fromkeys(WINDOWS, 0)
    for k, row in changed.items():
        reference = original[k]
        for field in ("validation_start", "validation_end", "trade_start", "trade_end"):
            if row[field] != reference[field]:
                raise ValueError(f"{k}: different validation or trading dates")
        scores = [float(row["score_" + alg]) for alg in ("ppo099", "a2c", "ddpg")]
        orig_scores = [float(reference["sharpe_" + alg]) for alg in ("ppo2", "a2c", "ddpg")]
        np.testing.assert_allclose(scores, orig_scores, rtol=0, atol=1e-8, equal_nan=True)
        if row["winner099"] != winner(*scores) or row["winner095"] != winner(float(row["score_ppo095"]), *scores[1:]):
            raise ValueError(f"{k}: winner does not match the validation scores")
        switches[k[0]] += int(row["winner099"] != row["winner095"])
    print("Changed Sharpe selections:", ", ".join(f"{p} {switches[p]}/{n * len(SEEDS)}" for p, n in WINDOWS.items()))


def summary(results):
    check_selections(results)
    raw = csv_index(results / "by_seed.csv", ("period", "seed", "strategy"))
    variants = tuple(m + g for m in MODES for g in ("099", "095"))
    if set(raw) != {(p, str(s), v) for p in WINDOWS for s in SEEDS for v in variants}:
        raise ValueError("Missing, repeated or unexpected seed result")
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for period in WINDOWS:
        daily = daily_table(results / f"{period}_daily.csv.gz")
        ref = daily_table(ABLATION / f"results/{period}_daily.csv.gz")
        if set(daily) != {"date"} | {f"{v}_{s}" for v in variants for s in SEEDS}:
            raise ValueError(f"Unexpected daily columns for {period}")
        np.testing.assert_array_equal(daily["date"], ref["date"])
        for mode in MODES:
            original = "ppo2" if mode == "ppo" else mode
            reference = np.column_stack([ref[f"{original}_{s}"] for s in SEEDS])
            base_r, base_mdd, _ = metric_arrays(reference)
            for gamma in ("099", "095"):
                strategy = mode + gamma
                nav = np.column_stack([daily[f"{strategy}_{s}"] for s in SEEDS])
                ret, mdd, sr = metric_arrays(nav)
                for i, s in enumerate(SEEDS):
                    row = raw[period, str(s), strategy]
                    np.testing.assert_allclose([ret[i], mdd[i]], [float(row[k]) for k in ("return_pct", "mdd_pct")],
                                               rtol=0, atol=1e-7)
                cells = [period, strategy, len(nav), ret.mean(), ret.std(ddof=1), mdd.mean(), sr.mean()]
                if gamma == "099":
                    np.testing.assert_allclose(nav, reference, rtol=0, atol=0.0001)
                    cells += [""] * 9
                else:
                    paired = ret - base_r
                    margin = T_DF4 * paired.std(ddof=1) / np.sqrt(len(SEEDS))
                    both = np.column_stack([reference, nav])
                    logs = np.diff(np.log(np.vstack([np.full(both.shape[1], START), both])), axis=0)
                    lo, hi = market_time_interval(logs, block=20, draws=20000)
                    cells += [paired.mean(), int(np.sum(paired > 0)), len(SEEDS),
                              paired.mean()-margin, paired.mean()+margin, lo, hi,
                              ret.std(ddof=1)-base_r.std(ddof=1), mdd.mean()-base_mdd.mean()]
                writer.writerow([f"{v:.8f}" if isinstance(v, (float, np.floating)) else v for v in cells])
    return buffer.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--audit-models", action="store_true", help="Also check all paired weights and two retraining controls.")
    parser.add_argument("--write", action="store_true", help="Write the independently recomputed result table.")
    args = parser.parse_args()
    if args.audit_models:
        audit_models()
    published = HERE / "results"
    if args.results.resolve() != published.resolve():
        check_daily_replay(args.results, published)
        check_ledger_replay(args.results, published)
    calculated = summary(args.results)
    path = args.results / "summary.csv"
    if args.write:
        temporary = path.with_suffix(".csv.tmp")
        temporary.write_bytes(calculated.encode("utf-8"))
        temporary.replace(path)
    elif (published / "summary.csv").read_text(encoding="utf-8") != calculated:
        raise ValueError("The archived summary differs from the checked result table.")
    print(calculated, end="")
