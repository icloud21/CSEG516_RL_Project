"""Replay each independent seed triple in continuous paired accounts, with an order ledger."""
import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

for key in ("RCALL_NUM_CPU", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[key] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
from stable_baselines import A2C, DDPG, PPO2
from market_env import FEE, INITIAL_CASH, OpenEnv, OpenMarket

HERE = Path(__file__).resolve().parent
DEFAULT_PANEL = HERE.parents[1] / "data" / "post2020" / "panel.csv"
MODELS = {"A2C": A2C, "DDPG": DDPG, "PPO": PPO2}
ARMS = ("single", "median")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_npz(path, arrays):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(str(tmp), **arrays)
    tmp.replace(path)


def replay(market, start, stop, threshold, previous, models):
    env = OpenEnv(market, start, stop, threshold, previous)
    obs = env.reset()
    records = {}
    for day in range(start, stop):
        prev_cash, prev_value, prev_shares = env.cash, env.value, env.shares.copy()
        votes = np.stack([model.predict(obs, deterministic=True)[0] for model in models])
        action = votes[0] if len(models) == 1 else np.median(votes, axis=0)
        obs, _, done, _ = env.step(action)
        if env.day != day or done != (day + 1 == stop):
            raise ValueError("Incorrect transition or episode end")
        fills = env.shares - prev_shares
        market_open = market.opens[day]
        prev_close, close = market.prices[day - 1], market.prices[day]
        fees = np.abs(fills) * market_open * FEE
        gross_pnl = prev_shares * (close - prev_close) + fills * (close - market_open)
        cost = np.dot(fills, market_open) + fees.sum()
        if (np.any(fills[~market.tradable[day]]) or env.cash < -1e-6 or np.any(env.shares < 0)
                or abs(prev_cash - env.cash - cost) > 1e-4
                or abs(gross_pnl.sum() - fees.sum() - (env.value - prev_value)) > 1e-4):
            raise ValueError("Ledger failed cash, holdings or P&L reconciliation on {}".format(market.dates[day]))
        fields = dict(date=market.dates[day], cash=env.cash, equity=env.value, prior_cash=prev_cash,
                      prior_equity=prev_value, prior_shares=prev_shares, shares=env.shares.copy(),
                      fills=fills, gross_pnl=gross_pnl, fees=fees, open=market_open,
                      prev_close=prev_close, close=close, tradable=market.tradable[day],
                      votes=votes, order=(action * 10).astype(np.int16),
                      turbulence=market.turbulence[day - 1], threshold=threshold,
                      forced_exit=env.liquidate)
        for key, value in fields.items():
            records.setdefault(key, []).append(value)
    return {k: np.asarray(v) for k, v in records.items()}, env.render()


def comparison(market, panel_hash, bank, out, pair, bounds, ready_only):
    folder = out / ("pair_%02d" % pair)
    folder.mkdir(parents=True, exist_ok=True)
    streams = tuple(range(3 * pair - 2, 3 * pair + 1))
    previous = {arm: None for arm in ARMS}
    segments = []
    protocol = {"panel": panel_hash, "environment": sha(HERE / "market_env.py"),
                "evaluator": sha(Path(__file__).resolve()), "streams": list(streams)}
    for fi, (start, stop) in enumerate(bounds, 1):
        trained = [bank / ("stream_%02d" % stream) / ("fold_%02d" % fi) for stream in streams]
        if not all((d / "fold.json").is_file() for d in trained):
            if ready_only:
                return None
            raise FileNotFoundError("Missing models for pair {} fold {}".format(pair, fi))
        metadata = [json.loads((d / "fold.json").read_text("utf-8")) for d in trained]
        checksums = [sha(d / "selected.zip") for d in trained]
        dates = market.dates[start:stop].tolist()
        thresholds = [record["turbulence_threshold"] for record in metadata]
        if (not all(record["trade_dates"] == dates for record in metadata)
                or not all(t == thresholds[0] for t in thresholds)
                or not all(c == r["selected_sha256"] for c, r in zip(checksums, metadata))):
            raise ValueError("Mismatched model, threshold or dates in pair {} fold {}".format(pair, fi))
        stem = "fold_%02d" % fi
        block = folder / (stem + ".npz")
        receipt = folder / (stem + ".json")
        fingerprint = dict(protocol, models=checksums, threshold=thresholds[0], dates=dates)
        if receipt.is_file():
            saved = json.loads(receipt.read_text("utf-8"))
            if saved != dict(fingerprint, ledger_sha256=sha(block)):
                raise ValueError("Saved ledger fingerprint differs: {}".format(block))
        else:
            models = []
            try:
                for record, d in zip(metadata, trained):
                    models.append(MODELS[record["winner"]].load(str(d / "selected.zip"), n_cpu_tf_sess=1))
                arrays = {}
                for arm in ARMS:
                    policies = models[:1] if arm == "single" else models
                    data, state = replay(market, start, stop, thresholds[0], previous[arm], policies)
                    if previous[arm] is not None:
                        initial = previous[arm][0] + np.dot(previous[arm][1:31], previous[arm][31:61])
                        if abs(initial - data["prior_equity"][0]) > 1e-4:
                            raise ValueError("Account value diverged at fold boundary")
                    arrays.update({arm + "_" + k: v for k, v in data.items()})
                    arrays[arm + "_state"] = np.asarray(state)
                save_npz(block, arrays)
                tmp = receipt.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(fingerprint, ledger_sha256=sha(block))), "utf-8")
                tmp.replace(receipt)
                print("Replayed pair {} fold {}/{}.".format(pair, fi, len(bounds)), flush=True)
            finally:
                for model in models:
                    model.sess.close()
        with np.load(str(block), allow_pickle=False) as f:
            for arm in ARMS:
                previous[arm] = f[arm + "_state"].copy()
        segments.append(block)
    totals = []
    for arm in ARMS:
        path = folder / (arm + ".npz")
        parts = {}
        for block in segments:
            with np.load(str(block), allow_pickle=False) as f:
                for name in f.files:
                    prefix = arm + "_"
                    if name.startswith(prefix) and name != arm + "_state":
                        parts.setdefault(name[len(prefix):], []).append(f[name])
        data = {k: np.concatenate(parts[k]) for k in parts}
        data["ticker"] = market.tickers
        if (not np.array_equal(data["date"], market.dates[bounds[0][0]:bounds[-1][1]])
                or not np.allclose(data["equity"][:-1], data["prior_equity"][1:], rtol=0, atol=1e-4)
                or data["prior_equity"][0] != INITIAL_CASH
                or abs(data["gross_pnl"].sum() - data["fees"].sum() - data["equity"][-1] + INITIAL_CASH) > 0.01):
            raise ValueError("Full-period accounting failed for {} {}".format(pair, arm))
        save_npz(path, data)
        totals.append((data["equity"][-1] / INITIAL_CASH - 1) * 100)
    return (pair, *totals, totals[1] - totals[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--runs", type=Path, default=HERE / "runs")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    parser.add_argument("--ready-only", action="store_true", help="replay only contiguous trained folds")
    parser.add_argument("--follow", action="store_true", help="wait for each complete triple until all runs finish")
    parser.add_argument("--pairs", type=int, nargs="+", default=list(range(1, 6)))
    args = parser.parse_args()
    market = OpenMarket(args.panel)
    start = market.index(20200901)
    end = int(np.searchsorted(market.dates, 20251231, side="right"))
    bounds = [(k, min(k + 63, end)) for k in range(start, end, 63)]
    panel_hash = sha(args.panel)
    if not all(1 <= pair <= 5 for pair in args.pairs) or len(set(args.pairs)) != len(args.pairs):
        raise ValueError("Expected distinct pair numbers from 1 to 5")
    finished = {}
    checked = {}
    while len(finished) < len(args.pairs):
        for pair in args.pairs:
            if pair in finished:
                continue
            # No replay work until all three independent streams have reached
            # the next fold. The training controller atomically publishes them.
            stamp = min(len(list((args.runs / ("stream_%02d" % s)).glob("fold_*/fold.json")))
                        for s in range(3 * pair - 2, 3 * pair + 1))
            if args.follow and (stamp == 0 or checked.get(pair) == stamp):
                continue
            row = comparison(market, panel_hash, args.runs, args.output, pair, bounds,
                             args.ready_only or args.follow)
            checked[pair] = stamp
            if row:
                finished[pair] = row
        if not args.follow:
            break
        if len(finished) < len(args.pairs):
            time.sleep(30)
    rows = list(finished.values())
    if len(rows) == 5 and sorted(args.pairs) == list(range(1, 6)):
        path = args.output / "paired_returns.csv"
        with path.with_suffix(".tmp").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(("pair", "single_pct", "median_pct", "difference_pp"))
            writer.writerows(sorted(rows))
        path.with_suffix(".tmp").replace(path)
        print(rows)


if __name__ == "__main__":
    main()
