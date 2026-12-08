"""Separate execution, validation and training changes on the report's next-open calendar."""
import argparse
import csv
import gzip
import multiprocessing as mp
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OPEN = Path("Project/post2020/paired_order_training/next_open")
sys.path.insert(0, str(ROOT / OPEN))
import replay
from replay import np, paper


ARMS = ("share", "fixed", "reselected", "won")
ACCOUNT_KEYS = ("dates", "nav", "cash", "shares", "fills", "fees", "tradable",
                "risk", "delayed", "delayed_after_clear")


def initialize(input_root):
    global PUBLISHED_SELECTIONS
    data = input_root / "data"
    replay.PANEL = data / "post2020/panel.csv"
    replay.OLD = data / "eaastudrl/kospi30_done_data.csv"
    post = input_root / "Project/post2020"
    replay.BANK = {"early": post / "half_risk/paper/paired_training/runs",
                   "late": post / "paired_order_training/runs"}
    replay.initialize()
    with (ROOT / "evidence/data/next_open_policy_selections.csv").open() as stream:
        PUBLISHED_SELECTIONS = {(r["period"], int(r["seed"]), int(r["fold"])): r
                                for r in csv.DictReader(stream)}


def load_model(folder, metadata, name):
    weights = folder / (name + ".zip")
    if paper.digest(weights) != metadata["model_sha256"][name]:
        raise ValueError("Weights differ from the fold manifest: " + str(weights))
    return replay.CLASSES[name].load(str(weights), n_cpu_tf_sess=1)


def internal_name(winner):
    return "PPO" if winner == "PPO2" else winner


def run_account(task):
    period, seed = task
    market = replay.MARKETS["sensitivity" if period == "early" else "strict"]
    first_date, last_date, nfolds = replay.PERIODS[period]
    run = replay.SEEDS.index(seed) + 1
    ledgers = {arm: {key: [] for key in ACCOUNT_KEYS} for arm in ARMS}
    previous = dict.fromkeys(ARMS)
    pending = {arm: np.zeros(30, dtype=bool) for arm in ARMS}
    fold_rows = []
    for fold in range(1, nfolds + 1):
        folder = replay.BANK[period] / "share" / ("seed_%d" % seed) / ("fold_%02d" % fold)
        won_folder = replay.BANK[period] / "won" / folder.parent.name / folder.name
        meta, won_meta = replay.read(folder / "fold.json"), replay.read(won_folder / "fold.json")
        for key in ("validation_dates", "trade_dates", "train_dates", "turbulence_threshold",
                    "seed", "fold", "training_seeds", "training_steps", "state_dim", "panel_sha256"):
            assert meta[key] == won_meta[key], (period, seed, fold, key)
        assert (meta["arm"], won_meta["arm"], meta["seed"], meta["fold"]) == ("share", "won", seed, fold)
        assert meta["state_dim"] == 181 and meta["panel_sha256"] == replay.DIGESTS[period]
        saved = PUBLISHED_SELECTIONS[period, seed, fold]
        share_pick = internal_name(saved["share_winner"])
        won_pick = internal_name(saved["won_winner"])
        valid = meta["validation_dates"]
        trade = [date for date in meta["trade_dates"] if date <= last_date]
        v, t = market.index(valid[0]), market.index(trade[0])
        stop = t + len(trade)
        assert market.dates[v:t].tolist() == valid and len(valid) == 63
        assert market.dates[t:stop].tolist() == trade
        assert [int(saved[k]) for k in ("validation_start", "validation_end", "trade_start", "trade_end")] == [
            valid[0], valid[-1], trade[0], trade[-1]]
        threshold = meta["turbulence_threshold"]
        models = {}
        try:
            scores = {}
            for idx, name in enumerate(paper.NAMES):
                model = load_model(folder, meta, name)
                models[name] = model
                val_env = replay.WonFullEnv(market, v, t, threshold)
                replay.trajectory(val_env, model, name, paper.noise_for(run, fold, idx), np.zeros(30, bool))
                assert len(val_env.asset_memory) == 64
                scores[name] = paper.sharpe(np.asarray(val_env.asset_memory))
            reselected = paper.select(*(scores[name] for name in paper.NAMES))
            models["won_control"] = load_model(won_folder, won_meta, won_pick)
            picks = {"share": share_pick, "fixed": share_pick, "reselected": reselected, "won": won_pick}
            # Same validation/trading phase and stochastic innovations as replay.py. The action
            # can change if an arm's own position and cash (state) change after a different fill.
            trade_noise = paper.noise_for(run, fold, 4)
            for arm, name in picks.items():
                env_class = replay.OpenEnv if arm == "share" else replay.WonFullEnv
                env = env_class(market, t, stop, threshold, previous_state=previous[arm])
                ledger = ledgers[arm]
                np.testing.assert_allclose(env.value, ledger["nav"][-1] if ledger["nav"] else paper.INITIAL_CASH,
                                           atol=0.0001, rtol=0)
                model = models["won_control" if arm == "won" else name]
                previous[arm] = replay.trajectory(env, model, name, trade_noise, pending[arm], ledger)
            fold_rows.append((period, seed, fold, valid[0], valid[-1], trade[0], trade[-1], share_pick,
                              reselected, won_pick, *(scores[name] for name in paper.NAMES)))
        finally:
            for model in models.values():
                model.sess.close()
    dates = np.asarray(ledgers["share"]["dates"])
    for ledger in ledgers.values():
        np.testing.assert_array_equal(ledger["dates"], dates)
    nav = np.column_stack([ledgers[arm]["nav"] for arm in ARMS])
    if period == "early":
        # 2016-01-04 is the cash-only first row of the original published account calendar.
        dates = np.r_[first_date, dates]
        nav = np.vstack([np.full(len(ARMS), paper.INITIAL_CASH), nav])
    expected = market.dates[market.index(first_date):market.index(last_date) + 1]
    np.testing.assert_array_equal(dates, expected)
    with gzip.open(str(ROOT / ("evidence/data/open_%s_10bp.csv.gz" % period)), "rt") as stream:
        reference = np.genfromtxt(stream, names=True, delimiter=",", dtype=None, encoding="utf-8")
    np.testing.assert_array_equal(reference["date"], dates)
    for idx, arm in ((0, "share"), (3, "won")):
        np.testing.assert_allclose(nav[:, idx], reference["%s_%d" % (arm, seed)], rtol=0, atol=0.0001)
    assert np.all(np.isfinite(nav)) and np.all(nav > 0)
    print(period, seed, "matched both daily controls;", np.round(100*(nav[-1]/paper.INITIAL_CASH - 1), 3),
          flush=True)
    return period, seed, dates, nav, fold_rows


def write_outputs(results, output):
    output.mkdir(exist_ok=True, parents=True)
    selection_fields = ["period", "seed", "fold", "validation_start", "validation_end", "trade_start",
                        "trade_end", "fixed_winner", "reselected_winner", "won_winner"]
    metrics_file = output / "next-open-crossover-by-seed.csv"
    with (output / "open_cross_selections.csv").open("w", newline="") as selection, metrics_file.open("w", newline="") as metrics:
        sw, mw = csv.writer(selection), csv.writer(metrics)
        sw.writerow(selection_fields + ["validation_score_" + name for name in paper.NAMES])
        mw.writerow(["period", "seed"] + [arm + "_" + metric for arm in ARMS for metric in ("return_pct", "mdd_pct")])
        for period in replay.PERIODS:
            dates, columns = None, []
            for seed in replay.SEEDS:
                _, _, days, nav, folds = results[period, seed]
                if dates is None:
                    dates = days
                np.testing.assert_array_equal(days, dates)
                columns.extend([nav[:, 1], nav[:, 2]])
                sw.writerows(folds)
                measures = [paper.summary_metrics(np.r_[paper.INITIAL_CASH, nav[:, i]]) for i in range(len(ARMS))]
                mw.writerow([period, seed] + [m[key] for m in measures for key in ("return_pct", "mdd_pct")])
            path = output / ("open_cross_%s.csv.gz" % period)
            with gzip.open(str(path), "wt", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["date"] + ["%s_%d" % (arm, seed) for seed in replay.SEEDS for arm in ("fixed", "reselected")])
                for date, row in zip(dates, np.column_stack(columns)):
                    writer.writerow([int(date)] + list(row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=ROOT, help="Checkout with installed price panels and model banks")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduction-output/open-crossover")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    tasks = [(period, seed) for period in replay.PERIODS for seed in replay.SEEDS]
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks)), mp_context=mp.get_context("spawn"),
                             initializer=initialize, initargs=(args.input_root.resolve(),)) as pool:
        results = {(r[0], r[1]): r for r in pool.map(run_account, tasks)}
    write_outputs(results, args.output)


if __name__ == "__main__":
    main()
