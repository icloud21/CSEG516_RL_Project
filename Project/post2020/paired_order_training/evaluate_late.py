"""Test fresh share- and won-trained policies under one common legacy close-price protocol."""
import argparse
import csv
import json
import multiprocessing
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
POST = HERE.parent
sys.path.insert(0, str(POST / "half_risk" / "paper"))
import paper_comparison as paper
from paper_comparison import np
from period_rerun.literal.replay import dated_bounds
from train_late import ROOT, SEEDS, N_FOLDS, load_market

RESULTS = HERE / "results"
START, END = 20200901, 20251230
PANEL = POST.parents[1] / "data" / "post2020" / "panel.csv"
ARMS = ("share", "won")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    temp = path.with_suffix(".%d.tmp" % os.getpid())
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def save_arrays(path, **fields):
    temp = path.with_suffix(".%d.tmp.npz" % os.getpid())
    np.savez_compressed(str(temp), **fields)
    temp.replace(path)


def initialize():
    global MARKET, FLAGS, DATES, PANEL_HASH
    import pandas as pd

    MARKET = load_market()
    PANEL_HASH = paper.digest(PANEL)
    tape = pd.read_csv(PANEL, usecols=["datadate", "tic", "open", "volume"]).sort_values(["datadate", "tic"])
    np.testing.assert_array_equal(tape.datadate, np.repeat(MARKET.dates, len(MARKET.tickers)))
    np.testing.assert_array_equal(tape.tic, np.tile(MARKET.tickers, len(MARKET.dates)))
    FLAGS = (~((tape.open > 0) & (tape.volume > 0))).values.reshape(MARKET.prices.shape)
    DATES = MARKET.dates[MARKET.index(START):MARKET.index(END)+1]
    assert len(DATES) == 1307 and N_FOLDS == 21


def score_and_trade(record, folder, run, fold, previous):
    from stable_baselines import A2C, DDPG, PPO2
    import tensorflow as tf

    assert tf.__version__ == "1.15.4" and not tf.test.is_gpu_available()
    tf.logging.set_verbosity(tf.logging.ERROR)
    classes = dict(PPO=PPO2, A2C=A2C, DDPG=DDPG)
    val, days = record["validation_dates"], record["trade_dates"]
    threshold = record["turbulence_threshold"]
    archive = read(POST / "runs" / "stream_01" / folder.name / "fold.json")
    for key in ("validation_dates", "trade_dates", "turbulence_threshold"):
        assert record[key] == archive[key], (folder, key)
    valid, trade = dated_bounds(MARKET, val, threshold), dated_bounds(MARKET, days, threshold)
    assert record["train_dates"][0] == 20090102 and record["train_dates"][1] == archive["train_dates"][1]
    assert len(val) == 63 and record["train_dates"][1] < val[0] and valid[2] == trade[1]
    np.testing.assert_array_equal(days, DATES[(fold-1)*63:fold*63])
    models = {}
    try:
        for name, cls in classes.items():
            path = folder / (name + ".zip")
            assert paper.digest(path) == record["model_sha256"][name]
            models[name] = cls.load(str(path), n_cpu_tf_sess=1)
            assert models[name].observation_space.shape == (181,)
        scores = {name: paper.validation(models[name], name, valid, paper.noise_for(run, fold, idx),
                                         paper.FullWonOrderEnv) for idx, name in enumerate(paper.NAMES)}
        aux, winner = [paper.select(*(scores[name][j] for name in paper.NAMES)) for j in range(2)]
        states, nav, gross, fees, positions = paper.execute(
            models, (aux, aux, winner), trade, paper.noise_for(run, fold, 4), previous, paper.FullWonOrderEnv)
        risk = paper.risk_days(MARKET, days, threshold)
        assert not np.any(positions[2, 1:][risk[:-1]] > 0)
        pnl = gross[2].sum(axis=1) - fees[2]
        np.testing.assert_allclose(pnl[1:], np.diff(nav[2]), rtol=0, atol=1e-5)
        start, stop = trade[1:3]
        # A fill on session i is booked in the simulator's next mark.
        delta = np.diff(positions[2], axis=0)
        prices = MARKET.prices[start:stop]
        marked_prices = prices.copy()
        if previous[2] is not None:
            marked_prices[0] = previous[2][1:31]
        stock_value = np.einsum("ij,ij->i", positions[2], marked_prices)
        cash = nav[2] - stock_value
        pre_order_value = cash[:-1] + np.einsum("ij,ij->i", positions[2, :-1], prices[:-1])
        turnover_krw = np.einsum("ij,ij->i", np.abs(delta), prices[:-1])
        assert np.all(pre_order_value > 0) and np.all(nav[2] > 0)
        assert abs(cash[-1] - states[2][0]) < 1e-4
        # Legacy close-price fills may leave a small cash overdraft; keep it in measured exposure.
        filled_while_flagged = (delta != 0) & FLAGS[start:stop-1]
        the_dates = np.asarray(days, dtype=np.int32)
        details = dict(fold=fold, winner=winner, train_dates=record["train_dates"],
                       training_seeds=record["training_seeds"], training_steps=record["training_steps"],
                       validation_start=val[0], validation_end=val[-1], trade_start=days[0], trade_end=days[-1],
                       scores={k: (float(v[1]) if np.isfinite(v[1]) else None) for k, v in scores.items()},
                       threshold=threshold, risk_sessions=int(risk.sum()),
                       flagged_instrument_days_with_fills=int(filled_while_flagged.sum()),
                       flagged_fill_dates=the_dates[:-1][filled_while_flagged.any(axis=1)].tolist())
        arrays = dict(dates=the_dates, nav=nav[2], states=np.asarray(states), fees=fees[2],
                      net_pnl=pnl, gross_by_name=gross[2], stock_exposure=stock_value/nav[2],
                      turnover_fraction=np.r_[turnover_krw/pre_order_value,0.0])
        return details, arrays
    finally:
        for model in models.values():
            model.sess.close()


def evaluate_account(task):
    arm, seed, ready_only = task
    run = SEEDS.index(seed) + 1
    root = RESULTS / ("seed_%d" % seed) / arm
    root.mkdir(parents=True, exist_ok=True)
    previous = [None] * 3
    source = ROOT / arm / ("seed_%d" % seed)
    previous_hash = None
    combined = {key: [] for key in ("dates", "nav", "fees", "net_pnl", "gross_by_name",
                                    "stock_exposure", "turnover_fraction")}
    receipts = []
    evaluator_hash = paper.digest(Path(__file__))
    for fold in range(1, N_FOLDS+1):
        folder = source / ("fold_%02d" % fold)
        train_record = folder / "fold.json"
        if not train_record.is_file() and ready_only:
            return False
        m = read(train_record)
        assert (m["arm"], m["seed"], m["fold"]) == (arm, seed, fold)
        assert m["state_dim"] == 181 and m["training_risk_threshold"] is None
        assert m["training_steps"] == dict(A2C=30000, PPO=99968, DDPG=10000)
        assert m["training_seeds"] == {n: seed + fold*10+i for i,n in enumerate(("A2C", "PPO", "DDPG"))}
        marker = root / (folder.name + ".json")
        ledger = root / (folder.name + ".npz")
        fingerprint = dict(training=paper.digest(train_record), evaluator=evaluator_hash, panel=PANEL_HASH,
                           environment=paper.digest(paper.HERE / "paper_comparison.py"), previous=previous_hash)
        if marker.exists():
            receipt = read(marker)
            assert receipt["fingerprint"] == fingerprint and receipt["ledger_sha256"] == paper.digest(ledger)
            for name in paper.NAMES:
                assert paper.digest(folder / (name + ".zip")) == m["model_sha256"][name]
        else:
            details, arrays = score_and_trade(m, folder, run, fold, previous)
            save_arrays(ledger, **arrays)
            receipt = dict(fingerprint=fingerprint, ledger_sha256=paper.digest(ledger), details=details)
            write_json(marker, receipt)
        previous_hash = receipt["ledger_sha256"]
        receipts.append(receipt["details"])
        with np.load(str(ledger), allow_pickle=False) as block:
            if fold > 1:
                assert abs(block["nav"][0] - combined["nav"][-1][-1]) < 1e-5
            for key in combined:
                combined[key].append(block[key])
            previous = block["states"].tolist()
    combined = {key: np.concatenate(values) for key, values in combined.items()}
    np.testing.assert_array_equal(combined["dates"], DATES)
    nav = combined["nav"]
    assert nav.shape == (1307,) and nav[0] == paper.INITIAL_CASH and np.isfinite(nav).all()
    assert abs(combined["net_pnl"].sum() - (nav[-1]-nav[0])) < .01
    gross_by_name = combined["gross_by_name"].sum(axis=0)
    fees = combined["fees"].sum()
    assert abs(gross_by_name.sum() - fees - (nav[-1] - nav[0])) < .01
    path = root / "daily.npz"
    save_arrays(path, tickers=MARKET.tickers, **combined)
    result = dict(arm=arm, seed=seed, run=run, folds=receipts, daily_sha256=paper.digest(path),
                  metrics=paper.summary_metrics(nav), fees=float(fees), fees_pp=100*fees/paper.INITIAL_CASH,
                  mean_stock_exposure_pct=100*combined["stock_exposure"].mean(),
                  annualized_two_sided_turnover_pct=252*100*combined["turnover_fraction"].mean(),
                  gross_contribution_pp=(100*gross_by_name/paper.INITIAL_CASH).tolist(),
                  risk_sessions=sum(r["risk_sessions"] for r in receipts),
                  flagged_instrument_days_with_fills=sum(r["flagged_instrument_days_with_fills"] for r in receipts))
    write_json(root / "account.json", result)
    print(arm, seed, result["metrics"], flush=True)
    return True


def benchmark():
    first, last = MARKET.index(START), MARKET.index(END)+1
    prices = MARKET.prices[first:last]
    assert not FLAGS[first].any()
    shares = np.floor((paper.INITIAL_CASH / prices.shape[1]) / (prices[0]*(1+paper.FEE)))
    principal = np.dot(shares, prices[0])
    cash = paper.INITIAL_CASH - principal*(1+paper.FEE)
    nav = cash + np.dot(prices, shares)
    nav[0] = paper.INITIAL_CASH
    # The RL books the prior closing mark on the first row of every later fold.
    boundaries = np.arange(63, len(nav), 63)
    nav[boundaries] = nav[boundaries-1]
    save_arrays(RESULTS / "buy_hold.npz", dates=DATES, nav=nav, initial_shares=shares, tickers=MARKET.tickers)
    return dict(paper.summary_metrics(nav), buy_fee=float(principal*paper.FEE), leftover_cash=float(cash),
                rule="Equal capital slices across the same 30 names, integer adjusted units bought at first close "
                     "including 0.1% purchase fees, residual cash and positions held to final close, no exit fee. "
                     "Initial and fold boundary marks aligned with the legacy accounts.")


def summarize():
    metrics = {arm: [] for arm in ARMS}
    pairs = []
    switches = 0
    for seed in SEEDS:
        accounts = []
        for arm in ARMS:
            path = RESULTS / ("seed_%d" % seed) / arm
            account = read(path / "account.json")
            assert (account["arm"], account["seed"]) == (arm, seed)
            curve = path / "daily.npz"
            assert paper.digest(curve) == account["daily_sha256"]
            with np.load(str(curve), allow_pickle=False) as data:
                np.testing.assert_array_equal(data["dates"], DATES)
                assert paper.summary_metrics(data["nav"]) == account["metrics"]
                np.testing.assert_allclose(data["gross_by_name"].sum(axis=1) - data["fees"],
                                           data["net_pnl"], rtol=0, atol=1e-5)
            accounts.append(account)
            metrics[arm].append(account)
        a,b = accounts
        assert len(a["folds"]) == len(b["folds"]) == N_FOLDS
        for left, right in zip(a["folds"], b["folds"]):
            for key in ("fold", "training_seeds", "training_steps", "train_dates", "validation_start", "validation_end",
                        "trade_start", "trade_end", "risk_sessions", "threshold"):
                assert left[key] == right[key]
            switches += int(left["winner"] != right["winner"])
        x, y = a["metrics"], b["metrics"]
        pairs.append(dict(seed=seed, share_return_pct=x["return_pct"], won_return_pct=y["return_pct"],
                          change_pp=y["return_pct"]-x["return_pct"], share_mdd_pct=x["mdd_pct"], won_mdd_pct=y["mdd_pct"]))
    summary = {}
    for arm, rows in metrics.items():
        gains = [r["metrics"]["return_pct"] for r in rows]
        summary[arm] = dict(mean_return_pct=np.mean(gains), sample_sd_pp=np.std(gains, ddof=1),
                            mean_mdd_pct=np.mean([r["metrics"]["mdd_pct"] for r in rows]),
                            mean_fees_pp=np.mean([r["fees_pp"] for r in rows]),
                            mean_stock_exposure_pct=np.mean([r["mean_stock_exposure_pct"] for r in rows]),
                            mean_annualized_two_sided_turnover_pct=np.mean(
                                [r["annualized_two_sided_turnover_pct"] for r in rows]),
                            flagged_fills_each=[r["flagged_instrument_days_with_fills"] for r in rows],
                            winner_counts=dict(Counter(f["winner"] for r in rows for f in r["folds"])))
    gross = {arm: np.mean([r["gross_contribution_pp"] for r in metrics[arm]], axis=0) for arm in ARMS}
    for arm in ARMS:
        assert abs(gross[arm].sum()-summary[arm]["mean_fees_pp"]-summary[arm]["mean_return_pct"]) < 1e-7
    contribution = RESULTS / "attribution.csv"
    tmp = contribution.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(("ticker", "share_gross_pp", "won_gross_pp", "won_minus_share_gross_pp"))
        for j, ticker in enumerate(MARKET.tickers):
            writer.writerow(("%06d" % ticker, gross["share"][j], gross["won"][j],
                             gross["won"][j]-gross["share"][j]))
    tmp.replace(contribution)
    result = dict(first=START, last=END, sessions=len(DATES), folds=N_FOLDS, seeds=list(SEEDS),
                  selection="single 63-session Sharpe, annualization factor 2, 62 period returns",
                  evaluation="won orders; legacy same-close fills and full liquidation; 21 valuation-only fold terminal "
                             "rows; full liquidation enforced on every eligible in-fold risk signal",
                  noise="530000 + seed ordinal * 1000 + fold * 10 + phase. PPO=0, A2C=1, DDPG=2; trade phase=4",
                  attribution="Average ticker gross P&L in percentage points of initial capital, minus portfolio "
                              "fees in the same units equals mean cumulative return. Exposure is marked stock value/NAV. "
                              "Turnover is 252 times average daily buys plus sales at close, divided by pre-fill NAV.",
                  data_sha256=PANEL_HASH, ddof=1, initial_cash=paper.INITIAL_CASH, summary=summary,
                  delta={k:summary["won"][k]-summary["share"][k] for k in ("mean_return_pct","sample_sd_pp","mean_mdd_pct")},
                  improved_pairs=sum(r["change_pp"] > 0 for r in pairs),
                  tied_pairs=sum(r["change_pp"] == 0 for r in pairs), changed_winners=switches, total_selections=105,
                  risk_sessions=metrics["share"][0]["risk_sessions"], pairs=pairs, benchmark=benchmark())
    write_json(RESULTS / "summary.json", result)
    dest = RESULTS / "paired.csv"
    tmp = dest.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0]))
        writer.writeheader()
        writer.writerows(pairs)
    tmp.replace(dest)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--ready-only", action="store_true")
    args = parser.parse_args()
    if not args.aggregate_only:
        tasks = [(a,s,args.ready_only) for s in SEEDS for a in ARMS]
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize) as pool:
            complete = list(pool.map(evaluate_account, tasks))
        if not all(complete):
            sys.exit(0)
    initialize()
    summarize()
