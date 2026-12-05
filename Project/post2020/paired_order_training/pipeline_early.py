"""Recover the original share-validation, share-execution control on the five frozen banks."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "half_risk" / "paper" / "paired_training"
sys.path.insert(0, str(BASE))
import evaluate as matched
from evaluate import np, paper


def replay(seed):
    import tensorflow as tf
    from stable_baselines import A2C, DDPG, PPO2

    assert tf.__version__ == "1.15.4" and not tf.test.is_gpu_available()
    tf.logging.set_verbosity(tf.logging.ERROR)
    classes = dict(PPO=PPO2, A2C=A2C, DDPG=DDPG)
    bank = matched.RUNS / "share" / ("seed_%d" % seed)
    archive_base = matched.RESULTS / ("share_%d" % seed)
    archived = json.loads(archive_base.with_suffix(".json").read_text())
    archive_nav = archive_base.with_suffix(".npz")
    assert paper.digest(archive_nav) == archived["daily_nav_sha256"]
    with np.load(str(archive_nav), allow_pickle=False) as saved:
        reference_dates, reference_nav = saved["dates"], saved["nav"]
    market = paper.market_from_published_panel()
    run = matched.SEEDS.index(seed) + 1
    dates, account, winners = [matched.START], [paper.INITIAL_CASH], []
    previous = [None] * 3
    assert len(archived["folds"]) == 18 and archived["run"] == run
    for fold, already in enumerate(archived["folds"], 1):
        folder = bank / ("fold_%02d" % fold)
        r = json.loads((folder / "fold.json").read_text())
        assert (r["arm"], r["seed"], r["fold"]) == ("share", seed, fold)
        assert r["model_sha256"] == already["model_sha256"] and r["training_seeds"] == already["training_seeds"]
        valid_days = r["validation_dates"]
        days = [d for d in r["trade_dates"] if d <= matched.END]
        assert len(valid_days) == 63 and r["train_dates"][-1] < valid_days[0] < valid_days[-1] < days[0]
        threshold = r["turbulence_threshold"]
        valid = matched.dated_bounds(market, valid_days, threshold)
        trade = matched.dated_bounds(market, days, threshold)
        models = {}
        try:
            for name in paper.NAMES:
                path = folder / (name + ".zip")
                assert paper.digest(path) == r["model_sha256"][name]
                models[name] = classes[name].load(str(path), n_cpu_tf_sess=1)
            scores = {name: paper.validation(models[name], name, valid,
                                             paper.noise_for(run, fold, i), paper.FullWonOrderEnv)
                      for i, name in enumerate(paper.NAMES)}
            original, won = [paper.select(*(scores[name][k] for name in paper.NAMES)) for k in (0, 1)]
            assert won == already["winner"]
            assert {n: float(v[1]) if np.isfinite(v[1]) else None for n,v in scores.items()} == already["validation_sharpe"]
            previous, nav, gross, fees, positions = paper.execute(
                models, (original, original, won), trade, paper.noise_for(run, fold, 4),
                previous, paper.FullWonOrderEnv)
            assert abs(account[-1] - nav[0, 0]) < 1e-5
            np.testing.assert_allclose(np.diff(nav[0]), (gross[0].sum(axis=1)-fees[0])[1:], rtol=0, atol=1e-5)
            risk = paper.risk_days(market, days, threshold)
            assert not np.any(positions[0, 1:][risk[:-1]] > 0)
            np.testing.assert_array_equal(reference_nav[len(dates):len(dates)+len(days)], nav[2])
            dates.extend(days)
            account.extend(nav[0])
            winners.append(original)
        finally:
            for model in models.values():
                model.sess.close()
    np.testing.assert_array_equal(dates, reference_dates)
    assert len(dates) == 1134 and (dates[0], dates[-1]) == (matched.START, matched.END)
    values = np.asarray(account)
    assert np.isfinite(values).all()
    metrics = paper.summary_metrics(values)
    print(seed, metrics, flush=True)
    return dict(seed=seed, original_return_pct=metrics["return_pct"], original_mdd_pct=metrics["mdd_pct"],
                share_validation_winners=winners, matched_comparison_days=len(dates))


if __name__ == "__main__":
    with ProcessPoolExecutor(5, mp_context=multiprocessing.get_context("spawn")) as pool:
        rows = list(pool.map(replay, matched.SEEDS))
    matched.write_json(HERE / "results" / "pipeline_early.json",
                       dict(first=matched.START, last=matched.END, sessions=1134,
                            baseline="share training, share validation, share execution, full risk liquidation",
                            comparison="per-day equality to archived share-trained won-executed path",
                            pairs=rows))
