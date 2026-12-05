"""Compare one draw and ten draws on the same 63 validation dates and frozen policies."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "paired_training"
sys.path.insert(0, str(BASE))
import evaluate as paired
from evaluate import np, paper

REPEATS = 10
RESULTS = HERE / "results"


def number(value):
    return float(value) if np.isfinite(value) else None


def validation_draw(run, fold, algorithm_index, repeat):
    if repeat == 0:
        return paper.noise_for(run, fold, algorithm_index)
    seed = 1530000 + repeat * 10000 + run * 1000 + fold * 10 + algorithm_index
    return np.random.RandomState(seed).standard_normal((63, 30)).astype(np.float32)


def select_models(models, valid, run, fold):
    auxiliary, scores = [], {}
    for index, name in enumerate(paper.NAMES):
        def evaluate_draw(repeat):
            noise = validation_draw(run, fold, index, repeat)
            return paper.validation(models[name], name, valid, noise, paper.FullWonOrderEnv)

        other, first = evaluate_draw(0)
        auxiliary.append(other)
        if name == "DDPG":
            scores[name] = [first] * REPEATS
        else:
            scores[name] = [first] + [evaluate_draw(r)[1] for r in range(1, REPEATS)]
    # DDPG's deterministic score stays exact, including in the event of a tie.
    means = {name: (values[0] if name == "DDPG" else np.mean(values))
             for name, values in scores.items()}
    single = paper.select(*(scores[name][0] for name in paper.NAMES))
    repeated = paper.select(*(means[name] for name in paper.NAMES))
    return paper.select(*auxiliary), single, repeated, scores, means


def run_seed(seed):
    import tensorflow as tf
    from stable_baselines import A2C, DDPG, PPO2
    assert tf.__version__ == "1.15.4" and not tf.test.is_gpu_available()
    tf.logging.set_verbosity(tf.logging.ERROR)
    classes = dict(PPO=PPO2, A2C=A2C, DDPG=DDPG)
    run = paired.SEEDS.index(seed) + 1
    market = paper.market_from_published_panel()
    baseline = json.loads((BASE / "results" / ("won_%d.json" % seed)).read_text())
    archive_path = BASE / "results" / ("won_%d.npz" % seed)
    assert paper.digest(archive_path) == baseline["daily_nav_sha256"]
    with np.load(str(archive_path), allow_pickle=False) as ref:
        ref_dates, ref_nav = ref["dates"], ref["nav"]
    bank = paired.RUNS / "won" / ("seed_%d" % seed)
    arms = ("single", "repeated")
    previous = {arm: [None] * 3 for arm in arms}
    navs = {arm: [paper.INITIAL_CASH] for arm in arms}
    dates, folds = [paired.START], []
    for fold, old in enumerate(baseline["folds"], 1):
        folder = bank / ("fold_%02d" % fold)
        record = json.loads((folder / "fold.json").read_text())
        assert (record["seed"], record["fold"], record["arm"]) == (seed, fold, "won")
        assert record["state_dim"] == 181 and record["train_dates"][0] == 20090102
        assert record["training_seeds"] == old["training_seeds"] and record["model_sha256"] == old["model_sha256"]
        val_dates = record["validation_dates"]
        trade_dates = [d for d in record["trade_dates"] if d <= paired.END]
        assert record["train_dates"][-1] < val_dates[0] <= val_dates[-1] < trade_dates[0]
        assert len(val_dates) == 63 and len(trade_dates) == (62 if fold == 18 else 63)
        threshold = record["turbulence_threshold"]
        valid = paired.dated_bounds(market, val_dates, threshold)
        trade = paired.dated_bounds(market, trade_dates, threshold)
        noise = paper.noise_for(run, fold, 4)
        risk = paper.risk_days(market, trade_dates, threshold)
        models = {}
        try:
            for name in paper.NAMES:
                path = folder / (name + ".zip")
                assert paper.digest(path) == record["model_sha256"][name]
                models[name] = classes[name].load(str(path), n_cpu_tf_sess=1)
            aux, single, repeated, scores, means = select_models(models, valid, run, fold)
            assert single == old["winner"]
            assert {k: number(v[0]) for k, v in scores.items()} == old["validation_sharpe"]
            for arm, winner in zip(arms, (single, repeated)):
                previous[arm], nav, gross, fees, positions = paper.execute(
                    models, (aux, aux, winner), trade, noise, previous[arm], paper.FullWonOrderEnv)
                assert not np.any(positions[2, 1:][risk[:-1]] > 0)
                np.testing.assert_allclose((gross[2].sum(axis=1) - fees[2]).sum(),
                                           nav[2, -1] - nav[2, 0], rtol=0, atol=.01)
                assert abs(navs[arm][-1] - nav[2, 0]) < .00001
                if arm == "single":
                    np.testing.assert_array_equal(nav[2], ref_nav[len(dates):len(dates) + len(trade_dates)])
                navs[arm].extend(nav[2])
            dates.extend(trade_dates)
            folds.append(dict(fold=fold, single_winner=single, repeated_winner=repeated,
                              validation_start=val_dates[0], validation_end=val_dates[-1],
                              trade_start=trade_dates[0], trade_end=trade_dates[-1],
                              scores={k: [number(v) for v in vals] for k, vals in scores.items()},
                              mean_scores={k: number(v) for k, v in means.items()}))
        finally:
            for model in models.values():
                model.sess.close()
    assert len(folds) == 18 and len(dates) == 1134 and dates[-1] == paired.END
    np.testing.assert_array_equal(dates, ref_dates)
    np.testing.assert_array_equal(navs["single"], ref_nav)
    for values in navs.values():
        assert np.isfinite(values).all()
    RESULTS.mkdir(exist_ok=True)
    stem = "seed_%d" % seed
    tmp = RESULTS / (stem + ".%d.tmp.npz" % os.getpid())
    np.savez_compressed(str(tmp), dates=dates, **navs)
    tmp.replace(RESULTS / (stem + ".npz"))
    paired.write_json(RESULTS / (stem + ".json"), dict(seed=seed, repeats=REPEATS, folds=folds))
    print("Checked and saved seed", seed, flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=len(paired.SEEDS),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        list(pool.map(run_seed, paired.SEEDS))
