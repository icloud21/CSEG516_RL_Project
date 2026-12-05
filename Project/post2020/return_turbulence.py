"""Paired deployment-only check of a returns-based turbulence gate on saved single policies."""
import json

from evaluate import DEFAULT_PANEL, HERE, INITIAL_CASH, MODELS, OpenMarket, replay, sha
import numpy as np


def return_distances(prices):
    changes = prices[1:] / prices[:-1] - 1
    warmup = 252
    sample = changes[:warmup]
    mean = sample.mean(axis=0)
    scatter = (sample - mean).T.dot(sample - mean)
    distances = np.zeros(len(prices))
    for n in range(warmup, len(changes)):
        diff = changes[n] - mean
        # The score for closing date n+1 sees only earlier days when fitting
        # the covariance. pinv also accommodates temporarily collinear stocks.
        distances[n+1] = (n - 1) * diff.dot(np.linalg.pinv(scatter)).dot(diff)
        mean += diff / (n+1)
        scatter += np.outer(diff, changes[n] - mean)
    for n in (warmup, len(changes)//2, len(changes)-1):
        delta = changes[n] - changes[:n].mean(axis=0)
        direct = delta.dot(np.linalg.pinv(np.cov(changes[:n],rowvar=False))).dot(delta)
        np.testing.assert_allclose(distances[n+1],direct,rtol=1e-8,atol=1e-8)
    return distances


def limit_for_fold(scores, dates, valid_start):
    training_reference = scores[(dates < 20151000) & (dates >= 20090000)]
    q90 = float(np.quantile(training_reference, .90))
    return q90 if scores[valid_start-63:valid_start].mean() > q90 else float(training_reference.max())


def metrics(nav, cash, fired):
    with_initial = np.r_[INITIAL_CASH, nav]
    return dict(return_pct=float(100*(nav[-1]/INITIAL_CASH-1)),
                max_drawdown_pct=float(100*(with_initial/np.maximum.accumulate(with_initial)-1).min()),
                average_cash_pct=float(100*np.mean(cash/nav)), triggered_days=int(fired.sum()))


def main():
    m = OpenMarket(DEFAULT_PANEL)
    panel_hash = sha(DEFAULT_PANEL)
    prices_risk = m.turbulence.copy()
    returns_risk = return_distances(m.prices)
    reference = (m.dates < 20151000) & (m.dates >= 20090000)
    peak_day = np.flatnonzero(reference)[np.argmax(returns_risk[reference])]
    details = dict(reference_peak_date=int(m.dates[peak_day]),
                   reference_peak_score=float(returns_risk[peak_day]),
                   reference_q90=float(np.quantile(returns_risk[reference], .90)),
                   warmup_prior_returns=252, fixed_policies=True, pairs=[])
    for pair, stream in enumerate((1,4,7,10,13), 1):
        with np.load(str(HERE/'results'/('pair_%02d'%pair)/'single.npz')) as saved:
            original = metrics(saved['equity'],saved['cash'],saved['forced_exit'])
            prior_flags = saved['forced_exit'].copy()
            dates = saved['date'].copy()
            original_nav = saved['equity'].copy()
        nav, cash, triggers, dates_seen = [], [], [], []
        state = None
        gates = []
        for meta in sorted((HERE/'runs'/('stream_%02d'%stream)).glob('fold_*/fold.json')):
            info = json.loads(meta.read_text())
            valid = m.index(info['validation_dates'][0])
            days = info['trade_dates']
            start, stop = m.index(days[0]), m.index(days[-1])+1
            old_cutoff = limit_for_fold(prices_risk, m.dates, valid)
            assert old_cutoff == info['turbulence_threshold']
            cutoff = limit_for_fold(returns_risk, m.dates, valid)
            weights = meta.parent/'selected.zip'
            assert sha(weights) == info['selected_sha256'] and panel_hash == info['panel_sha256']
            model = MODELS[info['winner']].load(str(weights),n_cpu_tf_sess=1)
            try:
                m.turbulence = returns_risk
                data,state = replay(m,start,stop,cutoff,state,[model])
            finally:
                model.sess.close()
            nav.extend(data['equity'])
            cash.extend(data['cash'])
            triggers.extend(data['forced_exit'])
            dates_seen.extend(data['date'])
            gates.append(dict(fold=info['fold'], start=days[0], stop=days[-1],threshold=cutoff))
        np.testing.assert_array_equal(dates_seen,dates)
        fired = np.asarray(triggers)
        changed = metrics(np.asarray(nav), np.asarray(cash), fired)
        differing = np.flatnonzero((fired != prior_flags))
        if len(differing):
            np.testing.assert_allclose(nav[:differing[0]], original_nav[:differing[0]],atol=1e-4,rtol=0)
        details['pairs'].append(dict(pair=pair, stream=stream, baseline=original, returns_gate=changed))
        if pair == 1:
            details.update(start=int(dates[0]), last=int(dates[-1]), sessions=len(dates),
                           both_gates=int(np.count_nonzero(fired & prior_flags)),
                           new_gate_by_year={str(y):int(fired[dates//10000 == y].sum()) for y in np.unique(dates//10000)},
                           original_gate_by_year={str(y):int(prior_flags[dates//10000 == y].sum()) for y in np.unique(dates//10000)},
                           folds=gates)
        print(pair, original, changed, flush=True)
    for key in ('baseline','returns_gate'):
        values = [p[key] for p in details['pairs']]
        returns = [v['return_pct'] for v in values]
        details[key] = dict(mean_return_pct=float(np.mean(returns)), sample_sd_pp=float(np.std(returns,ddof=1)),
                            mean_max_drawdown_pct=float(np.mean([v['max_drawdown_pct'] for v in values])),
                            mean_cash_pct=float(np.mean([v['average_cash_pct'] for v in values])),
                            triggered_days=values[0]['triggered_days'])
    output = HERE/'results'/'returns_gate_pilot.json'
    output.with_suffix('.tmp').write_text(json.dumps(details,indent=2))
    output.with_suffix('.tmp').replace(output)
    print(details['baseline'], details['returns_gate'])


if __name__ == '__main__':
    main()
