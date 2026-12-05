"""Replay the five published single accounts with their forced liquidation disabled."""
import json

from evaluate import DEFAULT_PANEL, HERE, MODELS, OpenMarket, replay, sha
from return_turbulence import metrics
import numpy as np


def main():
    market = OpenMarket(DEFAULT_PANEL)
    panel_hash = sha(DEFAULT_PANEL)
    results = {'panel_sha256': panel_hash, 'fixed_selected_policies': True, 'pairs': []}
    for pair, stream in enumerate((1, 4, 7, 10, 13), 1):
        folder = HERE / 'results' / ('pair_%02d' % pair)
        with np.load(str(folder / 'single.npz')) as saved:
            dates = saved['date'].copy()
            reference = saved['equity'].copy()
            original = metrics(reference, saved['cash'], saved['forced_exit'])
        states = {'baseline': None, 'off': None}
        curves, cash, blocked, seen = [], [], [], []
        error = 0.
        for meta in sorted((HERE / 'runs' / ('stream_%02d' % stream)).glob('fold_*/fold.json')):
            info = json.loads(meta.read_text())
            model_path = meta.parent / 'selected.zip'
            assert sha(model_path) == info['selected_sha256'] and panel_hash == info['panel_sha256']
            days = info['trade_dates']
            start, stop = market.index(days[0]), market.index(days[-1]) + 1
            model = MODELS[info['winner']].load(str(model_path), n_cpu_tf_sess=1)
            try:
                for label, cutoff in [('baseline', info['turbulence_threshold']), ('off', None)]:
                    ledger, states[label] = replay(market, start, stop, cutoff, states[label], [model])
                    if label == 'baseline':
                        section = reference[len(seen):len(seen) + len(days)]
                        error = max(error, float(np.max(abs(ledger['equity'] - section))))
                    else:
                        curves.extend(ledger['equity'])
                        cash.extend(ledger['cash'])
                        blocked.extend(ledger['forced_exit'])
                        seen.extend(ledger['date'])
            finally:
                model.sess.close()
        np.testing.assert_array_equal(dates, seen)
        assert error < .005 and not any(blocked)
        off = metrics(np.asarray(curves), np.asarray(cash), np.asarray(blocked))
        results['pairs'].append(dict(pair=pair, stream=stream, baseline=original, no_gate=off,
                                     max_baseline_replay_error_krw=error))
        print(pair, off, flush=True)
    results.update(start=int(dates[0]), end=int(dates[-1]), sessions=len(dates))
    for label in ('baseline', 'no_gate'):
        values = [p[label] for p in results['pairs']]
        returns = [val['return_pct'] for val in values]
        results[label] = dict(mean_return_pct=float(np.mean(returns)), sample_sd_pp=float(np.std(returns, ddof=1)),
                              mean_max_drawdown_pct=float(np.mean([val['max_drawdown_pct'] for val in values])),
                              mean_cash_pct=float(np.mean([val['average_cash_pct'] for val in values])))
    output = HERE / 'results' / 'no_gate_diagnostic.json'
    output.with_suffix('.tmp').write_text(json.dumps(results, indent=2))
    output.with_suffix('.tmp').replace(output)


if __name__ == '__main__':
    main()
