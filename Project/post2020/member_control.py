"""Check if the median beat the average of its own three separately traded models."""
import argparse
import json
import time
from pathlib import Path

import evaluate as trading
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true', help='wait for a pair still being evaluated')
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    run_dir = here/'runs'
    destination = here/'results'
    market = trading.OpenMarket(trading.DEFAULT_PANEL)
    config = json.loads((run_dir/'config.json').read_text())
    assert config['panel_sha256'] == trading.sha(trading.DEFAULT_PANEL)
    results = []
    for pair, streams in enumerate(config['triple_members'], 1):
        folder = destination / ('pair_%02d' % pair)
        while args.wait and not (folder/'median.npz').exists():
            time.sleep(5)
        with np.load(str(folder/'single.npz')) as first, np.load(str(folder/'median.npz')) as med:
            first_return, median_return = [100 * (t['equity'][-1] / trading.INITIAL_CASH - 1) for t in (first,med)]
        returns = [first_return]
        for stream in streams[1:]:
            state = None
            for f in range(1,config['folds']+1):
                path = run_dir / ('stream_%02d' % stream) / ('fold_%02d' % f)
                info = json.loads((path/'fold.json').read_text())
                assert info['panel_sha256'] == config['panel_sha256'] and info['selected_sha256'] == trading.sha(path/'selected.zip')
                days = info['trade_dates']
                model = trading.MODELS[info['winner']].load(str(path/'selected.zip'), n_cpu_tf_sess=1)
                try:
                    block,state = trading.replay(market,market.index(days[0]),market.index(days[-1])+1,
                                                 info['turbulence_threshold'],state,[model])
                finally:
                    model.sess.close()
            returns.append(100 * (block['equity'][-1] / trading.INITIAL_CASH - 1))
        average = float(np.mean(returns))
        results.append(dict(pair=pair,streams=streams,member_returns_pct=returns,members_mean_pct=average,
                            median_account_pct=median_return,median_minus_members_pp=median_return-average))
        print(results[-1],flush=True)
    avg = np.mean([r['members_mean_pct'] for r in results])
    uplift = np.mean([r['median_minus_members_pp'] for r in results])
    (destination/'members_control.json').write_text(json.dumps(dict(pairs=results,mean_members_pct=avg,median_minus_all_members_pp=uplift),indent=2))


if __name__ == '__main__':
    main()
