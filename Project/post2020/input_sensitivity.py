"""Test the response of frozen single-policy accounts to older technical indicators."""
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent


def orders(action):
    n = (np.clip(action, -1., 1.) * 10).astype(int)
    return np.where((n < 0) | (n > 3), n, 0)


def ddpg_price_inputs(market):
    low_values, high_values = [], []
    n_prices = upper_bound = folds = 0
    scaled_exceed_bound = 0
    for pair in range(1, 6):
        run = HERE/'runs'/('stream_%02d' % (3*pair-2))
        with np.load(str(HERE/'results'/('pair_%02d' % pair)/'single.npz')) as f:
            days, prices = f['date'], f['prev_close']
        for metadata_path in sorted(run.glob('fold_*/fold.json')):
            meta = json.loads(metadata_path.read_text())
            if meta['winner'] != 'DDPG':
                continue
            with ZipFile(metadata_path.parent/'selected.zip') as archive:
                model = json.loads(archive.read('data'))
            assert not model['normalize_observations'] and model['observation_range'] == [-5.,5.]
            subset = prices[np.isin(days, meta['trade_dates'])]
            # Use the closing prices seen at decision time in this fold's
            # training episodes. Execution on the first train date already
            # observes the preceding close. No validation or test prices fit the scale.
            first, last = [market.index(day) for day in meta['train_dates']]
            training_prices = market.prices[first-1:last]
            sigma = training_prices.std(axis=0)
            assert np.all(sigma > 0)
            z = (subset - training_prices.mean(axis=0)) / sigma
            scaled_exceed_bound += int((np.abs(z) >= 5).sum())
            low_values.append(float(subset.min()))
            high_values.append(float(subset.max()))
            n_prices += subset.size
            upper_bound += int((subset >= 5.).sum())
            folds += 1
    return dict(folds=folds, inputs=n_prices, inputs_clipped_to_5=upper_bound,
                train_standardized_price_inputs_at_or_beyond_bounds=scaled_exceed_bound,
                min_raw_price=min(low_values), max_raw_price=max(high_values))


def main():
    from evaluate import MODELS, DEFAULT_PANEL, OpenMarket

    market = OpenMarket(DEFAULT_PANEL)
    counts = {k:Counter() for k in MODELS}
    for pair in range(1, 6):
        run = HERE/'runs'/('stream_%02d' % (3*pair-2))
        with np.load(str(HERE/'results'/('pair_%02d' % pair)/'single.npz')) as f:
            dates = f['date']
            indices = np.searchsorted(market.dates, dates) - 1
            np.testing.assert_array_equal(market.dates[indices+1], dates)
            states = market.observations[indices].copy()
            states[:,0] = f['prior_cash']
            states[:,31:61] = f['prior_shares']
            recorded = f['votes'][:,0,:].copy()
            clearing = f['forced_exit'].copy()
        for metadata_path in sorted(run.glob('fold_*/fold.json')):
            meta = json.loads(metadata_path.read_text())
            mask = np.isin(dates, meta['trade_dates'])
            np.testing.assert_array_equal(dates[mask], meta['trade_dates'])
            model_type = meta['winner']
            totals = counts[model_type]
            totals['folds'] += 1
            model = MODELS[model_type].load(str(metadata_path.parent/'selected.zip'), n_cpu_tf_sess=1)
            try:
                obs = states[mask]
                original = model.predict(obs, deterministic=True)[0]
                np.testing.assert_allclose(original, recorded[mask], rtol=0, atol=3e-5)
                # The policy still sees the actual price, cash and stock counts.
                older = obs.copy()
                older[:,61:] = market.observations[indices[mask]-21,61:]
                assert np.all((older[:,61:] != obs[:,61:]).any(axis=1))
                altered = model.predict(older, deterministic=True)[0]
                changed = orders(altered) != orders(original)
                active = ~clearing[mask]
                totals['states'] += len(obs)
                totals['changed_order_states'] += int(changed.any(axis=1).sum())
                totals['changed_stock_orders'] += int(changed.sum())
                totals['stock_orders'] += changed.size
                totals['changed_stock_orders_outside_forced_sale'] += int(changed[active].sum())
                totals['stock_orders_outside_forced_sale'] += changed[active].size
                if model_type in ('A2C','PPO'):
                    params = model.get_parameters()
                    h = np.tanh(obs @ params['model/pi_fc0/w:0'] + params['model/pi_fc0/b:0'])
                    totals['first_units'] += h.size
                    totals['first_units_abs_tanh_gt_0999'] += int((np.abs(h) > .999).sum())
            finally:
                model.sess.close()
    counts['DDPG_price_input_audit'] = ddpg_price_inputs(market)
    print(json.dumps(counts, indent=2))
    output = HERE/'results'/'input_sensitivity.json'
    output.write_text(json.dumps(counts, indent=2)+'\n')


if __name__ == '__main__':
    main()
