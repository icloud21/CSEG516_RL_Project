"""Reconcile the five-run supplemental rules under fixed and reselected policies."""
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent/'results'
PER_POINT = 10_000_000
OVERLAYS = ('half_cap20','half_sma200','half_won_orders')


def order_and_risk_effects(variant, protocol):
    shares_full, shares_half, changed_full, changed_half = [], [], [], []
    for pair in range(1,6):
        folder = 'pair_%02d' % pair
        ledgers = [(shares_full, RESULTS.parents[1]/'results'/folder/'single.npz'),
                   (shares_half, RESULTS/folder/(protocol+'_half.npz')),
                   (changed_full, RESULTS/(protocol+'_full_'+variant)/(folder+'.npz')),
                   (changed_half, RESULTS/(protocol+'_half_'+variant)/(folder+'.npz'))]
        for target, path in ledgers:
            target.append(summarize_ledger(path)['ret'])
    shares_full, shares_half, changed_full, changed_half = map(np.array, (shares_full, shares_half, changed_full, changed_half))
    changes = dict(
        half_effect_with_share_sizing=shares_half-shares_full,
        half_effect_with_overlay=changed_half-changed_full,
        overlay_effect_with_full_sale=changed_full-shares_full,
        overlay_effect_with_half_sale=changed_half-shares_half,
        interaction=(changed_half-changed_full)-(shares_half-shares_full),
        combined_vs_initial=changed_half-shares_full)
    np.testing.assert_allclose(changes['combined_vs_initial'],
                               changes['half_effect_with_share_sizing'] +
                               changes['overlay_effect_with_full_sale'] + changes['interaction'])
    return {name:dict(mean_pp=d.mean(), pair_pp=d.tolist()) for name,d in changes.items()}


def summarize_ledger(path):
    with np.load(str(path),allow_pickle=False) as a:
        pnl = a['prior_shares']*(a['close']-a['prev_close'])+a['fills']*(a['close']-a['open'])
        fees = np.abs(a['fills'])*a['open']*.001
        np.testing.assert_allclose(pnl,a['gross_pnl'],rtol=0,atol=.001)
        np.testing.assert_allclose(fees,a['fees'],rtol=0,atol=.001)
        net = (pnl-fees).sum(axis=1)
        np.testing.assert_allclose(np.cumsum(net)+1e9,a['equity'],rtol=0,atol=.01)
        ranks=np.argsort(a['prev_close'],axis=1)
        purchases=np.maximum(0,a['fills'])*a['open']
        ranked=np.take_along_axis(purchases,ranks,axis=1)
        years = a['date']//10000
        year_contributions = [net[years==y].sum()/PER_POINT for y in np.unique(years)]
        return dict(ticker=a['ticker'],gross=pnl.sum(axis=0)/PER_POINT,fees=fees.sum()/PER_POINT,
                    high5=100*ranked[:,-5:].sum()/purchases.sum(),low5=100*ranked[:,:5].sum()/purchases.sum(),
                    ret=100*(a['equity'][-1]/1e9-1),
                    years=np.unique(years).tolist(), year_contributions=np.array(year_contributions),
                    weight=(100*a['shares']*a['close']/a['equity'][:,None]).mean(axis=0))

def contrast(baseline, changed):
    tickers=baseline[0]['ticker']
    def diff(key):
        return np.array([new[key]-old[key] for old,new in zip(baseline,changed)])
    gross=diff('gross')
    fees=-diff('fees')
    total=diff('ret')
    yearly=diff('year_contributions').mean(axis=0)
    np.testing.assert_allclose(total,gross.sum(axis=1)+fees,rtol=0,atol=1e-6)
    np.testing.assert_allclose(total.mean(),yearly.sum(),rtol=0,atol=1e-6)
    weight=diff('weight')
    def top_names(pair):
        gross_vector=gross[pair] if pair is not None else gross.mean(axis=0)
        weight_vector=weight[pair] if pair is not None else weight.mean(axis=0)
        return [dict(ticker='%06d'%tickers[j],gross_pp=float(gross_vector[j]),
                     mean_weight_change_pp=float(weight_vector[j])) for j in np.argsort(gross_vector)[::-1]]
    return dict(delta_return_pp=total.mean(),delta_return_per_pair_pp=total.tolist(),
                gross_difference_pp=gross.sum(axis=1).mean(),fee_savings_pp=fees.mean(),
                baseline_buy_notional_high_five_pct=np.mean([v['high5'] for v in baseline]),
                overlay_buy_notional_high_five_pct=np.mean([v['high5'] for v in changed]),
                baseline_buy_notional_low_five_pct=np.mean([v['low5'] for v in baseline]),
                overlay_buy_notional_low_five_pct=np.mean([v['low5'] for v in changed]),
                calendar_year_delta_pp=dict(zip(baseline[0]['years'],yearly)),
                contributions=top_names(None),pair_contributions=[top_names(i) for i in range(5)])


def main():
    def books(folder):
        return [summarize_ledger(RESULTS/folder/('pair_%02d.npz'%pair)) for pair in range(1,6)]
    baseline=[summarize_ledger(RESULTS/('pair_%02d'%p)/'fixed_half.npz') for p in range(1,6)]
    output={overlay:contrast(baseline,books('fixed_'+overlay)) for overlay in OVERLAYS}
    for variant in ('half_sma200','half_won_orders','full_sma200','full_won_orders'):
        selected = 'reselected_'+variant
        if (RESULTS/selected/'summary.json').is_file():
            changed = books(selected)
            output[selected+'_vs_same_rule_fixed_winners']=contrast(books('fixed_'+variant),changed)
            if variant.startswith('half_'):
                matched = [summarize_ledger(RESULTS/('pair_%02d'%p)/'reselected_half.npz') for p in range(1,6)]
                output[selected+'_vs_reselected_half']=contrast(matched,changed)
    for name,value in output.items():
        print(name,value['delta_return_pp'],value['fee_savings_pp'],value['contributions'][:3])
    factorials = {}
    for protocol in ('fixed','reselected'):
        for variant in ('won_orders','sma200'):
            paths = [RESULTS/(protocol+'_'+gate+'_'+variant)/'summary.json' for gate in ('half','full')]
            if all(path.is_file() for path in paths):
                effects = order_and_risk_effects(variant,protocol)
                factorials[protocol+'_'+variant] = effects
                print(protocol,variant,{k:v['mean_pp'] for k,v in effects.items()})
    output['factorial_comparisons'] = factorials
    if 'fixed_won_orders' in factorials:
        renamed = {'half_effect_with_overlay':'half_effect_with_won_sizing',
                   'overlay_effect_with_full_sale':'won_sizing_effect_with_full_sale',
                   'overlay_effect_with_half_sale':'won_sizing_effect_with_half_sale'}
        output['fixed_policy_factorial']={renamed.get(k,k):v for k,v in factorials['fixed_won_orders'].items()}
    out=RESULTS/'overlay_attribution.json'
    out.with_suffix('.tmp').write_text(json.dumps(output,indent=2,allow_nan=False))
    out.with_suffix('.tmp').replace(out)


if __name__=='__main__':
    main()
