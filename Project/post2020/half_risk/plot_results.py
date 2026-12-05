"""Draw the five-account averages with the exact same risk episodes shaded."""
import csv
from datetime import datetime
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


def main():
    root = Path(__file__).resolve().parent / 'results'
    with (root/'average_daily.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    day = [datetime.strptime(r['date'], '%Y%m%d') for r in rows]
    risk = np.array([int(r['risk_episode']) for r in rows])
    for family in ('Noto Sans CJK KR', 'Malgun Gothic', 'NanumGothic'):
        if any(item.name == family for item in font_manager.fontManager.ttflist):
            plt.rcParams['font.family'] = family
            break
    plt.rcParams['axes.unicode_minus'] = False
    fig, (ax, paired) = plt.subplots(1,2,figsize=(11,4.4),gridspec_kw={'width_ratios':[2.55,1]})
    for name, label, color, style in [('full','전량 청산','#325785','-'),('fixed_half','50% 매도 · 기존 승자','#828282','--'),
                                       ('reselected_half','50% 매도 · 샤프 재선발','#b24b20','-')]:
        y = (np.array([float(r[name+'_mean_account_krw']) for r in rows])/1e9-1)*100
        ax.plot(day,y,label='{} ({:+.1f}%)'.format(label,y[-1]),color=color,linestyle=style,linewidth=1.25 if style=='--' else 1.65)
    for i in sorted(set(risk)-{0}):
        ids = np.flatnonzero(risk==i)
        ax.axvspan(day[ids[0]],day[min(ids[-1]+1,len(day)-1)],color='#b59a50',alpha=.13,lw=0,
                   label='위험 신호 기간' if i==1 else None)
    ax.set_title('5개 계좌의 평균 누적수익률',loc='left')
    ax.set_ylabel('누적수익률')
    ax.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    ax.grid(axis='y',alpha=.18)
    ax.axhline(0,lw=.55,color='#666666')
    for side in ('right','top'):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False,fontsize=8,ncol=2)
    with (root/'attribution.json').open(encoding='utf-8') as file:
        metrics = json.load(file)['arms']
    full = metrics['full']['returns_pct']
    half = metrics['reselected_half']['returns_pct']
    for i,(old,new) in enumerate(zip(full,half)):
        paired.plot([0,1],[old,new],color='#aababf',lw=1.2,zorder=1)
        paired.scatter([0,1],[old,new],color=['#325785','#b24b20'],s=18,zorder=2)
        paired.annotate(str(i+1),(0,old),xytext=(-7,0),textcoords='offset points',ha='right',va='center',fontsize=8)
    paired.set_title('같은 시드의 최종 수익률',loc='left')
    paired.set_xticks([0,1])
    paired.set_xticklabels(['전량 청산','50% 매도\n샤프 재선발'])
    paired.set_xlim(-.25,1.2)
    paired.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
    paired.grid(axis='y',alpha=.18)
    paired.axhline(0,lw=.55,color='#666666')
    for side in ('right','top'):
        paired.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(root/'comparison.png',dpi=145,bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    main()
