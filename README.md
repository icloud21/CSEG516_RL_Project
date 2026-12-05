# Order Sizing for KOSPI Trading

서강대학교 2026학년도 2학기 강화학습개론(CSEG516) · 이채운

KOSPI 30종목에서 주문 단위가 강화학습 매매의 누적수익률에 미치는 영향을 실험했다. 같은 강도의 매수 신호가 나오면 한 전략은 같은 주식 수를, 다른 전략은 비슷한 원화 금액을 주문한다. 두 전략 모두 A2C·PPO·DDPG를 학습하고, 63거래일마다 검증 샤프 비율이 가장 높은 모델로 다음 구간을 거래했다.

## 프로젝트 자료

| 자료 | 파일 및 링크 |
|---|---|
| 최종 보고서 | [PDF로 읽기](reports/kospi-rl-order-sizing.pdf) · [제출용 PowerPoint](reports/kospi-rl-order-sizing.pptx) |
| 실험 결과 | [시드별 수익률·최대낙폭 CSV](reports/paired-seed-results.csv) · [일별 계좌 기록](evidence/data/) · [예비 지표 실험 결과](experiments/feature-comparison.csv) |
| 학습된 모델 | [보고서 실험 모델](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/report-v1-models) · [탐색 실험 모델](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/exploration-v1-models) |
| 코드 및 데이터 | [거래 환경·학습 코드](Project/) · [실험별 코드 안내](experiments/README.md) · [데이터 출처와 전처리](Project/SOURCES.md) |

## 주요 결과

전일 종가까지의 정보로 주문을 정하고 다음 거래일 시가에 체결한 모의실험이다. 강화학습 전략의 수익률은 시드 5개의 평균이다.

| 평가 기간 | 주수 주문 | 원화 주문 | 30종목 동일금액 매수 후 보유 |
|---|---:|---:|---:|
| 2016.01.04–2020.08.13 | +60.49% | **+107.25%** | +67.61% |
| 2020.09.01–2025.12.30 | +10.72% | +38.41% | **+90.04%** |

두 기간 모두 다섯 시드에서 원화 주문이 주수 주문보다 높은 수익률을 기록했다. 다만 거래일을 20일씩 묶어 재표집한 수익률 차이의 95% 신뢰구간은 두 기간 모두 0을 포함했다. 논문 재현 결과는 보고서 4–7쪽, 주문 방식 비교와 한계는 8–14쪽에 정리했다.

![주수 주문, 원화 주문, 동일금액 매수 후 보유의 기간별 누적수익률](reports/figures/next-open-returns.png)

## 실행 방법

Linux 또는 WSL2에서 Python 3.10 이상으로 공개된 일별 계좌와 보고서 수치를 대조할 수 있다.

```bash
git clone https://github.com/icloud21/CSEG516_RL_Project.git
cd CSEG516_RL_Project
python3 -m venv .venv-check
.venv-check/bin/python -m pip install numpy
.venv-check/bin/python evidence/verify_report.py
```

[저장 모델로 거래 재현하기 · 처음부터 학습하기](scripts/README.md) · [시드별 결과표와 지표 계산 방법](evidence/README.md)

## 참고문헌

- **기준 실험** — Minseok Kong & Jungmin So (2023). 한국 시장 실험의 표 4와 저자가 공개한 계좌를 재현 기준으로 삼았다. [Empirical Analysis of Automated Stock Trading Using Deep Reinforcement Learning](https://doi.org/10.3390/app13010633) · [저자 코드와 데이터](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)
- **앙상블 매매 전략** — Hongyang Yang, Xiao-Yang Liu, Shan Zhong & Anwar Walid (2020). 세 모델 중 검증 성과에 따라 다음 구간을 거래할 모델을 고르는 선행 연구다. [Deep Reinforcement Learning for Automated Stock Trading: An Ensemble Strategy](https://doi.org/10.1145/3383455.3422540)
- **수익률 차이의 신뢰구간** — Dimitris N. Politis & Joseph P. Romano (1992). 연속된 거래일을 함께 뽑는 원형 블록 재표집 방법을 참고했다. [A Circular Block-Resampling Procedure for Stationary Data (1991년 기술보고서)](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data)

<details>
<summary>탐색 실험에서 참고한 논문 7편</summary>

| 실험에 사용한 조건 | 참고문헌 |
|---|---|
| 전일 수익률 순위 | Ülkü & Onishchenko (2023). [Institutional Overcrowding Everyday](https://doi.org/10.1080/15427560.2021.1892678) |
| 당일 시가 갭 | Seok, Cho, Park & Ryu (2019). [Do Overnight Returns Truly Measure Firm-Specific Investor Sentiment in the KOSPI Market?](https://doi.org/10.3390/su11133718) |
| 전일 거래량 신호 | Chae & Kang (2019). [Low-volume return premium in the Korean stock market](https://doi.org/10.1016/j.pacfin.2019.101204) |
| 52주 고가 근접도 | George & Hwang (2004). [The 52-Week High and Momentum Investing](https://doi.org/10.1111/j.1540-6261.2004.00695.x) · 정대성·류호영 (2021). [52주 고가와 주가 모멘텀 투자전략](https://www.kci.go.kr/kciportal/landing/article.kci?arti_id=ART002750008) |
| 입력 단위 조정 | Andrychowicz 외 (2020). [What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study](https://arxiv.org/abs/2006.05990) |
| 200일 이동평균 매수 조건 | Brock, Lakonishok & LeBaron (1992). [Simple Technical Trading Rules and the Stochastic Properties of Stock Returns](https://doi.org/10.1111/j.1540-6261.1992.tb04681.x) |

</details>
