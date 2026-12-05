# CSEG516 Term Project · Order Sizing for KOSPI Trading

서강대학교 2026학년도 2학기 강화학습개론

[보고서 PDF](CSEG516_Report.pdf) · [제출용 PPTX](CSEG516_Report.pptx) · [결과표 HTML 다운로드](https://github.com/icloud21/CSEG516_RL_Project/raw/refs/heads/main/experiment_results.html) · [시드별 결과 CSV](reports/paired-seed-results.csv)

## Project Overview

KOSPI 30종목에서 같은 강도의 매수 신호에 주식 수를 맞출 때와 투자 금액을 맞출 때의 누적수익률을 비교했다.

| 항목 | 조건·결과 |
|---|---|
| 논문 재현 | 저자 공개 계좌 5개 평균 +84.725%, 독립 재학습 10회 평균 +66.31%. [보고서 4–7쪽](CSEG516_Report.pdf) |
| 비교 조건 | 같은 시드 5개로 두 방식을 각각 학습. 입력 181개, 학습량, 위험 시 전량 매도 규칙은 공통 |
| 모델 선발 | A2C·PPO2·DDPG 중 직전 63거래일의 검증 샤프 비율 1위가 다음 구간을 거래 |

![두 주문 방식의 독립 학습, 모델 선발, 체결 조건별 평가](diagram.png)

## Project Structure

| 용도 | 위치 |
|---|---|
| 학습 · 거래 재생 | [train.py](train.py) · [evaluate.py](evaluate.py) |
| 거래 환경 · 데이터 · 모델 | [구현](Project/) · [시세·전처리 정보](data/) · [모델 목록](models/) |
| 실험 결과 · 검산 | [보고서·결과표](reports/) · [탐색 실험](experiments/README.md) · [일별 계좌](evidence/) |

## Model Weights

[원 논문 기간 · 540개](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/paired-early.zip) · [후속 기간 · 630개](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/paired-late.zip) · [독립 재학습 · 540개](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/baseline-replications.zip) · [탐색 실험 모델](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/exploration-v1-models)

## Setup

보고서 검산에는 Linux 또는 WSL2 Ubuntu와 Python 3.10 이상을 사용한다.

```bash
git clone https://github.com/icloud21/CSEG516_RL_Project.git
cd CSEG516_RL_Project
python3 -m venv .venv-check
.venv-check/bin/python -m pip install -r requirements.txt
```

## Usage

```bash
.venv-check/bin/python evidence/verify_report.py
```

마지막 줄의 `All report checks passed.`로 검산 결과를 확인한다. [학습 환경 설치](scripts/README.md#학습-환경-설치) · [저장 모델로 거래 재현](scripts/README.md#저장-모델로-거래-재현) · [처음부터 학습](scripts/README.md#처음부터-학습)

## Hyperparameters

| 모델 | 구간당 학습 스텝 | 주요 설정 |
|---|---:|---|
| A2C | 30,000 | 롤아웃 5스텝, 학습률 0.0007 |
| PPO2 | 99,968 | 롤아웃 128스텝, 미니배치 8개, 4회 갱신, 엔트로피 계수 0.005 |
| DDPG | 10,000 | 배치 128, Actor/Critic 학습률 0.0001/0.001 |

초기 자본 10억 원 · 편도 거래비용 0.10% · 할인율 0.99 · 보상 = 일별 자산 증감 × 0.0001. [학습 코드](Project/post2020/half_risk/paper/paired_training/train.py)

## Evaluation Metrics

| 지표 | 계산 기준 |
|---|---|
| 누적수익률 · 전략 간 차이 | 초기 자산 대비 최종 손익(%), 같은 시드에서 원화 주문 − 주수 주문(%p) |
| 표준편차 · 최대낙폭 | 시드 5개 수익률의 표본 표준편차, 계좌별 최대낙폭의 평균 |
| 95% 신뢰구간 | 종가 체결은 대응표본 t 구간, 다음 시가 체결은 20거래일 블록 재표집 2만 회 |

[지표 계산과 검산 자료](evidence/README.md)

## KRW-Based Order Sizing

| 방식 | 주문 주수 |
|---|---|
| 주수 주문 | 정수 신호의 절댓값 |
| 원화 주문 | 내림(신호의 절댓값 × 전일 30종목 평균 종가 ÷ 해당 종목 전일 종가) |

[주문량 계산 코드](Project/post2020/half_risk/paper/paper_comparison.py)

| 체결 기준과 기간 | 주수 주문 | 원화 주문 | 평균 차이 | 동일금액 매수 후 보유 |
|---|---:|---:|---:|---:|
| 당일 종가 · 2016.01.05–2020.08.14 | +58.41% | +104.36% | +45.95%p | — |
| 다음 시가 · 2016.01.04–2020.08.13 | +60.49% | +107.25% | +46.76%p | +67.61% |
| 다음 시가 · 2020.09.01–2025.12.30 | +10.72% | +38.41% | +27.70%p | +90.04% |

- 세 조건 모두 시드 5쌍에서 원화 주문이 주수 주문을 앞섰다. 후속 기간에는 단순 보유 수익률이 가장 높았다.
- 다음 시가 체결의 95% 블록 신뢰구간은 두 기간 모두 0을 포함했다. 후속 기간도 전략 개발에 사용해, 새 기간에서의 검증이 남아 있다.

<details>
<summary>체결·재학습 검증 범위</summary>

- 종가 환경에서 학습한 후보를 전일 종가 판단·다음 시가 체결로 재평가했다. 거래 가능일은 일봉으로 사후 판별했다.
- 저장 모델은 두 기간 모두 거래를 재생했다. 새 환경에서 처음부터 재학습해 가중치를 대조한 범위는 후보 1,170개 중 대표 2개 구간의 모델 6개다.

</details>

![주수 주문·원화 주문·단순 보유의 기간별 누적수익률](reports/figures/next-open-returns.png)

## References

- 기준 실험 · Minseok Kong & Jungmin So (2023). [Empirical Analysis of Automated Stock Trading Using Deep Reinforcement Learning](https://doi.org/10.3390/app13010633) · [저자 코드·데이터](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)
- 앙상블 전략 · Hongyang Yang, Xiao-Yang Liu, Shan Zhong & Anwar Walid (2020). [Deep Reinforcement Learning for Automated Stock Trading: An Ensemble Strategy](https://doi.org/10.1145/3383455.3422540)
- 블록 재표집 · Dimitris N. Politis & Joseph P. Romano (1992). [A Circular Block-Resampling Procedure for Stationary Data (1991년 기술보고서)](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data)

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

[코드·데이터 출처 및 이용 조건](Project/SOURCES.md)
