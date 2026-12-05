# CSEG516 Term Project · Order Sizing for KOSPI Trading

서강대학교 2026학년도 2학기 강화학습개론

[최종 보고서 PDF](CSEG516_Report.pdf) · [제출용 PowerPoint](CSEG516_Report.pptx) · [실험 결과 HTML 다운로드](https://github.com/icloud21/CSEG516_RL_Project/raw/refs/heads/main/experiment_results.html) · [시드별 결과 CSV](reports/paired-seed-results.csv)

## Project Team

| 이름 | 학번 | 담당 |
|---|---|---|
| 이채운 | 20201628 | 1인 팀. 거래 환경 복원, 원화 주문 구현, 모델 학습과 평가 |

## Project Overview

**같은 매수 신호를 받았을 때, 같은 주식 수를 사는 것과 비슷한 금액을 투자하는 것 중 어느 쪽의 누적수익률이 높을까?** KOSPI 30종목에서 두 주문 방식으로 에이전트를 각각 학습했다. 각 방식에서는 직전 63거래일의 검증 샤프 비율이 가장 높은 모델로 다음 구간을 거래한다.

### Key Contributions

- **기준 실험 재현.** 논문 표 4의 평균 누적수익률 **+84.725%**를 저자의 공개 계좌 5개로 다시 계산했다. 같은 절차로 독립 재학습한 10회의 평균은 **+66.31%**였다. 당시 가중치·난수 상태와 한국 시장 거래 환경 원본을 확인할 수 없었던 점은 [보고서 4–7쪽](CSEG516_Report.pdf)에 정리했다.
- **주문 단위 비교.** 입력 181개, 학습량, 모델 선발, 위험 청산 규칙을 고정하고 같은 시드 5개로 주수 주문과 원화 주문을 비교했다.
- **체결 조건 검증.** 종가로 체결하는 환경에서 학습한 후보를 전일 종가 판단·다음 시가 체결 조건에서도 다시 선발해 평가했다. 같은 종목을 동일금액으로 매수 후 보유한 결과도 함께 계산했다.

![시장 데이터와 181개 상태, 두 주문 방식의 독립 학습, 63거래일 모델 선발 및 체결 조건별 평가](diagram.png)

## Project Structure

```text
CSEG516_Report.pdf / .pptx   최종 보고서와 제출본
experiment_results.html     브라우저에서 여는 재현 결과와 시드별 비교표
diagram.png                 거래 환경과 학습·평가 흐름도
train.py / evaluate.py      비교 모델 학습 / 저장 모델 거래 재생
requirements.txt            보고서 수치 검산과 그래프 생성에 필요한 패키지
Project/                    거래 환경, 알고리즘 학습, 체결 규칙
data/ / models/             시세·전처리 메타데이터 / 모델 다운로드 목록
scripts/                    데이터·모델 준비와 상세 실행 안내
evidence/                   일별 계좌와 지표 검산 코드
experiments/ / reports/     탐색 실험 / 시드별 결과표·수익률 그래프·보고서
```

## Model Weights

| 다운로드 | 내용 |
|---|---|
| [원 논문 기간](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/paired-early.zip) | 주수·원화 주문 × 5개 시드 × 18구간 × 3모델 = 540개 |
| [후속 기간](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/paired-late.zip) | 주수·원화 주문 × 5개 시드 × 21구간 × 3모델 = 630개 |
| [독립 재학습](https://github.com/icloud21/CSEG516_RL_Project/releases/download/report-v1-models/baseline-replications.zip) | 표 4의 절차로 이 프로젝트에서 재학습한 10회의 후보 모델 540개와 선발 기록 |

[탐색 실험 모델](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/exploration-v1-models) · [실험별 코드와 입력 자료](experiments/README.md)

## Setup

Linux 또는 WSL2 Ubuntu의 Bash에서 실행한다. 일별 계좌 검산과 그래프 생성에는 Python 3.10 이상을 사용한다.

```bash
git clone https://github.com/icloud21/CSEG516_RL_Project.git
cd CSEG516_RL_Project
python3 -m venv .venv-check
.venv-check/bin/python -m pip install -r requirements.txt
```

<details>
<summary>모델 학습·거래 재생용 환경 설치 (Linux x86-64)</summary>

설치 스크립트가 Python 3.7.11, TensorFlow 1.15.4 CPU, Stable Baselines 2.10.2를 준비한다. 이후 모델 실행 명령도 같은 셸에서 실행한다.

```bash
bash Project/paper_reproduction/runtime/install_author_stack.sh
RL_PY="${XDG_CACHE_HOME:-$HOME/.cache}/kospi-paper-sb2/author37/bin/python"
```

</details>

## Usage

**1. 보고서 수치 확인.** 저장소에 포함된 계좌 기록을 읽는다. 마지막 줄이 `All report checks passed.`이면 평균 수익률·표준편차·최대낙폭·신뢰구간이 보고서와 일치한다.

```bash
.venv-check/bin/python evidence/verify_report.py
```

<details>
<summary>2. 저장 모델로 거래 재현 · 3. 처음부터 학습</summary>

**2. 저장 모델로 거래 재현.** 위의 모델 실행 환경을 설치한다. 아래는 원 논문 기간의 종가 체결 예시다. 시세를 준비하고 저장 모델로 거래한 뒤 새 계좌를 공개 기록과 대조한다.

```bash
python3 scripts/prepare_data.py --period early
python3 scripts/download_models.py --group early
"$RL_PY" evaluate.py --stage close --workers 2
.venv-check/bin/python evidence/verify_replay.py --stage close
```

**3. 처음부터 학습.** 위와 같이 원 논문 기간의 시세를 준비한 뒤, 첫 구간에서 시드 하나로 주수 주문 모델 3개를 학습하는 예시다.

```bash
"$RL_PY" train.py --period early --arm share --seed 84217 --fold 1 --workers 1
```

</details>

[두 기간 전체 학습·재생 명령](scripts/README.md) · [데이터 출처 및 전처리](Project/SOURCES.md)

## Hyperparameters

| 모델 | 구간당 실제 학습 스텝 | 주요 설정 |
|---|---:|---|
| A2C | 30,000 | 5스텝 롤아웃, 학습률 0.0007 |
| PPO2 | 99,968 | 128스텝 롤아웃, 미니배치 8개, 4회 갱신, 엔트로피 계수 0.005 |
| DDPG | 10,000 | 배치 128, Actor 학습률 0.0001, Critic 학습률 0.001 |

공통 할인율은 0.99다. 2009년부터 각 검증 구간 직전까지 학습 자료를 누적했다. 초기 자본은 10억 원, 기본 거래비용은 매수·매도 각각 0.10%다. 모델은 현금과 종목별 수정종가·보유량·기술지표 4개를 관측하며, 일별 자산 증감 × 0.0001을 보상으로 받는다. [학습 코드](Project/post2020/half_risk/paper/paired_training/train.py)

## Evaluation Metrics

- **누적수익률**은 초기 자산 대비 최종 손익이다. 원화 주문과 주수 주문의 차이는 동일 시드끼리 구해 %p로 표시한다.
- **실행 간 표준편차**는 다섯 시드의 최종 수익률로 구한 표본 표준편차다. **평균 최대낙폭**은 각 계좌가 고점에서 가장 크게 하락한 비율을 구한 뒤 다섯 값을 평균한다.
- 종가 체결에서는 시드별 차이의 대응표본 t 신뢰구간을 구했다. 다음 시가 체결에서는 거래일을 20일씩 묶어 2만 번 재표집해 시장 시기에 따른 불확실성도 살폈다. [검산 방법과 개별 계좌](evidence/README.md)

## KRW-Based Order Sizing

기준 전략은 정수 신호의 절댓값만큼 주식을 주문한다. 원화 전략은 **신호의 절댓값 × 전일 30종목 평균 종가**를 목표 금액으로 정하고, 이를 해당 종목의 전일 종가로 나눠 소수점을 버린다. 같은 신호에서 고가주에 더 많은 자금이 들어가는 효과를 줄이기 위해 바꾼 규칙이다. 검증·거래 중 위험 지표가 기준에 도달하면 두 전략 모두 전량 매도를 지시한다. [주문량 계산 코드](Project/post2020/half_risk/paper/paper_comparison.py)

| 체결 기준과 기간 | 주수 주문 | 원화 주문 | 평균 차이 | 동일금액 매수 후 보유 |
|---|---:|---:|---:|---:|
| 당일 종가 · 2016.01.05–2020.08.14 | +58.41% | +104.36% | +45.95%p | — |
| 다음 시가 · 2016.01.04–2020.08.13 | +60.49% | +107.25% | +46.76%p | +67.61% |
| 다음 시가 · 2020.09.01–2025.12.30 | +10.72% | +38.41% | +27.70%p | +90.04% |

세 조건 모두 다섯 시드에서 원화 주문이 주수 주문을 앞섰다. 다음 시가 체결에서 전일 종가 상위 10개 종목이 차지한 매수대금 비중은 원 논문 기간에 73.62%에서 31.50%로, 후속 기간에 68.47%에서 30.42%로 줄었다. 종목과 매매 시점도 함께 달라져 이 비중 변화만의 수익 기여도는 분리하기 어렵다.

![두 기간의 다음 시가 체결 누적수익률과 동일금액 매수 후 보유](reports/figures/next-open-returns.png)

후속 기간에는 단순 보유가 두 학습 전략을 앞섰다. 다음 시가 체결에서 두 방식의 수익률 차이에 대한 95% 블록 신뢰구간은 두 기간 모두 0을 포함했다.

### 검증 범위와 남은 과제

| 항목 | 확인한 범위 | 추가로 확인할 부분 |
|---|---|---|
| 새 시장 기간에서의 성과 | 각 거래 구간은 시간순으로 평가했다. 후속 기간은 전략 개발 중 여러 후보를 비교할 때도 사용했다. | 주문 규칙·종목·비용을 고정한 뒤, 전략 선택에 쓰지 않은 기간에서 단순 보유와 다시 비교한다. |
| 시가 체결 | 종가 환경에서 학습한 후보를 다음 시가 체결 조건에서 재평가했다. 거래 가능일은 일봉으로 사후 판별했다. | 다음 시가 체결을 학습에도 적용한 전략과 같은 시드로 비교한다. 실제 체결을 평가하려면 개장 시점의 호가·유동성 자료가 필요하다. |
| 처음부터 재학습 | 저장 모델의 거래 재생은 두 기간에서 검증했다. 새 환경의 재학습은 대표 2개 구간, 모델 6개의 가중치가 일치했다. | 비교 실험의 후보 1,170개를 새 환경에서 모두 재학습해 일치하는지는 검증하지 않았다. |

## References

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

## Sources and Attribution

선행 연구에서 공개한 학습 함수와 한국 시장 데이터, 이번 프로젝트에서 구현한 거래 환경과 원화 주문 코드를 구분해 기록했다. 외부 데이터와 라이브러리의 이용 조건은 각 제공처에서 확인할 수 있다. [코드·데이터 출처](Project/SOURCES.md)
