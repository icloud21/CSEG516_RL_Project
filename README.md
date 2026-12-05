# 한국 주식 강화학습 매매에서 주문 단위가 수익률에 미치는 영향

강화학습개론 프로젝트 · 이채운

강화학습 모델이 두 종목에 같은 매수 신호를 냈을 때, 몇 주씩 사는 게 좋을까? 1만 원짜리 주식과 10만 원짜리 주식을 10주씩 사면 한 종목에는 10만 원, 다른 종목에는 100만 원이 들어간다. 이 프로젝트에서는 Kong과 So의 KOSPI 30종목 매매 실험을 재현하고, 같은 강도의 신호에 비슷한 금액을 배정하면 수익률이 어떻게 달라지는지 비교했다.

[보고서 PDF](reports/kospi-rl-order-sizing.pdf) · [제출용 PowerPoint](reports/kospi-rl-order-sizing.pptx) · [학습 모델 다운로드](https://github.com/icloud21/kospi-rl-order-sizing/releases/tag/report-v1-models) · [실험별 코드](experiments/README.md)

## 실험 결과

두 주문 방식에 같은 난수 시드 5개를 사용했다. 표의 수익률은 각 계좌의 누적수익률을 평균한 값이고, 차이는 같은 시드끼리 짝지어 원화 주문에서 주수 주문을 뺀 값이다. 세 조건 모두 5쌍에서 원화 주문의 수익률이 높았다.

| 평가 기간 | 체결 기준 | 주수 주문 | 원화 주문 | 평균 차이 |
|---|---|---:|---:|---:|
| 2016.01.05–2020.08.14 · 저자 공개 계좌 기준 | 당일 종가 | +58.41% | +104.36% | +45.95%p |
| 2016.01.04–2020.08.13 · 논문 표기 기간 | 다음 거래일 시가 | +60.49% | +107.25% | +46.76%p |
| 2020.09.01–2025.12.30 · 후속 기간 | 다음 거래일 시가 | +10.72% | +38.41% | +27.70%p |

![두 평가 기간의 다음 거래일 시가 체결 누적수익률. 주수 주문, 원화 주문, 동일금액 매수 후 보유를 비교한다.](reports/figures/next-open-returns.png)

각 기간의 초기 자산은 10억 원이고 거래 비용은 편도 0.10%다. 주수·원화 주문의 선은 5개 시드의 누적수익률을 거래일마다 산술평균한 값이다. 매수 후 보유의 선은 첫 매수일에 30종목에 같은 금액을 배정한 계좌 하나의 수익률이다. [그림 생성 코드](scripts/plot_next_open_returns.py)

후속 기간에 원화 주문은 주수 주문보다 평균 27.70%p 높았지만, 같은 종목을 매수 후 보유한 계좌(+90.04%)에는 미치지 못했다. 두 기간 모두 시드 5개가 같은 거래일과 가격을 공유한다. 거래일을 20일씩 묶어 재표집한 두 전략 간 수익률 차이의 95% 구간은 각각 −21.10~+150.98%p, −9.82~+73.09%p로 모두 0을 포함했다. [기간별 수익률·최대낙폭·신뢰구간 계산](evidence/README.md)

## 원 논문의 재현과 주문 방식 비교

Kong과 So는 A2C, PPO, DDPG를 각각 학습하고, 직전 63거래일의 검증 샤프 비율이 가장 높은 모델 하나로 다음 구간을 거래했다. 한국 시장에 맞게 주문 수량을 정수로 바꾸고 주문 상한과 최소 매수 신호를 조정했을 때, 논문의 평균 누적수익률은 +33.852%(표 2)에서 +84.725%(표 4)로 높아졌다. 이번 실험은 표 4의 설정을 기준으로 삼았다. [Kong·So (2023), §4.4·§6 및 표 2·4](https://doi.org/10.3390/app13010633) · [저자 코드와 자료의 고정 버전](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)

### 재현 결과

저자가 공개한 계좌 5개의 일별 기록으로 논문의 +84.725%를 확인했다. 공개 자료에는 당시의 모델 가중치, 초기 난수 상태와 한국 시장 거래 환경 구현 전체가 없어 논문과 공개 학습 함수에 맞춰 환경을 구성했다. 이 환경에서 표 4의 절차로 10회 새로 학습한 평균은 +66.31%였다. 위 표의 +58.41%는 주문 방식 비교를 위해 별도로 시드 5개를 고정해 얻은 값이다.

### 변경한 조건

주수 주문은 주문 신호의 크기를 주식 수로 사용한다. 원화 주문은 그 수에 전일 30종목의 평균 종가를 곱해 목표 금액을 정한 뒤, 해당 종목의 전일 종가로 나눠 정수 주식 수를 구한다. 두 방식 모두 학습·검증·거래에서 각자의 주문 단위를 일관되게 썼다. 현금, 종목별 주가·보유 수량·기술지표로 구성한 181개 입력, 검증 샤프 비율에 따른 선발, 위험 신호 발생 시 전량 청산은 공통이다. 다음 시가 체결 실험에서는 전일 종가까지의 정보로 판단하고 다음 거래일 시가에 체결한 것으로 계산했다. 해당일의 시가와 하루 총거래량이 모두 양수인 종목만 사후에 거래 가능한 것으로 분류했다. 이 기준만으로는 실제 개장 시점의 체결 여부를 확인할 수 없다.

### 주문 배분의 변화

다음 시가에 체결한 매수대금 중 전일 주가가 높은 10종목의 비중은 논문 기간에 73.62%에서 31.50%로, 후속 기간에 68.47%에서 30.42%로 낮아졌다. 원화 주문으로 고가주에 쏠리던 매수대금이 줄었다. 수익률과 위험은 고정된 30종목과 수정주가로 평가했고, 현금 배당·호가 스프레드·시장 충격은 별도로 반영하지 않았다. [매수대금 집계](evidence/data/purchase_krw_by_price_group.csv) · [구현 및 데이터 출처](Project/SOURCES.md)

## 1. 일별 계좌로 보고서 수치 확인

다음 명령은 Linux 또는 WSL2 Ubuntu의 Bash에서 실행한다. Python 3.10 이상과 NumPy만으로 저장된 일별 계좌에서 평균 누적수익률, 실행 간 표준편차, 최대낙폭과 신뢰구간을 계산할 수 있다. 검산에 사용한 버전은 Python 3.12.3과 NumPy 2.5.5다.

```bash
git clone https://github.com/icloud21/kospi-rl-order-sizing.git
cd kospi-rl-order-sizing
python3 -m venv .venv-check
.venv-check/bin/python -m pip install numpy
.venv-check/bin/python evidence/verify_report.py
```

저자 저장소의 계좌 CSV 90개도 확인하려면 아래 옵션을 쓴다. 파일별 Git 해시와 구간별 시작·종료 자산을 대조한다. [검산 자료와 지표 정의](evidence/README.md)

```bash
.venv-check/bin/python evidence/verify_report.py --check-author-files
```

위 그래프는 같은 일별 계좌 자료로 그린다. `.venv-check/bin/python -m pip install matplotlib`를 실행한 뒤 `.venv-check/bin/python scripts/plot_next_open_returns.py`를 실행하면 된다.

## 2. 저장된 모델로 거래 재현

아래 명령은 저장된 가중치로 구간별 모델을 다시 선발하고 매일의 주문과 잔액을 계산한다. 먼저 1절에서 저장소를 복제하고 검산용 가상환경을 만든다. 학습과 거래 재현에는 Linux x86-64(WSL2 Ubuntu 포함), Git, Bash, curl, Python 3가 필요하다. 설치 스크립트가 사용자 캐시에 Python 3.7.11, TensorFlow 1.15.4 CPU, Stable Baselines 2.10.2를 별도로 설치한다. [설치 스크립트](Project/paper_reproduction/runtime/install_author_stack.sh) · [고정 패키지 목록](Project/paper_reproduction/runtime/core-requirements.txt)

```bash
bash Project/paper_reproduction/runtime/install_author_stack.sh
RL_PY="${XDG_CACHE_HOME:-$HOME/.cache}/kospi-paper-sb2/author37/bin/python"
python3 scripts/download_models.py
python3 scripts/prepare_data.py --period all
"$RL_PY" scripts/replay_report.py --stage all --workers 4
.venv-check/bin/python evidence/verify_replay.py
```

마지막 명령은 새로 생성한 일별 잔액을 저장소의 기록과 대조한다. 원 논문 기간의 종가 체결만 확인하려면 환경 설치 후 아래 범위를 선택한다.

```bash
python3 scripts/download_models.py --group early
python3 scripts/prepare_data.py --period early
"$RL_PY" scripts/replay_report.py --stage close --workers 4
.venv-check/bin/python evidence/verify_replay.py --stage close
```

### 데이터

원 논문 기간에는 저자 저장소에 공개된 전처리 자료를 사용했다. 후속 기간에는 네이버의 수정주가와 거래량을 이어 붙이고 같은 정의로 기술지표를 계산했다. 데이터 준비 스크립트는 완성된 파일과 셀트리온의 거래 가능일 자료를 SHA-256으로 대조한다. 제공처의 과거 데이터가 달라지면 어느 파일이 달라졌는지 확인할 수 있다. [후속 데이터 출처 및 전처리](data/post2020/metadata.json) · [데이터 준비 코드](scripts/prepare_data.py)

### 모델

아래 세 묶음은 모두 이번 프로젝트에서 학습했다. 선발에서 탈락한 후보도 포함되어 있어 세 모델의 검증 점수를 다시 비교할 수 있다. 다운로드 스크립트는 압축을 풀고 SHA-256을 확인한다. [모델별 파일 및 체크섬](models/manifest.json)

| 모델 묶음 | 구성 | 다운로드 |
|---|---|---|
| 원 논문 기간 | 5개 시드 × 2가지 주문 방식 × 18구간 × 3모델 = 540개 | [paired-early.zip](https://github.com/icloud21/kospi-rl-order-sizing/releases/download/report-v1-models/paired-early.zip) |
| 후속 기간 | 5개 시드 × 2가지 주문 방식 × 21구간 × 3모델 = 630개 | [paired-late.zip](https://github.com/icloud21/kospi-rl-order-sizing/releases/download/report-v1-models/paired-late.zip) |
| 독립 재학습 | 10회 × 18구간 × 3모델 = 540개 및 구간별 선발 기록 | [baseline-replications.zip](https://github.com/icloud21/kospi-rl-order-sizing/releases/download/report-v1-models/baseline-replications.zip) |

독립 재학습 10회의 평균 +66.31%는 다음 명령으로 확인한다. 이 명령은 당시 검증 계좌로 모델을 선발한 뒤, `path.npz`에 저장된 주문을 다시 체결해 일별 잔액을 대조한다.

```bash
"$RL_PY" scripts/replay_baseline_actions.py
```

## 3. 모델을 처음부터 학습

2절에서 실행 환경과 데이터를 준비하면 저장된 모델을 내려받지 않고도 학습할 수 있다. 아래 두 명령 중 하나를 선택한다. 첫째는 원 논문 기간의 첫 구간에서 단일 시드로 주수 주문 모델 3개를 학습한다. 둘째는 두 기간의 다섯 시드와 두 주문 방식에 대해 전체 모델 1,170개를 학습한다. 출력 디렉터리는 `training-output/`이다.

```bash
"$RL_PY" scripts/train_report.py --period early --arm share --seed 84217 --fold 1 --workers 1
"$RL_PY" scripts/train_report.py --period all --workers 2
```

전체 학습 후에는 아래와 같이 새 가중치로 거래를 재현한다. 종가 체결, 다음 시가 체결, 비용 변경 결과는 `Project/post2020/paired_order_training/` 아래의 `results/notebook_calendar.json`, `next_open/results/summary.json`, `cost_sensitivity/replayed_30bp.json`에 각각 저장된다. 공개 모델로 재현한 결과도 보관하려면 별도 클론에서 실행한다.

```bash
KOSPI_EARLY_BANK="$PWD/training-output/early" KOSPI_LATE_BANK="$PWD/training-output/late" \
  "$RL_PY" scripts/replay_report.py --stage all --workers 4
```

표 4의 절차로 독립 재학습 10회를 새로 수행하는 명령은 다음과 같다. 각 명령은 계좌 5개를 만든다. 저자 학습 함수가 정책 초기화 시드를 지정하지 않으므로 독립 재학습의 수익률은 실행마다 달라질 수 있다.

```bash
"$RL_PY" Project/paper_reproduction/recheck/run_author_driver.py --feature baseline --output training-output/author-set-1
"$RL_PY" Project/paper_reproduction/recheck/run_author_driver.py --feature baseline --output training-output/author-set-2
```

## 재현성 확인 기록

새 WSL Ubuntu 작업 폴더에서 공개 저장소를 복제하고, 학습 패키지와 시세 데이터를 다시 받아 다음 항목을 확인했다.

| 대상 | 확인한 결과 |
|---|---|
| 원 논문 표 4 | 저자 계좌 CSV 90개의 Git 해시와 5개 계좌의 종료 자산이 일치했다. 평균 누적수익률은 +84.725%였다. |
| 독립 재학습 10회 | 180구간의 저장된 주문을 다시 체결했다. 10개 계좌의 일별 잔액이 보관 기록과 일치했다. |
| 두 주문 방식 | 공개 가중치로 다시 모델을 선발하고 주문을 생성했다. 종가 체결 10개 계좌, 다음 시가 체결 20개 계좌, 편도 비용을 0.30%로 높인 20개 계좌에서 일별 잔액이 일치했다. |
| 처음부터 학습 | 시드 84217로 원 논문 기간의 주수 주문과 후속 기간의 원화 주문 첫 구간을 각각 학습했다. 구간별로 A2C 30,000스텝, PPO 99,968스텝, DDPG 10,000스텝을 수행했고, 총 6개 모델의 파라미터 이름과 값이 바이트 단위로 일치했다. |
| 탐색 실험 | 11개 실험군의 모델 2,765개와 선발·검증 기록을 복원했다. 지표 4종의 후보 모델 1,080개에서 입력 차원과 선발 기록을 확인했고, 대표 모델 8개에서 같은 입력으로 같은 주문을 얻었다. |

[일별 잔액 대조 코드](evidence/verify_replay.py) · [독립 재학습의 주문 재생 코드](scripts/replay_baseline_actions.py)

## 탐색 실험과 제출 자료

시가 갭·거래량·52주 고점 지표, 세 모델의 주문 중앙값, 종목당 매수 한도, 최근 5년 학습 등의 실험은 조건별로 정리했다. 실험 코드와 필요한 입력은 아래 안내에서, 탐색용 가중치는 별도 릴리스에서 확인할 수 있다. [탐색 실험 안내](experiments/README.md) · [탐색 모델 목록](experiments/model-manifest.json) · [탐색 모델 다운로드](https://github.com/icloud21/kospi-rl-order-sizing/releases/tag/exploration-v1-models)

이 프로젝트는 1인 팀으로 진행했다. 사이버캠퍼스 제출 파일은 최종 보고서 PowerPoint 1부다. 저장소에는 같은 내용의 PDF와 실험 코드, 실행 스크립트, 일별 평가 자료를 함께 공개했다. [제출용 PowerPoint](reports/kospi-rl-order-sizing.pptx) · [환경·학습 코드](Project/) · [실행 스크립트](scripts/) · [일별 계좌 자료](evidence/)
