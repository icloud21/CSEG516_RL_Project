# 한국 주식 강화학습 매매에서 주문 단위가 수익률에 미치는 영향

강화학습개론 프로젝트 · 이채운

같은 신호로 10주씩 사도 1만 원 주식에는 10만 원, 10만 원 주식에는 100만 원을 투자하게 된다. 이 연구는 Kong과 So의 KOSPI 30종목 앙상블을 재현하고, 종목당 주문을 **주식 수**에서 **전일 가격을 기준으로 환산한 원화 금액**으로 바꿔 검증했다.

[보고서 읽기 (PDF)](reports/kospi-rl-order-sizing.pdf) · [편집 가능한 PowerPoint](reports/kospi-rl-order-sizing.pptx) · [학습 모델 다운로드](https://github.com/icloud21/kospi-rl-order-sizing/releases/tag/report-v1-models)

시가 갭·거래량·52주 고점 지표, 주문 중앙값, 매수 한도, 최근 5년 학습 등 주제 선정 과정에서 수행한 실험도 공개했다. 탐색 실험용 가중치 2,765개는 별도 릴리스에서 필요한 조건만 골라 받을 수 있다. [탐색 실험 코드와 실행 예시](experiments/README.md) · [탐색 실험 모델 다운로드](https://github.com/icloud21/kospi-rl-order-sizing/releases/tag/exploration-v1-models)

## 보고서와 공개 파일

| 용도 | 파일 또는 위치 |
|---|---|
| 사이버캠퍼스 제출 | [최종 보고서 PowerPoint](reports/kospi-rl-order-sizing.pptx). 1인 팀의 제출본은 이 파일 1부다. |
| GitHub에서 보고서 열람 | [같은 내용의 PDF](reports/kospi-rl-order-sizing.pdf) |
| 환경·학습·검증 구현 | [실험 코드](Project/)와 [실행 스크립트](scripts/) |
| 보고서 수치 재계산 | [일별 계좌와 검산 코드](evidence/) |
| 데이터 준비·모델 다운로드 | [후속 기간 데이터 설명](data/post2020/metadata.json), [보고서용 모델 목록](models/manifest.json), [탐색 실험용 모델 목록](experiments/model-manifest.json). 모델 ZIP은 GitHub Releases에서 받는다. |

## 무엇을 재현하는가

원 논문은 A2C, PPO, DDPG를 각각 학습하고 직전 63거래일의 검증 샤프 비율이 가장 높았던 하나의 정책으로 다음 구간을 거래했다. 한국 시장에서 주문을 정수화하고 주문 상한과 매수 문턱을 조정했을 때 앙상블 평균 누적수익률이 표 2의 **+33.852%**에서 표 4의 **+84.725%**로 바뀌었다. 이번 프로젝트는 **표 4의 3모델 앙상블**을 기준으로, 같은 주문 강도에 비슷한 금액이 배정되도록 수량 환산식을 바꿨다. [논문 §4.4, §6 및 표 2·4](https://doi.org/10.3390/app13010633) · [저자 공개 코드와 자료의 고정 버전](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)

| 대조 대상 | 주수 주문 | 원화 주문 | 차이 |
|---|---:|---:|---:|
| 저자 계좌와 같은 날짜, 종가 체결 (2016.01.05–2020.08.14) | +58.41% | +104.36% | +45.95%p |
| 원 논문 표기 기간, 전일 판단 후 다음 시가 체결 (2016.01.04–2020.08.13) | +60.49% | +107.25% | +46.76%p |
| 후속 기간, 다음 시가 체결 (2020.09.01–2025.12.30) | +10.72% | +38.41% | +27.70%p |

각 행은 같은 시드 5개의 평균 누적수익률이다. 각 행의 개선폭은 자체 기준 전략과 짝지어 계산했다. 저자 공개 계좌 5개로 재계산한 **+84.725%**와 저자 학습 절차를 독립적으로 다시 수행한 10회의 **+66.31%**는 별도의 재현 결과다. 실제 계좌가 끝나는 8월 14일과 표기 종료일인 8월 13일을 구분했다. 후속 기간의 동일금액 매수 후 보유는 +90.04%였다.

## 1. 보고서 수치를 빠르게 검산하기

아래 명령은 Bash 기준이다. 새 가상환경에서 NumPy를 설치하고, 동봉된 일별 계좌 기록으로 누적수익률, 표준편차, 최대낙폭과 신뢰구간을 다시 계산한다. TensorFlow와 모델 다운로드 없이 실행할 수 있다. 독립 검산에 사용한 버전은 Python 3.12.3과 NumPy 2.5.5다.

```bash
git clone https://github.com/icloud21/kospi-rl-order-sizing.git
cd kospi-rl-order-sizing
python3 -m venv .venv-check
.venv-check/bin/python -m pip install numpy
.venv-check/bin/python evidence/verify_report.py
```

저자가 공개한 원본 CSV 90개까지 서버에서 받아 파일별 Git 해시와 대조하려면 다음 명령을 실행한다. [검산 자료와 계산 정의](evidence/README.md)

```bash
.venv-check/bin/python evidence/verify_report.py --check-author-files
```

## 2. 저장된 모델로 주문부터 다시 생성하기

Linux x86-64 또는 Windows의 WSL2 Ubuntu에서 위와 같은 저장소 루트로 이동한다. Git, Bash, curl, Python 3가 필요하다. 아래 설치 스크립트는 전용 사용자 캐시에 Python 3.7.11, TensorFlow 1.15.4 CPU, Stable Baselines 2.10.2와 수치 연산 패키지를 설치한다. 빠른 검산에는 Python 3.10 이상을 쓴다. [런타임 설치 코드](Project/paper_reproduction/runtime/install_author_stack.sh) · [고정 패키지 목록](Project/paper_reproduction/runtime/core-requirements.txt)

```bash
bash Project/paper_reproduction/runtime/install_author_stack.sh
RL_PY="${XDG_CACHE_HOME:-$HOME/.cache}/kospi-paper-sb2/author37/bin/python"
python3 scripts/download_models.py
python3 scripts/prepare_data.py --period all
"$RL_PY" scripts/replay_report.py --stage all --workers 4
.venv-check/bin/python evidence/verify_replay.py
```

기본 모델 파일은 자동으로 압축을 풀고 SHA-256을 확인한다. 원 시장의 종가 비교만 실행하려면 `python3 scripts/download_models.py --group early`, `python3 scripts/prepare_data.py --period early`, `"$RL_PY" scripts/replay_report.py --stage close --workers 4` 순서로 실행한다.

| 모델 묶음 | 구성 | 다운로드 |
|---|---|---|
| 원 논문 기간 | 5시드 × 2가지 주문 방식 × 18구간 × 3후보 = 540개 | [paired-early.zip](https://github.com/icloud21/kospi-rl-order-sizing/releases/download/report-v1-models/paired-early.zip) |
| 후속 기간 | 5시드 × 2가지 주문 방식 × 21구간 × 3후보 = 630개 | [paired-late.zip](https://github.com/icloud21/kospi-rl-order-sizing/releases/download/report-v1-models/paired-late.zip) |
| 독립 재학습 기준선 | 10회 × 18구간 × 3후보 = 540개 및 구간별 선발 기록 | [baseline-replications.zip](https://github.com/icloud21/kospi-rl-order-sizing/releases/download/report-v1-models/baseline-replications.zip) |

모두 **이 프로젝트가 학습한 모델**이다. 저자가 표 4 작성에 사용한 다섯 모델의 가중치와 원래 난수 상태는 공개 자료에서 찾지 못했다. 공개한 후보에는 선택되지 않은 모델도 포함되어 있어 검증 구간부터 선발을 다시 할 수 있다. 다운로드 정보와 체크섬은 [모델 목록](models/manifest.json)에 있다.

독립 재학습 기준선의 +66.31%도 실제 체결 규칙으로 확인할 수 있다. 다음 명령은 당시 저장한 검증 계좌로 각 구간의 모델을 다시 선발하고, 당시 주문을 가격 패널에 다시 체결해 10개 계좌의 일별 잔액을 대조한다. 확률적 정책이 당시에 낸 주문은 `path.npz`에 들어 있다.

```bash
"$RL_PY" scripts/replay_baseline_actions.py
```

원 논문 기간의 가격은 저자 저장소의 고정 커밋에서 받는다. 후속 기간은 네이버의 수정주가와 거래량에 당시 계산한 기술지표를 결합한다. 준비 스크립트가 두 기간의 완성된 데이터와 셀트리온 거래 가능일 확인 자료를 SHA-256으로 검사한다. 공급자가 과거 가격을 수정하면 프로그램이 중단된다. [가격과 거래량 출처](data/post2020/metadata.json) · [데이터 준비 코드](scripts/prepare_data.py)

## 3. 가중치부터 새로 학습하기

위에서 실행 환경과 데이터를 준비한 뒤 아래 명령 중 원하는 범위를 선택한다. 모델 다운로드는 새 학습의 선행 조건이 아니다. 첫 명령은 원 논문 기간의 첫 63거래일 구간에 쓸 A2C·PPO·DDPG를 실제 학습 예산으로 훈련한다. 두 번째 명령은 5개 시드 × 두 주문 방식 × 두 기간의 전체 후보 1,170개를 만든다. 출력은 `training-output/`에 저장한다.

```bash
"$RL_PY" scripts/train_report.py --period early --arm share --seed 84217 --fold 1 --workers 1
"$RL_PY" scripts/train_report.py --period all --workers 2
```

전체 학습을 마친 뒤 다음 명령으로 새 가중치의 수익률을 계산한다. 출력 위치는 `Project/post2020/paired_order_training/` 아래의 `results/notebook_calendar.json`, `next_open/results/summary.json`, `cost_sensitivity/replayed_30bp.json`이다. 저장된 모델과 새 학습 결과를 모두 보관하려면 별도 클론에서 실행한다.

```bash
KOSPI_EARLY_BANK="$PWD/training-output/early" KOSPI_LATE_BANK="$PWD/training-output/late" \
  "$RL_PY" scripts/replay_report.py --stage all --workers 4
```

저자 절차를 따라 **독립 재학습 10회**의 분포를 새로 구하려면 다음 두 명령을 각각 실행한다. 두 명령은 5회씩 새 계좌를 만든다. 저자 코드가 각 실행의 정책 초기화 시드를 고정하지 않으므로 새 계좌의 수익률은 공개된 열 개 계좌와 달라질 수 있다. 저자가 공개하지 않은 거래 환경과 초기 난수 상태는 보고서에서 별도로 다룬다.

```bash
"$RL_PY" Project/paper_reproduction/recheck/run_author_driver.py --feature baseline --output training-output/author-set-1
"$RL_PY" Project/paper_reproduction/recheck/run_author_driver.py --feature baseline --output training-output/author-set-2
```

## 참고 문헌과 해석 범위

Kong, M. & So, J. (2023). *Empirical Analysis of Automated Stock Trading Using Deep Reinforcement Learning*. Applied Sciences, 13(1), 633. 저자의 공개 함수와 전처리 자료는 고정된 원본과 대조한다. 이 저장소에는 이번 프로젝트에서 복원한 거래 환경, 원화 주문 규칙, 후속 기간과 거래 비용에 대한 실험을 담았다. [논문 전문](https://doi.org/10.3390/app13010633) · [실험별 코드와 자료 출처](Project/SOURCES.md)

다섯 시드는 같은 시장 경로를 공유한다. 기간별 5쌍 비교는 초기화에 따른 변동을, 거래일 블록 재표집은 관측 기간 안의 시점 변동을 확인한다. 고정된 30종목 패널과 수정주가를 사용했고 배당 현금, 호가 스프레드와 시장 충격은 따로 모의하지 않았다. 후속 기간에는 원화 주문이 주수 주문을 앞섰지만 동일금액 매수 후 보유에 뒤졌다.

## 재현성 확인 기록

공개 저장소를 새 WSL Ubuntu 작업 폴더에 복제했다. 저자 데이터와 시세를 제공처에서 다시 받았고, 학습 패키지도 새 캐시에 설치했다.

| 무엇을 확인했나 | 비교 기준과 결과 |
|---|---|
| 저자 표 4 | 고정 커밋의 계좌 파일 90개의 Git 해시와 5개 계좌의 종료 자산이 일치했다. 평균은 +84.725%였다. |
| 독립 재학습 10회 | 당시 저장한 거래 주문을 원 가격에 다시 체결했다. 180구간에서 일별 계좌가 보관 기록과 일치했고 평균은 +66.31%였다. |
| 두 주문 방식의 정책 재생 | 공개 가중치로 매 구간의 샤프 비율을 다시 구해 모델을 선발하고 주문을 생성했다. 종가 체결 10개 계좌, 두 기간의 시가 체결 20개 계좌, 편도 비용 0.30%로 높인 20개 계좌에서 일별 잔액이 보관 기록과 일치했다. |
| 탐색 실험 자료 | 11개 실험군에서 서로 다른 모델 파일 2,765개와 선발·검증 기록을 복구했다. 네 지표 실험의 후보 1,080개는 입력 차원과 선발 기록을 확인했고, 대표 모델 8개는 같은 입력에 같은 주문을 냈다. |
| 처음부터 학습 | 원 논문 기간의 주수 주문과 후속 기간의 원화 주문에서 첫 구간을 각각 시드 84217로 다시 학습했다. 각 구간에서 A2C 30,000스텝, PPO 99,968스텝, DDPG 10,000스텝을 수행했고 6개 모델 모두 파라미터 이름과 값의 바이트가 보관 가중치와 일치했다. |

전체 후보를 새로 학습하는 명령은 3절에 있다. 공개 시점의 확인 범위는 저장 모델의 전체 구간 재생과 지정 구간의 독립 재학습이다. [일별 잔액 대조 코드](evidence/verify_replay.py) · [독립 기준선의 주문 재생](scripts/replay_baseline_actions.py)
