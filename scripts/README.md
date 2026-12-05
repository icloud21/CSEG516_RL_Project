# 실험 재현 방법

아래 명령은 Linux x86-64 또는 WSL2 Ubuntu의 Bash에서 실행한다. 저장소를 복제한 뒤 모든 명령을 저장소 루트에서 실행한다.

```bash
git clone https://github.com/icloud21/CSEG516_RL_Project.git
cd CSEG516_RL_Project
```

## 보고서 수치와 그래프

일별 계좌로 수익률·최대낙폭·신뢰구간을 계산하려면 Python 3.10 이상과 NumPy가 필요하다. 마지막 줄이 `All report checks passed.`이면 보고서 수치와 일치한다. [검산 자료와 지표 정의](../evidence/README.md)

```bash
python3 -m venv .venv-check
.venv-check/bin/python -m pip install numpy
.venv-check/bin/python evidence/verify_report.py
```

저자가 공개한 계좌 CSV 90개의 해시와 종료 자산도 대조하려면 마지막 명령에 `--check-author-files`를 붙인다. 수익률 그래프를 다시 그리려면 같은 가상환경에 Matplotlib를 추가한다.

```bash
.venv-check/bin/python -m pip install matplotlib
.venv-check/bin/python scripts/plot_next_open_returns.py
```

## 학습 환경 설치

모델을 실행할 때는 Git, curl과 Python 3가 필요하다. 설치 스크립트가 Python 3.7.11, TensorFlow 1.15.4 CPU와 Stable Baselines 2.10.2를 사용자 캐시에 설치한다. 아래에서 정의한 `RL_PY`는 이후 같은 셸에서 사용한다. [고정 패키지 목록](../Project/paper_reproduction/runtime/core-requirements.txt)

```bash
bash Project/paper_reproduction/runtime/install_author_stack.sh
RL_PY="${XDG_CACHE_HOME:-$HOME/.cache}/kospi-paper-sb2/author37/bin/python"
```

## 저장 모델로 거래 재현

`prepare_data.py`는 기준 연구에서 공개한 시세 자료와 네이버 후속 시세로 입력 데이터를 구성하고 해시를 대조한다. `download_models.py`는 이 프로젝트의 학습 모델과 선발 기록을 내려받고 SHA-256을 확인한다. [코드·데이터 출처](../Project/SOURCES.md) · [후속 데이터 전처리](../data/post2020/metadata.json) · [학습 모델 다운로드](https://github.com/icloud21/CSEG516_RL_Project/releases/tag/report-v1-models) · [모델 체크섬](../models/manifest.json)

두 기간 전체를 재현하려면 다음 명령을 실행한다. 마지막 명령은 새로 생성한 종가 체결·다음 시가 체결·비용 변경 계좌의 일별 잔액을 보관 기록과 대조한다.

```bash
python3 scripts/prepare_data.py --period all
python3 scripts/download_models.py
"$RL_PY" evaluate.py --stage all --workers 4
.venv-check/bin/python evidence/verify_replay.py
```

원 논문 기간의 종가 체결만 확인할 경우에는 다음 네 줄로 범위를 줄일 수 있다.

```bash
python3 scripts/prepare_data.py --period early
python3 scripts/download_models.py --group early
"$RL_PY" evaluate.py --stage close --workers 4
.venv-check/bin/python evidence/verify_replay.py --stage close
```

루트의 `evaluate.py`는 시드 84217로도 확인했다. `"$RL_PY" evaluate.py --stage close --seed 84217 --workers 2`로 두 방식의 모델을 다시 선발하고 거래한 결과, 1,134거래일 × 2계좌의 일별 잔액 2,268개가 [보관 계좌](../evidence/data/notebook_close.csv.gz)와 모두 일치했다. 최대 절대 오차는 0원이었고, 누적수익률은 주수 주문 +35.34%, 원화 주문 +131.45%였다.

독립 재학습 10회의 계좌(평균 +66.31%)는 당시의 검증 기록으로 모델을 다시 선발하고 보관된 주문을 재체결해 확인한다. 위에서 전체 묶음을 받았다면 다운로드 단계는 생략할 수 있다.

```bash
python3 scripts/prepare_data.py --period early
python3 scripts/download_models.py --group baseline
"$RL_PY" scripts/replay_baseline_actions.py
```

## 처음부터 학습

학습 환경을 설치하고 `python3 scripts/prepare_data.py --period all`로 두 기간의 시세를 받는다. 단일 실행은 원 논문 기간의 첫 63거래일 평가 구간에 쓸 주수 주문 모델 세 개(A2C·PPO·DDPG)를 학습한다.

```bash
"$RL_PY" train.py --period early --arm share --seed 84217 --fold 1 --workers 1
```

전체 비교는 두 기간에 주수·원화 주문을 각각 다섯 시드(84217, 156419, 237467, 318721, 409261)로 학습한다. 후보 모델 1,170개를 `training-output/`에 저장한 뒤 새 가중치로 평가한다.

```bash
"$RL_PY" train.py --period all --workers 2
KOSPI_EARLY_BANK="$PWD/training-output/early" KOSPI_LATE_BANK="$PWD/training-output/late" \
  "$RL_PY" evaluate.py --stage all --workers 4
```

평가 결과는 `Project/post2020/paired_order_training/` 아래 `results/notebook_calendar.json`, `next_open/results/summary.json`, `cost_sensitivity/replayed_30bp.json`에 저장한다. 공개 가중치의 평가 결과도 보관하려면 새 가중치는 별도 클론에서 평가한다.

논문 표 4의 독립 재학습을 되풀이하려면 아래 명령을 실행한다. 각 명령은 5회 학습하며, 원저자의 함수가 초기화 시드를 지정하지 않아 실행마다 결과가 달라질 수 있다. [원 논문](https://doi.org/10.3390/app13010633) · [저자 코드의 고정 버전](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)

```bash
"$RL_PY" Project/paper_reproduction/recheck/run_author_driver.py --feature baseline --output training-output/author-set-1
"$RL_PY" Project/paper_reproduction/recheck/run_author_driver.py --feature baseline --output training-output/author-set-2
```
