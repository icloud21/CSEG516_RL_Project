# 주문 방식 비교에 앞서 진행한 실험

최종 실험의 주문 단위를 정하기 전에 입력 지표, 학습 기간, 위험 신호 처리 방식을 각각 바꿔 보았다. 아래 표에서 각 실험의 코드와 필요한 데이터를 확인할 수 있다. [최종 실험 실행 방법](../scripts/README.md) · [보고서 수치 재계산](../evidence/README.md)

| 비교한 조건 | 실험 코드 | 입력 및 비교 방법 |
|---|---|---|
| 종목별 입력 지표 1종 추가 | [학습](../Project/paper_reproduction/recheck/run_author_driver.py) · [시가 갭·전일 수익률 순위·전일 거래량](../Project/paper_reproduction/recheck/feature_inputs.py) · [52주 최고 종가 근접도](../Project/paper_reproduction/recheck/high52_inputs.py) | 원 논문 기간의 KOSPI 30종목 데이터에 종목별 값 1개씩을 추가했다. 입력 수는 181개에서 211개로 늘어난다. |
| 입력 단위와 보상 크기 | [후속 기간의 181개 입력 스케일 조정](../Project/post2020/scaled/train_scaled.py) · [초기 NumPy 학습에서 입력·보상 분리](../Project/diagnostics/training_scale_check.py) | 전자는 후속 기간의 동일 시드 기준 학습 결과, 후자는 초기 [NumPy 학습기](../Project/run_experiments.py)의 기준 계좌가 필요하다. 두 구현은 별도 실험이다. |
| 샤프 비율로 선발한 모델과 3모델의 주문 중앙값 | [원 논문 기간의 조합별 재생](../Project/variance_study/consensus_orders.py) · [후속 기간의 개별 모델 대조](../Project/post2020/member_control.py) | 구간별 선발 모델과 거래일을 사용했다. 후속 기간의 초기 실험에서는 독립적으로 실행한 15개 정책의 주문을 세 개씩 묶었다. |
| 위험 신호 첫날 50% 매도, 종목당 자산의 20% 매수 한도 | [절반 매도](../Project/post2020/half_risk/episode_env.py) · [원화 주문과 20% 한도](../Project/post2020/half_risk/won_cap20/environment.py) · [한도 적용 전후 비교](../Project/post2020/half_risk/won_cap20/compare_cap.py) | 주문 규칙 검사는 인공 시장에서 바로 실행한다. 수익률 비교에는 각 대조군의 선발 정책과 계좌 경로가 필요하다. |
| 2009년부터 누적 학습과 최근 5년 학습 | [최근 5년 재학습](../Project/post2020/half_risk/paper/training_window/train_window.py) · [두 계좌 평가](../Project/post2020/half_risk/paper/training_window/evaluate_window.py) | 누적 학습의 각 시드·구간 설정을 읽고 같은 거래일과 같은 학습량으로 5년 모델을 새로 학습한다. |
| 1회 검증과 주문 난수를 바꾼 10회 검증 | [1회와 10회 평균 샤프 비교](../Project/post2020/half_risk/paper/validation_repeats/run.py) · [검증 자료 재표집](../Project/variance_study/validation_sensitivity.py) | 전자는 원화 주문으로 학습한 모델 3개와 [해당 평가 스크립트](../Project/post2020/half_risk/paper/paired_training/evaluate.py)가 생성한 시드별 JSON·NPZ를 읽는다. |
| 저자 계좌와 독립 재학습 계좌의 차이 | [저자 계좌·체결 기록](../Project/paper_reproduction/archive_checks/check_orders.py) · [주문과 손익](../Project/paper_reproduction/recheck/order_gap_diagnosis.py) · [구간 인계](../Project/diagnostics/window_handoff.py) · [검증 점수와 계좌](../Project/paper_reproduction/recheck/check_validation_accounts.py) | 저자의 고정 커밋과 자체 학습·선발 기록을 대조한다. 각 스크립트의 입력 계좌와 기간은 모듈 설명에 적었다. |

## 예비 지표의 선정 근거

예비 실험에서는 두 지표를 하나씩 추가해 비교했다. 전일 수익률 순위는 KOSPI 200에서 일별 수익률 상·하위 종목의 단기 반전을 분석한 Ülkü와 Onishchenko의 연구를 참고했다. 시가 갭(전일 종가 대비 당일 시가의 변화율)은 한국 시장에서 밤사이 수익률과 이후 단기 수익률의 관계를 분석한 Seok 등의 연구를 참고했다. [Ülkü·Onishchenko, Institutional Overcrowding Everyday](https://doi.org/10.1080/15427560.2021.1892678) · [Seok 등, Do Overnight Returns Truly Measure Firm-Specific Investor Sentiment in the KOSPI Market?](https://doi.org/10.3390/su11133718)

저자 공개 계좌와 같은 기간에 종가로 체결했을 때, 기존 입력으로 직전에 학습한 5회의 평균 누적수익률은 +74.25%였다. 전일 수익률 순위를 추가한 5회는 +68.14%, 시가 갭을 추가한 5회는 +62.30%였다. 순위 추가의 효과는 어떤 실행을 기준으로 삼느냐에 따라 방향까지 바뀌었다. 직전 5회와 비교하면 −6.11%p이고, 독립 재학습 10회 평균(+66.31%)과 비교하면 +1.83%p다. 예비 실험에서는 지표별로 정책 초기화 난수를 짝짓지 않았다. 최종 주문 단위 실험은 기존 입력 181개를 유지하고 두 주문 방식에 같은 시드를 사용했다. [예비 실험 집계표](feature-comparison.csv)

## 실행 예시

저장소 루트에서 Linux 또는 WSL2의 Bash를 사용한다. 가상 가격 데이터로 거래 정지, 시가 갭, 수수료, 20% 매수 한도와 구간 인계를 확인하는 검사는 시장 데이터나 학습 모델 없이 실행할 수 있다. [학습 환경 설치](../scripts/README.md#학습-환경-설치)

```bash
RL_PY="${XDG_CACHE_HOME:-$HOME/.cache}/kospi-paper-sb2/author37/bin/python"
"$RL_PY" Project/post2020/half_risk/won_cap20/check_environment.py
```

아래 명령은 각 종목의 종가가 52주 최고 종가에 얼마나 가까운지 나타내는 지표를 추가한 뒤, 처음부터 5회 학습한다. 다른 지표를 시험하려면 `high52` 두 곳을 각각 `gap`, `rank`, `volume` 중 하나로 바꾸면 된다. 새 학습 결과는 `training-output` 디렉터리에 저장한다. 이 단계의 원본 저자 학습 함수는 난수 시드를 지정하지 않아, 재학습할 때마다 수익률이 달라질 수 있다.

```bash
python3 scripts/prepare_data.py --period early
CHECK=Project/paper_reproduction/recheck
"$RL_PY" "$CHECK/run_author_driver.py" --feature high52 --output training-output/features/high52
```

학습 입력을 원시 종가·시가·거래량과 대조하려면 저자의 원시 CSV도 필요하다. 위의 `prepare_data.py --period early`를 실행한 뒤 저장소 루트에서 아래 두 명령으로 파일을 내려받고 SHA-256을 확인할 수 있다. [저자 원시 CSV의 고정 버전](https://github.com/kongminseok/EAASTUDRL/blob/7f34003a422470140d7ba94b474bde7ecaae6879/data/kospi_30_2009_2020.csv)

```bash
curl -fL https://raw.githubusercontent.com/kongminseok/EAASTUDRL/7f34003a422470140d7ba94b474bde7ecaae6879/data/kospi_30_2009_2020.csv -o data/eaastudrl/kospi_30_2009_2020.csv
echo '089972b65d28911a22b3c28dd116b09be3bf0288cc456a16d0d7a4624995142b  data/eaastudrl/kospi_30_2009_2020.csv' | sha256sum -c -
```

일부 비교 및 그래프 스크립트에는 앞선 실험이 생성한 시드별 계좌, 구간별 선발 기록 또는 비교표가 필요하다. 예를 들어 `compare_volume.py`는 입력 대조군을 먼저 집계한 `features_tf154/comparison.json`을 사용한다.

## 보관된 모델 받기

추가 지표, 최근 5년 학습, 위험 신호 처리, 종목당 매수 한도, 입력 단위 조정, 초기 NumPy 학습기의 가중치를 실험별로 받을 수 있다. 첫 줄에서 그룹 이름을 확인한 뒤 두 번째 줄과 같이 원하는 실험을 선택한다. 전체를 받으려면 `--group all`을 사용한다. [탐색 모델 릴리스](https://github.com/icloud21/CSEG516-KOSPI-Trading/releases/tag/exploration-v1-models) · [파일별 SHA-256과 실험별 모델 수](model-manifest.json)

```bash
python3 scripts/download_exploratory_models.py --list
python3 scripts/download_exploratory_models.py --group feature-high52
```

| 그룹 | 복원되는 가중치 |
|---|---|
| `feature-gap`, `feature-rank`, `feature-volume`, `feature-high52` | 그룹마다 지표 하나, 5회 × 18구간 × 3후보와 각 구간의 선발 파일 |
| `window5y` | 최근 5년 학습, 5개 시드 × 18구간 × 3후보 |
| `stream-post2020`, `scale181` | 후속 기간의 독립 실행 15개와 입력 단위를 조정한 실행 5개에서 선발한 모델 |
| `risk-and-caps` | 후속 기간의 절반·전량 매도, 추세 필터, 원화 주문, 20% 한도 실험의 후보 및 선발 파일 |
| `legacy-tf150`, `legacy-table4` | TensorFlow 1.15.0 버전 비교의 후보와 선발 모델, 초기 표 4 재구현의 선발 모델 |
| `numpy-pilot` | NumPy로 구현한 에이전트의 기준 입력, 수익률 순위, 시가 갭별 선발 모델 |

다운로드 스크립트는 ZIP과 개별 파일의 SHA-256을 확인하고 각 실험 코드가 읽는 위치에 파일을 푼다. 여러 경로에서 같은 가중치를 쓰는 경우가 있어 복원된 경로의 개수는 서로 다른 모델의 개수보다 많다. 학습과 관련된 구간 설정, 선발 기준과 선발 결과도 함께 설치한다. 후보 전체가 저장된 실험과 선발된 정책만 보존한 실험은 위 표에서 구분했다. 보고서의 최종 비교와 독립 기준선 재학습 모델은 별도 릴리스에 있다. [보고서 모델 다운로드](https://github.com/icloud21/CSEG516-KOSPI-Trading/releases/tag/report-v1-models)

## 확인 범위

별도 폴더에 소스와 원 논문의 전처리된 패널을 넣고 TensorFlow 1.15.4 CPU 환경에서 주문 한도 검사를 실행했다. 네 지표 모두 2,876거래일 × 211개 입력을 생성했고, 30개 추가 열의 SHA-256은 각각 당시 학습 기록과 일치했다. 탐색 실험의 입력과 저장된 가중치 복원까지 확인했다. 새 학습의 수익률은 위 명령으로 별도로 측정할 수 있다. 저자 코드와 자료를 읽을 때에는 같은 커밋을 사용한다. [Kong·So 공개 연구 자료](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)
