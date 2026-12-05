# 실험 코드와 데이터의 출처

한국 30종목 기준 실험은 Minseok Kong & Jungmin So (2023), *Empirical Analysis of Automated Stock Trading Using Deep Reinforcement Learning*의 표 4를 따른다. 저자들이 공개한 노트북, 전처리 데이터, 학습 함수와 계좌 기록을 사용했다. 저자의 공개 계좌, 독립 재학습 계좌, 주문 방식 비교에 사용한 계좌는 각각 별도로 집계했다. [논문 원문](https://doi.org/10.3390/app13010633) · [저자 코드와 데이터의 고정 버전](https://github.com/kongminseok/EAASTUDRL/tree/7f34003a422470140d7ba94b474bde7ecaae6879)

- `paper_reproduction/recheck/run_author_driver.py`는 공개 학습 함수와 노트북을 저자 저장소에서 내려받아 Git blob 해시를 확인한다. `paper_reproduction/restore_env.py`는 거래 규칙과 계좌 상태를 복원한 구현이다.
- `post2020/half_risk/paper/paired_training/train.py`와 `post2020/paired_order_training/train_late.py`는 동일한 시드·학습 예산으로 주수 주문과 원화 주문을 비교한다. `fold_calendar.json`은 각 학습 구간, 검증·거래일 및 위험 문턱을 기록한다. 기존 프로젝트의 다른 실행 폴더가 없어도 학습할 수 있도록 이 입력을 분리했다.
- `post2020/data_prep.py`에 네이버 시세의 단위 정렬과 기술지표·위험도 계산식을 보존했다. `scripts/prepare_data.py`는 원저자 시세 CSV와 네이버 일봉을 각 제공처에서 받아 이 프로젝트가 계산한 일자·종목별 지표를 결합하고 두 시세 패널의 SHA-256을 검사한다. `data/post2020/report_features.csv.gz`는 확장 구간에서 계산한 지표와 위험도를 담는다. [원저자 전처리](https://github.com/kongminseok/EAASTUDRL/blob/7f34003a422470140d7ba94b474bde7ecaae6879/preprocessing/preprocessors_kospi.py) · [네이버 금융](https://finance.naver.com/)
- `post2020/paired_order_training/notebook_calendar.py`는 검증 샤프 비율로 A2C·PPO·DDPG 중 하나를 다시 선발한 뒤 저자 노트북의 1,134개 관측 시점에 같은 날 종가로 계좌를 평가한다. `next_open/replay.py`는 전일 종가 상태로 익일 시가에 체결하고, `cost_sensitivity/replay_high_cost.py`는 비용을 바꾼 뒤 검증 선발과 체결을 처음부터 반복한다.
- Stable Baselines와 TensorFlow의 라이선스 및 저자 표시는 각 배포판을 따른다. 모델과 데이터의 원저작자 표시는 해당 자료의 출처를 따른다. [Stable Baselines](https://github.com/hill-a/stable-baselines) · [TensorFlow](https://github.com/tensorflow/tensorflow)
