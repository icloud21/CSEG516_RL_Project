# Order Sizing for KOSPI Trading

서강대학교 **CSEG516 강화학습개론 (RL)** · 이채운

Kong과 So(2023)의 KOSPI 30종목 강화학습 매매 실험을 재현했다. 같은 매수 신호에 대해 **주식 수를 맞출 때**와 **투자 금액을 맞출 때** 누적수익률이 어떻게 달라지는지 비교했다.

[보고서 PDF](reports/kospi-rl-order-sizing.pdf) · [제출용 PPTX](reports/kospi-rl-order-sizing.pptx) · [학습 모델 다운로드](https://github.com/icloud21/CSEG516-KOSPI-Trading/releases/tag/report-v1-models)

## 주요 결과

전일 종가로 판단하고 다음 거래일 시가에 체결한 모의실험에서, 원화 주문은 주수 주문보다 평균 누적수익률이 **원 논문 기간에 46.76%p**, **후속 기간에 27.70%p** 높았다. 각 기간의 시드 5쌍 모두에서 원화 주문이 앞섰다. 후속 기간에는 30종목을 같은 금액으로 사서 보유한 전략(+90.04%)이 원화 주문(+38.41%)보다 수익률이 높았다.

![두 평가 기간의 주수 주문·원화 주문·단순 보유 누적수익률](reports/figures/next-open-returns.png)

원 논문의 재현 조건과 결과는 보고서 4–7쪽, 주문 단위 비교와 신뢰구간은 8–14쪽에서 볼 수 있다.

## 실행 방법

공개된 일별 계좌로 보고서 수치를 확인하려면 Linux 또는 WSL2에서 Python 3.10 이상으로 실행한다.

```bash
git clone https://github.com/icloud21/CSEG516-KOSPI-Trading.git
cd CSEG516-KOSPI-Trading
python3 -m venv .venv-check
.venv-check/bin/python -m pip install numpy
.venv-check/bin/python evidence/verify_report.py
```

[모델로 거래 재현하기 · 새로 학습하기](scripts/README.md) · [실험별 코드](experiments/README.md) · [데이터·코드 출처](Project/SOURCES.md)
