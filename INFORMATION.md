# SECANT 상세 정보

README에 담기엔 깊지만 프로젝트를 이해하는 데 중요한 내용을 정리한 문서입니다.
구현이 진행되면 각 섹션을 갱신합니다.

---

## 1. 디렉토리 구조

```
secant/
├── README.md              프로젝트 개요 + 실행 방법
├── INFORMATION.md         (이 문서) 상세 정보
├── CONTRIBUTING.md        협업 규칙 (브랜치, PR, 커밋, 기록)
├── requirements.txt       파이썬 의존성 (버전 고정, torch는 Dockerfile에서 설치)
├── Dockerfile             실행 환경 이미지 (python 3.12.16-slim + torch 2.14.1 CPU)
├── docker-compose.yml     실행 서비스: secant(명령 실행), jupyter(localhost:8888)
├── .dockerignore          빌드 컨텍스트를 requirements.txt로 제한
├── .devcontainer/         VS Code Dev Container 설정
├── .gitignore
├── configs/
│   └── default.yaml       실험 설정 (W, h, hidden size, lr, 임계값 등)
├── data/
│   ├── raw/               NAB 원본 CSV + 라벨 JSON (수정 금지)
│   └── processed/         전처리된 중간 데이터
├── scripts/
│   ├── check_env.py       환경 점검 (패키지 버전 + LSTM 동작 확인)
│   ├── check_metrics.py   채점 지표 검증 (구간 단위 규칙, VUS 이식 정확성)
│   └── download_nab.py    NAB 데이터 다운로드
├── src/
│   ├── __init__.py
│   ├── data.py            로드 → 시간순 분할 → 정규화 → 슬라이딩 윈도우
│   ├── train.py           학습 루프 (MSE, gradient clipping, early stopping)
│   ├── detect.py          이상 점수(예측 오차 또는 복원 오차) → 평활(EWMA) → 임계값 판정
│   ├── evaluate.py        MAE/RMSE + 이상 구간 단위 Precision/Recall/F1, 실행 진입점
│   ├── vus.py             VUS-PR/VUS-ROC (Paparrizos et al. 2022 저자 구현 이식)
│   ├── visualize.py       결과 그림 (test 구간 실제값·예측값 / 점수·임계값 / 이상 구간)
│   ├── utils.py           시드 고정, config 로드, 경로, 구간(segments) 찾기
│   └── models/            ★ 모델 하나당 파일 하나
│       ├── __init__.py    모델 레지스트리 (이름 → 클래스)
│       ├── base.py        공통 인터페이스
│       ├── persistence.py
│       ├── moving_average.py
│       ├── mlp.py
│       ├── rnn.py
│       ├── lstm.py
│       └── lstm_ae.py     (추가 예정) LSTM Autoencoder
├── notebooks/             EDA, 결과 시각화 (계산은 src/에서 import)
├── results/
│   ├── checkpoints/       학습된 가중치 (.pt)
│   ├── figures/           보고서·영상용 그래프
│   └── metrics/           모델·설정별 수치 결과 (CSV)
└── history/               날짜별 작업 기록 (사용법: history/instruction.md)
```

### 데이터 흐름

```
scripts/download_nab.py → src/data.py → src/models/* + src/train.py → src/detect.py → src/evaluate.py
      (데이터 받기)        (윈도우 생성)        (예측·복원 모델 학습)        (이상 판정)       (채점)
```

---

## 2. 모델

모델은 이상을 찾는 방식에 따라 두 종류로 나뉩니다.

| 종류 | 입력 → 출력 | 이상 점수 | 아이디어 |
|---|---|---|---|
| 예측 기반 | 윈도우 `(batch, W, features)` → 다음 값 `(batch, h)` | 예측 오차 \|y − ŷ\| | 정상 패턴을 배운 모델이 다음 값을 크게 틀리면 이상 |
| 복원 기반 | 윈도우 `(batch, W, features)` → 복원된 윈도우 `(batch, W, features)` | 복원 오차 \|x − x̂\| (윈도우 평균) | 정상 윈도우만 복원하도록 배운 모델이 잘 복원하지 못하면 이상 |

두 종류 모두 `src/models/base.py`의 `BaseModel`을 상속합니다. 클래스 속성으로 종류를 표시합니다.

- `kind = "forecast"` 또는 `"reconstruct"`
- `trainable = True / False`. False면 `train.py`를 거치지 않고 바로 평가합니다.

생성자는 `Model(window, horizon, **kwargs)`, 평가 때는 `model.predict(X)`(numpy 입출력)를 씁니다.
`train.py`는 종류에 맞는 정답(다음 값 또는 입력 윈도우 자체)으로 손실을 계산하고,
`detect.py`는 모델 종류와 상관없이 **이상 점수**만 받아 판정합니다.

| 모델 | 파일 | 종류 | 학습 | 역할 | 상태 |
|---|---|---|---|---|---|
| Persistence | `persistence.py` | 예측 | ✗ | ŷ = x_t. 가장 단순한 기준선 | ✅ 완료 |
| Moving Average | `moving_average.py` | 예측 | ✗ | ŷ = 윈도우 평균 (W개 전체) | ✅ 완료 |
| Window MLP | `mlp.py` | 예측 | ✓ | 윈도우 평탄화 후 FC. 고정 문맥의 한계 확인 | ⬜ 예정 |
| Vanilla RNN | `rnn.py` | 예측 | ✓ | 은닉 상태 순환. 기울기 소실 비교 대상 | ⬜ 예정 |
| **LSTM** | `lstm.py` | 예측 | ✓ | **메인 모델 1**. 게이트 + cell state | ⬜ 예정 |
| **LSTM-AE** | `lstm_ae.py` | 복원 | ✓ | **메인 모델 2**. LSTM 인코더가 윈도우를 짧은 벡터(latent)로 압축하고 LSTM 디코더가 다시 복원. LSTM + Autoencoder 결합 | ⬜ 예정 |

### 새 모델 추가 방법

1. `src/models/<model_name>.py` 파일을 새로 만든다.
2. `base.py`의 인터페이스를 따르는 클래스를 구현하고, 종류(예측/복원)를 지정한다.
3. `src/models/__init__.py` 레지스트리에 등록한다.
4. `configs/`에서 `model.name: <model_name>`으로 선택한다.
5. 이 문서의 모델 표와 `history/`에 기록한다.

---

## 3. 데이터

- **출처**: NAB (Numenta Anomaly Benchmark), 커밋 `ea702d7` 고정. `scripts/download_nab.py`가 이름에 `cpu_utilization`이 들어간 CSV 11개를 받음
- **형식**: CSV (`timestamp`, `value`), 5분 간격, 빠진 시점 거의 없음 (최대 간격 20분)
- **라벨**: `data/raw/labels/combined_windows.json`: 파일별 이상 구간 `[시작, 끝]` 목록 (파일당 전체의 약 10%)
- **EDA**: `notebooks/01_eda.ipynb`, 그림 `results/figures/eda_overview.png`
- **사전학습용 추가 데이터 (실험 2)**: UCR anomaly archive (Wu & Keogh, 2021). 단변량 시계열 250개, zip 184MB. 서버 데이터는 없고 절반 이상이 심전도·호흡·혈압 같은 생체 신호. 실험 2 단계에서 다운로드

### 평가 기준: 분할 방식 (방법 A)

| 구분 | 범위 | 용도 |
|---|---|---|
| train | 앞 45% | 학습. 이상 구간은 마스킹(학습에서 제외) |
| val | 45 ~ 60% | early stopping, 임계값 계산. 이상 구간은 마스킹 |
| test | 마지막 40% | 채점. 라벨은 여기서만 채점에 사용 |

- **바꾼 이유**: 첫 안(60/20/20, train에 이상이 없는 파일만 사용)은 사용 파일 4개, test 이상 구간 5개뿐이었음. 1~2개만 더 맞히거나 틀려도 F1이 크게 흔들려 평가를 믿기 어려움 → 방법 A로 사용 파일 8개, test 이상 구간 10개로 늘림
- train·val 라벨은 이상 구간을 빼는 데만 쓰고, test 라벨은 채점에만 씀 → 정보 누수 없음
- 사용 파일 8개는 분할 경계에 걸치는 이상 구간이 없음

### 사용 파일 (8개, test 이상 구간 총 10개)

| 파일 | 길이 | train·val 이상 (마스킹) | test 이상 | test 이상 유형 |
|---|---|---|---|---|
| `realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv` | 4,032 | 0 | 2 | 스파이크 |
| `realAWSCloudwatch/ec2_cpu_utilization_53ea38.csv` | 4,032 | 1 | 1 | 변동 증가 |
| `realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv` | 4,032 | 1 | 1 | 스파이크 후 레벨 하락 |
| `realAWSCloudwatch/ec2_cpu_utilization_ac20cd.csv` | 4,032 | 0 | 1 | 레벨 상승 |
| `realAWSCloudwatch/ec2_cpu_utilization_fe7f93.csv` | 4,032 | 2 | 1 | 눈에 띄지 않음 |
| `realAWSCloudwatch/rds_cpu_utilization_cc0c53.csv` | 4,032 | 0 | 2 | 레벨 상승, 작은 스파이크 |
| `realAWSCloudwatch/rds_cpu_utilization_e47b3b.csv` | 4,032 | 1 | 1 | 레벨 상승 |
| `realKnownCause/cpu_utilization_asg_misconfiguration.csv` | 18,050 | 0 | 1 | 급락 |

- 제외: `77c1ca`, `825cc2` (이상 구간이 train·val에만 있어 test에서 평가 불가)
- (선택) `ec2_cpu_utilization_c6585a.csv`: 이상이 없는 파일 → 오탐(false positive) 확인용
- 53ea38, fe7f93은 노이즈가 많아 탐지가 어려움 → 첫 안보다 점수가 낮을 수 있지만, 모든 모델을 같은 test set으로 비교하므로 문제없음

### 데이터 특징 (모델링에 영향)

- 값의 크기가 파일마다 크게 다름 (평균 0.09 ~ 89.8) → 파일별 정규화
- 정상인데 튀는 값이 많음 (24ae8d의 주기적 스파이크 등) → 오탐 원인, EWMA 평활로 완화 가능
- 라벨은 없지만 이상처럼 보이는 구간이 있음 (ac20cd 초반 급락) → train이 완벽히 정상은 아님 (한계)
- 레벨이 크게 바뀐 뒤 그대로 유지되는 파일이 있음 (cc0c53, e47b3b, ac20cd). 정규화 값이 train 범위를 크게 벗어남 (cc0c53은 test에서 최대 z = 54) → 바뀐 이후 구간 전체가 이상으로 잡힐 수 있음. 정적 vs 동적 임계값 ablation에서 확인

### 전처리 (`src/data.py`)

`load_dataset(cfg)`가 config의 파일마다 아래 결과를 돌려줍니다. 설정값(분할 비율, W, h, 파일 목록)은 `configs/default.yaml`의 `data`에 있습니다.

1. **분할**: 방법 A 비율로 train / val / test 경계 인덱스 계산
2. **정규화**: z-score. 평균·표준편차는 **train 구간의 정상 시점**에서만 계산
3. **윈도우**: 예측 시점 t마다 입력 = 앞의 W개 `(W, 1)`, 정답 = t부터 h개 `(h,)`
   - 윈도우는 예측 시점 t가 속한 split에 들어감 (입력은 앞 split에 걸칠 수 있음, 과거 데이터라 문제없음)
   - train·val: 입력이나 정답이 이상 구간에 걸치면 제외
   - test: 모든 시점 사용
4. **반환**: 파일별 dict. `train` / `val` / `test` = `(X, y, t)` (X: `(N, W, 1)`, y: `(N, h)`, t: 각 윈도우의 예측 시점 인덱스), `label` = 시점별 이상 여부 (채점용)

| 파일 | train | val | test | test 이상 시점 |
|---|---|---|---|---|
| ec2_24ae8d | 1,766 | 605 | 1,613 | 402 |
| ec2_53ea38 | 1,517 | 605 | 1,613 | 201 |
| ec2_5f5533 | 1,517 | 605 | 1,613 | 201 |
| ec2_ac20cd | 1,766 | 605 | 1,613 | 403 |
| ec2_fe7f93 | 1,583 | 422 | 1,613 | 135 |
| rds_cc0c53 | 1,766 | 605 | 1,613 | 402 |
| rds_e47b3b | 1,517 | 605 | 1,613 | 201 |
| asg_misconfiguration | 8,074 | 2,708 | 7,220 | 1,499 |

(윈도우 개수, W = 48, h = 1 기준. 확인: `python -m src.data`)

### 이상 판정 (`src/detect.py`)

설정은 `configs/default.yaml`의 `detect`에 있습니다. 파일마다 다음 순서로 판정합니다.

1. **이상 점수**
   - 예측 기반: |y − ŷ| (h > 1이면 h개 평균)
   - 복원 기반: |x − x̂| (윈도우 평균)
2. **(선택) EWMA 평활**: `s_t = α·score_t + (1−α)·s_{t−1}`. 과거 값만 쓰므로 미래 정보가 섞이지 않습니다. 기본값은 꺼짐이고, 효과는 ablation에서 비교합니다.
   - 참고: val은 이상 구간을 뺀 상태라 시점이 이어지지 않습니다. 평활을 켜면 끊긴 곳 앞뒤가 섞이는 근사가 생깁니다.
3. **임계값**: val 점수(정상 시점만)의 **99번째 백분위수**(`threshold: percentile`, `q: 99`). 대안은 `mean_std`(평균 + k·표준편차)입니다.
   - 백분위수를 고른 이유: 오차 분포가 한쪽으로 길게 치우쳐 있어 평균 + 3σ는 잘 맞지 않습니다.
4. **판정**: test 점수 > 임계값이면 "이상"

### 채점 (`src/evaluate.py`)

지표마다 근거 문헌을 따릅니다. 문헌 그대로가 아니라 우리가 정한 부분은 **(우리 설계)**로 표시했습니다.
검증 스크립트: `docker compose run --rm secant python scripts/check_metrics.py`

#### ① 이상 구간 단위 Precision / Recall / F1: Hundman et al. (2018) §4.1, telemanom 구현

| 항목 | 규칙 |
|---|---|
| 판정 구간 확장 | "이상" 판정 시점마다 앞뒤 `error_buffer`개를 붙인 뒤, 연속된 시점을 하나의 판정 구간으로 묶음. 가까운 판정들이 한 경보로 합쳐짐 (telemanom `error_buffer`, 원 구현 기본값 100) |
| TP | 이상 구간(라벨 연속 덩어리)과 겹치는 판정 구간이 하나라도 있으면 그 이상 구간 1개. 여러 판정 구간이 겹쳐도 1개 |
| FN | 겹치는 판정 구간이 없는 이상 구간 |
| FP | 어떤 이상 구간과도 겹치지 않는 판정 구간 하나당 1개 |
| P / R / F1 | TP/(TP+FP), TP/(TP+FN), 조화평균. 분모가 0이면 0 |

- **`error_buffer = 6` (우리 설계):** 5분 × 6 = 앞뒤 30분이라, 1시간 안에 나온 판정은 한 경보로 묶입니다. telemanom의 100은 다른 샘플링 간격의 데이터 기준이라 그대로 쓸 수 없습니다. 값에 따른 변화는 ablation에서 확인합니다.
- 원 구현과 다른 점: telemanom은 길이 1짜리 판정 구간을 버리지만, buffer > 0이면 길이 1인 구간이 생기지 않으므로 차이가 없습니다.

#### ② 무작위 판정 점검 (`f1_random`): 보조 지표, (우리 설계)

- 파일마다 모델과 같은 비율(`flag_rate`)로 무작위 판정하고 ①과 같은 규칙으로 채점, 200회 평균입니다.
- **목적:** 넓은 이상 구간에서는 "구간 안에 한 점만 맞혀도 인정"하는 규칙이 우연히도 쉽게 높아집니다. Kim et al. (2022) §3.2가 보인 이 현상을 우리 데이터에서 확인하는 용도입니다.
- **문헌이 권하는 기준선**은 학습하지 않은(무작위 초기화) 모델입니다 (Kim et al. §4.1: 새 모델이 이 기준선을 넘지 못하면 효과를 다시 검토해야 함). Step 4에서 추가합니다.

#### ③ VUS-PR / VUS-ROC (주 지표): Paparrizos et al. (2022), `src/vus.py`

- **왜:** 임계값 기반 지표(①)는 임계값·노이즈·이상 비율에 크게 흔들리고(§3.1), 시점 단위 AUC는 구간형 이상과 라벨 경계의 애매함에 약합니다(§3.2). 논문 Figure 3에는 경계를 넓게 잡는 라벨링의 예로 NAB가 나옵니다.
- **계산:** 라벨 구간 양옆에 경계에서 멀어질수록 줄어드는 부분 정답(buffer)을 붙여 Range-AUC를 구하고, buffer 길이를 0 ~ 최대 길이로 바꿔 가며 평균합니다.
- **구현:** 저자 공식 저장소(TheDatumOrg/VUS)의 `RangeAUC_volume_opt`·`find_length`를 계산 로직 그대로 옮겼습니다. tqdm·statsmodels 의존성만 numpy로 대체했습니다.
  - PyPI `vus` 패키지는 저자 저장소가 아니고 numpy 1.21.6 고정이라 쓰지 않았습니다.
  - VUS 저장소에는 LICENSE 파일이 없습니다. 같은 저자들의 TSB-UAD 저장소(`TSB_UAD/vus/` 포함, 내용 동일 여부는 미확인)는 Apache 2.0입니다. 출처는 `src/vus.py` 머리말에 명시했습니다.
- **검증 (`scripts/check_metrics.py`):**
  - 저자 파일에 함께 있는 단순 반복문 버전(`RangeAUC_volume_opt_mem`)을 옮겨 25개 무작위 사례에서 비교: 최대 차이 2.2e-16
  - 완벽한 점수 → VUS-ROC·VUS-PR = 1
  - FFT 자기상관 = 직접 계산, 주기 50인 사인파 → `find_length` = 50
  - **저자 원본 코드와 직접 비교 (일회성, 별도 컨테이너에서 원본 + statsmodels 설치 후 실행):** 무작위 30개 사례에서 차이 0, 실제 8개 파일에서 `find_length` 결과와 VUS-ROC·VUS-PR이 모두 일치
- **최대 buffer 길이 = `find_length(파일 시계열)` (저자 기본 규칙):** 자기상관에서 가장 높은 극대의 lag입니다. 극대가 없거나 3~300 범위 밖이면 125입니다.
  - 주의: CPU 데이터는 노이즈가 커서 몇몇 파일은 6~12처럼 짧은 lag가 잡힙니다(`vus_window` 열). 이런 파일은 buffer가 거의 없어 VUS-PR이 시점 단위 PR-AUC와 비슷해집니다.
- **`vus_pr_random`:** 균등분포 무작위 점수의 VUS-PR, 20회 평균. 모델 VUS-PR은 이 값과 비교합니다.
- **참고용:** 시점 단위 PR-AUC(`pr_auc`)와 그 무작위 기준(`pr_auc_random` = 이상 시점 비율, Saito & Rehmsmeier 2015)

#### 기타

| 항목 | 계산 |
|---|---|
| MAE, RMSE | test 전체 윈도우, **정규화된 값(z-score) 기준**. 파일마다 값 크기가 0.1 ~ 90으로 달라 원래 단위로는 평균을 낼 수 없음 |
| flag_rate | test 시점 중 "이상" 판정 비율 (확장 전) |
| TOTAL 행 | TP/FP/FN은 8개 파일 합계로 P/R/F1 계산(micro, f1_random도 같은 방식). 나머지는 파일 평균 (파일마다 점수 크기가 달라 시점을 합쳐 AUC를 계산하지 않음) |

### Baseline 결과 (Step 3)

| 모델 | MAE | RMSE | TP | FP | FN | Precision | Recall | F1 | F1 무작위 | **VUS-PR** | VUS-PR 무작위 | VUS-ROC | PR-AUC | PR-AUC 무작위 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Persistence | 0.823 | 1.369 | 9 | 146 | 1 | 0.058 | 0.900 | 0.109 | 0.067 | **0.223** | 0.203 | 0.535 | 0.198 | 0.177 |
| Moving Average | 0.666 | 1.297 | 9 | 168 | 1 | 0.051 | 0.900 | 0.096 | 0.064 | **0.271** | 0.203 | 0.538 | 0.247 | 0.177 |

(F1 무작위는 각 모델과 같은 flag_rate 기준이라 모델마다 다름)

**관찰**

- **두 baseline 모두 무작위보다 조금 나은 수준입니다.**
  - VUS-PR: Persistence +0.020, Moving Average +0.068
  - F1: Persistence +0.042, Moving Average +0.032
  - 학습 모델은 이 차이를 얼마나 벌리는지로 평가합니다.
- **판정 구간 확장(①)으로 FP가 크게 줄었습니다** (Persistence 425 → 146, Moving Average 532 → 168). 1시간 안에 깜빡이듯 반복되던 판정들이 한 경보로 묶였기 때문입니다. asg 파일은 237 → 66입니다.
- **Recall 0.9는 의미가 거의 없습니다.** NAB 이상 구간이 넓어서(구간당 135 ~ 1,499 시점) 같은 비율로 무작위로 찍어도 거의 모든 구간을 맞힙니다.
- **cc0c53의 레벨 변화 문제는 예상과 다른 모양으로 나타났습니다.** 예측 기반은 마지막 값을 따라가므로 바뀐 구간 전체가 이상으로 잡히지는 않습니다. 대신 바뀐 뒤 노이즈 폭이 train보다 훨씬 커서 작은 흔들림도 임계값을 넘습니다(flag_rate 16.6%). 학습 모델(train 범위를 벗어난 입력)과 LSTM-AE(복원 기반)에서는 원래 우려한 형태가 나타날 수 있어 Step 4에서 다시 확인합니다.
- **asg_misconfiguration의 주기적 스파이크가 FP의 가장 큰 원인입니다.** 스파이크 높이가 임계값 근처이고, Persistence는 스파이크가 시작하는 순간을 예측할 수 없습니다. 주기를 배울 수 있는 학습 모델과 비교할 지점입니다.
- **e47b3b는 이상 구간 이후 원래 수준으로 돌아오는 순간도 FP로 잡힙니다.** 라벨은 상승만 이상으로 표시하므로, 예측 기반 탐지의 구조적 한계입니다.
- fe7f93은 두 모델 모두 놓쳤고, VUS-PR도 무작위보다 낮습니다(EDA에서 "눈에 띄지 않음"으로 분류한 구간).

---

## 4. 주요 설계 결정

| 결정 | 이유 |
|---|---|
| 시간 순서대로 train/val/test 분할 (셔플 X) | 미래 정보로 과거를 학습하는 누수 방지 |
| 정규화 통계는 train 구간에서만 계산 | 테스트 데이터 정보 누수 방지 |
| 이상 판정 = 이상 점수(예측 오차 또는 복원 오차) > 임계값 | 정상 패턴을 학습한 모델이 크게 빗나가는 지점이 이상 (강의 슬라이드 8) |
| 탐지 평가는 이상 구간(window) 단위 | 이상 라벨이 매우 적어 점 단위 F1은 불안정 |
| 모델과 탐지 규칙 분리 (`models/` vs `detect.py`) | 모델 × 임계값 방식 조합 실험을 코드 수정 없이 수행. 예측 기반·복원 기반도 같은 탐지 코드로 비교 |
| test = 마지막 40% (방법 A) | test 이상 구간을 5개 → 10개로 늘려 평가 신뢰도 확보. 모든 실험은 이 test set으로 비교 (3장) |
| train·val 안의 이상 구간은 마스킹 (학습·임계값 계산에서 제외) | LSTM-AE가 이상까지 잘 복원하도록 배우면 복원 오차가 커지지 않아 탐지가 안 됨. 공정한 비교를 위해 모든 모델에 똑같이 적용. test 라벨은 채점에만 사용 |
| overfitting은 dropout, early stopping, weight decay로 대응 | Autoencoder는 overfitting 해결 도구가 아니라 이상 탐지 방식으로 사용. overfitting 여부는 먼저 train/val loss 곡선으로 확인 |

---

## 5. 실험 계획

모든 비교는 같은 test set(3장의 방법 A)에서 합니다. 평가 기준을 먼저 고정해야 모델 간 차이를 믿을 수 있기 때문입니다.

1. **Baseline 비교**: 예측 기반 5개 모델의 예측 성능(MAE/RMSE) 및 탐지 성능(Precision/Recall/F1). 처음부터 NAB로만 학습한 LSTM이 이후 실험의 기준
   - 주 지표는 VUS-PR. 무작위 점검(`vus_pr_random`, `f1_random`)과 **학습하지 않은(무작위 초기화) 모델 기준선**(Kim et al. 2022 §4.1)을 함께 보고
2. **사전학습-추가 학습 (transfer learning)**
   - 가설: NAB 학습 데이터가 적으므로, UCR anomaly archive로 사전학습한 뒤 NAB로 추가 학습하면 성능이 오른다
   - 비교: NAB만 학습한 LSTM vs UCR 사전학습 + NAB 추가 학습 LSTM
   - 실패하면 원인 분석: 데이터 모양 차이(UCR은 규칙적으로 반복되는 생체 신호 위주, CPU는 불규칙한 스파이크·레벨 변화), 시간 척도 차이, loss 곡선(수렴 속도, 최종 오차)
   - 개선 시도: CPU와 비슷한 UCR 파일(전력 수요, 기온 등)만 사용, 앞쪽 층 고정(freeze), 추가 학습 learning rate 낮추기
   - LSTM-AE에는 적용하지 않음 (다양한 신호를 미리 배우면 이상까지 잘 복원할 위험)
   - 성공·실패와 관계없이 결과를 그대로 보고
3. **예측 기반 vs 복원 기반**: LSTM vs LSTM-AE 탐지 성능 비교 (같은 데이터 분할, 같은 임계값 방식)
4. **(선택) 앙상블**: 두 이상 점수를 정규화해 합친 점수로 탐지
5. **Ablation**:
   - 윈도우 길이 W
   - 예측 horizon h (예측 기반만)
   - LSTM-AE latent 크기 (복원 기반만)
   - 오차 평활 유무
   - 정적 vs 동적 임계값
   - gradient clipping 유무
   - dropout / early stopping 유무 (overfitting 대응 효과)

---

## 6. 참고문헌

- Lavin & Ahmad (2015). *Evaluating Real-time Anomaly Detection Algorithms: the Numenta Anomaly Benchmark.*
- Malhotra et al. (2015). *Long Short Term Memory Networks for Anomaly Detection in Time Series.* ESANN.
- Malhotra et al. (2016). *LSTM-based Encoder-Decoder for Multi-sensor Anomaly Detection.* ICML Anomaly Detection Workshop. arXiv:1607.00148.
- Wu & Keogh (2021). *Current Time Series Anomaly Detection Benchmarks are Flawed and are Creating the Illusion of Progress.* IEEE TKDE.
- Hundman et al. (2018). *Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding.* KDD. (구간 단위 채점 규칙 §4.1, 구현 github.com/khundman/telemanom)
- Kim et al. (2022). *Towards a Rigorous Evaluation of Time-series Anomaly Detection.* AAAI 36(7): 7194-7201.
- Paparrizos et al. (2022). *Volume Under the Surface: A New Accuracy Evaluation Measure for Time-Series Anomaly Detection.* PVLDB 15(11): 2774-2787. (구현 github.com/TheDatumOrg/VUS)
- Tatbul et al. (2018). *Precision and Recall for Time Series.* NeurIPS.
- Saito & Rehmsmeier (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets.* PLOS ONE 10(3): e0118432.
- Hochreiter & Schmidhuber (1997). *Long Short-Term Memory.* Neural Computation.
