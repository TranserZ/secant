#!/bin/sh
# 실험 재현용: 컨테이너 안에서 실행
#   docker compose run --rm secant sh scripts/run_experiments.sh seeds
#   docker compose run --rm secant sh scripts/run_experiments.sh window
#   docker compose run --rm secant sh scripts/run_experiments.sh smoothing   (학습한 기본 모델 필요, 평가만)
# 결과: results/metrics/<run>.csv → python scripts/summarize_runs.py 로 요약
set -e
MODELS="mlp rnn lstm lstm_ae"

case "$1" in
  seeds)    # 같은 설정, 초기화·셔플 seed만 바꿈 (기본 seed 42는 이미 실행된 것으로 가정)
    for s in 1 2 3 4; do
      for m in $MODELS; do
        python -m src.train --model "$m" --seed "$s"
        python -m src.evaluate --model "$m" --seed "$s" > /dev/null
      done
    done ;;
  window)   # 윈도우 길이 W (기본 48 = 4시간). 24 = 2시간, 96 = 8시간, 192 = 16시간
    for w in 24 96 192; do
      for m in $MODELS; do
        python -m src.train --model "$m" --set data.window=$w --tag "w$w"
        python -m src.evaluate --model "$m" --set data.window=$w --tag "w$w" > /dev/null
      done
    done ;;
  smoothing)  # 이상 점수 평활 (span = W = 48). 학습 없이 평가만 다시 함
    for sm in ewma mean; do
      for m in persistence moving_average $MODELS; do
        python -m src.evaluate --model "$m" --set detect.smooth.method=$sm --eval-tag "$sm" > /dev/null
      done
      for m in lstm lstm_ae; do
        python -m src.evaluate --model "$m" --untrained --set detect.smooth.method=$sm --eval-tag "$sm" > /dev/null
      done
    done
    for s in 1 2 3 4; do          # seed 반복도 EWMA로 평가 (seeds 실행 후)
      for m in $MODELS; do
        python -m src.evaluate --model "$m" --seed "$s" --set detect.smooth.method=ewma --eval-tag ewma > /dev/null
      done
    done ;;
  *) echo "usage: $0 seeds|window|smoothing"; exit 1 ;;
esac
