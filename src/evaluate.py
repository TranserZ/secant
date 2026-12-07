"""채점: 예측 지표(MAE/RMSE) + 이상 구간 단위 탐지 지표(Precision/Recall/F1).

    python -m src.evaluate --model persistence
    python -m src.evaluate --model moving_average --config configs/default.yaml

출력
    results/metrics/<model>.csv          파일별 점수 + TOTAL(8개 파일 합계) 행
    results/figures/<model>/<file>.png   test 구간: 실제값·예측값 / 점수·임계값 / 이상 구간

채점 규칙 (이상 구간 단위)
    - 이상 구간 = 라벨에서 연속으로 True인 시점 덩어리
    - TP: 이상 구간 안에 "이상" 판정이 1개라도 있으면 그 구간은 맞힌 것
    - FN: 판정이 하나도 없는 이상 구간
    - FP: 연속된 "이상" 판정 덩어리 중 이상 구간과 전혀 겹치지 않는 덩어리 하나당 1개
    - Precision = TP / (TP + FP),  Recall = TP / (TP + FN)
    - MAE/RMSE는 정규화된 값(z-score) 기준. 파일마다 값 크기가 달라 원래 단위로는 평균을 낼 수 없음
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_dataset
from src.detect import anomaly_score, detect, fit_threshold, smooth
from src.models import build_model
from src.utils import ROOT, load_config, segments, set_seed
from src.visualize import plot_detection

METRICS_DIR = ROOT / "results" / "metrics"
FIGURES_DIR = ROOT / "results" / "figures"


def safe_div(a, b):
    return a / b if b > 0 else 0.0


def prf(tp, fp, fn):
    p, r = safe_div(tp, tp + fp), safe_div(tp, tp + fn)
    return p, r, safe_div(2 * p * r, p + r)


def event_metrics(pred, label):
    """이상 구간 단위 TP/FP/FN과 Precision/Recall/F1. pred·label은 같은 시점 순서의 bool 배열."""
    pred, label = np.asarray(pred, dtype=bool), np.asarray(label, dtype=bool)
    events = segments(label)
    tp = sum(pred[s:e].any() for s, e in events)
    fp = sum(not label[s:e].any() for s, e in segments(pred))
    fn = len(events) - tp
    p, r, f1 = prf(tp, fp, fn)
    return {"n_events": len(events), "tp": tp, "fp": fp, "fn": fn,
            "precision": p, "recall": r, "f1": f1}


def forecast_metrics(y, y_hat):
    err = y - y_hat
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean()))}


def evaluate_file(model, f, cfg):
    """파일 하나: val로 임계값 → test 판정 → 점수 계산. 그림에 필요한 배열도 함께 반환."""
    (Xv, yv, _), (Xt, yt, tt) = f["val"], f["test"]
    out_v, out_t = model.predict(Xv), model.predict(Xt)

    score_v = smooth(anomaly_score(model.kind, Xv, yv, out_v), cfg["detect"])
    score_t = smooth(anomaly_score(model.kind, Xt, yt, out_t), cfg["detect"])
    threshold = fit_threshold(score_v, cfg["detect"])
    pred = detect(score_t, threshold)
    label = f["label"][tt]

    row = {"file": Path(f["name"]).stem}
    if model.kind == "forecast":
        row.update(forecast_metrics(yt, out_t))
    row.update(threshold=threshold, **event_metrics(pred, label), flag_rate=float(pred.mean()))
    arrays = dict(t=tt, y=yt, out=out_t, score=score_t, threshold=threshold, pred=pred, label=label)
    return row, arrays


def total_row(rows):
    """8개 파일 합계: TP/FP/FN은 더해서 P/R/F1 계산, MAE/RMSE/flag_rate는 파일 평균."""
    df = pd.DataFrame(rows)
    tp, fp, fn = (int(df[c].sum()) for c in ("tp", "fp", "fn"))
    p, r, f1 = prf(tp, fp, fn)
    total = {"file": "TOTAL", "n_events": int(df["n_events"].sum()),
             "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1,
             "flag_rate": df["flag_rate"].mean()}
    for c in ("mae", "rmse"):
        if c in df:
            total[c] = df[c].mean()
    return total


def run(model_name, cfg):
    set_seed(cfg["seed"])
    d = cfg["data"]
    model = build_model(model_name, window=d["window"], horizon=d["horizon"])
    if model.trainable:
        raise NotImplementedError(f"'{model_name}' needs training (train.py, Step 4).")

    fig_dir = FIGURES_DIR / model_name
    fig_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, f in load_dataset(cfg).items():
        row, arrays = evaluate_file(model, f, cfg)
        rows.append(row)
        plot_detection(f, arrays, model.kind, title=f"{model_name} | {row['file']}",
                       path=fig_dir / f"{row['file']}.png")

    df = pd.DataFrame(rows + [total_row(rows)])
    cols = ["file", "mae", "rmse", "threshold", "n_events", "tp", "fp", "fn",
            "precision", "recall", "f1", "flag_rate"]
    df = df[[c for c in cols if c in df]]
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out = METRICS_DIR / f"{model_name}.csv"
    df.to_csv(out, index=False, float_format="%.4f")
    return df, out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    df, out = run(args.model, load_config(args.config))
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nsaved {out.relative_to(ROOT)}  and  results/figures/{args.model}/")
