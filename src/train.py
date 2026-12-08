"""학습: 파일마다 모델을 따로 학습한다 (Hundman et al. 2018이 채널마다 모델을 학습한 방식).

    python -m src.train --model lstm
    python -m src.train --model rnn --seed 1
    python -m src.train --model lstm --set model.revin=false --tag norevin   # ablation

- 손실: MSE. 정답은 모델 종류에 따라 다음 h개 값(forecast) 또는 입력 윈도우 자체(reconstruct)
- 최적화: Adam, gradient norm clipping (기울기 폭발 방지, 강의 슬라이드 58-59)
- early stopping: val 손실(이상 구간을 뺀 정상 윈도우)이 patience epoch 동안 나아지지 않으면 중단,
  가장 좋았던 epoch의 가중치로 되돌림
- 설정: configs/default.yaml 의 model, train

출력
    results/checkpoints/<run>/<file>.pt          가중치 (git에 올리지 않음)
    results/metrics/train_logs/<run>/<file>.csv  epoch별 train/val 손실
    results/figures/<run>/loss_<file>.png        손실 곡선 (overfitting 확인용)
"""
import argparse
import copy
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import load_dataset
from src.models import build_model
from src.utils import ROOT, load_config, set_seed
from src.visualize import plot_losses

CKPT_DIR = ROOT / "results" / "checkpoints"
LOG_DIR = ROOT / "results" / "metrics" / "train_logs"
FIGURES_DIR = ROOT / "results" / "figures"


def run_name(model_name, cfg, seed=None, untrained=False, tag=""):
    """결과 폴더·파일 이름. tag가 있으면 _<tag> (ablation), 학습하지 않은 모델이면 _untrained,
    기본 seed가 아니면 _seed<n>."""
    name = model_name + (f"_{tag}" if tag else "") + ("_untrained" if untrained else "")
    if seed is not None and seed != cfg["seed"]:
        name += f"_seed{seed}"
    return name


def ckpt_path(run, file_name):
    return CKPT_DIR / run / f"{Path(file_name).stem}.pt"


def _target(model, X, y):
    return y if model.kind == "forecast" else X


@torch.no_grad()
def _eval_loss(model, X, y, loss_fn, batch_size=4096):
    model.eval()
    total = 0.0
    for i in range(0, len(X), batch_size):
        xb, yb = X[i:i + batch_size], y[i:i + batch_size]
        total += loss_fn(model(xb), _target(model, xb, yb)).item() * len(xb)
    return total / len(X)


def train_file(model_name, f, cfg, seed):
    """파일 하나에 대해 학습. 반환: (가장 좋은 val 손실의 모델, epoch별 손실 DataFrame)"""
    set_seed(seed)
    d, t = cfg["data"], cfg["train"]
    model = build_model(model_name, window=d["window"], horizon=d["horizon"], **cfg["model"])

    Xtr, ytr, _ = (torch.as_tensor(a, dtype=torch.float32) for a in f["train"])
    Xv, yv, _ = (torch.as_tensor(a, dtype=torch.float32) for a in f["val"])
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=t["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    loss_fn = nn.MSELoss()

    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, t["max_epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), _target(model, xb, yb))
            loss.backward()
            if t["grad_clip"] > 0:
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            total += loss.item() * len(xb)
        val = _eval_loss(model, Xv, yv, loss_fn)
        history.append({"epoch": epoch, "train_loss": total / len(Xtr), "val_loss": val})

        if val < best:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= t["patience"]:
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def run(model_name, cfg, seed, tag=""):
    d = cfg["data"]
    if not build_model(model_name, window=d["window"], horizon=d["horizon"]).trainable:
        raise ValueError(f"'{model_name}' does not need training. run: python -m src.evaluate --model {model_name}")
    run = run_name(model_name, cfg, seed, tag=tag)
    summary = []
    for name, f in load_dataset(cfg).items():
        model, hist = train_file(model_name, f, cfg, seed)
        stem = Path(name).stem

        path = ckpt_path(run, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)

        (LOG_DIR / run).mkdir(parents=True, exist_ok=True)
        hist.to_csv(LOG_DIR / run / f"{stem}.csv", index=False, float_format="%.6f")
        (FIGURES_DIR / run).mkdir(parents=True, exist_ok=True)
        plot_losses(hist, title=f"{run} | {stem}", path=FIGURES_DIR / run / f"loss_{stem}.png")

        best = hist.loc[hist["val_loss"].idxmin()]
        summary.append({"file": stem, "epochs": len(hist), "best_epoch": int(best["epoch"]),
                        "train_loss": best["train_loss"], "val_loss": best["val_loss"]})
        print(f"{stem:<38} epochs {len(hist):>3}  best {int(best['epoch']):>3}  "
              f"train {best['train_loss']:.4f}  val {best['val_loss']:.4f}", flush=True)
    return pd.DataFrame(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=None, help="기본값: config의 seed")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="config 덮어쓰기, 예: model.revin=false data.window=96")
    parser.add_argument("--tag", default="", help="결과 이름에 붙일 표시 (ablation 구분용)")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    seed = cfg["seed"] if args.seed is None else args.seed
    run(args.model, cfg, seed, args.tag)
    print(f"\nsaved results/checkpoints/{run_name(args.model, cfg, seed, tag=args.tag)}/")
