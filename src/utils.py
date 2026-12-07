"""공통 유틸: 시드 고정, config 로드, 경로 관리, 구간 찾기."""
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def segments(mask):
    """bool 배열에서 연속으로 True인 구간 목록 [(시작, 끝+1), ...]. 이상 구간·판정 덩어리 찾기에 사용."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2], edges[1::2]))
