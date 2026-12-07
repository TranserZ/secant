"""데이터 파이프라인: NAB CSV/라벨 로드, 시간순 분할, 정규화, 슬라이딩 윈도우 생성."""
import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"
LABEL_FILE = RAW_DIR / "labels" / "combined_windows.json"


def load_windows():
    """내려받은 파일별 이상 구간을 읽는다.

    반환: {'realAWSCloudwatch/ec2_cpu_utilization_24ae8d.csv': [(시작, 끝), ...], ...}
          시작·끝은 pd.Timestamp. data/raw/ 에 CSV가 있는 파일만 포함한다.
    """
    windows = json.loads(LABEL_FILE.read_text())
    return {name: [(pd.Timestamp(s), pd.Timestamp(e)) for s, e in wins]
            for name, wins in sorted(windows.items())
            if (RAW_DIR / name).exists()}


def load_series(name):
    """NAB CSV 하나를 DataFrame(timestamp, value)으로 읽는다."""
    return pd.read_csv(RAW_DIR / name, parse_dates=["timestamp"])


def anomaly_mask(df, wins):
    """각 시점이 이상 구간 안에 있으면 True인 bool Series."""
    mask = pd.Series(False, index=df.index)
    for start, end in wins:
        mask |= df["timestamp"].between(start, end)
    return mask
