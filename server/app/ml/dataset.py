"""Dataset management for both legacy 15-dim CSV and enhanced 94-dim JSONL store."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

from app.core.labels import VALID_LABEL_IDS
from app.ml.features import ENHANCED_DIM, LEGACY_DIM, extract_enhanced94_features

REPO_ROOT = Path(__file__).resolve().parents[3]
LEGACY_CSV_PATH = REPO_ROOT / "KNN" / "dataset.csv"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DATASET_V2_PATH = DATA_DIR / "dataset_v2.jsonl"
MODEL_WEIGHTS_PATH = DATA_DIR / "model_weights.json"


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def load_legacy_dataset(csv_path: Path = LEGACY_CSV_PATH) -> Tuple[np.ndarray, np.ndarray]:
    """Load and clean legacy KNN/dataset.csv (removes blank rows and invalid rows)."""
    if not csv_path.exists():
        return np.empty((0, LEGACY_DIM), dtype=np.float32), np.empty((0,), dtype=np.int64)

    X_rows: List[List[float]] = []
    y_rows: List[int] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) != LEGACY_DIM + 1:
                continue
            try:
                vals = [float(v) for v in row]
            except ValueError:
                continue
            if any(math.isnan(v) or math.isinf(v) for v in vals):
                continue
            label_id = int(round(vals[-1]))
            if label_id not in VALID_LABEL_IDS:
                continue
            X_rows.append(vals[:-1])
            y_rows.append(label_id)

    if not X_rows:
        return np.empty((0, LEGACY_DIM), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.asarray(X_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int64)


def append_v2_samples(
    label_id: int,
    landmarks_list: List[List[List[float]]],
    dataset_path: Path = DATASET_V2_PATH,
) -> int:
    """Extract 94-dim features from raw 21x3 landmarks and append to dataset_v2.jsonl."""
    if label_id not in VALID_LABEL_IDS:
        raise ValueError(f"Invalid label_id: {label_id}")

    ensure_data_dir()
    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with dataset_path.open("a", encoding="utf-8") as f:
        for landmarks in landmarks_list:
            feats = extract_enhanced94_features(landmarks)
            record = {
                "label": label_id,
                "features": [round(float(x), 6) for x in feats.tolist()],
            }
            f.write(json.dumps(record) + "\n")
            count += 1
    return count


def load_v2_dataset(dataset_path: Path = DATASET_V2_PATH) -> Tuple[np.ndarray, np.ndarray]:
    """Load 94-dim samples from dataset_v2.jsonl."""
    if not dataset_path.exists():
        return np.empty((0, ENHANCED_DIM), dtype=np.float32), np.empty((0,), dtype=np.int64)

    X_rows: List[List[float]] = []
    y_rows: List[int] = []
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                feats = rec["features"]
                label_id = int(rec["label"])
                if len(feats) != ENHANCED_DIM or label_id not in VALID_LABEL_IDS:
                    continue
                X_rows.append([float(x) for x in feats])
                y_rows.append(label_id)
            except (KeyError, ValueError, TypeError, json.JSONDecodeError):
                continue

    if not X_rows:
        return np.empty((0, ENHANCED_DIM), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.asarray(X_rows, dtype=np.float32), np.asarray(y_rows, dtype=np.int64)


def delete_v2_samples_for_label(label_id: int, dataset_path: Path = DATASET_V2_PATH) -> int:
    """Remove all v2 samples belonging to `label_id`. Returns number of deleted rows."""
    if not dataset_path.exists():
        return 0

    kept: List[str] = []
    deleted = 0
    with dataset_path.open("r", encoding="utf-8") as f:
        for line in f:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
                if int(rec.get("label", -1)) == label_id:
                    deleted += 1
                    continue
            except (ValueError, json.JSONDecodeError):
                continue
            kept.append(stripped)

    with dataset_path.open("w", encoding="utf-8") as f:
        for row in kept:
            f.write(row + "\n")
    return deleted


def get_label_counts(
    legacy_path: Path = LEGACY_CSV_PATH,
    v2_path: Path = DATASET_V2_PATH,
) -> Dict[str, Dict[int, int]]:
    """Return sample counts per label for both legacy and v2 datasets."""
    _, y_leg = load_legacy_dataset(legacy_path)
    _, y_v2 = load_v2_dataset(v2_path)
    return {
        "legacy15": dict(Counter(int(y) for y in y_leg)),
        "enhanced94": dict(Counter(int(y) for y in y_v2)),
    }
