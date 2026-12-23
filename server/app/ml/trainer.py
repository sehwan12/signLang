"""MLP model trainer with Stratified K-Fold CV and JSON weight export for browser inference."""
from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.core.labels import LABEL_BY_ID
from app.ml.dataset import (
    DATASET_V2_PATH,
    LEGACY_CSV_PATH,
    MODEL_WEIGHTS_PATH,
    ensure_data_dir,
    load_legacy_dataset,
    load_v2_dataset,
)

FeatureMode = Literal["legacy15", "enhanced94"]


def _build_pipeline(feature_mode: FeatureMode, n_samples: int) -> Pipeline:
    hidden = (128, 64) if feature_mode == "enhanced94" else (64, 32)
    max_iter = 500 if n_samples < 3000 else 300
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=hidden,
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    batch_size=min(32, max(8, n_samples // 10)),
                    learning_rate_init=1e-3,
                    max_iter=max_iter,
                    early_stopping=False,
                    random_state=42,
                ),
            ),
        ]
    )


def _compute_top_confusions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[int],
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    pairs: List[Tuple[int, int, int]] = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), classes[i], classes[j]))
    pairs.sort(reverse=True)
    result = []
    for count, true_id, pred_id in pairs[:top_k]:
        result.append(
            {
                "true_label": LABEL_BY_ID[true_id].symbol if true_id in LABEL_BY_ID else str(true_id),
                "pred_label": LABEL_BY_ID[pred_id].symbol if pred_id in LABEL_BY_ID else str(pred_id),
                "count": count,
            }
        )
    return result


def train_and_export(
    mode: Literal["auto", "legacy15", "enhanced94"] = "auto",
    legacy_path: Path = LEGACY_CSV_PATH,
    v2_path: Path = DATASET_V2_PATH,
    output_path: Path = MODEL_WEIGHTS_PATH,
) -> Dict[str, Any]:
    """Train StandardScaler + MLPClassifier and export lightweight JSON weights."""
    X_v2, y_v2 = load_v2_dataset(v2_path)
    X_leg, y_leg = load_legacy_dataset(legacy_path)

    selected_mode: FeatureMode
    if mode == "enhanced94":
        if len(set(y_v2.tolist())) < 2:
            raise ValueError("enhanced94 모드 학습에는 최소 2개 이상의 라벨 샘플이 필요합니다.")
        X, y, selected_mode = X_v2, y_v2, "enhanced94"
    elif mode == "legacy15":
        if len(set(y_leg.tolist())) < 2:
            raise ValueError("legacy15 데이터셋이 비어 있거나 라벨이 2개 미만입니다.")
        X, y, selected_mode = X_leg, y_leg, "legacy15"
    else:
        # auto: prefer enhanced94 if at least 2 classes exist with >= 5 samples each
        v2_counts = Counter(int(v) for v in y_v2)
        eligible_v2 = [k for k, c in v2_counts.items() if c >= 5]
        if len(eligible_v2) >= 2:
            mask = np.isin(y_v2, eligible_v2)
            X, y, selected_mode = X_v2[mask], y_v2[mask], "enhanced94"
        elif len(set(y_leg.tolist())) >= 2:
            X, y, selected_mode = X_leg, y_leg, "legacy15"
        else:
            raise ValueError("학습 가능한 데이터셋이 없습니다.")

    class_counts = Counter(int(v) for v in y)
    min_class_samples = min(class_counts.values())
    classes = sorted(class_counts.keys())

    # Cross-validation evaluation when enough samples exist
    cv_accuracy: float | None = None
    top_confusions: List[Dict[str, Any]] = []
    if min_class_samples >= 2:
        n_splits = min(5, min_class_samples)
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_pipe = _build_pipeline(selected_mode, len(y))
        y_pred = cross_val_predict(cv_pipe, X, y, cv=cv)
        cv_accuracy = round(float(accuracy_score(y, y_pred)), 4)
        top_confusions = _compute_top_confusions(y, y_pred, classes)

    # Fit final model on full dataset
    pipe = _build_pipeline(selected_mode, len(y))
    pipe.fit(X, y)

    scaler: StandardScaler = pipe.named_steps["scaler"]
    mlp: MLPClassifier = pipe.named_steps["mlp"]
    train_acc = round(float(accuracy_score(y, pipe.predict(X))), 4)

    # Compute per-class feature centroids and standard deviations for explainable posture coaching
    class_stats: Dict[str, Dict[str, Any]] = {}
    for cls_id in mlp.classes_.tolist():
        cls_int = int(cls_id)
        cls_X = X[y == cls_int]
        cls_mean = np.mean(cls_X, axis=0)
        cls_std = np.maximum(np.std(cls_X, axis=0), 1e-3)
        class_stats[str(cls_int)] = {
            "count": int(len(cls_X)),
            "mean": [round(float(v), 6) for v in cls_mean.tolist()],
            "std": [round(float(v), 6) for v in cls_std.tolist()],
        }

    payload: Dict[str, Any] = {
        "version": datetime.now(timezone.utc).isoformat(),
        "feature_mode": selected_mode,
        "input_dim": int(X.shape[1]),
        "classes": [int(c) for c in mlp.classes_.tolist()],
        "class_symbols": [
            LABEL_BY_ID[int(c)].symbol if int(c) in LABEL_BY_ID else str(c)
            for c in mlp.classes_.tolist()
        ],
        "class_stats": class_stats,
        "scaler": {
            "mean": [round(float(v), 6) for v in scaler.mean_.tolist()],
            "scale": [round(float(v), 6) for v in scaler.scale_.tolist()],
        },
        "mlp": {
            "activation": "relu",
            "coefs": [
                [[round(float(x), 6) for x in row] for row in w.tolist()]
                for w in mlp.coefs_
            ],
            "intercepts": [
                [round(float(x), 6) for x in b.tolist()]
                for b in mlp.intercepts_
            ],
        },
        "metrics": {
            "sample_count": int(len(y)),
            "num_classes": len(classes),
            "train_accuracy": train_acc,
            "cv_accuracy": cv_accuracy,
            "top_confusions": top_confusions,
        },
    }

    ensure_data_dir()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def load_or_bootstrap_weights(
    weights_path: Path = MODEL_WEIGHTS_PATH,
    legacy_path: Path = LEGACY_CSV_PATH,
    v2_path: Path = DATASET_V2_PATH,
) -> Dict[str, Any]:
    """Load existing model_weights.json or train an initial model automatically."""
    if weights_path.exists():
        data = json.loads(weights_path.read_text(encoding="utf-8"))
        if "class_stats" in data and data["class_stats"]:
            return data
    return train_and_export(
        mode="auto",
        legacy_path=legacy_path,
        v2_path=v2_path,
        output_path=weights_path,
    )
