"""Unit & integration tests for SignLang v2 ML pipeline and FastAPI endpoints."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.ml.dataset import (
    LEGACY_CSV_PATH,
    append_v2_samples,
    delete_v2_samples_for_label,
    load_legacy_dataset,
    load_v2_dataset,
)
from app.ml.features import (
    ENHANCED_DIM,
    LEGACY_DIM,
    extract_enhanced94_features,
    extract_legacy15_features,
)
from app.ml.trainer import train_and_export


def _synthetic_open_hand() -> np.ndarray:
    """Create a synthetic 21x3 hand facing the camera (+Z normal)."""
    pts = np.zeros((21, 3), dtype=np.float64)
    # Wrist at origin
    pts[0] = [0.0, 0.0, 0.0]
    # Thumb
    pts[1], pts[2], pts[3], pts[4] = [-0.2, -0.1, 0.0], [-0.35, -0.25, 0.0], [-0.45, -0.4, 0.0], [-0.55, -0.5, 0.0]
    # Index
    pts[5], pts[6], pts[7], pts[8] = [-0.15, -0.5, 0.0], [-0.15, -0.75, 0.0], [-0.15, -0.95, 0.0], [-0.15, -1.1, 0.0]
    # Middle
    pts[9], pts[10], pts[11], pts[12] = [0.0, -0.55, 0.0], [0.0, -0.82, 0.0], [0.0, -1.05, 0.0], [0.0, -1.2, 0.0]
    # Ring
    pts[13], pts[14], pts[15], pts[16] = [0.15, -0.5, 0.0], [0.15, -0.75, 0.0], [0.15, -0.95, 0.0], [0.15, -1.1, 0.0]
    # Pinky
    pts[17], pts[18], pts[19], pts[20] = [0.3, -0.42, 0.0], [0.32, -0.62, 0.0], [0.34, -0.78, 0.0], [0.36, -0.9, 0.0]
    return pts


def test_feature_dimensions_and_orientation_sensitivity():
    front = _synthetic_open_hand()
    # Flip hand front-to-back (rotate 180 deg around Y axis: x -> -x, z -> -z)
    back = front.copy()
    back[:, 0] *= -1.0
    back[:, 2] *= -1.0

    # Legacy 15 angles are rotation/mirror invariant -> almost identical!
    leg_front = extract_legacy15_features(front)
    leg_back = extract_legacy15_features(back)
    assert leg_front.shape == (LEGACY_DIM,)
    assert np.allclose(leg_front, leg_back, atol=1e-4)

    # Enhanced 94 features capture palm normal inversion (distinguishes ㅏ vs ㅗ)
    enh_front = extract_enhanced94_features(front)
    enh_back = extract_enhanced94_features(back)
    assert enh_front.shape == (ENHANCED_DIM,)
    # Palm normal vector is at indices [15:18]; Z component flips sign
    assert np.sign(enh_front[17]) == -np.sign(enh_back[17])
    assert abs(enh_front[17] - enh_back[17]) > 1.5


def test_scale_and_translation_invariance():
    base = _synthetic_open_hand()
    transformed = base * 2.5 + np.array([10.0, -4.0, 3.0])
    f1 = extract_enhanced94_features(base)
    f2 = extract_enhanced94_features(transformed)
    assert np.allclose(f1, f2, atol=1e-5)


def test_legacy_dataset_cleaning():
    X, y = load_legacy_dataset(LEGACY_CSV_PATH)
    assert X.shape == (659, LEGACY_DIM)
    assert y.shape == (659,)
    assert len(set(y.tolist())) == 33


def test_v2_dataset_and_mlp_training(tmp_path: Path):
    v2_path = tmp_path / "dataset_v2.jsonl"
    weights_path = tmp_path / "weights.json"

    rng = np.random.default_rng(7)
    front = _synthetic_open_hand()
    back = front.copy()
    back[:, 0] *= -1.0

    # Simulate ㅏ (18) vs ㅗ (22)
    samples_a = [(front + rng.normal(0, 0.01, front.shape)).tolist() for _ in range(12)]
    samples_o = [(back + rng.normal(0, 0.01, back.shape)).tolist() for _ in range(12)]

    assert append_v2_samples(18, samples_a, dataset_path=v2_path) == 12
    assert append_v2_samples(22, samples_o, dataset_path=v2_path) == 12

    X, y = load_v2_dataset(v2_path)
    assert X.shape == (24, ENHANCED_DIM)

    payload = train_and_export(
        mode="enhanced94",
        v2_path=v2_path,
        output_path=weights_path,
    )
    assert payload["feature_mode"] == "enhanced94"
    assert payload["input_dim"] == ENHANCED_DIM
    assert payload["metrics"]["cv_accuracy"] >= 0.95
    assert weights_path.exists()

    # Delete label 22 and verify
    deleted = delete_v2_samples_for_label(22, dataset_path=v2_path)
    assert deleted == 12
    X2, y2 = load_v2_dataset(v2_path)
    assert X2.shape == (12, ENHANCED_DIM)


def test_api_endpoints():
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_labels = client.get("/api/labels")
    assert r_labels.status_code == 200
    assert len(r_labels.json()["labels"]) == 39

    r_weights = client.get("/api/model/weights")
    assert r_weights.status_code == 200
    w = r_weights.json()
    assert w["input_dim"] in (LEGACY_DIM, ENHANCED_DIM)
    assert len(w["mlp"]["coefs"]) >= 2
    assert "class_stats" in w and len(w["class_stats"]) == len(w["classes"])
    sample_stat = next(iter(w["class_stats"].values()))
    assert len(sample_stat["mean"]) == w["input_dim"]
    assert len(sample_stat["std"]) == w["input_dim"]
    assert all(s > 0 for s in sample_stat["std"])

    r_corr = client.post("/api/correct", json={"text": "  안녕   하세요  "})
    assert r_corr.status_code == 200
    assert r_corr.json()["corrected"] == "안녕 하세요"
