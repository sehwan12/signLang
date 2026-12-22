"""Feature extraction for 21 MediaPipe hand landmarks.

MUST stay mathematically identical to `web/src/core/features.ts`.
Supports two feature modes:
- `legacy15`: 15 joint flexion angles in degrees (compatible with KNN/dataset.csv)
- `enhanced94`: 15 angles + 3 palm normal + 6 hand orientation + 60 normalized relative coords + 10 fingertip distances
"""
from __future__ import annotations

from typing import Sequence
import numpy as np

EPS = 1e-8

# Bone definitions (20 bones from 21 landmarks)
V1_IDX = [0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
V2_IDX = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]

# 15 angle pairs matching legacy DetectKNN.py
COMPARE_V1 = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 16, 17]
COMPARE_V2 = [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19]

FINGERTIP_INDICES = [4, 8, 12, 16, 20]

LEGACY_DIM = 15
ENHANCED_DIM = 94


def _safe_normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < EPS:
        return np.zeros_like(vec, dtype=np.float64)
    return vec / norm


def _to_joint_array(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.shape != (21, 3):
        raise ValueError(f"Expected landmarks shape (21, 3), got {arr.shape}")
    return arr


def extract_legacy15_features(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Extract the 15 bone-to-bone flexion angles in degrees (matching legacy KNN/dataset.csv)."""
    joint = _to_joint_array(landmarks)
    v = joint[V2_IDX] - joint[V1_IDX]
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    v = np.where(norms > EPS, v / np.maximum(norms, EPS), 0.0)

    dots = np.einsum("nt,nt->n", v[COMPARE_V1], v[COMPARE_V2])
    dots = np.clip(dots, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(dots))
    return angles_deg.astype(np.float32)


def extract_enhanced94_features(landmarks: Sequence[Sequence[float]]) -> np.ndarray:
    """Extract 94-dimensional orientation-aware features.

    Layout:
      [0:15]   15 joint angles normalized to [0, 1] (radians / pi)
      [15:18]  3D palm normal unit vector: normalize((p5 - p0) x (p17 - p0))
      [18:21]  3D hand up-axis unit vector: normalize(p9 - p0)
      [21:24]  3D hand across-axis unit vector: normalize(p17 - p5)
      [24:84]  60 normalized 3D relative coordinates of landmarks 1..20 w.r.t wrist (p0) / palm_scale
      [84:94]  10 pairwise normalized distances between the 5 fingertips [4, 8, 12, 16, 20]
    """
    joint = _to_joint_array(landmarks)

    # 1. 15 joint angles normalized to [0, 1]
    angles_deg = extract_legacy15_features(joint).astype(np.float64)
    angles_norm = angles_deg / 180.0

    # 2. Palm normal vector (distinguishes front vs back of hand, e.g., ㅏ vs ㅗ)
    v_index = joint[5] - joint[0]
    v_pinky = joint[17] - joint[0]
    palm_normal = _safe_normalize(np.cross(v_index, v_pinky))

    # 3. Hand orientation basis vectors (distinguishes up/down/left/right, e.g., ㄱ vs ㄴ)
    hand_up = _safe_normalize(joint[9] - joint[0])
    hand_across = _safe_normalize(joint[17] - joint[5])

    # Scale reference: distance from wrist(0) to middle MCP(9)
    palm_scale = float(np.linalg.norm(joint[9] - joint[0]))
    if palm_scale < EPS:
        palm_scale = 1.0

    # 4. Normalized 3D relative coordinates for landmarks 1..20 (60 dims)
    rel_coords = ((joint[1:] - joint[0]) / palm_scale).reshape(-1)

    # 5. Pairwise fingertip distances (10 dims)
    tip_dists = []
    for i in range(len(FINGERTIP_INDICES)):
        for j in range(i + 1, len(FINGERTIP_INDICES)):
            p_i = joint[FINGERTIP_INDICES[i]]
            p_j = joint[FINGERTIP_INDICES[j]]
            tip_dists.append(float(np.linalg.norm(p_i - p_j)) / palm_scale)

    features = np.concatenate(
        [
            angles_norm,
            palm_normal,
            hand_up,
            hand_across,
            rel_coords,
            np.asarray(tip_dists, dtype=np.float64),
        ]
    )
    assert features.shape == (ENHANCED_DIM,)
    return features.astype(np.float32)
