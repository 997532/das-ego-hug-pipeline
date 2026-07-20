"""Small geometry helpers shared by data-pipeline tools."""

from __future__ import annotations

import numpy as np


def project_points(
    points: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project camera-frame 3D points and return ``(uv, valid)``.

    Invalid or non-positive-depth points receive NaN image coordinates.
    """
    points = np.asarray(points, dtype=np.float64)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points 必须是 (N,3)，实际 {points.shape}")

    z = points[:, 2]
    valid = np.isfinite(points).all(axis=1) & (z > 1e-6)
    uv = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    uv[valid, 0] = K[0, 0] * points[valid, 0] / z[valid] + K[0, 2]
    uv[valid, 1] = K[1, 1] * points[valid, 1] / z[valid] + K[1, 2]
    return uv, valid
