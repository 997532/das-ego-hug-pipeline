#!/usr/bin/env python3
"""Robust multi-joint RGB-D alignment for a HaMeR MANO prediction.

Why this stage exists
---------------------
A single palm-depth anchor plus global scale/translation is often insufficient:
HaMeR's full-frame overlay is rendered with a near-orthographic virtual camera,
while DAS-Ego uses a calibrated perspective camera. This script samples depth
around multiple HaMeR joint projections and robustly fits a 3D similarity
transform with RANSAC.

It keeps the HaMeR articulation fixed and estimates:
    metric_points = scale * R_adjust @ hamer_points + translation

This fixed version strictly enforces ``--max-adjust-rotation-deg`` during both
RANSAC and the subsequent robust inlier refit.

The adjustment rotation is limited because HaMeR has already predicted the
global hand orientation.

Example
-------
python tools/align_mano_multijoint_depth.py \
  event_samples/event_000_mouse \
  --frame 001085
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PALM_JOINTS = np.asarray([0, 5, 9, 13, 17], dtype=np.int64)


def _scalar(value: Any) -> float:
    return float(np.asarray(value).reshape(-1)[0])


def _project(
    points: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    z = points[:, 2]
    valid = np.isfinite(points).all(axis=1) & (z > 1e-6)
    uv = np.full((points.shape[0], 2), np.nan, dtype=np.float64)
    uv[valid, 0] = K[0, 0] * points[valid, 0] / z[valid] + K[0, 2]
    uv[valid, 1] = K[1, 1] * points[valid, 1] / z[valid] + K[1, 2]
    return uv, valid


def _unproject(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    return np.array(
        [
            (u - K[0, 2]) * z / K[0, 0],
            (v - K[1, 2]) * z / K[1, 1],
            z,
        ],
        dtype=np.float64,
    )


def _virtual_projection(
    points_root: np.ndarray,
    translation: np.ndarray,
    focal: float,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    K_virtual = np.array(
        [
            [focal, 0.0, width / 2.0],
            [0.0, focal, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return _project(points_root + translation[None, :], K_virtual)


def _read_anchor_from_previous(
    candidate_dir: Path,
    target_uv: np.ndarray,
) -> tuple[tuple[float, float], float | None]:
    report_paths = [
        candidate_dir / "metric_alignment_refined" / "refined_report.json",
        candidate_dir / "metric_alignment" / "alignment_report.json",
    ]
    for path in report_paths:
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            anchor = report.get("anchor_uv")
            depth = report.get("observed_palm_depth_m")
            if anchor is not None:
                return (float(anchor[0]), float(anchor[1])), (
                    float(depth) if depth is not None else None
                )

    palm_uv = np.nanmean(target_uv[PALM_JOINTS], axis=0)
    return (float(palm_uv[0]), float(palm_uv[1])), None


def _depth_values(
    depth_mm: np.ndarray,
    u: float,
    v: float,
    radius: int,
    min_depth_m: float,
    max_depth_m: float,
) -> np.ndarray:
    x = int(round(u))
    y = int(round(v))
    x0 = max(0, x - radius)
    x1 = min(depth_mm.shape[1], x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(depth_mm.shape[0], y + radius + 1)

    patch = depth_mm[y0:y1, x0:x1].astype(np.float64) / 1000.0
    values = patch[
        np.isfinite(patch)
        & (patch >= min_depth_m)
        & (patch <= max_depth_m)
    ]
    return values


def _split_depth_clusters(
    values: np.ndarray,
    gap_m: float,
) -> list[np.ndarray]:
    if values.size == 0:
        return []
    values = np.sort(values)
    split_indices = np.where(np.diff(values) > gap_m)[0] + 1
    return [cluster for cluster in np.split(values, split_indices) if cluster.size]


def _select_joint_depth(
    values: np.ndarray,
    anchor_depth: float,
    depth_band_m: float,
    cluster_gap_m: float,
    min_samples: int,
) -> tuple[float, int] | None:
    if values.size < min_samples:
        return None

    near = values[np.abs(values - anchor_depth) <= depth_band_m]
    if near.size >= min_samples:
        values = near

    clusters = _split_depth_clusters(values, cluster_gap_m)
    candidates = [cluster for cluster in clusters if cluster.size >= min_samples]
    if not candidates:
        return None

    def score(cluster: np.ndarray) -> float:
        median = float(np.median(cluster))
        # Prefer the depth layer nearest the palm while rewarding stable clusters.
        return abs(median - anchor_depth) - 0.0005 * min(cluster.size, 30)

    best = min(candidates, key=score)
    return float(np.median(best)), int(best.size)


def _umeyama_similarity(
    source: np.ndarray,
    target: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    if source.shape != target.shape or source.shape[0] < 3:
        raise ValueError("Umeyama 至少需要 3 组 3D 对应点")

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean

    if np.linalg.matrix_rank(source_centered) < 2:
        raise ValueError("源点退化，无法估计相似变换")

    covariance = target_centered.T @ source_centered / source.shape[0]
    U, singular_values, Vt = np.linalg.svd(covariance)

    correction = np.eye(3, dtype=np.float64)
    if np.linalg.det(U @ Vt) < 0:
        correction[-1, -1] = -1.0

    rotation = U @ correction @ Vt
    variance = float(np.mean(np.sum(source_centered**2, axis=1)))
    if variance < 1e-12:
        raise ValueError("源点方差过小")

    scale = float(
        np.sum(singular_values * np.diag(correction)) / variance
    )
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def _rotation_angle_deg(rotation: np.ndarray) -> float:
    value = (np.trace(rotation) - 1.0) / 2.0
    value = float(np.clip(value, -1.0, 1.0))
    return math.degrees(math.acos(value))


def _transform_points(
    points: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    return scale * (points @ rotation.T) + translation[None, :]


def _robust_refit(
    source: np.ndarray,
    target: np.ndarray,
    initial_inliers: np.ndarray,
    min_scale: float,
    max_scale: float,
    max_rotation_deg: float,
    initial_model: tuple[float, np.ndarray, np.ndarray],
    iterations: int = 4,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Refine inliers without ever violating scale/rotation constraints.

    The previous implementation checked ``max_rotation_deg`` inside RANSAC,
    but then performed an unconstrained Umeyama refit. That final refit could
    return a rotation larger than the user-requested limit. This version keeps
    the last valid constrained model whenever a refinement step would violate
    the limits.
    """
    inliers = initial_inliers.copy()
    best_scale, best_rotation, best_translation = initial_model
    best_inliers = inliers.copy()

    for _ in range(iterations):
        try:
            scale, rotation, translation = _umeyama_similarity(
                source[inliers],
                target[inliers],
            )
        except (ValueError, np.linalg.LinAlgError):
            break

        if not (min_scale <= scale <= max_scale):
            break
        if _rotation_angle_deg(rotation) > max_rotation_deg + 1e-6:
            break

        transformed = _transform_points(source, scale, rotation, translation)
        residuals = np.linalg.norm(transformed - target, axis=1)

        best_scale = scale
        best_rotation = rotation
        best_translation = translation
        best_inliers = inliers.copy()

        current = residuals[inliers]
        median = float(np.median(current))
        mad = float(np.median(np.abs(current - median)))
        threshold = max(0.018, median + 2.5 * max(1.4826 * mad, 0.003))
        new_inliers = residuals <= threshold

        if new_inliers.sum() < 4 or np.array_equal(new_inliers, inliers):
            break
        inliers = new_inliers

    # Try one final constrained fit on the latest inlier set. Reject it if it
    # breaks the limits and keep the last valid model instead.
    try:
        final_scale, final_rotation, final_translation = _umeyama_similarity(
            source[inliers],
            target[inliers],
        )
        final_valid = (
            min_scale <= final_scale <= max_scale
            and _rotation_angle_deg(final_rotation)
            <= max_rotation_deg + 1e-6
        )
        if final_valid:
            best_scale = final_scale
            best_rotation = final_rotation
            best_translation = final_translation
            best_inliers = inliers.copy()
    except (ValueError, np.linalg.LinAlgError):
        pass

    return (
        best_scale,
        best_rotation,
        best_translation,
        best_inliers,
    )


def _ransac_similarity(
    source: np.ndarray,
    target: np.ndarray,
    iterations: int,
    threshold_m: float,
    min_scale: float,
    max_scale: float,
    max_rotation_deg: float,
    seed: int,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    count = source.shape[0]
    if count < 4:
        raise RuntimeError("多关节深度有效点不足 4 个")

    best_score: tuple[int, float] | None = None
    best_model: tuple[
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ] | None = None

    sample_size = min(4, count)
    for _ in range(iterations):
        indices = rng.choice(count, size=sample_size, replace=False)
        try:
            scale, rotation, translation = _umeyama_similarity(
                source[indices],
                target[indices],
            )
        except (ValueError, np.linalg.LinAlgError):
            continue

        if not (min_scale <= scale <= max_scale):
            continue
        if _rotation_angle_deg(rotation) > max_rotation_deg:
            continue

        transformed = _transform_points(source, scale, rotation, translation)
        residuals = np.linalg.norm(transformed - target, axis=1)
        inliers = residuals <= threshold_m
        inlier_count = int(inliers.sum())
        if inlier_count < 4:
            continue

        median = float(np.median(residuals[inliers]))
        score = (inlier_count, -median)
        if best_score is None or score > best_score:
            best_score = score
            best_model = (scale, rotation, translation, inliers)

    if best_model is None:
        raise RuntimeError(
            "RANSAC 未找到可靠相似变换。可增大 --depth-band-m、"
            "--ransac-threshold-m 或 --max-adjust-rotation-deg。"
        )

    return _robust_refit(
        source,
        target,
        best_model[3],
        min_scale=min_scale,
        max_scale=max_scale,
        max_rotation_deg=max_rotation_deg,
        initial_model=(best_model[0], best_model[1], best_model[2]),
    )


def _draw_points(
    image: np.ndarray,
    uv: np.ndarray,
    color: tuple[int, int, int],
    radius: int,
) -> None:
    for point in uv:
        if not np.isfinite(point).all():
            continue
        x, y = int(round(point[0])), int(round(point[1]))
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            cv2.circle(image, (x, y), radius, color, -1, cv2.LINE_AA)


def _depth_preview(depth_mm: np.ndarray) -> np.ndarray:
    valid = depth_mm > 0
    normalized = np.zeros(depth_mm.shape, dtype=np.uint8)
    if valid.any():
        near = float(np.percentile(depth_mm[valid], 2))
        far = float(np.percentile(depth_mm[valid], 98))
        normalized[valid] = np.clip(
            (depth_mm[valid].astype(np.float32) - near)
            / max(far - near, 1.0)
            * 255.0,
            0,
            255,
        ).astype(np.uint8)
    preview = cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)
    preview[~valid] = 0
    return preview


def _overlay(
    rgb: np.ndarray,
    vertices_uv: np.ndarray,
    joints_uv: np.ndarray,
    target_uv: np.ndarray,
    observed_uv: np.ndarray,
    inlier_mask: np.ndarray,
    lines: list[str],
) -> np.ndarray:
    output = rgb.copy()

    for index, point in enumerate(vertices_uv):
        if index % 3 != 0 or not np.isfinite(point).all():
            continue
        x, y = int(round(point[0])), int(round(point[1]))
        if 0 <= x < output.shape[1] and 0 <= y < output.shape[0]:
            cv2.circle(output, (x, y), 1, (255, 190, 80), -1)

    _draw_points(output, target_uv, (0, 255, 255), 4)
    _draw_points(output, joints_uv, (0, 0, 255), 3)

    for index, point in enumerate(observed_uv):
        if not np.isfinite(point).all():
            continue
        color = (0, 255, 0) if inlier_mask[index] else (255, 0, 255)
        cv2.drawMarker(
            output,
            (int(round(point[0])), int(round(point[1]))),
            color,
            cv2.MARKER_CROSS,
            16,
            2,
            cv2.LINE_AA,
        )

    overlay = output.copy()
    box_height = 32 + 29 * len(lines)
    cv2.rectangle(overlay, (0, 0), (980, box_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.58, output, 0.42, 0, output)

    for index, line in enumerate(lines):
        cv2.putText(
            output,
            line,
            (18, 29 + index * 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_dir", type=Path)
    parser.add_argument(
        "--frame",
        required=True,
        help="需要进行 RGB-D 米制对齐的抓取帧",
    )
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument("--anchor-u", type=float, default=None)
    parser.add_argument("--anchor-v", type=float, default=None)
    parser.add_argument("--depth-radius", type=int, default=6)
    parser.add_argument("--anchor-radius", type=int, default=9)
    parser.add_argument("--depth-band-m", type=float, default=0.16)
    parser.add_argument("--cluster-gap-m", type=float, default=0.015)
    parser.add_argument("--min-depth-samples", type=int, default=3)
    parser.add_argument("--min-depth-m", type=float, default=0.1)
    parser.add_argument("--max-depth-m", type=float, default=3.0)
    parser.add_argument("--ransac-iterations", type=int, default=3000)
    parser.add_argument("--ransac-threshold-m", type=float, default=0.028)
    parser.add_argument("--min-scale", type=float, default=0.55)
    parser.add_argument("--max-scale", type=float, default=1.35)
    parser.add_argument(
        "--max-adjust-rotation-deg",
        type=float,
        default=30.0,
    )
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    event_dir = args.event_dir.expanduser().resolve()
    frame = str(args.frame).zfill(6)
    candidate_dir = event_dir / "mano_candidates" / frame

    prediction_path = candidate_dir / "prediction_raw.npz"
    rgb_path = event_dir / "rgb" / f"{frame}_camera{args.camera}.jpg"
    if not rgb_path.exists():
        rgb_path = event_dir / "rgb" / f"{frame}_camera{args.camera}.png"
    depth_path = event_dir / "depth" / f"{frame}_camera{args.camera}.png"
    calib_path = event_dir / "calib" / f"camera{args.camera}.npz"

    for path in (prediction_path, rgb_path, depth_path, calib_path):
        if not path.exists():
            raise FileNotFoundError(path)

    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    depth_mm = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if rgb is None:
        raise IOError(f"读取 RGB 失败：{rgb_path}")
    if depth_mm is None:
        raise IOError(f"读取深度失败：{depth_path}")
    if depth_mm.dtype != np.uint16:
        raise TypeError(f"深度必须为 uint16，实际为 {depth_mm.dtype}")
    if rgb.shape[:2] != depth_mm.shape:
        raise ValueError("RGB 和深度尺寸不一致")

    with np.load(calib_path) as calibration:
        K = np.asarray(calibration["K"], dtype=np.float64).reshape(3, 3)

    with np.load(prediction_path) as prediction:
        vertices_root = np.asarray(
            prediction["pred_vertices_root"], dtype=np.float64
        ).reshape(-1, 3)
        joints_root = np.asarray(
            prediction["pred_keypoints_3d_root"], dtype=np.float64
        ).reshape(-1, 3)
        old_translation = np.asarray(
            prediction["pred_cam_t_full_approx"], dtype=np.float64
        ).reshape(3)
        old_focal = _scalar(prediction["hamer_assumed_focal_length_px"])
        global_orient = np.asarray(
            prediction["pred_global_orient_rotmat"], dtype=np.float64
        ).reshape(-1, 3, 3)[0]
        hand_pose = np.asarray(
            prediction["pred_hand_pose_rotmat"], dtype=np.float64
        ).reshape(-1, 3, 3)
        betas = np.asarray(prediction["pred_betas"], dtype=np.float64).reshape(-1)
        faces = np.asarray(prediction["mano_faces"])

    height, width = rgb.shape[:2]
    target_uv, target_valid = _virtual_projection(
        joints_root,
        old_translation,
        old_focal,
        width,
        height,
    )

    default_anchor, previous_depth = _read_anchor_from_previous(
        candidate_dir,
        target_uv,
    )
    if (args.anchor_u is None) != (args.anchor_v is None):
        raise ValueError("--anchor-u 和 --anchor-v 必须同时给出")
    anchor_uv = (
        (float(args.anchor_u), float(args.anchor_v))
        if args.anchor_u is not None
        else default_anchor
    )

    anchor_values = _depth_values(
        depth_mm,
        anchor_uv[0],
        anchor_uv[1],
        args.anchor_radius,
        args.min_depth_m,
        args.max_depth_m,
    )
    if anchor_values.size < 5:
        raise RuntimeError("掌心锚点附近有效深度不足")
    anchor_depth = (
        float(previous_depth)
        if previous_depth is not None
        else float(np.median(anchor_values))
    )

    observed_points: list[np.ndarray] = []
    source_points: list[np.ndarray] = []
    observed_uv_list: list[np.ndarray] = []
    joint_indices: list[int] = []
    depth_counts: list[int] = []
    joint_depths: list[float] = []

    for joint_index, uv in enumerate(target_uv):
        if (
            not target_valid[joint_index]
            or not np.isfinite(uv).all()
            or uv[0] < 0
            or uv[0] >= width
            or uv[1] < 0
            or uv[1] >= height
        ):
            continue

        values = _depth_values(
            depth_mm,
            float(uv[0]),
            float(uv[1]),
            args.depth_radius,
            args.min_depth_m,
            args.max_depth_m,
        )
        selected = _select_joint_depth(
            values,
            anchor_depth,
            args.depth_band_m,
            args.cluster_gap_m,
            args.min_depth_samples,
        )
        if selected is None:
            continue

        joint_depth, sample_count = selected
        observed_points.append(
            _unproject(float(uv[0]), float(uv[1]), joint_depth, K)
        )
        source_points.append(joints_root[joint_index])
        observed_uv_list.append(uv)
        joint_indices.append(joint_index)
        depth_counts.append(sample_count)
        joint_depths.append(joint_depth)

    source = np.asarray(source_points, dtype=np.float64)
    target = np.asarray(observed_points, dtype=np.float64)
    observed_uv = np.asarray(observed_uv_list, dtype=np.float64)

    if source.shape[0] < 4:
        raise RuntimeError(
            f"只有 {source.shape[0]} 个关节获得可靠深度，至少需要 4 个"
        )

    scale, adjust_rotation, translation, inliers = _ransac_similarity(
        source,
        target,
        args.ransac_iterations,
        args.ransac_threshold_m,
        args.min_scale,
        args.max_scale,
        args.max_adjust_rotation_deg,
        args.seed,
    )

    joints_metric = _transform_points(
        joints_root,
        scale,
        adjust_rotation,
        translation,
    )
    vertices_metric = _transform_points(
        vertices_root,
        scale,
        adjust_rotation,
        translation,
    )

    joints_uv, joints_valid = _project(joints_metric, K)
    vertices_uv, _ = _project(vertices_metric, K)

    compare = (
        target_valid
        & joints_valid
        & np.isfinite(target_uv).all(axis=1)
        & np.isfinite(joints_uv).all(axis=1)
    )
    reprojection_errors = np.linalg.norm(
        joints_uv[compare] - target_uv[compare],
        axis=1,
    )
    median_reprojection = float(np.median(reprojection_errors))
    p90_reprojection = float(np.percentile(reprojection_errors, 90))

    transformed_observed_joints = _transform_points(
        source,
        scale,
        adjust_rotation,
        translation,
    )
    depth_residuals = np.linalg.norm(
        transformed_observed_joints - target,
        axis=1,
    )

    final_adjustment_deg = _rotation_angle_deg(adjust_rotation)
    if final_adjustment_deg > args.max_adjust_rotation_deg + 1e-5:
        raise RuntimeError(
            "内部错误：最终附加旋转 "
            f"{final_adjustment_deg:.3f}° 超过命令行限制 "
            f"{args.max_adjust_rotation_deg:.3f}°"
        )

    wrist_xyz = joints_metric[0]
    final_global_rotation = adjust_rotation @ global_orient
    T_camera_wrist = np.eye(4, dtype=np.float64)
    T_camera_wrist[:3, :3] = final_global_rotation
    T_camera_wrist[:3, 3] = wrist_xyz

    output_dir = candidate_dir / "metric_alignment_multijoint"
    output_dir.mkdir(parents=True, exist_ok=True)

    full_observed_uv = np.full((joints_root.shape[0], 2), np.nan)
    full_inlier_mask = np.zeros(joints_root.shape[0], dtype=bool)
    full_joint_depths = np.full(joints_root.shape[0], np.nan)
    full_depth_counts = np.zeros(joints_root.shape[0], dtype=np.int64)
    for local_index, joint_index in enumerate(joint_indices):
        full_observed_uv[joint_index] = observed_uv[local_index]
        full_inlier_mask[joint_index] = bool(inliers[local_index])
        full_joint_depths[joint_index] = joint_depths[local_index]
        full_depth_counts[joint_index] = depth_counts[local_index]

    np.savez_compressed(
        output_dir / "metric_fit_multijoint.npz",
        frame=np.asarray(frame),
        K=K,
        anchor_uv=np.asarray(anchor_uv),
        anchor_depth_m=np.asarray(anchor_depth),
        global_scale=np.asarray(scale),
        adjustment_rotation=adjust_rotation,
        adjustment_rotation_deg=np.asarray(
            final_adjustment_deg
        ),
        translation_camera=translation,
        T_camera_wrist=T_camera_wrist,
        wrist_translation_m=wrist_xyz,
        global_orient_rotmat=final_global_rotation,
        hamer_global_orient_rotmat=global_orient,
        hand_pose_rotmat=hand_pose,
        betas=betas,
        landmarks_3d=joints_metric,
        landmarks_2d=joints_uv,
        target_landmarks_2d=target_uv,
        mesh_vertices=vertices_metric,
        mesh_faces=faces,
        depth_joint_indices=np.asarray(joint_indices),
        depth_joint_values_m=full_joint_depths,
        depth_joint_sample_counts=full_depth_counts,
        depth_inlier_mask=full_inlier_mask,
        median_reprojection_error_px=np.asarray(median_reprojection),
        p90_reprojection_error_px=np.asarray(p90_reprojection),
        median_inlier_3d_residual_m=np.asarray(
            float(np.median(depth_residuals[inliers]))
        ),
    )

    lines = [
        f"palm depth reference: {anchor_depth:.3f} m",
        (
            f"depth joints: {source.shape[0]}, "
            f"RANSAC inliers: {int(inliers.sum())}"
        ),
        (
            f"scale: {scale:.4f}, adjustment rotation: "
            f"{final_adjustment_deg:.2f} deg"
        ),
        (
            "wrist xyz: "
            f"[{wrist_xyz[0]:.3f}, {wrist_xyz[1]:.3f}, "
            f"{wrist_xyz[2]:.3f}] m"
        ),
        (
            f"2D median: {median_reprojection:.2f}px, "
            f"P90: {p90_reprojection:.2f}px"
        ),
        "yellow=HaMeR target, red=metric, green cross=depth inlier",
    ]
    overlay = _overlay(
        rgb,
        vertices_uv,
        joints_uv,
        target_uv,
        full_observed_uv,
        full_inlier_mask,
        lines,
    )
    cv2.imwrite(str(output_dir / "multijoint_overlay.jpg"), overlay)

    preview = _depth_preview(depth_mm)
    _draw_points(preview, joints_uv, (255, 255, 255), 3)
    for joint_index, point in enumerate(full_observed_uv):
        if not np.isfinite(point).all():
            continue
        color = (0, 0, 0) if full_inlier_mask[joint_index] else (255, 0, 255)
        cv2.drawMarker(
            preview,
            (int(round(point[0])), int(round(point[1]))),
            color,
            cv2.MARKER_CROSS,
            15,
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(
        str(output_dir / "multijoint_depth_preview.jpg"),
        preview,
    )

    report = {
        "frame": frame,
        "anchor_uv": [anchor_uv[0], anchor_uv[1]],
        "anchor_depth_m": anchor_depth,
        "depth_joint_indices": joint_indices,
        "depth_joint_values_m": joint_depths,
        "depth_joint_sample_counts": depth_counts,
        "depth_correspondence_count": int(source.shape[0]),
        "ransac_inlier_count": int(inliers.sum()),
        "ransac_inlier_joint_indices": [
            joint_indices[index]
            for index, is_inlier in enumerate(inliers)
            if is_inlier
        ],
        "global_scale": scale,
        "adjustment_rotation_deg": final_adjustment_deg,
        "translation_camera_m": translation.tolist(),
        "wrist_translation_m": wrist_xyz.tolist(),
        "median_reprojection_error_px": median_reprojection,
        "p90_reprojection_error_px": p90_reprojection,
        "median_inlier_3d_residual_m": float(
            np.median(depth_residuals[inliers])
        ),
        "warnings": [],
    }
    if inliers.sum() < 6:
        report["warnings"].append(
            "多关节深度内点少于 6 个，结果稳定性有限。"
        )
    if median_reprojection > 6.0:
        report["warnings"].append(
            "中位二维重投影误差仍超过 6 px。"
        )
    if final_adjustment_deg > 20.0:
        report["warnings"].append(
            "相对 HaMeR 的附加旋转超过 20 度，请检查深度对应点。"
        )
    if wrist_xyz[2] <= 0:
        report["warnings"].append("手腕位于相机后方，结果无效。")

    (output_dir / "multijoint_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"frame: {frame}")
    print(f"深度对应点: {source.shape[0]}")
    print(f"RANSAC 内点: {int(inliers.sum())}")
    print(f"全局尺度: {scale:.6f}")
    print(
        f"附加旋转: {final_adjustment_deg:.3f} deg"
    )
    print(f"手腕平移: {wrist_xyz.tolist()} m")
    print(
        f"二维误差: median={median_reprojection:.3f}px, "
        f"P90={p90_reprojection:.3f}px"
    )
    print(
        "三维内点残差中位数: "
        f"{float(np.median(depth_residuals[inliers])):.4f} m"
    )
    print(f"输出目录: {output_dir}")
    if report["warnings"]:
        print("警告：")
        for warning in report["warnings"]:
            print(" -", warning)


if __name__ == "__main__":
    main()
