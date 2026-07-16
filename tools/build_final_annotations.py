#!/usr/bin/env python3
"""Generate final_annotations.json for a DAS-Ego grasp event.

The condition point is selected from the interior of a hand-free object mask,
unprojected with aligned depth into the reference camera, transformed to world
coordinates with the validated camera pose, then converted into the grasp-frame
camera coordinates expected by tools/das_ego_to_hug.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def load_k(path: Path) -> np.ndarray:
    with np.load(path) as data:
        for key in ("K", "camera_matrix", "intrinsics"):
            if key in data:
                value = np.asarray(data[key], dtype=np.float64)
                if value.size == 9:
                    return value.reshape(3, 3)
    raise KeyError(f"{path} does not contain a 3x3 K matrix")


def load_pose(path: Path) -> np.ndarray:
    pose = np.asarray(np.load(path), dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"pose must be 4x4: {path}, got {pose.shape}")
    if not np.isfinite(pose).all():
        raise ValueError(f"pose contains NaN/Inf: {path}")
    return pose


def resolve_pose(pose_dir: Path, frame: str, camera: int) -> Path:
    candidates = (
        pose_dir / f"{frame}_T_world_camera{camera}.npy",
        pose_dir / f"{frame}.npy",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"no pose for frame {frame}; tried "
        + ", ".join(str(p) for p in candidates)
    )


def load_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(path)
    values = set(np.unique(mask).tolist())
    if not values.issubset({0, 255}):
        raise ValueError(f"mask must contain only 0/255: {path}, {sorted(values)}")
    if not np.any(mask > 0):
        raise ValueError(f"mask is empty: {path}")
    return mask


def load_depth(path: Path) -> np.ndarray:
    depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise FileNotFoundError(path)
    if depth.ndim != 2:
        raise ValueError(f"depth must be single-channel: {path}, {depth.shape}")
    return depth


def select_condition_pixel(
    mask: np.ndarray,
    depth_mm: np.ndarray,
    erosion_size: int,
    depth_tolerance_mm: float,
) -> tuple[int, int, int, dict]:
    if mask.shape != depth_mm.shape:
        raise ValueError(f"mask/depth mismatch: {mask.shape} vs {depth_mm.shape}")

    binary = (mask > 0).astype(np.uint8)
    k = max(1, int(erosion_size))
    if k % 2 == 0:
        k += 1
    eroded = cv2.erode(binary, np.ones((k, k), np.uint8), iterations=1)

    valid = (eroded > 0) & (depth_mm > 0)
    if not np.any(valid):
        valid = (binary > 0) & (depth_mm > 0)
    if not np.any(valid):
        raise RuntimeError("mask contains no valid depth")

    depths = depth_mm[valid].astype(np.float64)
    median_mm = float(np.median(depths))
    mad_mm = float(np.median(np.abs(depths - median_mm)))
    tolerance = max(float(depth_tolerance_mm), 3.0 * 1.4826 * mad_mm)
    consistent = valid & (
        np.abs(depth_mm.astype(np.float64) - median_mm) <= tolerance
    )
    if not np.any(consistent):
        consistent = valid

    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    score = np.where(consistent, distance, -1.0)
    v, u = np.unravel_index(int(np.argmax(score)), score.shape)
    z_mm = int(depth_mm[v, u])
    if z_mm <= 0:
        raise RuntimeError("selected condition point has invalid depth")

    return int(u), int(v), z_mm, {
        "mask_pixels": int(np.count_nonzero(binary)),
        "valid_depth_pixels": int(np.count_nonzero(valid)),
        "consistent_depth_pixels": int(np.count_nonzero(consistent)),
        "median_depth_mm": median_mm,
        "mad_depth_mm": mad_mm,
        "used_tolerance_mm": tolerance,
        "distance_to_boundary_px": float(distance[v, u]),
    }


def project(point_camera: np.ndarray, K: np.ndarray) -> np.ndarray:
    if point_camera[2] <= 0:
        raise ValueError(f"point behind camera: z={point_camera[2]}")
    uvw = K @ point_camera
    return uvw[:2] / uvw[2]


def find_rgb(rgb_dir: Path, frame: str, camera: int) -> Path:
    for suffix in (".jpg", ".png", ".jpeg"):
        path = rgb_dir / f"{frame}_camera{camera}{suffix}"
        if path.exists():
            return path
    raise FileNotFoundError(f"RGB not found for frame {frame}")


def draw_preview(
    rgb_path: Path,
    mask: np.ndarray,
    uv: np.ndarray,
    output_path: Path,
    text: str,
) -> None:
    image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(rgb_path)
    tint = np.zeros_like(image)
    tint[:, :, 1] = mask
    preview = cv2.addWeighted(image, 1.0, tint, 0.28, 0.0)

    center = tuple(np.round(uv).astype(int).tolist())
    cv2.circle(preview, center, 10, (0, 0, 255), 3, cv2.LINE_AA)
    cv2.drawMarker(
        preview,
        center,
        (0, 0, 255),
        cv2.MARKER_CROSS,
        28,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        text,
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), preview):
        raise RuntimeError(f"failed to write {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_dir", type=Path)
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument(
        "--reference-frame",
        required=True,
        help="用于选择 condition point 的无手参考帧",
    )
    parser.add_argument(
        "--grasp-frame",
        required=True,
        help="稳定抓取帧",
    )
    parser.add_argument(
        "--source-frames",
        nargs="+",
        required=True,
        help="用于生成 HUG 输入的无手帧",
    )
    parser.add_argument("--crop-size", type=int, default=1200)
    parser.add_argument("--erosion-size", type=int, default=11)
    parser.add_argument("--depth-tolerance-mm", type=float, default=25.0)
    parser.add_argument("--membership-dilation", type=int, default=7)
    parser.add_argument(
        "--object-name",
        required=True,
        help="目标物体名称，例如 mouse、notebook",
    )
    parser.add_argument(
        "--mano-fit",
        required=True,
        help="相对于事件目录或绝对路径的 HUG 兼容 MANO 拟合文件",
    )
    parser.add_argument("--pose-dir", type=Path, default=None)
    parser.add_argument("--mask-dir", type=Path, default=None)
    parser.add_argument("--rgb-dir", type=Path, default=None)
    parser.add_argument("--depth-dir", type=Path, default=None)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    event_dir = args.event_dir.expanduser().resolve()
    pose_dir = (
        args.pose_dir.expanduser().resolve()
        if args.pose_dir
        else event_dir / "poses_official_candidate"
    )
    mask_dir = (
        args.mask_dir.expanduser().resolve()
        if args.mask_dir
        else event_dir / "object_masks_manual_candidate"
    )
    rgb_dir = (
        args.rgb_dir.expanduser().resolve()
        if args.rgb_dir
        else event_dir / "rgb"
    )
    depth_dir = (
        args.depth_dir.expanduser().resolve()
        if args.depth_dir
        else event_dir / "depth"
    )
    calibration = (
        args.calibration.expanduser().resolve()
        if args.calibration
        else event_dir / "calib" / f"camera{args.camera}.npz"
    )
    output = (
        args.output.expanduser().resolve()
        if args.output
        else event_dir / "final_annotations.json"
    )

    camera = args.camera
    reference_frame = str(args.reference_frame)
    grasp_frame = str(args.grasp_frame)
    source_frames = [str(x) for x in args.source_frames]

    K = load_k(calibration)
    ref_mask = load_mask(
        mask_dir / f"{reference_frame}_camera{camera}.png"
    )
    ref_depth = load_depth(
        depth_dir / f"{reference_frame}_camera{camera}.png"
    )
    u, v, z_mm, selection_stats = select_condition_pixel(
        ref_mask,
        ref_depth,
        args.erosion_size,
        args.depth_tolerance_mm,
    )

    z_m = z_mm / 1000.0
    point_ref_camera = np.array(
        [
            (u - K[0, 2]) * z_m / K[0, 0],
            (v - K[1, 2]) * z_m / K[1, 1],
            z_m,
        ],
        dtype=np.float64,
    )

    T_world_ref = load_pose(resolve_pose(pose_dir, reference_frame, camera))
    point_world = (T_world_ref @ np.r_[point_ref_camera, 1.0])[:3]

    T_world_grasp = load_pose(resolve_pose(pose_dir, grasp_frame, camera))
    point_grasp_camera = (
        np.linalg.inv(T_world_grasp) @ np.r_[point_world, 1.0]
    )[:3]
    if point_grasp_camera[2] <= 0:
        raise RuntimeError("condition point is behind grasp-frame camera")

    review_dir = event_dir / "condition_point_review"
    checks = {}
    d = max(1, int(args.membership_dilation))
    dilate_kernel = np.ones((d, d), np.uint8)

    for frame in source_frames:
        T_world_camera = load_pose(resolve_pose(pose_dir, frame, camera))
        point_camera = (
            np.linalg.inv(T_world_camera) @ np.r_[point_world, 1.0]
        )[:3]
        uv = project(point_camera, K)

        mask = load_mask(mask_dir / f"{frame}_camera{camera}.png")
        h, w = mask.shape
        ui, vi = np.round(uv).astype(int)
        in_image = bool(0 <= ui < w and 0 <= vi < h)
        inside_mask = bool(in_image and mask[vi, ui] > 0)
        dilated = cv2.dilate(
            (mask > 0).astype(np.uint8),
            dilate_kernel,
            iterations=1,
        )
        inside_dilated = bool(in_image and dilated[vi, ui] > 0)

        draw_preview(
            find_rgb(rgb_dir, frame, camera),
            mask,
            uv,
            review_dir / f"{frame}_condition_point.jpg",
            f"{frame} inside_mask={inside_mask}",
        )
        checks[frame] = {
            "condition_uv": uv.tolist(),
            "condition_xyz_camera_m": point_camera.tolist(),
            "in_image": in_image,
            "inside_mask": inside_mask,
            "inside_dilated_mask": inside_dilated,
        }

    failed = [
        frame
        for frame, check in checks.items()
        if not check["inside_dilated_mask"]
    ]
    if failed:
        raise RuntimeError(
            "condition point misses the object mask in frames "
            f"{failed}; inspect {review_dir}"
        )

    mano_fit_value = args.mano_fit
    mano_fit_path = Path(mano_fit_value)
    resolved_fit = (
        mano_fit_path
        if mano_fit_path.is_absolute()
        else output.parent / mano_fit_path
    )
    if not resolved_fit.exists():
        raise FileNotFoundError(
            f"MANO fit referenced by annotation does not exist: {resolved_fit}"
        )

    annotation = {
        "camera": camera,
        "grasps": [
            {
                "grasp_frame": grasp_frame,
                "source_frames": source_frames,
                "mano_fit": mano_fit_value,
                "object_name": args.object_name,
                "condition_xyz_camera": point_grasp_camera.tolist(),
                "crop_size": int(args.crop_size),
                "condition_source_frame": reference_frame,
                "condition_source_uv": [float(u), float(v)],
                "condition_source_depth_mm": int(z_mm),
            }
        ],
    }
    output.write_text(
        json.dumps(annotation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = {
        "camera": camera,
        "reference_frame": reference_frame,
        "grasp_frame": grasp_frame,
        "source_frames": source_frames,
        "condition_source_uv": [u, v],
        "condition_source_depth_mm": z_mm,
        "condition_source_xyz_camera_m": point_ref_camera.tolist(),
        "condition_world_xyz_m": point_world.tolist(),
        "condition_grasp_camera_xyz_m": point_grasp_camera.tolist(),
        "selection_stats": selection_stats,
        "projection_checks": checks,
        "pose_dir": str(pose_dir),
        "mask_dir": str(mask_dir),
        "calibration": str(calibration),
        "annotation_file": str(output),
        "review_dir": str(review_dir),
    }
    report_path = event_dir / "condition_point_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"condition source: frame={reference_frame}, uv=({u}, {v})")
    print(f"condition source depth: {z_mm} mm")
    print(f"condition point in grasp camera: {point_grasp_camera.tolist()} m")
    for frame, check in checks.items():
        print(
            f"{frame}: uv={check['condition_uv']}, "
            f"inside_mask={check['inside_mask']}, "
            f"inside_dilated_mask={check['inside_dilated_mask']}"
        )
    print(f"annotations: {output}")
    print(f"report: {report_path}")
    print(f"review images: {review_dir}")


if __name__ == "__main__":
    main()
