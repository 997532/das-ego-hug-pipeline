#!/usr/bin/env python3
"""Propagate one metric MANO grasp from the grasp frame to no-hand frames.

Default convention
------------------
Each pose file is assumed to store T_world_camera such that:

    p_world = T_world_camera @ p_camera

For a grasp frame g and a target no-hand frame i:

    T_camera_i_camera_g = inv(T_world_camera_i) @ T_world_camera_g
    T_camera_i_wrist    = T_camera_i_camera_g @ T_camera_g_wrist

The MANO articulation and shape remain unchanged. Wrist pose, landmarks and
mesh vertices are transformed into each target camera coordinate system.

Example
-------
python tools/propagate_grasp_to_nohand.py \
  event_samples/event_000_mouse \
  --grasp-frame 001085
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _load_annotation(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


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


def _transform_points(points: np.ndarray, T_dst_src: np.ndarray) -> np.ndarray:
    homogeneous = np.concatenate(
        [points.astype(np.float64), np.ones((points.shape[0], 1))],
        axis=1,
    )
    transformed = (T_dst_src @ homogeneous.T).T
    return transformed[:, :3]


def _read_pose(
    path: Path,
    convention: str,
) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(path)

    pose = np.asarray(np.load(path), dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"{path} 不是 4x4 矩阵：{pose.shape}")
    if not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError(f"{path} 最后一行不是 [0,0,0,1]")

    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4):
        raise ValueError(f"{path} 的旋转矩阵不正交")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-4):
        raise ValueError(f"{path} 的旋转矩阵行列式不接近 1")

    if convention == "camera_to_world":
        return pose
    if convention == "world_to_camera":
        return np.linalg.inv(pose)
    raise ValueError(f"未知 pose convention：{convention}")


def _find_rgb(event_dir: Path, frame: str, camera: int) -> Path:
    for extension in (".jpg", ".jpeg", ".png"):
        path = event_dir / "rgb" / f"{frame}_camera{camera}{extension}"
        if path.exists():
            return path
    raise FileNotFoundError(f"找不到 frame={frame} 的 RGB")


def _draw_overlay(
    image: np.ndarray,
    landmarks_uv: np.ndarray,
    mesh_uv: np.ndarray,
    frame: str,
    grasp_frame: str,
    wrist_xyz: np.ndarray,
) -> np.ndarray:
    output = image.copy()

    for index, point in enumerate(mesh_uv):
        if index % 4 != 0 or not np.isfinite(point).all():
            continue
        x = int(round(point[0]))
        y = int(round(point[1]))
        if 0 <= x < output.shape[1] and 0 <= y < output.shape[0]:
            cv2.circle(output, (x, y), 1, (255, 190, 80), -1)

    for point in landmarks_uv:
        if not np.isfinite(point).all():
            continue
        x = int(round(point[0]))
        y = int(round(point[1]))
        if 0 <= x < output.shape[1] and 0 <= y < output.shape[0]:
            cv2.circle(output, (x, y), 4, (0, 0, 255), -1, cv2.LINE_AA)

    lines = [
        f"target no-hand frame: {frame}",
        f"source grasp frame: {grasp_frame}",
        (
            "propagated wrist xyz: "
            f"[{wrist_xyz[0]:.3f}, {wrist_xyz[1]:.3f}, "
            f"{wrist_xyz[2]:.3f}] m"
        ),
    ]
    panel = output.copy()
    cv2.rectangle(panel, (0, 0), (760, 102), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.58, output, 0.42, 0, output)
    for index, line in enumerate(lines):
        cv2.putText(
            output,
            line,
            (18, 29 + 31 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_dir", type=Path)
    parser.add_argument(
        "--grasp-frame",
        required=True,
        help="已完成米制 MANO 对齐的抓取帧",
    )
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument(
        "--metric-fit",
        type=Path,
        default=None,
        help=(
            "默认使用 mano_candidates/<grasp-frame>/"
            "metric_alignment_multijoint/metric_fit_multijoint.npz"
        ),
    )
    parser.add_argument(
        "--target-frames",
        nargs="*",
        default=None,
        help="默认读取 annotation_draft.json 中的 no_hand_frames",
    )
    parser.add_argument(
        "--pose-convention",
        choices=("camera_to_world", "world_to_camera"),
        default="camera_to_world",
    )
    parser.add_argument(
        "--min-positive-z-ratio",
        type=float,
        default=0.95,
    )
    parser.add_argument(
        "--pose-dir",
        type=Path,
        default=None,
        help="已验证的 Pose 目录；默认 <event_dir>/poses_official_candidate",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="传播输出目录；默认 <event_dir>/propagated_grasp_official_candidate",
    )
    parser.add_argument(
        "--static-validation-review",
        type=Path,
        default=None,
        help=(
            "静态点人工复核 JSON；默认 "
            "<event_dir>/pose_validation_official_candidate/"
            "static_validation_review.json"
        ),
    )
    args = parser.parse_args()

    event_dir = args.event_dir.expanduser().resolve()
    grasp_frame = str(args.grasp_frame).zfill(6)
    pose_dir = (
        args.pose_dir.expanduser().resolve()
        if args.pose_dir is not None
        else event_dir / "poses_official_candidate"
    )
    output_root = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else event_dir / "propagated_grasp_official_candidate"
    )
    static_review_path = (
        args.static_validation_review.expanduser().resolve()
        if args.static_validation_review is not None
        else (
            event_dir
            / "pose_validation_official_candidate"
            / "static_validation_review.json"
        )
    )
    if not pose_dir.is_dir():
        raise FileNotFoundError(f"Pose 目录不存在：{pose_dir}")
    if not static_review_path.is_file():
        raise FileNotFoundError(
            f"缺少静态点复核文件，拒绝传播：{static_review_path}"
        )
    static_review = json.loads(static_review_path.read_text(encoding="utf-8"))
    if static_review.get("verdict") != "pass":
        raise RuntimeError(
            f"静态点复核未通过，拒绝传播：{static_review.get('verdict')!r}"
        )
    reviewed_pose_dir = Path(static_review.get("pose_dir", "")).resolve()
    if reviewed_pose_dir != pose_dir:
        raise RuntimeError(
            f"复核 Pose 目录 {reviewed_pose_dir} 与请求目录 {pose_dir} 不一致"
        )

    annotation = _load_annotation(event_dir / "annotation_draft.json")
    if args.target_frames:
        target_frames = [
            str(frame).zfill(6) for frame in args.target_frames
        ]
    else:
        target_frames = [
            str(frame).zfill(6)
            for frame in annotation.get("roles", {}).get(
                "no_hand_frames",
                [],
            )
        ]
    if not target_frames:
        raise ValueError("没有指定 no-hand target frames")

    metric_fit_path = (
        args.metric_fit.expanduser().resolve()
        if args.metric_fit is not None
        else (
            event_dir
            / "mano_candidates"
            / grasp_frame
            / "metric_alignment_multijoint"
            / "metric_fit_multijoint.npz"
        )
    )
    if not metric_fit_path.exists():
        raise FileNotFoundError(metric_fit_path)

    calib_path = event_dir / "calib" / f"camera{args.camera}.npz"
    with np.load(calib_path) as calibration:
        K = np.asarray(calibration["K"], dtype=np.float64).reshape(3, 3)
        width = int(np.asarray(calibration["width"]).reshape(-1)[0])
        height = int(np.asarray(calibration["height"]).reshape(-1)[0])

    with np.load(metric_fit_path) as fit:
        T_camera_grasp_wrist = np.asarray(
            fit["T_camera_wrist"],
            dtype=np.float64,
        ).reshape(4, 4)
        landmarks_grasp = np.asarray(
            fit["landmarks_3d"],
            dtype=np.float64,
        ).reshape(-1, 3)
        vertices_grasp = np.asarray(
            fit["mesh_vertices"],
            dtype=np.float64,
        ).reshape(-1, 3)
        mesh_faces = np.asarray(fit["mesh_faces"])
        hand_pose_rotmat = np.asarray(
            fit["hand_pose_rotmat"],
            dtype=np.float64,
        ).reshape(-1, 3, 3)
        betas = np.asarray(fit["betas"], dtype=np.float64).reshape(-1)
        source_global_orient = np.asarray(
            fit["global_orient_rotmat"],
            dtype=np.float64,
        ).reshape(3, 3)

    grasp_pose_path = (
        pose_dir
        / f"{grasp_frame}_T_world_camera{args.camera}.npy"
    )
    T_world_camera_grasp = _read_pose(
        grasp_pose_path,
        args.pose_convention,
    )
    T_world_wrist = T_world_camera_grasp @ T_camera_grasp_wrist

    output_root.mkdir(parents=True, exist_ok=True)

    summary: list[dict[str, Any]] = []

    for frame in target_frames:
        target_pose_path = (
            pose_dir
            / f"{frame}_T_world_camera{args.camera}.npy"
        )
        T_world_camera_target = _read_pose(
            target_pose_path,
            args.pose_convention,
        )

        T_camera_target_camera_grasp = (
            np.linalg.inv(T_world_camera_target)
            @ T_world_camera_grasp
        )
        T_camera_target_wrist = (
            T_camera_target_camera_grasp
            @ T_camera_grasp_wrist
        )

        landmarks_target = _transform_points(
            landmarks_grasp,
            T_camera_target_camera_grasp,
        )
        vertices_target = _transform_points(
            vertices_grasp,
            T_camera_target_camera_grasp,
        )

        landmarks_uv, landmarks_valid = _project(landmarks_target, K)
        vertices_uv, vertices_valid = _project(vertices_target, K)

        positive_z_ratio = float(
            np.mean(vertices_target[:, 2] > 1e-6)
        )
        in_image_landmarks = (
            landmarks_valid
            & (landmarks_uv[:, 0] >= 0)
            & (landmarks_uv[:, 0] < width)
            & (landmarks_uv[:, 1] >= 0)
            & (landmarks_uv[:, 1] < height)
        )
        in_image_ratio = float(np.mean(in_image_landmarks))

        if positive_z_ratio < args.min_positive_z_ratio:
            raise RuntimeError(
                f"frame={frame}: 只有 {positive_z_ratio:.1%} 的网格点 "
                "位于相机前方。请检查 pose convention。"
            )

        target_dir = output_root / frame
        target_dir.mkdir(parents=True, exist_ok=True)

        wrist_translation = T_camera_target_wrist[:3, 3]
        global_orient_target = T_camera_target_wrist[:3, :3]

        np.savez_compressed(
            target_dir / "grasp_label.npz",
            frame=np.asarray(frame),
            source_grasp_frame=np.asarray(grasp_frame),
            K=K,
            T_world_camera=T_world_camera_target,
            T_world_wrist=T_world_wrist,
            T_camera_wrist=T_camera_target_wrist,
            wrist_translation_m=wrist_translation,
            global_orient_rotmat=global_orient_target,
            source_global_orient_rotmat=source_global_orient,
            hand_pose_rotmat=hand_pose_rotmat,
            betas=betas,
            landmarks_3d=landmarks_target,
            landmarks_2d=landmarks_uv,
            mesh_vertices=vertices_target,
            mesh_faces=mesh_faces,
            positive_z_ratio=np.asarray(positive_z_ratio),
            in_image_landmark_ratio=np.asarray(in_image_ratio),
        )

        rgb_path = _find_rgb(event_dir, frame, args.camera)
        image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"读取失败：{rgb_path}")
        overlay = _draw_overlay(
            image,
            landmarks_uv,
            vertices_uv,
            frame,
            grasp_frame,
            wrist_translation,
        )
        cv2.imwrite(str(target_dir / "propagated_overlay.jpg"), overlay)

        summary.append(
            {
                "frame": frame,
                "source_grasp_frame": grasp_frame,
                "wrist_translation_m": wrist_translation.tolist(),
                "positive_z_ratio": positive_z_ratio,
                "in_image_landmark_ratio": in_image_ratio,
                "label": str(
                    (target_dir / "grasp_label.npz").relative_to(
                        event_dir
                    )
                ),
                "overlay": str(
                    (target_dir / "propagated_overlay.jpg").relative_to(
                        event_dir
                    )
                ),
            }
        )

        print(
            f"{frame}: wrist={wrist_translation.tolist()} m, "
            f"positive_z={positive_z_ratio:.1%}, "
            f"landmarks_in_image={in_image_ratio:.1%}"
        )

    report = {
        "source_grasp_frame": grasp_frame,
        "source_metric_fit": str(metric_fit_path),
        "pose_dir": str(pose_dir),
        "pose_convention": args.pose_convention,
        "static_validation_review": str(static_review_path),
        "target_frames": target_frames,
        "samples": summary,
        "important_note": (
            "The propagated hand should align with the unchanged target object. "
            "If overlays systematically miss the target object, verify T_world_camera "
            "direction and ensure the object did not move between target and "
            "grasp frames."
        ),
    }
    (output_root / "propagation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n已传播 {len(target_frames)} 个 no-hand 帧")
    print(f"输出目录：{output_root}")
    print("请先查看 propagated_overlay.jpg，再继续生成 HUG pkl。")


if __name__ == "__main__":
    main()
