#!/usr/bin/env python3
"""Validate DAS-Ego pose direction by propagating one static RGB-D scene point.

Pick a clearly identifiable static point in the source frame (for example a
notebook corner, keyboard key, or visible mouse point). The script unprojects
that pixel with the source depth map and projects it into the no-hand frames
under BOTH pose conventions:

    camera_to_world: stored matrix is T_world_camera
    world_to_camera: stored matrix is T_camera_world

The correct convention should place the marker on the same physical scene point
in every target image.

Example
-------
python tools/validate_pose_propagation.py \
  event_samples/event_000_mouse \
  --source-frame 001085

You can avoid the interactive click:
python tools/validate_pose_propagation.py \
  event_samples/event_000_mouse \
  --source-frame 001085 --u 900 --v 610
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def _load_annotation(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _find_rgb(event_dir: Path, frame: str, camera: int) -> Path:
    for extension in (".jpg", ".jpeg", ".png"):
        path = event_dir / "rgb" / f"{frame}_camera{camera}{extension}"
        if path.exists():
            return path
    raise FileNotFoundError(f"找不到 frame={frame} 的 RGB")


def _read_pose(path: Path, convention: str) -> np.ndarray:
    pose = np.asarray(np.load(path), dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(f"{path} shape={pose.shape}，不是 4x4")
    if convention == "camera_to_world":
        return pose
    if convention == "world_to_camera":
        return np.linalg.inv(pose)
    raise ValueError(convention)


def _rotation_angle_deg(rotation: np.ndarray) -> float:
    value = float(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(value))


def _robust_depth(
    depth_mm: np.ndarray,
    u: float,
    v: float,
    radius: int,
) -> tuple[float, int]:
    x = int(round(u))
    y = int(round(v))
    x0 = max(0, x - radius)
    x1 = min(depth_mm.shape[1], x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(depth_mm.shape[0], y + radius + 1)

    values = depth_mm[y0:y1, x0:x1].astype(np.float64) / 1000.0
    values = values[np.isfinite(values) & (values > 0.1) & (values < 5.0)]
    if values.size < 5:
        raise RuntimeError(
            f"点击位置 ({u:.1f},{v:.1f}) 附近有效深度不足：{values.size}"
        )

    median = float(np.median(values))
    inliers = values[np.abs(values - median) <= 0.04]
    if inliers.size >= 5:
        values = inliers
        median = float(np.median(values))
    return median, int(values.size)


def _unproject(u: float, v: float, z: float, K: np.ndarray) -> np.ndarray:
    return np.array(
        [
            (u - K[0, 2]) * z / K[0, 0],
            (v - K[1, 2]) * z / K[1, 1],
            z,
            1.0,
        ],
        dtype=np.float64,
    )


def _project(point_camera: np.ndarray, K: np.ndarray) -> tuple[float, float] | None:
    x, y, z = point_camera[:3]
    if not np.isfinite([x, y, z]).all() or z <= 1e-6:
        return None
    u = K[0, 0] * x / z + K[0, 2]
    v = K[1, 1] * y / z + K[1, 2]
    return float(u), float(v)


def _select_point(image: np.ndarray, frame: str) -> tuple[float, float]:
    state: dict[str, tuple[int, int] | None] = {"point": None}
    display = image.copy()

    def callback(event: int, x: int, y: int, flags: int, userdata: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            state["point"] = (x, y)

    window = f"Select a STATIC scene point in frame {frame}"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, callback)

    while True:
        canvas = display.copy()
        cv2.putText(
            canvas,
            "Click a static point; ENTER confirm; ESC cancel",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if state["point"] is not None:
            cv2.drawMarker(
                canvas,
                state["point"],
                (0, 255, 0),
                cv2.MARKER_CROSS,
                28,
                3,
                cv2.LINE_AA,
            )
        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (10, 13, 32) and state["point"] is not None:
            break
        if key == 27:
            cv2.destroyAllWindows()
            raise RuntimeError("用户取消了静态点选择")

    cv2.destroyAllWindows()
    assert state["point"] is not None
    return float(state["point"][0]), float(state["point"][1])


def _draw_result(
    image: np.ndarray,
    uv: tuple[float, float] | None,
    convention: str,
    source_frame: str,
    target_frame: str,
    z: float | None,
) -> np.ndarray:
    output = image.copy()
    if uv is not None:
        x = int(round(uv[0]))
        y = int(round(uv[1]))
        cv2.drawMarker(
            output,
            (x, y),
            (0, 0, 255),
            cv2.MARKER_CROSS,
            34,
            4,
            cv2.LINE_AA,
        )
        cv2.circle(output, (x, y), 18, (0, 255, 255), 3, cv2.LINE_AA)

    lines = [
        f"pose convention: {convention}",
        f"source={source_frame}, target={target_frame}",
        (
            f"projected uv={None if uv is None else [round(uv[0],1), round(uv[1],1)]}, "
            f"z={None if z is None else round(z,3)} m"
        ),
    ]
    panel = output.copy()
    cv2.rectangle(panel, (0, 0), (900, 108), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.58, output, 0.42, 0, output)
    for index, line in enumerate(lines):
        cv2.putText(
            output,
            line,
            (18, 30 + 31 * index),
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
        "--source-frame",
        required=True,
        help="包含静态验证点的参考帧",
    )
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument("--target-frames", nargs="*", default=None)
    parser.add_argument("--u", type=float, default=None)
    parser.add_argument("--v", type=float, default=None)
    parser.add_argument("--depth-radius", type=int, default=5)
    parser.add_argument(
        "--pose-dir",
        type=Path,
        default=None,
        help="候选 Pose 目录；默认 <event_dir>/poses_official_candidate",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="验证输出目录；默认 <event_dir>/pose_validation_official_candidate",
    )
    args = parser.parse_args()

    event_dir = args.event_dir.expanduser().resolve()
    source_frame = str(args.source_frame).zfill(6)
    pose_dir = (
        args.pose_dir.expanduser().resolve()
        if args.pose_dir is not None
        else event_dir / "poses_official_candidate"
    )
    output_root = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else event_dir / "pose_validation_official_candidate"
    )
    if not pose_dir.is_dir():
        raise FileNotFoundError(f"候选 Pose 目录不存在：{pose_dir}")

    annotation = _load_annotation(event_dir / "annotation_draft.json")
    target_frames = (
        [str(frame).zfill(6) for frame in args.target_frames]
        if args.target_frames
        else [
            str(frame).zfill(6)
            for frame in annotation.get("roles", {}).get(
                "no_hand_frames",
                [],
            )
        ]
    )
    if not target_frames:
        raise ValueError("没有 target frames")

    calib_path = event_dir / "calib" / f"camera{args.camera}.npz"
    with np.load(calib_path) as calibration:
        K = np.asarray(calibration["K"], dtype=np.float64).reshape(3, 3)
        width = int(np.asarray(calibration["width"]).reshape(-1)[0])
        height = int(np.asarray(calibration["height"]).reshape(-1)[0])

    source_rgb_path = _find_rgb(event_dir, source_frame, args.camera)
    source_depth_path = (
        event_dir / "depth" / f"{source_frame}_camera{args.camera}.png"
    )
    source_image = cv2.imread(str(source_rgb_path), cv2.IMREAD_COLOR)
    source_depth = cv2.imread(str(source_depth_path), cv2.IMREAD_UNCHANGED)
    if source_image is None:
        raise IOError(source_rgb_path)
    if source_depth is None:
        raise IOError(source_depth_path)

    if (args.u is None) != (args.v is None):
        raise ValueError("--u 和 --v 必须同时给出")
    source_uv = (
        (float(args.u), float(args.v))
        if args.u is not None
        else _select_point(source_image, source_frame)
    )
    depth_m, depth_count = _robust_depth(
        source_depth,
        source_uv[0],
        source_uv[1],
        args.depth_radius,
    )
    point_source_camera = _unproject(
        source_uv[0],
        source_uv[1],
        depth_m,
        K,
    )

    output_root.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "source_frame": source_frame,
        "source_uv": [source_uv[0], source_uv[1]],
        "source_depth_m": depth_m,
        "source_depth_sample_count": depth_count,
        "target_frames": target_frames,
        "pose_dir": str(pose_dir),
        "output_dir": str(output_root),
        "conventions": {},
    }

    # Save the selected source point.
    selected = source_image.copy()
    cv2.drawMarker(
        selected,
        (int(round(source_uv[0])), int(round(source_uv[1]))),
        (0, 255, 0),
        cv2.MARKER_CROSS,
        34,
        4,
        cv2.LINE_AA,
    )
    cv2.imwrite(str(output_root / "source_selected_point.jpg"), selected)

    for convention in ("camera_to_world", "world_to_camera"):
        convention_dir = output_root / convention
        convention_dir.mkdir(parents=True, exist_ok=True)

        source_pose_path = (
            pose_dir
            / f"{source_frame}_T_world_camera{args.camera}.npy"
        )
        T_world_source = _read_pose(source_pose_path, convention)
        point_world = T_world_source @ point_source_camera

        convention_report: list[dict[str, Any]] = []
        for target_frame in target_frames:
            target_pose_path = (
                pose_dir
                / f"{target_frame}_T_world_camera{args.camera}.npy"
            )
            T_world_target = _read_pose(target_pose_path, convention)
            T_target_source = np.linalg.inv(T_world_target) @ T_world_source
            point_target = np.linalg.inv(T_world_target) @ point_world
            uv = _project(point_target, K)

            relative_translation = float(
                np.linalg.norm(T_target_source[:3, 3])
            )
            relative_rotation = _rotation_angle_deg(
                T_target_source[:3, :3]
            )
            in_image = (
                uv is not None
                and 0 <= uv[0] < width
                and 0 <= uv[1] < height
            )

            image_path = _find_rgb(event_dir, target_frame, args.camera)
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(image_path)
            visualization = _draw_result(
                image,
                uv,
                convention,
                source_frame,
                target_frame,
                float(point_target[2]),
            )
            cv2.imwrite(
                str(convention_dir / f"{target_frame}_projection.jpg"),
                visualization,
            )

            convention_report.append(
                {
                    "target_frame": target_frame,
                    "projected_uv": None if uv is None else [uv[0], uv[1]],
                    "projected_z_m": float(point_target[2]),
                    "in_image": bool(in_image),
                    "relative_translation_m": relative_translation,
                    "relative_rotation_deg": relative_rotation,
                }
            )
            print(
                f"{convention} | {target_frame}: "
                f"uv={uv}, z={point_target[2]:.3f}m, "
                f"in_image={in_image}, "
                f"dT={relative_translation:.3f}m, "
                f"dR={relative_rotation:.2f}deg"
            )

        report["conventions"][convention] = convention_report

    (output_root / "pose_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n结果目录：{output_root}")
    print(
        "比较 camera_to_world 和 world_to_camera 两组投影图；"
        "标记落在同一静态场景点上的 convention 才是正确方向。"
    )


if __name__ == "__main__":
    main()
