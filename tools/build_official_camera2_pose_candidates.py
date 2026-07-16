#!/usr/bin/env python3
"""Build non-final rectified camera2 pose candidates from official DAS semantics.

The transform chain follows the implementation in official das-datakit:

    T_world_camera_rect = T_world_body @ R_BODY @ T_body_camera_rect

``T_world_body`` comes from pose.txt and ``T_body_camera_rect`` comes from the
rectified event calibration's ``T_ref_cam``. Outputs are deliberately written
to ``poses_official_candidate`` and must pass static-scene validation before
they can become formal poses or drive grasp propagation.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


R_BODY = np.array(
    [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)


def _read_pose_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(path, comments="#", dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape[1] != 8:
        raise ValueError(f"expected timestamp + 7 pose values, got {values.shape}")
    if not np.all(np.diff(values[:, 0]) > 0):
        raise ValueError("pose.txt timestamps must be strictly increasing")
    return values[:, 0], values[:, 1:]


def _read_event_records(path: Path) -> list[dict[str, Any]]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError(f"no event records in {path}")
    return records


def _nearest_index(reference: np.ndarray, query: float) -> int:
    index = int(np.searchsorted(reference, query))
    index = min(max(index, 0), len(reference) - 1)
    previous = max(index - 1, 0)
    if abs(reference[previous] - query) < abs(reference[index] - query):
        return previous
    return index


def _quaternion_to_matrix(quaternion_xyzw: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(quaternion_xyzw, dtype=np.float64).reshape(4)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1e-12:
        raise ValueError("zero-norm quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _pose_to_matrix(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64).reshape(7)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _quaternion_to_matrix(pose[3:])
    transform[:3, 3] = pose[:3]
    return transform


def _validate_rigid_transform(name: str, transform: np.ndarray) -> None:
    transform = np.asarray(transform, dtype=np.float64)
    if transform.shape != (4, 4):
        raise ValueError(f"{name} must be 4x4, got {transform.shape}")
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-9):
        raise ValueError(f"{name} has an invalid homogeneous last row")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
        raise ValueError(f"{name} rotation is not orthonormal")
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-6):
        raise ValueError(f"{name} rotation determinant is not +1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_dir", type=Path)
    parser.add_argument("--pose-txt", type=Path, default=Path("pose.txt"))
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument("--max-time-error-ms", type=float, default=1.0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    event_dir = args.event_dir.expanduser().resolve()
    pose_txt = args.pose_txt.expanduser().resolve()
    frames_path = event_dir / "frames.jsonl"
    calibration_path = event_dir / "calib" / f"camera{args.camera}.npz"
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else event_dir / "poses_official_candidate"
    )
    for path in (event_dir, pose_txt, frames_path, calibration_path):
        if not path.exists():
            raise FileNotFoundError(path)

    existing = list(output_dir.glob("*.npy")) if output_dir.exists() else []
    if existing and not args.overwrite:
        raise FileExistsError(
            f"{output_dir} already contains {len(existing)} npy files; "
            "use --overwrite only after reviewing them"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    pose_times, poses = _read_pose_txt(pose_txt)
    records = _read_event_records(frames_path)
    with np.load(calibration_path) as calibration:
        if "T_ref_cam" not in calibration:
            raise KeyError(f"{calibration_path} has no T_ref_cam")
        t_body_camera_rect = np.asarray(
            calibration["T_ref_cam"], dtype=np.float64
        ).reshape(4, 4)
        composition_error = None
        if {
            "T_ref_cam_original",
            "T_original_from_rectified",
        }.issubset(calibration.files):
            composed = (
                np.asarray(calibration["T_ref_cam_original"], dtype=np.float64)
                @ np.asarray(
                    calibration["T_original_from_rectified"], dtype=np.float64
                )
            )
            composition_error = float(np.max(np.abs(composed - t_body_camera_rect)))

    r_body_4x4 = np.eye(4, dtype=np.float64)
    r_body_4x4[:3, :3] = R_BODY
    _validate_rigid_transform("R_BODY", r_body_4x4)
    _validate_rigid_transform("T_body_camera_rect", t_body_camera_rect)

    output_records: list[dict[str, Any]] = []
    for record in records:
        frame = str(record["frame"]).zfill(6)
        timestamp = float(record["timestamp"])
        index = _nearest_index(pose_times, timestamp)
        time_error_ms = abs(float(pose_times[index]) - timestamp) * 1000.0
        if time_error_ms > args.max_time_error_ms:
            raise RuntimeError(
                f"frame {frame} pose time error {time_error_ms:.6f} ms exceeds "
                f"{args.max_time_error_ms:.6f} ms"
            )
        t_world_body = _pose_to_matrix(poses[index])
        t_world_camera = t_world_body @ r_body_4x4 @ t_body_camera_rect
        _validate_rigid_transform(f"T_world_camera[{frame}]", t_world_camera)
        output_path = output_dir / f"{frame}_T_world_camera{args.camera}.npy"
        np.save(output_path, t_world_camera)
        output_records.append(
            {
                "frame": frame,
                "image_timestamp": timestamp,
                "pose_index": index,
                "pose_timestamp": float(pose_times[index]),
                "time_error_ms": time_error_ms,
                "output": output_path.name,
            }
        )

    report = {
        "status": "candidate_only_static_validation_required",
        "event_dir": str(event_dir),
        "pose_txt": str(pose_txt),
        "calibration": str(calibration_path),
        "output_dir": str(output_dir),
        "camera": args.camera,
        "formula": "T_world_camera_rect = T_world_body @ R_BODY @ T_body_camera_rect",
        "official_source": (
            "das-datakit/scripts/export_projected_hand_frames.py::"
            "_build_vio_from_camera_transform"
        ),
        "R_BODY": R_BODY.tolist(),
        "T_body_camera_rect_source": "event calib camera2.npz:T_ref_cam",
        "T_body_camera_rect": t_body_camera_rect.tolist(),
        "rectified_extrinsic_composition_max_abs_error": composition_error,
        "frame_count": len(output_records),
        "max_time_error_ms": max(
            record["time_error_ms"] for record in output_records
        ),
        "frames": output_records,
        "next_gate": (
            "Validate a static RGB-D scene point across frames before using "
            "these poses for grasp propagation."
        ),
    }
    report_path = output_dir / "pose_candidate_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(output_records)} candidate poses to {output_dir}")
    print(f"Max timestamp error: {report['max_time_error_ms']:.9f} ms")
    print(f"Report: {report_path}")
    print("CANDIDATE ONLY: static-scene validation is still required.")


if __name__ == "__main__":
    main()
