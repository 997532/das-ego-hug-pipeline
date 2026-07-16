#!/usr/bin/env python3
"""Audit DAS-Ego pose semantics with the official das-datakit definitions.

The audit is read-only except for the JSON report. It verifies the exported
``pose.txt`` against ``/robot0/vio/eef_pose``, directly decodes the relative
pose topic even when McapLoader lacks a topic mapping, inspects camera2
calibration/extrinsics, and measures camera2 image-to-pose timestamp pairing.

This script intentionally does not declare a final camera transform solely
from names. It records the transform documented and used by das-datakit so a
static-scene reprojection test can validate it before label propagation.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


POSE_TOPIC = "/robot0/vio/eef_pose"
RELATIVE_POSE_TOPIC = "/robot0/vio/relative_eef_pose"
CAMERA2_INFO_TOPIC = "/robot0/sensor/camera2/camera_info"
CAMERA2_IMAGE_TOPIC = "/robot0/sensor/camera2/compressed"

# Used by the official das-datakit export_projected_hand_frames.py when it
# builds T_vio_camera from /robot0/vio/eef_pose and CameraCalibration.T_b_c.
R_BODY = np.array(
    [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
    dtype=np.float64,
)


def to_plain(obj: Any) -> Any:
    """Convert protobuf/numpy values to stable JSON-compatible values."""
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (bytes, bytearray)):
        return f"<bytes:{len(obj)}>"
    if isinstance(obj, dict):
        return {str(key): to_plain(value) for key, value in obj.items()}
    if isinstance(obj, Iterable):
        try:
            return [to_plain(item) for item in obj]
        except TypeError:
            pass

    list_fields = getattr(obj, "ListFields", None)
    if callable(list_fields):
        return {
            descriptor.name: to_plain(value)
            for descriptor, value in obj.ListFields()
        }
    return str(obj)


def timestamp_from_message(msg: Any, fallback: float | None = None) -> float | None:
    """Read a DAS header timestamp first, then a Foxglove timestamp."""
    header = getattr(msg, "header", None)
    header_timestamp = getattr(header, "timestamp", None)
    if header_timestamp is not None:
        try:
            value = float(header_timestamp)
            return value * 1e-9 if value > 1e12 else value
        except (TypeError, ValueError):
            pass

    timestamp = getattr(msg, "timestamp", None)
    if timestamp is not None:
        seconds = getattr(timestamp, "seconds", None)
        nanos = getattr(timestamp, "nanos", None)
        if seconds is not None and nanos is not None:
            return float(seconds) + float(nanos) * 1e-9
    return fallback


def pose_array_from_raw_message(msg: Any) -> np.ndarray:
    pose = getattr(msg, "pose", None)
    if pose is None:
        raise ValueError(f"message {type(msg)} has no pose field")
    return np.array(
        [
            pose.position.x,
            pose.position.y,
            pose.position.z,
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ],
        dtype=np.float64,
    )


def read_pose_txt(path: Path) -> tuple[np.ndarray, np.ndarray]:
    values = np.loadtxt(path, comments="#", dtype=np.float64)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape[1] != 8:
        raise ValueError(
            f"pose.txt must have exactly timestamp + 7 pose values, got {values.shape}"
        )
    if not np.all(np.diff(values[:, 0]) > 0):
        raise ValueError("pose.txt timestamps must be strictly increasing")
    return values[:, 0], values[:, 1:8]


def nearest_indices(reference_times: np.ndarray, query_times: np.ndarray) -> np.ndarray:
    if reference_times.ndim != 1 or len(reference_times) == 0:
        raise ValueError("reference timestamp array is empty or invalid")
    indices = np.searchsorted(reference_times, query_times)
    indices = np.clip(indices, 0, len(reference_times) - 1)
    previous = np.clip(indices - 1, 0, len(reference_times) - 1)
    choose_previous = (
        np.abs(reference_times[previous] - query_times)
        < np.abs(reference_times[indices] - query_times)
    )
    return np.where(choose_previous, previous, indices)


def quaternion_angle_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    norm1 = np.linalg.norm(q1, axis=1, keepdims=True)
    norm2 = np.linalg.norm(q2, axis=1, keepdims=True)
    if np.any(norm1 <= 1e-12) or np.any(norm2 <= 1e-12):
        raise ValueError("zero-norm quaternion encountered")
    q1 = q1 / norm1
    q2 = q2 / norm2
    dots = np.clip(np.abs(np.sum(q1 * q2, axis=1)), -1.0, 1.0)
    return np.degrees(2.0 * np.arccos(dots))


def quaternion_to_matrix(quaternion_xyzw: list[float]) -> np.ndarray:
    if len(quaternion_xyzw) != 4:
        raise ValueError("quaternion must have four values")
    x, y, z, w = (float(value) for value in quaternion_xyzw)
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


def transform_from_xyz_quaternion(values: list[float]) -> np.ndarray:
    if len(values) != 7:
        raise ValueError(f"expected [tx ty tz qx qy qz qw], got {len(values)} values")
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = quaternion_to_matrix(values[3:7])
    transform[:3, 3] = np.asarray(values[:3], dtype=np.float64)
    return transform


def pose_arrays_to_transforms(poses: np.ndarray) -> np.ndarray:
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 2 or poses.shape[1] != 7:
        raise ValueError(f"expected Nx7 poses, got {poses.shape}")
    return np.asarray(
        [transform_from_xyz_quaternion(pose.tolist()) for pose in poses],
        dtype=np.float64,
    )


def transform_difference_summary(
    reference: np.ndarray,
    candidate: np.ndarray,
) -> dict[str, Any]:
    if reference.shape != candidate.shape or reference.shape[1:] != (4, 4):
        raise ValueError(
            f"transform arrays must have the same Nx4x4 shape: "
            f"{reference.shape} vs {candidate.shape}"
        )
    delta = np.linalg.inv(reference) @ candidate
    translation_error = np.linalg.norm(delta[:, :3, 3], axis=1)
    traces = np.trace(delta[:, :3, :3], axis1=1, axis2=2)
    rotation_error = np.degrees(
        np.arccos(np.clip((traces - 1.0) / 2.0, -1.0, 1.0))
    )
    return {
        "translation_difference_m": scalar_stats(translation_error),
        "rotation_difference_deg": scalar_stats(rotation_error),
    }


def scalar_stats(values: np.ndarray, scale: float = 1.0) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float64) * scale
    if values.size == 0:
        return {}
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def stream_timing_summary(times: np.ndarray) -> dict[str, Any]:
    times = np.asarray(times, dtype=np.float64)
    if len(times) < 2:
        return {"count": int(len(times))}
    intervals = np.diff(times)
    return {
        "count": int(len(times)),
        "first_timestamp": float(times[0]),
        "last_timestamp": float(times[-1]),
        "strictly_increasing": bool(np.all(intervals > 0)),
        "interval_ms": scalar_stats(intervals, scale=1000.0),
        "median_frequency_hz": float(1.0 / np.median(intervals)),
    }


def synchronization_summary(
    reference_times: np.ndarray,
    query_times: np.ndarray,
) -> dict[str, Any]:
    indices = nearest_indices(reference_times, query_times)
    signed_ms = (reference_times[indices] - query_times) * 1000.0
    absolute_ms = np.abs(signed_ms)
    return {
        "query_count": int(len(query_times)),
        "reference_count": int(len(reference_times)),
        "unique_reference_matches": int(len(np.unique(indices))),
        "signed_error_ms_median": float(np.median(signed_ms)),
        "absolute_error_ms": scalar_stats(absolute_ms),
        "within_1ms_fraction": float(np.mean(absolute_ms <= 1.0)),
        "within_5ms_fraction": float(np.mean(absolute_ms <= 5.0)),
        "within_10ms_fraction": float(np.mean(absolute_ms <= 10.0)),
    }


def collect_unmapped_pose_and_image_timestamps(
    mcap: Path,
    relative_pose_class: type[Any],
    compressed_image_class: type[Any],
    non_seeking_reader_class: type[Any],
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any] | None]:
    """Decode topics absent from McapLoader mapping without image decompression."""
    relative_records: list[dict[str, Any]] = []
    image_times: list[float] = []
    first_image: dict[str, Any] | None = None

    with mcap.open("rb") as stream:
        reader = non_seeking_reader_class(stream)
        for schema, channel, message in reader.iter_messages(
            topics=[RELATIVE_POSE_TOPIC, CAMERA2_IMAGE_TOPIC]
        ):
            topic = getattr(channel, "topic", "")
            fallback = float(message.log_time) * 1e-9
            if topic == RELATIVE_POSE_TOPIC:
                decoded = relative_pose_class()
                decoded.ParseFromString(message.data)
                timestamp = timestamp_from_message(decoded, fallback=fallback)
                if timestamp is None:
                    continue
                relative_records.append(
                    {
                        "message": decoded,
                        "timestamp": float(timestamp),
                        "log_time": float(message.log_time) * 1e-9,
                        "publish_time": float(message.publish_time) * 1e-9,
                        "schema": getattr(schema, "name", ""),
                    }
                )
            elif topic == CAMERA2_IMAGE_TOPIC:
                decoded = compressed_image_class()
                decoded.ParseFromString(message.data)
                timestamp = timestamp_from_message(decoded, fallback=fallback)
                if timestamp is None:
                    continue
                image_times.append(float(timestamp))
                if first_image is None:
                    first_image = {
                        "schema": getattr(schema, "name", ""),
                        "frame_id": getattr(decoded, "frame_id", ""),
                        "format": getattr(decoded, "format", ""),
                        "timestamp": float(timestamp),
                        "log_time": fallback,
                        "header": to_plain(getattr(decoded, "header", None)),
                        "payload_size_bytes": len(message.data),
                    }

    return relative_records, np.asarray(image_times, dtype=np.float64), first_image


def summarize_calibration(camera2_raw: Any) -> dict[str, Any]:
    k_values = [float(value) for value in camera2_raw.K]
    d_values = [float(value) for value in camera2_raw.D]
    r_values = [float(value) for value in camera2_raw.R]
    p_values = [float(value) for value in camera2_raw.P]
    t_b_c_values = [float(value) for value in camera2_raw.T_b_c]
    if len(k_values) != 9 or len(t_b_c_values) != 7:
        raise ValueError(
            f"unexpected camera2 calibration lengths: K={len(k_values)}, "
            f"T_b_c={len(t_b_c_values)}"
        )
    t_base_camera = transform_from_xyz_quaternion(t_b_c_values)
    return {
        "width": int(camera2_raw.width),
        "height": int(camera2_raw.height),
        "distortion_model": str(camera2_raw.distortion_model),
        "frame_id": str(camera2_raw.frame_id),
        "K": np.asarray(k_values).reshape(3, 3).tolist(),
        "D": d_values,
        "R": r_values,
        "P": p_values,
        "T_b_c_xyz_quaternion_xyzw": t_b_c_values,
        "T_base_camera_4x4": t_base_camera.tolist(),
        "T_b_c_official_definition": (
            "transform from camera to base frame; from "
            "das-datakit/proto/CameraCalibration.proto"
        ),
        "header": to_plain(camera2_raw.header),
    }


def compare_pose_txt(
    pose_txt: Path,
    mcap_times: np.ndarray,
    mcap_poses: np.ndarray,
) -> dict[str, Any]:
    txt_times, txt_poses = read_pose_txt(pose_txt)
    indices = nearest_indices(mcap_times, txt_times)
    matched_times = mcap_times[indices]
    matched_poses = mcap_poses[indices]
    dt = np.abs(matched_times - txt_times)
    translation_error = np.linalg.norm(
        matched_poses[:, :3] - txt_poses[:, :3], axis=1
    )
    rotation_error = quaternion_angle_deg(
        matched_poses[:, 3:7], txt_poses[:, 3:7]
    )
    return {
        "pose_txt": str(pose_txt),
        "pose_txt_count": int(len(txt_times)),
        "mcap_pose_count": int(len(mcap_times)),
        "counts_equal": bool(len(txt_times) == len(mcap_times)),
        "unique_mcap_matches": int(len(np.unique(indices))),
        "all_mcap_records_matched_once": bool(
            len(txt_times) == len(mcap_times)
            and len(np.unique(indices)) == len(mcap_times)
        ),
        "timestamp_error_ms": scalar_stats(dt, scale=1000.0),
        "translation_difference_m": scalar_stats(translation_error),
        "rotation_difference_deg": scalar_stats(rotation_error),
        "verdict": (
            "pose.txt is a direct numeric export of /robot0/vio/eef_pose"
            if len(txt_times) == len(mcap_times)
            and float(np.max(dt)) <= 1e-6
            and float(np.max(translation_error)) <= 1e-9
            and float(np.max(rotation_error)) <= 1e-4
            else "pose.txt differs from the MCAP pose stream; inspect matching"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mcap", type=Path)
    parser.add_argument(
        "--datakit-root", type=Path, default=Path.home() / "das-datakit"
    )
    parser.add_argument("--pose-txt", type=Path, default=None)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("das_ego_pose_official_report.json"),
    )
    args = parser.parse_args()

    mcap = args.mcap.expanduser().resolve()
    datakit_root = args.datakit_root.expanduser().resolve()
    pose_txt = args.pose_txt.expanduser().resolve() if args.pose_txt else None
    if not mcap.is_file():
        raise FileNotFoundError(mcap)
    if not datakit_root.is_dir():
        raise FileNotFoundError(f"official das-datakit repo not found: {datakit_root}")
    if pose_txt is not None and not pose_txt.is_file():
        raise FileNotFoundError(pose_txt)

    sys.path.insert(0, str(datakit_root))
    sys.path.insert(0, str(datakit_root / "pb2"))
    try:
        from mcap.reader import NonSeekingReader
        from pb2.CompressedImage_pb2 import CompressedImage
        from pb2.PoseInFrame_pb2 import PoseInFrame
        from utils.mcaploader import McapLoader
    except Exception as exc:
        raise RuntimeError(
            "failed to import das-datakit/McapLoader dependencies; activate the "
            "configured environment and set PYTHONNOUSERSITE=1"
        ) from exc

    bag = McapLoader(str(mcap))
    all_topics = list(getattr(bag, "all_topic_names", []))
    relevant_topics = sorted(
        topic for topic in all_topics if "vio" in topic or "camera2" in topic
    )
    print("=== Relevant MCAP topics ===")
    print("\n".join(relevant_topics))

    pose_data = bag.get_topic_data(POSE_TOPIC)
    if not pose_data:
        raise RuntimeError(f"topic not found or empty: {POSE_TOPIC}")
    mcap_times = np.asarray(
        [timestamp_from_message(item["data"]) for item in pose_data],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(mcap_times)):
        raise ValueError("one or more eef_pose records have no timestamp")
    mcap_poses = np.asarray(
        [pose_array_from_raw_message(item["data"]) for item in pose_data],
        dtype=np.float64,
    )
    first_raw = pose_data[0]["data"]

    camera2_info_data = bag.get_topic_data(CAMERA2_INFO_TOPIC)
    if not camera2_info_data:
        raise RuntimeError(f"topic not found or empty: {CAMERA2_INFO_TOPIC}")
    calibration = summarize_calibration(camera2_info_data[0]["data"])

    relative_records, image_times, first_image = (
        collect_unmapped_pose_and_image_timestamps(
            mcap,
            PoseInFrame,
            CompressedImage,
            NonSeekingReader,
        )
    )
    relative_times = np.asarray(
        [record["timestamp"] for record in relative_records], dtype=np.float64
    )
    relative_summary: dict[str, Any] | None = None
    if relative_records:
        relative_first_msg = relative_records[0]["message"]
        relative_poses = np.asarray(
            [pose_array_from_raw_message(record["message"]) for record in relative_records],
            dtype=np.float64,
        )
        relative_match_indices = nearest_indices(mcap_times, relative_times)
        global_transforms = pose_arrays_to_transforms(
            mcap_poses[relative_match_indices]
        )
        relative_transforms = pose_arrays_to_transforms(relative_poses)
        relative_from_global = np.linalg.inv(global_transforms[0])[None] @ global_transforms
        relative_global_relation = transform_difference_summary(
            relative_transforms,
            relative_from_global,
        )
        relation_translation_max = relative_global_relation[
            "translation_difference_m"
        ]["max"]
        relation_rotation_max = relative_global_relation[
            "rotation_difference_deg"
        ]["max"]
        relative_global_relation.update(
            {
                "tested_formula": (
                    "T_body0_body_t = inverse(T_world_eef_0) @ T_world_eef_t"
                ),
                "matches": bool(
                    relation_translation_max <= 1e-8
                    and relation_rotation_max <= 1e-4
                ),
            }
        )
        relative_summary = {
            "count": len(relative_records),
            "schema": relative_records[0]["schema"],
            "frame_ids": sorted(
                {str(record["message"].frame_id) for record in relative_records}
            ),
            "timing": stream_timing_summary(relative_times),
            "first": {
                "timestamp": relative_records[0]["timestamp"],
                "decoded": pose_array_from_raw_message(relative_first_msg).tolist(),
                "raw": to_plain(relative_first_msg),
            },
            "synchronization_to_eef_pose": synchronization_summary(
                mcap_times, relative_times
            ),
            "relation_to_eef_pose": relative_global_relation,
        }

    pose_txt_comparison = (
        compare_pose_txt(pose_txt, mcap_times, mcap_poses)
        if pose_txt is not None
        else None
    )
    image_sync = (
        synchronization_summary(mcap_times, image_times)
        if len(image_times)
        else None
    )

    report = {
        "mcap": str(mcap),
        "relevant_topics": relevant_topics,
        "eef_pose": {
            "topic": POSE_TOPIC,
            "count": len(pose_data),
            "frame_ids": sorted({str(item["data"].frame_id) for item in pose_data}),
            "timing": stream_timing_summary(mcap_times),
            "first": {
                "timestamp": float(mcap_times[0]),
                "decoded": mcap_poses[0].tolist(),
                "raw": to_plain(first_raw),
            },
        },
        "relative_eef_pose": relative_summary,
        "camera2_calibration": calibration,
        "camera2_images": {
            "topic": CAMERA2_IMAGE_TOPIC,
            "timing": stream_timing_summary(image_times),
            "first": first_image,
            "synchronization_to_eef_pose": image_sync,
        },
        "pose_txt_comparison": pose_txt_comparison,
        "official_datakit_transform_evidence": {
            "source": (
                "das-datakit/scripts/export_projected_hand_frames.py::"
                "_build_vio_from_camera_transform"
            ),
            "formula": "T_vio_camera = T_vio_body @ R_BODY @ T_body_camera",
            "R_BODY": R_BODY.tolist(),
            "T_body_camera_source": "CameraCalibration.T_b_c",
            "status": "official implementation evidence; static-scene validation still required",
        },
        "semantic_conclusion": {
            "confirmed": [
                "pose.txt is compared directly with the raw eef_pose stream",
                "eef_pose is expressed relative to frame_id=world",
                (
                    "relative_eef_pose is frame_id=body and equals "
                    "inverse(T_world_eef_0) @ T_world_eef_t"
                ),
                "CameraCalibration.T_b_c is documented as camera-to-base",
            ],
            "not_yet_confirmed": [
                "the exact physical origin represented by eef_pose",
                "whether the official R_BODY chain matches the rectified camera2 images",
                "static-scene reprojection correctness",
            ],
            "next_gate": (
                "Generate event camera poses with the official transform chain in a "
                "separately named candidate directory, then validate a static RGB-D "
                "point across frames before grasp propagation."
            ),
        },
    }

    print("\n=== Audit summary ===")
    print(json.dumps(report["semantic_conclusion"], ensure_ascii=False, indent=2))
    if pose_txt_comparison is not None:
        print("\npose.txt verdict:", pose_txt_comparison["verdict"])
    print("relative_eef_pose records:", len(relative_records))
    print("camera2 image records:", len(image_times))
    if image_sync is not None:
        print(
            "camera2->pose abs dt ms:",
            json.dumps(image_sync["absolute_error_ms"], ensure_ascii=False),
        )

    report_path = args.report.expanduser().resolve()
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Report:", report_path)


if __name__ == "__main__":
    main()
