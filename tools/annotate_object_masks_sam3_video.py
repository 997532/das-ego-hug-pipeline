#!/usr/bin/env python3
"""Track a text-described object through a video with SAM 3 and save binary masks.

The script supports two input forms:

1. An event directory containing ``rgb/<frame>_camera<camera>.*`` images.
   Output mask names preserve the original frame ids and can be used directly by
   ``build_final_annotations.py`` and ``das_ego_to_hug.py``.
2. An MP4/AVI/MOV video. Output frame ids are generated from ``--frame-start``.

SAM 3 Video performs text-conditioned detection and identity-preserving tracking
across the whole sequence. By default, this script selects one persistent target
track (the object id visible in the most frames, then the highest median score)
and writes one full-resolution mask per frame.

Mask contract:

- single-channel uint8 PNG;
- background = 0;
- selected object = 255;
- filename = ``<frame>_camera<camera>.png``;
- incremental ``mask_annotation_report.json``;
- optional per-frame previews and preview videos.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Iterable

import cv2
import numpy as np
import torch
from PIL import Image

try:
    import transformers
    from transformers import Sam3VideoModel, Sam3VideoProcessor
except ImportError as exc:  # pragma: no cover - depends on user's environment
    raise ImportError(
        "当前 transformers 不包含 Sam3VideoModel/Sam3VideoProcessor。"
        "请升级到支持 SAM 3 Video 的版本。"
    ) from exc


VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class FrameRecord:
    """One frame in the pre-loaded SAM 3 video session."""

    session_index: int
    source_index: int
    frame_id: str
    image_rgb: np.ndarray
    source_path: str

    @property
    def height(self) -> int:
        return int(self.image_rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.image_rgb.shape[1])


@dataclass
class FrameObjects:
    """Post-processed SAM 3 objects for one frame."""

    object_ids: np.ndarray
    masks: np.ndarray
    scores: np.ndarray
    boxes: np.ndarray


# -----------------------------------------------------------------------------
# Generic helpers
# -----------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp.png")
    if not cv2.imwrite(str(temporary), mask):
        raise IOError(f"写入 Mask 失败: {temporary}")
    temporary.replace(path)


def _to_numpy(value: Any, dtype: np.dtype | None = None) -> np.ndarray:
    if value is None:
        array = np.empty((0,), dtype=np.float32)
    elif torch.is_tensor(value):
        array = value.detach().float().cpu().numpy()
    else:
        array = np.asarray(value)
    return array.astype(dtype, copy=False) if dtype is not None else array


def _normalize_masks(value: Any, height: int, width: int) -> np.ndarray:
    """Return boolean masks with shape (N, H, W)."""

    masks = _to_numpy(value)
    if masks.size == 0:
        return np.zeros((0, height, width), dtype=bool)

    while masks.ndim > 3 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim == 2:
        masks = masks[None]
    if masks.ndim != 3:
        raise ValueError(f"无法解析 SAM3 video masks shape={masks.shape}")

    result: list[np.ndarray] = []
    for mask in masks:
        mask_2d = np.asarray(mask)
        if mask_2d.shape != (height, width):
            mask_2d = cv2.resize(
                mask_2d.astype(np.float32),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
        result.append(mask_2d > 0)
    return np.stack(result, axis=0) if result else np.zeros((0, height, width), bool)


def _normalize_vector(value: Any, length: int, default: float = 0.0) -> np.ndarray:
    array = _to_numpy(value).reshape(-1)
    if array.size < length:
        array = np.pad(array, (0, length - array.size), constant_values=default)
    return array[:length]


def _normalize_boxes(value: Any, length: int) -> np.ndarray:
    boxes = _to_numpy(value)
    if boxes.size == 0:
        return np.zeros((length, 4), dtype=np.float32)
    boxes = boxes.reshape(-1, 4)
    if len(boxes) < length:
        boxes = np.concatenate(
            [boxes, np.zeros((length - len(boxes), 4), dtype=boxes.dtype)],
            axis=0,
        )
    return boxes[:length].astype(np.float32, copy=False)


def _mask_stats(mask: np.ndarray) -> dict[str, Any]:
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError(f"Mask 必须为 uint8 HxW，实际 {mask.dtype} {mask.shape}")
    values = sorted(int(x) for x in np.unique(mask))
    if not set(values).issubset({0, 255}):
        raise ValueError(f"Mask 只能包含 0/255，实际 {values}")

    ys, xs = np.nonzero(mask)
    stats: dict[str, Any] = {
        "shape_hw": [int(mask.shape[0]), int(mask.shape[1])],
        "dtype": str(mask.dtype),
        "binary_values": values,
        "foreground_pixels": int(xs.size),
        "foreground_ratio": float(xs.size / mask.size),
    }
    stats["bbox_xyxy"] = (
        [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
        if xs.size
        else None
    )
    return stats


def _largest_component(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    label = 1 + int(np.argmax(areas))
    return (labels == label).astype(np.uint8) * 255


def _depth_stats(depth_path: Path | None, mask: np.ndarray) -> dict[str, Any]:
    if depth_path is None or not depth_path.is_file():
        return {"available": False, "path": str(depth_path) if depth_path else None}

    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2 or depth.shape != mask.shape:
        return {
            "available": False,
            "path": str(depth_path),
            "error": "read_failed_or_shape_mismatch",
        }

    foreground = mask > 0
    foreground_count = int(np.count_nonzero(foreground))
    values = depth[foreground & (depth > 0)].astype(np.float64)
    if values.size == 0:
        return {
            "available": True,
            "path": str(depth_path),
            "valid_depth_pixels": 0,
            "valid_depth_ratio": 0.0,
        }

    depth_median = float(np.median(values))
    return {
        "available": True,
        "path": str(depth_path),
        "valid_depth_pixels": int(values.size),
        "valid_depth_ratio": float(values.size / max(foreground_count, 1)),
        "median_depth_mm": depth_median,
        "mad_depth_mm": float(np.median(np.abs(values - depth_median))),
        "min_depth_mm": float(values.min()),
        "max_depth_mm": float(values.max()),
    }


def _comparison(prediction: np.ndarray, reference_path: Path | None) -> dict[str, Any]:
    if reference_path is None or not reference_path.is_file():
        return {
            "available": False,
            "path": str(reference_path) if reference_path else None,
        }

    reference = cv2.imread(str(reference_path), cv2.IMREAD_GRAYSCALE)
    if reference is None or reference.shape != prediction.shape:
        return {
            "available": False,
            "path": str(reference_path),
            "error": "read_failed_or_shape_mismatch",
        }

    pred = prediction > 0
    ref = reference > 0
    intersection = int(np.count_nonzero(pred & ref))
    union = int(np.count_nonzero(pred | ref))
    pred_count = int(np.count_nonzero(pred))
    ref_count = int(np.count_nonzero(ref))
    return {
        "available": True,
        "path": str(reference_path),
        "iou": float(intersection / union) if union else 1.0,
        "dice": float(2 * intersection / (pred_count + ref_count))
        if (pred_count + ref_count)
        else 1.0,
        "precision": float(intersection / pred_count) if pred_count else 0.0,
        "recall": float(intersection / ref_count) if ref_count else 0.0,
    }


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 --device cuda，但当前 CUDA 不可用")
    return torch.device(value)


def _resolve_dtype(value: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        return torch.float32
    if value == "auto":
        return torch.bfloat16
    return {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[value]


# -----------------------------------------------------------------------------
# Input loading
# -----------------------------------------------------------------------------


def _frame_id_from_image(path: Path, camera: int) -> str | None:
    match = re.fullmatch(
        rf"(.+)_camera{camera}\.(?:jpg|jpeg|png|bmp|webp)",
        path.name,
        flags=re.IGNORECASE,
    )
    return match.group(1) if match else None


def _read_image_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"无法读取图像: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_image_sequence(
    input_path: Path,
    camera: int,
    requested_frames: list[str] | None,
    stride: int,
    max_frames: int | None,
) -> tuple[list[FrameRecord], float, Path | None]:
    rgb_dir = input_path / "rgb" if (input_path / "rgb").is_dir() else input_path
    if not rgb_dir.is_dir():
        raise FileNotFoundError(f"RGB 序列目录不存在: {rgb_dir}")

    indexed: dict[str, Path] = {}
    for path in rgb_dir.iterdir():
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            frame_id = _frame_id_from_image(path, camera)
            if frame_id is not None:
                indexed[frame_id] = path

    if not indexed:
        raise FileNotFoundError(
            f"在 {rgb_dir} 中找不到 *_camera{camera}.jpg/png 图像"
        )

    if requested_frames:
        missing = [frame for frame in requested_frames if frame not in indexed]
        if missing:
            raise FileNotFoundError(f"RGB 序列缺少指定帧: {missing}")
        ordered_ids = requested_frames
    else:
        ordered_ids = sorted(indexed, key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else x))

    ordered_ids = ordered_ids[::stride]
    if max_frames is not None:
        ordered_ids = ordered_ids[:max_frames]

    records: list[FrameRecord] = []
    expected_shape: tuple[int, int] | None = None
    for session_index, frame_id in enumerate(ordered_ids):
        path = indexed[frame_id]
        image_rgb = _read_image_rgb(path)
        shape = image_rgb.shape[:2]
        if expected_shape is None:
            expected_shape = shape
        elif shape != expected_shape:
            raise ValueError(
                f"SAM3 Video 要求序列分辨率一致: {path}={shape}, expected={expected_shape}"
            )
        records.append(
            FrameRecord(
                session_index=session_index,
                source_index=session_index * stride,
                frame_id=frame_id,
                image_rgb=image_rgb,
                source_path=str(path.resolve()),
            )
        )

    event_dir = input_path if (input_path / "rgb").is_dir() else None
    return records, 30.0, event_dir


def _load_video_file(
    video_path: Path,
    stride: int,
    max_frames: int | None,
    frame_start: int,
    frame_step: int,
    zero_pad: int,
) -> tuple[list[FrameRecord], float, None]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise IOError(f"无法打开视频: {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    records: list[FrameRecord] = []
    source_index = 0
    expected_shape: tuple[int, int] | None = None
    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            if source_index % stride != 0:
                source_index += 1
                continue

            image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            shape = image_rgb.shape[:2]
            if expected_shape is None:
                expected_shape = shape
            elif shape != expected_shape:
                raise ValueError(
                    f"视频帧分辨率发生变化: index={source_index}, {shape} != {expected_shape}"
                )

            original_frame_number = frame_start + source_index * frame_step
            frame_id = str(original_frame_number).zfill(zero_pad)
            records.append(
                FrameRecord(
                    session_index=len(records),
                    source_index=source_index,
                    frame_id=frame_id,
                    image_rgb=image_rgb,
                    source_path=f"{video_path.resolve()}#frame={source_index}",
                )
            )
            source_index += 1
            if max_frames is not None and len(records) >= max_frames:
                break
    finally:
        capture.release()

    return records, fps / stride, None


def _load_input(
    input_path: Path,
    camera: int,
    requested_frames: list[str] | None,
    stride: int,
    max_frames: int | None,
    frame_start: int,
    frame_step: int,
    zero_pad: int,
) -> tuple[list[FrameRecord], float, Path | None, str]:
    if input_path.is_file() and input_path.suffix.lower() in VIDEO_SUFFIXES:
        if requested_frames:
            raise ValueError("MP4 输入不支持 --frames；请使用 --stride/--max-frames")
        records, fps, event_dir = _load_video_file(
            input_path,
            stride=stride,
            max_frames=max_frames,
            frame_start=frame_start,
            frame_step=frame_step,
            zero_pad=zero_pad,
        )
        input_kind = "video_file"
    elif input_path.is_dir():
        records, fps, event_dir = _load_image_sequence(
            input_path,
            camera=camera,
            requested_frames=requested_frames,
            stride=stride,
            max_frames=max_frames,
        )
        input_kind = "event_or_rgb_sequence"
    else:
        raise FileNotFoundError(f"输入不存在或格式不支持: {input_path}")

    if not records:
        raise RuntimeError("输入序列为空")
    return records, fps, event_dir, input_kind


# -----------------------------------------------------------------------------
# SAM 3 output processing and track selection
# -----------------------------------------------------------------------------


def _parse_frame_outputs(
    processed: dict[str, Any],
    record: FrameRecord,
) -> FrameObjects:
    object_ids = _to_numpy(processed.get("object_ids"), np.int64).reshape(-1)
    masks = _normalize_masks(processed.get("masks"), record.height, record.width)

    count = min(len(object_ids), len(masks))
    object_ids = object_ids[:count]
    masks = masks[:count]
    scores = _normalize_vector(processed.get("scores"), count, default=0.0).astype(
        np.float32,
        copy=False,
    )
    boxes = _normalize_boxes(processed.get("boxes"), count)
    return FrameObjects(object_ids=object_ids, masks=masks, scores=scores, boxes=boxes)


def _track_summaries(outputs: dict[int, FrameObjects]) -> dict[int, dict[str, Any]]:
    scores_by_id: dict[int, list[float]] = defaultdict(list)
    areas_by_id: dict[int, list[int]] = defaultdict(list)
    frame_indices_by_id: dict[int, list[int]] = defaultdict(list)

    for frame_idx, frame_outputs in outputs.items():
        for object_id, mask, score in zip(
            frame_outputs.object_ids,
            frame_outputs.masks,
            frame_outputs.scores,
        ):
            oid = int(object_id)
            area = int(np.count_nonzero(mask))
            if area <= 0:
                continue
            frame_indices_by_id[oid].append(int(frame_idx))
            scores_by_id[oid].append(float(score))
            areas_by_id[oid].append(area)

    summaries: dict[int, dict[str, Any]] = {}
    for oid in sorted(frame_indices_by_id):
        summaries[oid] = {
            "object_id": oid,
            "visible_frames": len(frame_indices_by_id[oid]),
            "first_frame_index": min(frame_indices_by_id[oid]),
            "last_frame_index": max(frame_indices_by_id[oid]),
            "median_score": float(median(scores_by_id[oid])),
            "max_score": float(max(scores_by_id[oid])),
            "median_area_pixels": float(median(areas_by_id[oid])),
            "max_area_pixels": int(max(areas_by_id[oid])),
        }
    return summaries


def _choose_best_track(summaries: dict[int, dict[str, Any]]) -> int:
    if not summaries:
        raise RuntimeError("SAM3 Video 没有产生任何非空目标轨迹")
    return max(
        summaries,
        key=lambda oid: (
            summaries[oid]["visible_frames"],
            summaries[oid]["median_score"],
            summaries[oid]["median_area_pixels"],
            -oid,
        ),
    )


def _select_mask(
    frame_outputs: FrameObjects,
    selection: str,
    selected_track_id: int | None,
) -> tuple[np.ndarray, list[int], float | None, np.ndarray | None]:
    if len(frame_outputs.object_ids) == 0:
        height = int(frame_outputs.masks.shape[-2])
        width = int(frame_outputs.masks.shape[-1])
        return np.zeros((height, width), dtype=np.uint8), [], None, None

    selected_indices: list[int]
    if selection == "union":
        selected_indices = list(range(len(frame_outputs.object_ids)))
    elif selection in {"best-track", "object-id"}:
        if selected_track_id is None:
            raise ValueError(f"selection={selection} 需要 selected_track_id")
        selected_indices = [
            index
            for index, oid in enumerate(frame_outputs.object_ids)
            if int(oid) == int(selected_track_id)
        ]
    elif selection == "highest-score":
        selected_indices = [int(np.argmax(frame_outputs.scores))]
    elif selection == "largest":
        areas = [int(np.count_nonzero(mask)) for mask in frame_outputs.masks]
        selected_indices = [int(np.argmax(areas))]
    else:
        raise ValueError(f"未知 selection: {selection}")

    if not selected_indices:
        height = int(frame_outputs.masks.shape[-2])
        width = int(frame_outputs.masks.shape[-1])
        return np.zeros((height, width), dtype=np.uint8), [], None, None

    merged = np.any(frame_outputs.masks[selected_indices], axis=0)
    mask = merged.astype(np.uint8) * 255
    selected_ids = [int(frame_outputs.object_ids[index]) for index in selected_indices]
    selected_scores = [float(frame_outputs.scores[index]) for index in selected_indices]
    score = max(selected_scores) if selected_scores else None

    boxes = frame_outputs.boxes[selected_indices]
    if len(boxes) == 0:
        box = None
    elif len(boxes) == 1:
        box = boxes[0]
    else:
        box = np.array(
            [
                float(np.min(boxes[:, 0])),
                float(np.min(boxes[:, 1])),
                float(np.max(boxes[:, 2])),
                float(np.max(boxes[:, 3])),
            ],
            dtype=np.float32,
        )
    return mask, selected_ids, score, box


# -----------------------------------------------------------------------------
# Visualization
# -----------------------------------------------------------------------------


def _draw_preview(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    box_xyxy: np.ndarray | None,
    frame_id: str,
    prompt: str,
    selected_ids: list[int],
    score: float | None,
) -> np.ndarray:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    green = np.zeros_like(image_bgr)
    green[:, :, 1] = mask
    preview = cv2.addWeighted(image_bgr, 1.0, green, 0.35, 0.0)

    if box_xyxy is not None and np.asarray(box_xyxy).size >= 4:
        x1, y1, x2, y2 = np.round(np.asarray(box_xyxy).reshape(-1)[:4]).astype(int)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 255), 3)

    score_text = f"{score:.4f}" if score is not None else "n/a"
    lines = [
        f"frame={frame_id} ids={selected_ids} score={score_text}",
        f"prompt={prompt}",
    ]
    for row, text in enumerate(lines):
        y = 35 + 34 * row
        cv2.putText(
            preview,
            text,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return preview


def _make_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(float(fps), 1.0),
        (width, height),
    )
    if not writer.isOpened():
        raise IOError(f"无法创建视频: {path}")
    return writer


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        type=Path,
        help="事件目录、RGB 序列目录，或 MP4/AVI/MOV 视频",
    )
    parser.add_argument("--model-dir", type=Path, default=Path("local_models/sam3"))
    parser.add_argument("--text-prompt", required=True)
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument(
        "--frames",
        nargs="+",
        default=None,
        help="仅用于事件/RGB 目录；不指定则处理目录中的全部 camera 帧",
    )
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--frame-start",
        type=int,
        default=0,
        help="MP4 输出首帧编号；事件目录输入时忽略",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="MP4 原始每前进一帧，输出帧号增加多少",
    )
    parser.add_argument("--zero-pad", type=int, default=6)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--depth-dir", type=Path, default=None)
    parser.add_argument("--manual-mask-dir", type=Path, default=None)
    parser.add_argument(
        "--selection",
        choices=("best-track", "object-id", "union", "highest-score", "largest"),
        default="best-track",
        help=(
            "best-track=选整段最稳定的固定 object id；object-id=显式指定；"
            "union=合并全部匹配实例；highest-score/largest=逐帧选择"
        ),
    )
    parser.add_argument("--object-id", type=int, default=None)
    parser.add_argument("--keep-largest-component", action="store_true")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument(
        "--inference-state-device",
        choices=("cpu", "cuda"),
        default="cpu",
    )
    parser.add_argument(
        "--video-storage-device",
        choices=("cpu", "cuda"),
        default="cpu",
    )
    parser.add_argument("--vision-cache-size", type=int, default=1)
    parser.add_argument("--output-fps", type=float, default=None)
    parser.add_argument("--no-frame-previews", action="store_true")
    parser.add_argument("--no-preview-video", action="store_true")
    parser.add_argument("--no-mask-video", action="store_true")
    parser.add_argument("--fail-on-empty", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.stride <= 0:
        parser.error("--stride 必须大于 0")
    if args.frame_step <= 0:
        parser.error("--frame-step 必须大于 0")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames 必须大于 0")
    if args.selection == "object-id" and args.object_id is None:
        parser.error("--selection object-id 时必须提供 --object-id")

    input_path = args.input.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"SAM3 模型目录不存在: {model_dir}")

    records, source_fps, event_dir, input_kind = _load_input(
        input_path=input_path,
        camera=args.camera,
        requested_frames=[str(x) for x in args.frames] if args.frames else None,
        stride=args.stride,
        max_frames=args.max_frames,
        frame_start=args.frame_start,
        frame_step=args.frame_step,
        zero_pad=args.zero_pad,
    )
    output_fps = args.output_fps if args.output_fps is not None else source_fps

    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
    elif event_dir is not None:
        output_dir = event_dir / "object_masks_sam3_video_candidate"
    else:
        output_dir = input_path.parent / f"{input_path.stem}_sam3_masks"

    if output_dir.exists() and any(output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(
            f"输出目录非空: {output_dir}。使用 --overwrite 允许覆盖同名输出。"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = output_dir / "previews"
    if not args.no_frame_previews:
        preview_dir.mkdir(parents=True, exist_ok=True)

    if args.depth_dir is not None:
        depth_dir: Path | None = args.depth_dir.expanduser().resolve()
    elif event_dir is not None and (event_dir / "depth").is_dir():
        depth_dir = event_dir / "depth"
    else:
        depth_dir = None

    if args.manual_mask_dir is not None:
        manual_mask_dir: Path | None = args.manual_mask_dir.expanduser().resolve()
    elif event_dir is not None and (event_dir / "object_masks_manual_candidate").is_dir():
        manual_mask_dir = event_dir / "object_masks_manual_candidate"
    else:
        manual_mask_dir = None

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)
    if args.inference_state_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--inference-state-device cuda 需要可用 CUDA")
    if args.video_storage_device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--video-storage-device cuda 需要可用 CUDA")

    report_path = output_dir / "mask_annotation_report.json"
    report: dict[str, Any] = {
        "input": str(input_path),
        "input_kind": input_kind,
        "model_dir": str(model_dir),
        "transformers_version": transformers.__version__,
        "method": "sam3_transformers_video_text_tracking",
        "text_prompt": args.text_prompt,
        "selection": args.selection,
        "requested_object_id": args.object_id,
        "camera": int(args.camera),
        "format": "uint8 PNG; background=0; object=255",
        "source_fps": source_fps,
        "output_fps": output_fps,
        "stride": int(args.stride),
        "frame_count": len(records),
        "frame_ids": [record.frame_id for record in records],
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "inference_state_device": args.inference_state_device,
        "video_storage_device": args.video_storage_device,
        "vision_cache_size": int(args.vision_cache_size),
        "keep_largest_component": bool(args.keep_largest_component),
        "created_at_utc": _utc_now(),
        "frames": {},
    }
    if depth_dir is not None:
        report["depth_dir"] = str(depth_dir)
    if manual_mask_dir is not None:
        report["manual_mask_dir"] = str(manual_mask_dir)
    _atomic_write_json(report_path, report)

    print(f"input: {input_path}")
    print(f"frames: {len(records)}")
    print(f"resolution: {records[0].width}x{records[0].height}")
    print(f"device: {device}, dtype: {dtype}")
    print(f"loading processor: {model_dir}")
    processor = Sam3VideoProcessor.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    print(f"loading model: {model_dir}")
    model = Sam3VideoModel.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    model.eval()

    pil_frames = [Image.fromarray(record.image_rgb) for record in records]
    print("initializing SAM3 video session...")
    inference_session = processor.init_video_session(
        video=pil_frames,
        inference_device=device,
        inference_state_device=args.inference_state_device,
        processing_device="cpu",
        video_storage_device=args.video_storage_device,
        max_vision_features_cache_size=args.vision_cache_size,
        dtype=dtype,
    )
    inference_session = processor.add_text_prompt(
        inference_session=inference_session,
        text=args.text_prompt,
    )

    print("tracking through video...")
    raw_outputs: dict[int, FrameObjects] = {}
    iterator_kwargs = {
        "inference_session": inference_session,
        "max_frame_num_to_track": max(0, len(records) - 1),
    }
    try:
        iterator: Iterable[Any] = model.propagate_in_video_iterator(
            **iterator_kwargs,
            show_progress_bar=True,
        )
    except TypeError:
        iterator = model.propagate_in_video_iterator(**iterator_kwargs)

    with torch.inference_mode():
        for model_outputs in iterator:
            frame_idx = int(model_outputs.frame_idx)
            if not (0 <= frame_idx < len(records)):
                print(f"warning: ignore out-of-range SAM3 frame_idx={frame_idx}")
                continue
            processed = processor.postprocess_outputs(inference_session, model_outputs)
            raw_outputs[frame_idx] = _parse_frame_outputs(processed, records[frame_idx])

    # Fill any omitted frames with empty outputs so every input frame gets a mask.
    for record in records:
        if record.session_index not in raw_outputs:
            raw_outputs[record.session_index] = FrameObjects(
                object_ids=np.zeros((0,), dtype=np.int64),
                masks=np.zeros((0, record.height, record.width), dtype=bool),
                scores=np.zeros((0,), dtype=np.float32),
                boxes=np.zeros((0, 4), dtype=np.float32),
            )

    track_summary = _track_summaries(raw_outputs)
    report["tracks"] = [track_summary[oid] for oid in sorted(track_summary)]

    selected_track_id: int | None
    if args.selection == "best-track":
        selected_track_id = _choose_best_track(track_summary)
    elif args.selection == "object-id":
        selected_track_id = int(args.object_id)
        if selected_track_id not in track_summary:
            raise RuntimeError(
                f"指定 object id={selected_track_id} 不存在；"
                f"可用 ids={sorted(track_summary)}"
            )
    else:
        selected_track_id = None
    report["selected_track_id"] = selected_track_id
    _atomic_write_json(report_path, report)
    print(f"track ids: {sorted(track_summary)}")
    print(f"selected track id: {selected_track_id}")

    preview_video_path = output_dir / "sam3_tracking_preview.mp4"
    mask_video_path = output_dir / "sam3_binary_masks.mp4"
    preview_writer: cv2.VideoWriter | None = None
    mask_writer: cv2.VideoWriter | None = None
    if not args.no_preview_video:
        preview_writer = _make_writer(
            preview_video_path,
            output_fps,
            records[0].width,
            records[0].height,
        )
    if not args.no_mask_video:
        mask_writer = _make_writer(
            mask_video_path,
            output_fps,
            records[0].width,
            records[0].height,
        )

    empty_frames: list[str] = []
    try:
        for record in records:
            frame_outputs = raw_outputs[record.session_index]
            mask, selected_ids, score, box = _select_mask(
                frame_outputs,
                selection=args.selection,
                selected_track_id=selected_track_id,
            )
            if args.keep_largest_component and np.any(mask):
                mask = _largest_component(mask)

            is_empty = not np.any(mask)
            if is_empty:
                empty_frames.append(record.frame_id)

            mask_path = output_dir / f"{record.frame_id}_camera{args.camera}.png"
            preview_path = preview_dir / f"{record.frame_id}_camera{args.camera}_preview.jpg"
            _write_mask(mask_path, mask)

            preview = _draw_preview(
                image_rgb=record.image_rgb,
                mask=mask,
                box_xyxy=box,
                frame_id=record.frame_id,
                prompt=args.text_prompt,
                selected_ids=selected_ids,
                score=score,
            )
            if not args.no_frame_previews:
                if not cv2.imwrite(str(preview_path), preview):
                    raise IOError(f"预览图写入失败: {preview_path}")
            if preview_writer is not None:
                preview_writer.write(preview)
            if mask_writer is not None:
                mask_writer.write(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))

            depth_path = (
                depth_dir / f"{record.frame_id}_camera{args.camera}.png"
                if depth_dir is not None
                else None
            )
            manual_path = (
                manual_mask_dir / f"{record.frame_id}_camera{args.camera}.png"
                if manual_mask_dir is not None
                else None
            )

            per_object = []
            for oid, obj_mask, obj_score, obj_box in zip(
                frame_outputs.object_ids,
                frame_outputs.masks,
                frame_outputs.scores,
                frame_outputs.boxes,
            ):
                per_object.append(
                    {
                        "object_id": int(oid),
                        "score": float(obj_score),
                        "area_pixels": int(np.count_nonzero(obj_mask)),
                        "box_xyxy": [float(x) for x in obj_box.tolist()],
                    }
                )

            frame_report: dict[str, Any] = {
                "session_index": int(record.session_index),
                "source_index": int(record.source_index),
                "frame_id": record.frame_id,
                "source": record.source_path,
                "mask": str(mask_path),
                "preview": str(preview_path) if not args.no_frame_previews else None,
                "status": "empty" if is_empty else "tracked",
                "detected_object_count": int(len(frame_outputs.object_ids)),
                "selected_object_ids": selected_ids,
                "selected_score": score,
                "selected_box_xyxy": [float(x) for x in box.tolist()]
                if box is not None
                else None,
                "objects": per_object,
                **_mask_stats(mask),
                "depth": _depth_stats(depth_path, mask),
                "manual_comparison": _comparison(mask, manual_path),
                "mask_sha256": _sha256(mask_path),
            }
            source_file = Path(record.source_path)
            if source_file.is_file():
                frame_report["rgb_sha256"] = _sha256(source_file)

            report["frames"][record.frame_id] = frame_report
            _atomic_write_json(report_path, report)
            print(
                f"[{record.session_index + 1:04d}/{len(records):04d}] "
                f"frame={record.frame_id} ids={selected_ids} "
                f"foreground={frame_report['foreground_pixels']}"
            )
    finally:
        if preview_writer is not None:
            preview_writer.release()
        if mask_writer is not None:
            mask_writer.release()

    report["empty_frames"] = empty_frames
    report["empty_frame_count"] = len(empty_frames)
    report["preview_video"] = (
        str(preview_video_path) if not args.no_preview_video else None
    )
    report["mask_video"] = str(mask_video_path) if not args.no_mask_video else None
    report["completed_at_utc"] = _utc_now()
    report["verdict"] = "pass" if not empty_frames else "partial_failure"
    _atomic_write_json(report_path, report)

    # Explicitly release model/session memory before this process exits.
    del inference_session
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"masks: {output_dir}")
    print(f"report: {report_path}")
    if not args.no_preview_video:
        print(f"preview video: {preview_video_path}")
    if empty_frames:
        message = f"存在 {len(empty_frames)} 个空 Mask 帧: {empty_frames}"
        if args.fail_on_empty:
            raise RuntimeError(message)
        print(f"WARNING: {message}")
    else:
        print(f"SAM3 video annotation: PASS ({len(records)} frames)")


if __name__ == "__main__":
    main()
