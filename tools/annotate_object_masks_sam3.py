#!/usr/bin/env python3
"""Generate full-resolution binary object masks with SAM 3 text prompting.

The script keeps the same downstream mask contract as
``tools/annotate_object_masks.py``:

- one single-channel ``uint8`` PNG per frame;
- background value ``0`` and object value ``255``;
- filename ``<frame>_camera<camera>.png``;
- an incremental ``mask_annotation_report.json``.

The SAM 3 model and processor are loaded once, then all requested frames are
processed sequentially. Optional aligned depth statistics and comparisons with
existing manual masks are written to the report, but neither is required for
inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor


def _find_rgb(event_dir: Path, frame: str, camera: int) -> Path:
    for suffix in (".jpg", ".jpeg", ".png"):
        path = event_dir / "rgb" / f"{frame}_camera{camera}{suffix}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"找不到 frame={frame} camera={camera} 的 RGB")


def _resolve_frames(
    event_dir: Path,
    requested_frames: list[str] | None,
) -> list[str]:
    """Resolve frames from CLI or annotation_draft.json."""
    if requested_frames:
        frames = [str(frame).zfill(6) for frame in requested_frames]
    else:
        draft_path = event_dir / "annotation_draft.json"
        if not draft_path.is_file():
            raise ValueError(
                "未提供 --frames，且事件目录中不存在 annotation_draft.json"
            )
        draft = json.loads(draft_path.read_text(encoding="utf-8"))
        frames = [
            str(frame).zfill(6)
            for frame in draft.get("roles", {}).get("no_hand_frames", [])
        ]

    if not frames:
        raise ValueError(
            "没有待处理帧；请提供 --frames，或在 "
            "annotation_draft.json 中设置 roles.no_hand_frames"
        )
    if len(set(frames)) != len(frames):
        raise ValueError(f"待处理帧中存在重复项: {frames}")
    return frames


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mask_stats(mask: np.ndarray) -> dict[str, Any]:
    if mask.ndim != 2:
        raise ValueError(f"mask 必须是单通道，实际 shape={mask.shape}")
    values = set(np.unique(mask).tolist())
    if not values.issubset({0, 255}):
        raise ValueError(f"mask 只能包含 0/255，实际 values={sorted(values)}")

    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ValueError("mask 不能为空")

    return {
        "shape_hw": [int(mask.shape[0]), int(mask.shape[1])],
        "dtype": str(mask.dtype),
        "foreground_pixels": int(xs.size),
        "foreground_ratio": float(xs.size / mask.size),
        "bbox_xyxy": [
            int(xs.min()),
            int(ys.min()),
            int(xs.max()),
            int(ys.max()),
        ],
        "binary_values": sorted(int(x) for x in values),
    }


def _read_binary_mask(path: Path, expected_shape: tuple[int, int] | None = None) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise IOError(f"无法读取 mask: {path}")
    mask = (mask > 0).astype(np.uint8) * 255
    if expected_shape is not None and mask.shape != expected_shape:
        raise ValueError(
            f"mask 尺寸不一致: {path}, got={mask.shape}, expected={expected_shape}"
        )
    return mask


def _largest_component(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if count <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    label = 1 + int(np.argmax(areas))
    return (labels == label).astype(np.uint8) * 255


def _depth_stats(depth_path: Path, mask: np.ndarray) -> dict[str, Any]:
    if not depth_path.is_file():
        return {"available": False, "path": str(depth_path)}

    depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        return {
            "available": False,
            "path": str(depth_path),
            "error": "read_failed",
        }
    if depth.ndim != 2 or depth.shape != mask.shape:
        return {
            "available": False,
            "path": str(depth_path),
            "error": f"shape_mismatch depth={depth.shape} mask={mask.shape}",
        }

    foreground = mask > 0
    total = int(np.count_nonzero(foreground))
    valid_values = depth[foreground & (depth > 0)].astype(np.float64)
    if valid_values.size == 0:
        return {
            "available": True,
            "path": str(depth_path),
            "valid_depth_pixels": 0,
            "valid_depth_ratio": 0.0,
        }

    median = float(np.median(valid_values))
    mad = float(np.median(np.abs(valid_values - median)))
    return {
        "available": True,
        "path": str(depth_path),
        "dtype": str(depth.dtype),
        "valid_depth_pixels": int(valid_values.size),
        "valid_depth_ratio": float(valid_values.size / max(total, 1)),
        "median_depth_mm": median,
        "mad_depth_mm": mad,
        "min_depth_mm": float(valid_values.min()),
        "max_depth_mm": float(valid_values.max()),
    }


def _mask_comparison(pred: np.ndarray, reference_path: Path) -> dict[str, Any]:
    if not reference_path.is_file():
        return {"available": False, "path": str(reference_path)}

    reference = _read_binary_mask(reference_path, expected_shape=pred.shape)
    pred_fg = pred > 0
    ref_fg = reference > 0

    intersection = int(np.count_nonzero(pred_fg & ref_fg))
    union = int(np.count_nonzero(pred_fg | ref_fg))
    pred_count = int(np.count_nonzero(pred_fg))
    ref_count = int(np.count_nonzero(ref_fg))

    iou = intersection / union if union else 1.0
    dice_denominator = pred_count + ref_count
    dice = 2.0 * intersection / dice_denominator if dice_denominator else 1.0
    precision = intersection / pred_count if pred_count else 0.0
    recall = intersection / ref_count if ref_count else 0.0

    return {
        "available": True,
        "path": str(reference_path),
        "intersection_pixels": intersection,
        "union_pixels": union,
        "prediction_pixels": pred_count,
        "reference_pixels": ref_count,
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
    }


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if value == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 --device cuda，但当前 CUDA 不可用")
    return torch.device(value)


def _resolve_dtype(value: str, device: torch.device) -> torch.dtype:
    if device.type == "cpu":
        if value not in ("auto", "float32"):
            print("CPU 推理强制使用 float32")
        return torch.float32

    if value == "auto":
        return torch.bfloat16
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    return mapping[value]


def _tensor_to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if torch.is_tensor(value):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def _candidate_summary(scores: np.ndarray | None, boxes: np.ndarray | None, count: int) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for index in range(count):
        item: dict[str, Any] = {"index": index}
        if scores is not None and index < len(scores):
            item["score"] = float(np.asarray(scores[index]).reshape(-1)[0])
        if boxes is not None and index < len(boxes):
            box = np.asarray(boxes[index]).reshape(-1)
            if box.size >= 4:
                item["box_xyxy"] = [float(x) for x in box[:4]]
        summaries.append(item)
    return summaries


def _write_mask(path: Path, mask: np.ndarray) -> None:
    temporary = path.with_name(f".{path.stem}.tmp.png")
    if not cv2.imwrite(str(temporary), mask):
        raise IOError(f"写入失败: {temporary}")
    temporary.replace(path)


def _draw_preview(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    box_xyxy: np.ndarray | None,
    frame: str,
    prompt: str,
    score: float | None,
    destination: Path,
) -> None:
    green = np.zeros_like(image_bgr)
    green[:, :, 1] = mask
    preview = cv2.addWeighted(image_bgr, 1.0, green, 0.35, 0.0)

    if box_xyxy is None:
        ys, xs = np.nonzero(mask)
        if xs.size:
            box_xyxy = np.array([xs.min(), ys.min(), xs.max(), ys.max()])

    if box_xyxy is not None and np.asarray(box_xyxy).size >= 4:
        x1, y1, x2, y2 = np.round(np.asarray(box_xyxy).reshape(-1)[:4]).astype(int)
        cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 255, 255), 3)

    score_text = f"{score:.4f}" if score is not None else "n/a"
    lines = [f"frame={frame}  score={score_text}", f"prompt={prompt}"]
    for row, text in enumerate(lines):
        y = 36 + row * 34
        cv2.putText(
            preview,
            text,
            (18, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), preview):
        raise IOError(f"预览图写入失败: {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_dir", type=Path)
    parser.add_argument("--model-dir", type=Path, default=Path("local_models/sam3"))
    parser.add_argument(
        "--frames",
        nargs="+",
        default=None,
        help=(
            "待处理帧；省略时读取 annotation_draft.json 中的 "
            "roles.no_hand_frames"
        ),
    )
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument(
        "--text-prompt",
        required=True,
        help='目标文本提示，例如 "computer mouse" 或 "brown spiral notebook"',
    )
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--depth-dir", type=Path, default=None)
    parser.add_argument("--manual-mask-dir", type=Path, default=None)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "bfloat16", "float16", "float32"),
        default="auto",
    )
    parser.add_argument("--keep-largest-component", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    event_dir = args.event_dir.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    if not event_dir.is_dir():
        raise FileNotFoundError(f"事件目录不存在: {event_dir}")
    if not model_dir.is_dir():
        raise FileNotFoundError(f"SAM3 模型目录不存在: {model_dir}")

    frames = _resolve_frames(event_dir, args.frames)

    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else event_dir / "object_masks_sam3_candidate"
    )
    depth_dir = (
        args.depth_dir.expanduser().resolve()
        if args.depth_dir is not None
        else event_dir / "depth"
    )
    if args.manual_mask_dir is not None:
        manual_mask_dir: Path | None = args.manual_mask_dir.expanduser().resolve()
    else:
        candidate = event_dir / "object_masks_manual_candidate"
        manual_mask_dir = candidate if candidate.is_dir() else None

    output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = output_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "mask_annotation_report.json"

    device = _resolve_device(args.device)
    dtype = _resolve_dtype(args.dtype, device)

    report: dict[str, Any] = {
        "event_dir": str(event_dir),
        "camera": int(args.camera),
        "method": "sam3_transformers_text_prompt",
        "format": "uint8 PNG; background=0; object=255",
        "model_dir": str(model_dir),
        "text_prompt": str(args.text_prompt),
        "threshold": float(args.threshold),
        "mask_threshold": float(args.mask_threshold),
        "device": str(device),
        "dtype": str(dtype).replace("torch.", ""),
        "keep_largest_component": bool(args.keep_largest_component),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "frames": {},
    }
    if manual_mask_dir is not None:
        report["manual_mask_dir"] = str(manual_mask_dir)

    if report_path.is_file():
        try:
            old = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(old.get("frames"), dict):
                report["frames"].update(old["frames"])
        except (OSError, json.JSONDecodeError):
            pass

    print(f"device: {device}")
    print(f"dtype: {dtype}")
    print(f"loading processor: {model_dir}")
    processor = Sam3Processor.from_pretrained(
        str(model_dir),
        local_files_only=True,
    )

    print(f"loading model: {model_dir}")
    model = Sam3Model.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    model.eval()
    print("SAM3 model loaded")

    failures: list[str] = []

    for frame in frames:
        try:
            rgb_path = _find_rgb(event_dir, frame, args.camera)
            mask_path = output_dir / f"{frame}_camera{args.camera}.png"
            preview_path = preview_dir / f"{frame}_camera{args.camera}_preview.jpg"
            depth_path = depth_dir / f"{frame}_camera{args.camera}.png"
            manual_path = (
                manual_mask_dir / f"{frame}_camera{args.camera}.png"
                if manual_mask_dir is not None
                else None
            )

            image_bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if image_bgr is None:
                raise IOError(f"无法读取 RGB: {rgb_path}")
            expected_shape = image_bgr.shape[:2]

            if mask_path.is_file() and not args.overwrite:
                mask = _read_binary_mask(mask_path, expected_shape=expected_shape)
                frame_report: dict[str, Any] = {
                    "rgb": str(rgb_path),
                    "mask": str(mask_path),
                    "preview": str(preview_path) if preview_path.is_file() else None,
                    "status": "existing",
                    **_mask_stats(mask),
                    "depth": _depth_stats(depth_path, mask),
                    "rgb_sha256": _sha256(rgb_path),
                    "mask_sha256": _sha256(mask_path),
                }
                if manual_path is not None:
                    frame_report["manual_comparison"] = _mask_comparison(mask, manual_path)
                report["frames"][frame] = frame_report
                print(f"skip existing: {mask_path}")
                continue

            image = Image.open(rgb_path).convert("RGB")
            inputs = processor(
                images=image,
                text=args.text_prompt,
                return_tensors="pt",
            )
            inputs = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in inputs.items()
            }

            with torch.inference_mode():
                outputs = model(**inputs)

            results = processor.post_process_instance_segmentation(
                outputs,
                threshold=args.threshold,
                mask_threshold=args.mask_threshold,
                target_sizes=inputs["original_sizes"].tolist(),
            )[0]

            masks_value = results.get("masks")
            scores_value = results.get("scores")
            boxes_value = results.get("boxes")
            if masks_value is None or len(masks_value) == 0:
                raise RuntimeError(
                    f"SAM3 在 frame={frame} 没有找到 {args.text_prompt!r}"
                )

            masks_np = _tensor_to_numpy(masks_value)
            scores_np = _tensor_to_numpy(scores_value)
            boxes_np = _tensor_to_numpy(boxes_value)
            if masks_np is None:
                raise RuntimeError("SAM3 masks 无法转换为 NumPy")

            candidate_count = int(len(masks_np))
            best_index = int(np.argmax(scores_np)) if scores_np is not None else 0
            score = (
                float(np.asarray(scores_np[best_index]).reshape(-1)[0])
                if scores_np is not None
                else None
            )

            mask = np.asarray(masks_np[best_index])
            while mask.ndim > 2:
                mask = mask[0]
            mask = (mask > 0).astype(np.uint8) * 255

            if mask.shape != expected_shape:
                mask = cv2.resize(
                    mask,
                    (expected_shape[1], expected_shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                mask = (mask > 0).astype(np.uint8) * 255

            if args.keep_largest_component:
                mask = _largest_component(mask)

            stats = _mask_stats(mask)
            box = None
            if boxes_np is not None and best_index < len(boxes_np):
                candidate_box = np.asarray(boxes_np[best_index]).reshape(-1)
                if candidate_box.size >= 4:
                    box = candidate_box[:4]

            _write_mask(mask_path, mask)
            _draw_preview(
                image_bgr=image_bgr,
                mask=mask,
                box_xyxy=box,
                frame=frame,
                prompt=args.text_prompt,
                score=score,
                destination=preview_path,
            )

            frame_report = {
                "rgb": str(rgb_path),
                "mask": str(mask_path),
                "preview": str(preview_path),
                "status": "annotated_sam3",
                "candidate_count": candidate_count,
                "selected_candidate_index": best_index,
                "selected_score": score,
                "selected_box_xyxy": (
                    [float(x) for x in box] if box is not None else None
                ),
                "candidates": _candidate_summary(scores_np, boxes_np, candidate_count),
                **stats,
                "depth": _depth_stats(depth_path, mask),
                "rgb_sha256": _sha256(rgb_path),
                "mask_sha256": _sha256(mask_path),
            }
            if manual_path is not None:
                frame_report["manual_comparison"] = _mask_comparison(mask, manual_path)

            report["frames"][frame] = frame_report
            report_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(
                f"saved frame={frame} score={score if score is not None else 'n/a'} "
                f"foreground={stats['foreground_pixels']} -> {mask_path}"
            )

        except Exception as exc:  # keep an auditable partial report
            failures.append(frame)
            report["frames"][frame] = {
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            report_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"ERROR frame={frame}: {type(exc).__name__}: {exc}")
            if not args.continue_on_error:
                raise

    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["requested_frames"] = [str(x) for x in args.frames]
    report["failed_frames"] = failures
    report["verdict"] = "pass" if not failures else "partial_failure"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"report: {report_path}")
    if failures:
        raise RuntimeError(f"SAM3 标注存在失败帧: {failures}")
    print(f"SAM3 batch annotation: PASS ({len(args.frames)} frames)")


if __name__ == "__main__":
    main()
