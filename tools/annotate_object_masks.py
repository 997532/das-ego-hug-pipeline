#!/usr/bin/env python3
"""Interactively annotate full-resolution binary object masks for event frames.

Left click adds polygon vertices, right click removes the latest vertex, R clears
the current polygon, Enter saves it, and Esc exits without overwriting the
current frame. Existing masks are shown and skipped unless ``--overwrite`` is
provided.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np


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
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        raise ValueError("mask 不能为空")
    return {
        "foreground_pixels": int(xs.size),
        "foreground_ratio": float(xs.size / mask.size),
        "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
        "binary_values": [0, 255],
    }


def _annotate(image: np.ndarray, frame: str) -> tuple[np.ndarray, list[list[int]]]:
    points: list[tuple[int, int]] = []
    window = f"Object mask: {frame}"

    def callback(event: int, x: int, y: int, flags: int, userdata: Any) -> None:
        del flags, userdata
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, callback)
    while True:
        canvas = image.copy()
        if points:
            polygon = np.asarray(points, dtype=np.int32)
            if len(points) >= 3:
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [polygon], (0, 255, 0))
                cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0.0, canvas)
                cv2.polylines(canvas, [polygon], True, (0, 255, 255), 2)
            for index, point in enumerate(points):
                cv2.circle(canvas, point, 4, (0, 0, 255), -1)
                cv2.putText(
                    canvas,
                    str(index + 1),
                    (point[0] + 5, point[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 48), (0, 0, 0), -1)
        cv2.putText(
            canvas,
            "Left:add  Right:undo  R:reset  Enter:save  Esc:quit",
            (18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
        if key in (10, 13, 32):
            if len(points) < 3:
                continue
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [np.asarray(points, dtype=np.int32)], 255)
            cv2.destroyWindow(window)
            return mask, [[int(x), int(y)] for x, y in points]
        if key in (ord("r"), ord("R")):
            points.clear()
        elif key == 27:
            cv2.destroyWindow(window)
            raise KeyboardInterrupt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_dir", type=Path)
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
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    event_dir = args.event_dir.expanduser().resolve()
    frames = _resolve_frames(event_dir, args.frames)
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else event_dir / "object_masks_manual_candidate"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "mask_annotation_report.json"
    report: dict[str, Any] = {
        "event_dir": str(event_dir),
        "camera": args.camera,
        "format": "uint8 PNG; background=0; object=255",
        "frames": {},
    }
    if report_path.is_file():
        old = json.loads(report_path.read_text(encoding="utf-8"))
        if isinstance(old.get("frames"), dict):
            report["frames"].update(old["frames"])

    try:
        for frame in frames:
            rgb_path = _find_rgb(event_dir, frame, args.camera)
            mask_path = output_dir / f"{frame}_camera{args.camera}.png"
            if mask_path.is_file() and not args.overwrite:
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise IOError(f"无法读取已有 mask: {mask_path}")
                report["frames"][frame] = {
                    "rgb": str(rgb_path),
                    "mask": str(mask_path),
                    "status": "existing",
                    **_mask_stats(mask),
                    "mask_sha256": _sha256(mask_path),
                }
                print(f"skip existing: {mask_path}")
                continue

            image = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
            if image is None:
                raise IOError(f"无法读取 RGB: {rgb_path}")
            mask, polygon = _annotate(image, frame)
            if not cv2.imwrite(str(mask_path), mask):
                raise IOError(f"写入失败: {mask_path}")
            report["frames"][frame] = {
                "rgb": str(rgb_path),
                "mask": str(mask_path),
                "status": "annotated",
                "polygon_xy": polygon,
                **_mask_stats(mask),
                "rgb_sha256": _sha256(rgb_path),
                "mask_sha256": _sha256(mask_path),
            }
            report_path.write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"saved: {mask_path}")
    except KeyboardInterrupt:
        print("annotation stopped; completed masks were preserved")
    finally:
        cv2.destroyAllWindows()
        report_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"report: {report_path}")


if __name__ == "__main__":
    main()
