"""Shared helpers used by the standalone pipeline tools.

This module deliberately has no heavy third-party dependencies so it can be
imported by validation and annotation utilities before CUDA/model libraries are
available.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def normalize_frame_id(value: str | int) -> str:
    """Return a six-character frame identifier."""
    return str(value).zfill(6)


def normalize_frame_ids(values: Iterable[str | int]) -> list[str]:
    """Normalize frame identifiers and reject duplicates."""
    frames = [normalize_frame_id(value) for value in values]
    if len(set(frames)) != len(frames):
        raise ValueError(f"帧号中存在重复项: {frames}")
    return frames


def load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object from *path* with clear error messages."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON 顶层必须是对象: {path}")
    return payload


def atomic_write_json(path: Path, payload: Any, *, indent: int = 2) -> None:
    """Atomically write UTF-8 JSON to avoid partially written reports."""
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=indent)
            handle.write("\n")
        temporary.replace(path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_rgb(event_dir: Path, frame: str | int, camera: int = 2) -> Path:
    """Find a frame image under ``event_dir/rgb``."""
    frame_id = normalize_frame_id(frame)
    for suffix in IMAGE_SUFFIXES:
        path = event_dir / "rgb" / f"{frame_id}_camera{camera}{suffix}"
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"找不到 frame={frame_id} camera={camera} 的 RGB: {event_dir / 'rgb'}"
    )


def resolve_event_frames(
    event_dir: Path,
    requested_frames: list[str] | None,
    *,
    role: str = "no_hand_frames",
    annotation_name: str = "annotation_draft.json",
) -> list[str]:
    """Resolve frames from CLI values or an event annotation role."""
    if requested_frames:
        return normalize_frame_ids(requested_frames)

    annotation_path = event_dir / annotation_name
    annotation = load_json(annotation_path)
    raw_frames = annotation.get("roles", {}).get(role, [])
    if not raw_frames:
        raise ValueError(
            f"未提供 --frames，且 {annotation_path} 中没有 roles.{role}"
        )
    return normalize_frame_ids(raw_frames)
