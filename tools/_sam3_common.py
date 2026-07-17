"""Shared SAM 3 image/video helpers."""

from __future__ import annotations

import cv2
import numpy as np
import torch


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected foreground component of a binary mask."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (mask > 0).astype(np.uint8), connectivity=8
    )
    if count <= 1:
        return (mask > 0).astype(np.uint8) * 255
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == largest).astype(np.uint8) * 255


def resolve_device(choice: str) -> torch.device:
    """Resolve ``auto``/``cuda``/``cpu`` to a torch device."""
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if choice == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda，但当前环境不可用 CUDA")
    return torch.device(choice)
