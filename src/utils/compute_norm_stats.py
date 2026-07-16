"""Compute MANO normalization stats for HUG training.

The flow model learns in normalized MANO space, grouped as translation,
wrist rotation, and finger rotations. This script streams training `.pkl`
files and writes the JSON format expected by `GraspFlowMatching`.
"""

import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import tyro
from rich.console import Console
from rich.progress import track

from ..dataloader.grasp_dataset import GraspDataset
from .data_keys import NORM_STATS_FILE

console = Console()


class RunningStats:
    """Streaming mean/std for fixed-width vectors."""

    def __init__(self, dim: int):
        self.dim = dim
        self.count = 0
        self.sum = np.zeros(dim, dtype=np.float64)
        self.sum_sq = np.zeros(dim, dtype=np.float64)

    def update(self, value: np.ndarray) -> None:
        value = np.asarray(value, dtype=np.float64).reshape(-1, self.dim)
        self.count += value.shape[0]
        self.sum += value.sum(axis=0)
        self.sum_sq += np.square(value).sum(axis=0)

    def to_dict(self, eps: float = 1e-6) -> dict[str, list[float]]:
        if self.count == 0:
            raise ValueError("cannot compute stats with zero samples")
        mean = self.sum / self.count
        var = self.sum_sq / self.count - np.square(mean)
        std = np.sqrt(np.maximum(var, eps * eps))
        return {
            "mean": mean.astype(np.float32).tolist(),
            "std": std.astype(np.float32).tolist(),
        }


def _load_file_list(dataset_path: Path, samples_filename: Optional[str]) -> list[Path]:
    if samples_filename is None:
        return GraspDataset.find_pkls(dataset_path)
    samples_path = dataset_path / samples_filename
    if not samples_path.exists():
        raise FileNotFoundError(samples_path)
    stems = [line.strip() for line in samples_path.read_text().splitlines() if line.strip()]
    return [dataset_path / f"{stem}.pkl" for stem in stems]


def _mano_groups(grasp: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    trans = np.asarray(grasp["t"], dtype=np.float32).reshape(3)
    wrist = np.asarray(grasp["R_6d"], dtype=np.float32).reshape(6)
    fingers = np.asarray(grasp["pose_6d"], dtype=np.float32).reshape(90)
    return trans, wrist, fingers


def compute_norm_stats(
    dataset_path: Path,
    samples_filename: Optional[str] = "samples.txt",
    output_path: Path = NORM_STATS_FILE,
) -> dict:
    """Compute grouped MANO normalization stats from a HUG-format dataset."""
    files = _load_file_list(dataset_path, samples_filename)
    if not files:
        raise FileNotFoundError(f"no .pkl files found under {dataset_path}")

    trans_stats = RunningStats(3)
    wrist_stats = RunningStats(6)
    finger_stats = RunningStats(90)
    skipped = 0

    for path in track(files, description="Computing norm stats"):
        with open(path, "rb") as f:
            sample = pickle.load(f)
        grasp = sample.get("grasp")
        if grasp is None:
            skipped += 1
            continue
        trans, wrist, fingers = _mano_groups(grasp)
        trans_stats.update(trans)
        wrist_stats.update(wrist)
        finger_stats.update(fingers)

    if trans_stats.count == 0:
        raise ValueError("no samples with `grasp` labels were found")

    stats = {
        "translation": trans_stats.to_dict(),
        "wrist_rot": wrist_stats.to_dict(),
        "finger_rot": finger_stats.to_dict(),
        "num_samples": trans_stats.count,
        "skipped": skipped,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(stats, indent=2))
    console.print(
        f"[green]wrote[/green] {output_path} "
        f"([cyan]{trans_stats.count}[/cyan] labeled, [yellow]{skipped}[/yellow] skipped)"
    )
    return stats


def main(
    dataset_path: Path,
    samples_filename: Optional[str] = "samples.txt",
    output_path: Path = NORM_STATS_FILE,
) -> None:
    """CLI entrypoint."""
    compute_norm_stats(dataset_path, samples_filename, output_path)


if __name__ == "__main__":
    tyro.cli(main)
