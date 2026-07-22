"""Run S2M2 on a rectified DAS-Ego episode and write uint16-mm depth.

Run this script in the S2M2 conda environment.  It imports the official model
from ``--s2m2-root`` and consumes calibration produced by
``das_ego_rectify_stereo.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


def _import_s2m2(root: Path):
    source = root / "src"
    if not source.is_dir():
        raise FileNotFoundError(f"S2M2 source directory not found: {source}")
    sys.path.insert(0, str(source))
    try:
        import torch

        from s2m2.core.model.s2m2 import S2M2
        from s2m2.core.utils.image_utils import image_crop, image_pad
    except ImportError as exc:
        raise RuntimeError(
            f"failed to import S2M2 from {root}; activate its conda environment "
            "and run `pip install -e .` in that repository"
        ) from exc

    def load_model(
        pretrain_path: str,
        model_type: str,
        use_positivity: bool,
        refine_iter: int,
        device,
    ):
        configurations = {
            "S": (128, 1),
            "M": (192, 2),
            "L": (256, 3),
            "XL": (384, 3),
        }
        feature_channels, num_transformer = configurations[model_type]
        model = S2M2(
            feature_channels=feature_channels,
            dim_expansion=1,
            num_transformer=num_transformer,
            use_positivity=use_positivity,
            refine_iter=refine_iter,
        )
        checkpoint_path = (
            Path(pretrain_path) / f"CH{feature_channels}NTR{num_transformer}.pth"
        )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"missing S2M2 weights: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.my_load_state_dict(checkpoint["state_dict"])
        return model.to(device).eval()

    return load_model, image_pad, image_crop


def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"failed to read {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _find_frames(rgb_dir: Path, left_camera: int) -> list[str]:
    frames = []
    suffix = f"_camera{left_camera}"
    for path in sorted(rgb_dir.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if path.stem.endswith(suffix):
            frames.append(path.stem[: -len(suffix)])
    if not frames:
        raise FileNotFoundError(f"no camera{left_camera} images under {rgb_dir}")
    return frames


def _select_frames(
    available_frames: list[str],
    requested_frames: Optional[list[str]],
) -> list[str]:
    """Return validated frame IDs, preserving the user's requested order."""
    if requested_frames is None:
        return available_frames
    frames = [str(frame).zfill(6) for frame in requested_frames]
    if not frames:
        raise ValueError("--frames must contain at least one frame ID")
    if len(set(frames)) != len(frames):
        raise ValueError(f"--frames contains duplicate frame IDs: {frames}")
    available = set(available_frames)
    missing = [frame for frame in frames if frame not in available]
    if missing:
        raise FileNotFoundError(
            "requested frames are missing from the rectified RGB directory: "
            + ", ".join(missing)
        )
    return frames


def _image_path(rgb_dir: Path, frame: str, camera: int) -> Path:
    for extension in (".jpg", ".jpeg", ".png"):
        path = rgb_dir / f"{frame}_camera{camera}{extension}"
        if path.is_file():
            return path
    raise FileNotFoundError(f"missing frame {frame} camera{camera} under {rgb_dir}")


def disparity_to_depth_mm(
    disparity: np.ndarray,
    confidence: np.ndarray,
    occlusion: np.ndarray,
    fx: float,
    baseline_m: float,
    min_depth_m: float,
    max_depth_m: float,
    confidence_threshold: float,
    occlusion_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(disparity) & (disparity > 1e-4)
    valid &= confidence >= confidence_threshold
    valid &= occlusion >= occlusion_threshold
    depth_m = np.zeros_like(disparity, dtype=np.float32)
    depth_m[valid] = fx * baseline_m / disparity[valid]
    valid &= (depth_m >= min_depth_m) & (depth_m <= max_depth_m)
    depth_m[~valid] = 0.0
    depth_mm = np.clip(np.rint(depth_m * 1000.0), 0, 65534).astype(np.uint16)
    return depth_mm, depth_m, valid


def generate_depth(
    processed_dir: Path,
    s2m2_root: Path,
    model_type: str = "L",
    num_refine: int = 3,
    left_camera: int = 2,
    right_camera: int = 3,
    min_depth_m: float = 0.1,
    max_depth_m: float = 5.0,
    confidence_threshold: float = 0.5,
    occlusion_threshold: float = 0.5,
    allow_negative: bool = False,
    save_disparity: bool = False,
    frames: Optional[list[str]] = None,
) -> int:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("S2M2 batch depth requires a working CUDA GPU")
    if not 0 <= confidence_threshold <= 1 or not 0 <= occlusion_threshold <= 1:
        raise ValueError("confidence and occlusion thresholds must be in [0,1]")
    load_model, image_pad, image_crop = _import_s2m2(s2m2_root)
    device = torch.device("cuda:0")
    weights_dir = s2m2_root / "weights" / "pretrain_weights"
    model = load_model(
        str(weights_dir),
        model_type,
        use_positivity=not allow_negative,
        refine_iter=num_refine,
        device=device,
    )
    if model is None:
        raise RuntimeError(f"failed to load S2M2 {model_type} weights from {weights_dir}")
    model.eval()

    calibration_path = processed_dir / "calib" / f"camera{left_camera}.npz"
    with np.load(calibration_path) as calibration:
        K = np.asarray(calibration["K"], dtype=np.float64)
        baseline_m = float(np.asarray(calibration["baseline_m"]).reshape(()))
    fx = float(K[0, 0])
    rgb_dir = processed_dir / "rgb"
    depth_dir = processed_dir / "depth"
    diagnostic_dir = processed_dir / "s2m2"
    disparity_dir = diagnostic_dir / "disparity"
    depth_dir.mkdir(parents=True, exist_ok=True)
    diagnostic_dir.mkdir(parents=True, exist_ok=True)
    if save_disparity:
        disparity_dir.mkdir(parents=True, exist_ok=True)

    available_frames = _find_frames(rgb_dir, left_camera)
    frames = _select_frames(available_frames, frames)
    if len(frames) != len(available_frames):
        print(
            f"selected {len(frames)} of {len(available_frames)} rectified "
            f"frames: {' '.join(frames)}"
        )
    stats = []
    for index, frame in enumerate(frames):
        left = _read_rgb(_image_path(rgb_dir, frame, left_camera))
        right = _read_rgb(_image_path(rgb_dir, frame, right_camera))
        if left.shape != right.shape:
            raise ValueError(f"frame {frame}: stereo shape mismatch {left.shape} vs {right.shape}")
        height, width = left.shape[:2]
        left_tensor = torch.from_numpy(left).permute(2, 0, 1).unsqueeze(0).to(device)
        right_tensor = torch.from_numpy(right).permute(2, 0, 1).unsqueeze(0).to(device)
        left_pad = image_pad(left_tensor, 32)
        right_pad = image_pad(right_tensor, 32)
        with torch.inference_mode(), torch.amp.autocast(
            device_type="cuda", dtype=torch.float16
        ):
            disparity, occlusion, confidence = model(left_pad, right_pad)
        disparity = image_crop(disparity, (height, width)).squeeze().float().cpu().numpy()
        occlusion = image_crop(occlusion, (height, width)).squeeze().float().cpu().numpy()
        confidence = image_crop(confidence, (height, width)).squeeze().float().cpu().numpy()

        depth_mm, depth_m, valid = disparity_to_depth_mm(
            disparity,
            confidence,
            occlusion,
            fx,
            baseline_m,
            min_depth_m,
            max_depth_m,
            confidence_threshold,
            occlusion_threshold,
        )
        destination = depth_dir / f"{frame}_camera{left_camera}.png"
        if not cv2.imwrite(str(destination), depth_mm):
            raise IOError(f"failed to write {destination}")
        if save_disparity:
            np.save(disparity_dir / f"{frame}.npy", disparity.astype(np.float32))
        stats.append(
            {
                "frame": frame,
                "valid_ratio": float(valid.mean()),
                "median_depth_m": float(np.median(depth_m[valid])) if valid.any() else None,
                "mean_confidence": float(np.mean(confidence)),
            }
        )
        print(
            f"[{index + 1:04d}/{len(frames):04d}] {frame}: "
            f"valid={valid.mean():.1%}, "
            f"median={stats[-1]['median_depth_m']}m"
        )

    summary = {
        "model_type": model_type,
        "num_refine": num_refine,
        "fx": fx,
        "baseline_m": baseline_m,
        "min_depth_m": min_depth_m,
        "max_depth_m": max_depth_m,
        "confidence_threshold": confidence_threshold,
        "occlusion_threshold": occlusion_threshold,
        "available_frame_count": len(available_frames),
        "selected_frame_count": len(frames),
        "selected_frames": frames,
        "frames": stats,
    }
    (diagnostic_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {len(frames)} aligned uint16-mm depth maps to {depth_dir}")
    return len(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("processed_dir", type=Path)
    parser.add_argument("--s2m2-root", type=Path, required=True)
    parser.add_argument("--model-type", choices=("S", "M", "L", "XL"), default="L")
    parser.add_argument("--num-refine", type=int, default=3)
    parser.add_argument("--left-camera", type=int, default=2)
    parser.add_argument("--right-camera", type=int, default=3)
    parser.add_argument("--min-depth-m", type=float, default=0.1)
    parser.add_argument("--max-depth-m", type=float, default=5.0)
    parser.add_argument("--confidence-threshold", type=float, default=0.5)
    parser.add_argument("--occlusion-threshold", type=float, default=0.5)
    parser.add_argument("--allow-negative", action="store_true")
    parser.add_argument(
        "--save-disparity",
        action="store_true",
        help="save selected-frame float32 disparity arrays under s2m2/disparity",
    )
    parser.add_argument(
        "--frames",
        nargs="+",
        default=None,
        help=(
            "only generate depth/disparity for these frame IDs; "
            "default: process every rectified frame"
        ),
    )
    args = parser.parse_args()
    generate_depth(
        args.processed_dir,
        args.s2m2_root,
        model_type=args.model_type,
        num_refine=args.num_refine,
        left_camera=args.left_camera,
        right_camera=args.right_camera,
        min_depth_m=args.min_depth_m,
        max_depth_m=args.max_depth_m,
        confidence_threshold=args.confidence_threshold,
        occlusion_threshold=args.occlusion_threshold,
        allow_negative=args.allow_negative,
        save_disparity=args.save_disparity,
        frames=args.frames,
    )


if __name__ == "__main__":
    main()
