"""Propagate a fitted DAS-Ego grasp and package hand-free HUG samples.

This tool consumes an episode exported by ``das_ego_record_episode.py`` after
RGB rectification and aligned-depth generation.  A MANO fit is required only
at each grasp frame.  The fitted wrist is moved into world coordinates with
the grasp-frame camera pose and then into every selected hand-free camera.

See ``configs/annotations/final_annotations.example.json`` for the annotation schema.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

try:
    from hug.models.mano import MANO, mano_params_to_grasp_dict
    from hug.utils.data_keys import MANO_RIGHT_MESH_FACES_FILE
except ModuleNotFoundError:  # source checkout before ``pip install -e .``
    from src.models.mano import MANO, mano_params_to_grasp_dict
    from src.utils.data_keys import MANO_RIGHT_MESH_FACES_FILE


TARGET_SIZE = 224


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _load_pose_gate_review(
    path: Path,
    expected_pose_dir: Path,
    accepted_verdicts: set[str],
    label: str,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {label} review: {path}")
    review = _load_json(path)
    verdict = str(review.get("verdict", ""))
    if verdict not in accepted_verdicts:
        raise RuntimeError(
            f"{label} review has verdict={verdict!r}; expected one of "
            f"{sorted(accepted_verdicts)}: {path}"
        )
    reviewed_pose_dir = review.get("pose_dir")
    if not reviewed_pose_dir:
        raise RuntimeError(f"{label} review does not record pose_dir: {path}")
    reviewed_pose_dir = Path(str(reviewed_pose_dir)).expanduser().resolve()
    if reviewed_pose_dir != expected_pose_dir:
        raise RuntimeError(
            f"{label} review covers {reviewed_pose_dir}, not requested "
            f"pose directory {expected_pose_dir}"
        )
    return review


def _load_records(episode_dir: Path) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    path = episode_dir / "frames.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing episode index: {path}")
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError(f"no frames in {path}")
    by_frame = {str(record["frame"]): record for record in records}
    return records, by_frame


def _resolve_override(
    episode_dir: Path,
    override_dir: Optional[Path],
    recorded_path: Optional[str],
    frame: str,
    camera: int,
    kind: str,
) -> Path:
    if override_dir is None:
        if not recorded_path:
            raise FileNotFoundError(f"frame {frame} has no recorded {kind} path")
        return episode_dir / recorded_path

    suffixes = {
        "rgb": (".jpg", ".jpeg", ".png"),
        "depth": (".png", ".npy"),
        "pose": (".npy", ".txt"),
        "mask": (".png",),
    }[kind]
    stems = [
        f"{frame}_camera{camera}",
        f"{frame}_T_world_camera{camera}",
        frame,
    ]
    if recorded_path:
        recorded_name = Path(recorded_path).name
        candidate = override_dir / recorded_name
        if candidate.is_file():
            return candidate
    for stem in stems:
        for suffix in suffixes:
            candidate = override_dir / f"{stem}{suffix}"
            if candidate.is_file():
                return candidate
    raise FileNotFoundError(
        f"no {kind} for frame {frame}, camera {camera} under {override_dir}"
    )


def _read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"failed to read RGB: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _read_depth_mm(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        depth = np.load(path)
    else:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise IOError(f"failed to read depth: {path}")
    if depth.ndim != 2:
        raise ValueError(f"aligned depth must be HxW, got {depth.shape}: {path}")
    if depth.dtype != np.uint16:
        raise ValueError(
            f"depth must be uint16 millimetres, got {depth.dtype}: {path}"
        )
    return depth


def _load_matrix(path: Path) -> np.ndarray:
    matrix = np.load(path) if path.suffix.lower() == ".npy" else np.loadtxt(path)
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.size != 16:
        raise ValueError(f"expected a 4x4 transform in {path}, got {matrix.shape}")
    matrix = matrix.reshape(4, 4)
    if not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"invalid homogeneous transform in {path}")
    return matrix


def _load_calibration(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npz":
        with np.load(path) as data:
            K = data["K"]
    elif path.suffix.lower() == ".npy":
        K = np.load(path)
    else:
        K = np.loadtxt(path)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    if K[0, 0] <= 0 or K[1, 1] <= 0 or not np.isclose(K[2, 2], 1.0):
        raise ValueError(f"invalid pinhole intrinsics in {path}:\n{K}")
    return K


def _first_array(data: Any, names: tuple[str, ...]) -> Optional[np.ndarray]:
    for name in names:
        if name in data:
            return np.asarray(data[name])
    return None


def load_mano_fit(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (T_camera_wrist, 15x3 finger axis-angle, 10D shape)."""
    with np.load(path, allow_pickle=False) as data:
        pose = _first_array(data, ("pose", "hand_pose", "mano_pose"))
        if pose is None:
            pose_rotmat = _first_array(data, ("hand_pose_rotmat",))
            if pose_rotmat is not None:
                pose_rotmat = np.asarray(pose_rotmat, dtype=np.float64)
                if pose_rotmat.shape != (15, 3, 3):
                    raise ValueError(
                        f"{path}: expected hand_pose_rotmat (15,3,3), "
                        f"got {pose_rotmat.shape}"
                    )
                pose = Rotation.from_matrix(pose_rotmat).as_rotvec()
        shape = _first_array(data, ("shape", "betas", "mano_shape"))
        T_camera_wrist = _first_array(data, ("T_camera_wrist", "T_cam_wrist"))

        if pose is None or shape is None:
            raise ValueError(
                f"{path} needs pose/hand_pose (15x3) or "
                "hand_pose_rotmat (15x3x3), and shape/betas (10,)"
            )
        pose = np.asarray(pose, dtype=np.float32).reshape(-1, 3)
        if pose.shape == (16, 3):
            root_from_pose = pose[0]
            pose = pose[1:]
        elif pose.shape == (15, 3):
            root_from_pose = None
        else:
            raise ValueError(f"{path}: expected 15x3 or 16x3 MANO pose, got {pose.shape}")
        shape = np.asarray(shape, dtype=np.float32).reshape(-1)
        if shape.size != 10:
            raise ValueError(f"{path}: expected 10 MANO betas, got {shape.size}")

        if T_camera_wrist is None:
            root = _first_array(data, ("global_orient", "root_orient", "root_pose"))
            translation = _first_array(data, ("t", "transl", "translation"))
            if root is None:
                root = root_from_pose
            if root is None or translation is None:
                raise ValueError(
                    f"{path} needs T_camera_wrist, or global_orient + transl"
                )
            T_camera_wrist = np.eye(4, dtype=np.float64)
            root = np.asarray(root, dtype=np.float64)
            if root.size == 3:
                T_camera_wrist[:3, :3] = Rotation.from_rotvec(root.reshape(3)).as_matrix()
            elif root.size == 9:
                T_camera_wrist[:3, :3] = root.reshape(3, 3)
            else:
                raise ValueError(f"{path}: root orientation must have 3 or 9 values")
            T_camera_wrist[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
        else:
            T_camera_wrist = np.asarray(T_camera_wrist, dtype=np.float64).reshape(4, 4)

    return T_camera_wrist, pose, shape


def _matrix_to_6d(R: np.ndarray) -> np.ndarray:
    return np.asarray(R, dtype=np.float32)[:, :2].reshape(6)


def _pose_to_6d(pose_axis_angle: np.ndarray) -> np.ndarray:
    rotations = Rotation.from_rotvec(pose_axis_angle.reshape(-1, 3)).as_matrix()
    return rotations[:, :, :2].reshape(-1, 6).astype(np.float32)


def _project(point_camera: np.ndarray, K: np.ndarray) -> np.ndarray:
    point = np.asarray(point_camera, dtype=np.float64).reshape(3)
    if point[2] <= 1e-6:
        raise ValueError(f"point is behind camera: {point}")
    uvw = K @ point
    return uvw[:2] / uvw[2]


def _backproject(uv: np.ndarray, depth_m: float, K: np.ndarray) -> np.ndarray:
    u, v = np.asarray(uv, dtype=np.float64).reshape(2)
    return np.linalg.inv(K) @ np.array([u * depth_m, v * depth_m, depth_m])


def _crop_box(center: np.ndarray, size: int, width: int, height: int) -> tuple[int, int, int]:
    size = int(min(size, width, height))
    if size <= 0:
        raise ValueError(f"crop size must be positive, got {size}")
    x = int(round(float(center[0]) - size / 2))
    y = int(round(float(center[1]) - size / 2))
    return int(np.clip(x, 0, width - size)), int(np.clip(y, 0, height - size)), size


def _crop_resize(
    image: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    center: np.ndarray,
    crop_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int]]:
    height, width = image.shape[:2]
    x, y, size = _crop_box(center, crop_size, width, height)
    scale = TARGET_SIZE / size
    image_small = cv2.resize(
        image[y : y + size, x : x + size],
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_AREA,
    )
    depth_small = cv2.resize(
        depth[y : y + size, x : x + size],
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_NEAREST,
    )
    mask_small = cv2.resize(
        mask[y : y + size, x : x + size],
        (TARGET_SIZE, TARGET_SIZE),
        interpolation=cv2.INTER_NEAREST,
    )
    K_small = K.copy()
    K_small[0, 2] -= x
    K_small[1, 2] -= y
    K_small[:2] *= scale
    return image_small, depth_small, mask_small, K_small, (x, y, size)


def _encode(image: np.ndarray, extension: str) -> bytes:
    source = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
    ok, buffer = cv2.imencode(extension, source)
    if not ok:
        raise IOError(f"failed to encode {extension}")
    return buffer.tobytes()


def _selected_frames(
    annotation: dict[str, Any], records: list[dict[str, Any]]
) -> list[str]:
    if "source_frames" in annotation:
        return [str(frame) for frame in annotation["source_frames"]]
    start = str(annotation["start_frame"])
    end = str(annotation.get("end_frame", annotation["grasp_frame"]))
    stride = int(annotation.get("stride", 1))
    if stride <= 0:
        raise ValueError("stride must be positive")
    names = [str(record["frame"]) for record in records]
    try:
        first, last = names.index(start), names.index(end)
    except ValueError as exc:
        raise ValueError(f"frame range {start}..{end} is not in the episode") from exc
    if first > last:
        raise ValueError(f"start_frame {start} occurs after end_frame {end}")
    return names[first : last + 1 : stride]


def _record_path(record: dict[str, Any], field: str, camera: int) -> Optional[str]:
    value = record.get(field)
    if isinstance(value, dict):
        return value.get(str(camera))
    return value


def _condition_world(
    annotation: dict[str, Any],
    K: np.ndarray,
    grasp_depth: np.ndarray,
    T_world_camera: np.ndarray,
    T_camera_wrist: np.ndarray,
) -> np.ndarray:
    if "condition_xyz_camera" in annotation:
        point_camera = np.asarray(annotation["condition_xyz_camera"], dtype=np.float64)
    elif "condition_point" in annotation:
        uv = np.asarray(annotation["condition_point"], dtype=np.float64)
        u = int(np.clip(round(float(uv[0])), 0, grasp_depth.shape[1] - 1))
        v = int(np.clip(round(float(uv[1])), 0, grasp_depth.shape[0] - 1))
        depth_m = float(grasp_depth[v, u]) / 1000.0
        if depth_m <= 0:
            raise ValueError(
                f"condition_point {uv.tolist()} has invalid grasp-frame depth; "
                "provide condition_xyz_camera"
            )
        point_camera = _backproject(uv, depth_m, K)
    else:
        point_camera = T_camera_wrist[:3, 3]
    return (T_world_camera @ np.r_[point_camera.reshape(3), 1.0])[:3]


def package_episode(
    episode_dir: Path,
    annotations_path: Path,
    output_dir: Path,
    rgb_dir: Optional[Path] = None,
    depth_dir: Optional[Path] = None,
    pose_dir: Optional[Path] = None,
    calibration: Optional[Path] = None,
    mask_dir: Optional[Path] = None,
    default_crop_size: Optional[int] = None,
    pose_validation_review: Optional[Path] = None,
    propagation_review: Optional[Path] = None,
) -> int:
    episode_dir = episode_dir.expanduser().resolve()
    if pose_dir is None:
        raise ValueError(
            "--pose-dir is required; DAS-Ego packaging may not use unreviewed "
            "pose paths from frames.jsonl"
        )
    pose_dir = pose_dir.expanduser().resolve()
    if not pose_dir.is_dir():
        raise FileNotFoundError(f"pose directory does not exist: {pose_dir}")
    static_review_path = (
        pose_validation_review.expanduser().resolve()
        if pose_validation_review is not None
        else episode_dir
        / "pose_validation_official_candidate"
        / "static_validation_review.json"
    )
    propagation_review_path = (
        propagation_review.expanduser().resolve()
        if propagation_review is not None
        else episode_dir
        / "propagated_grasp_official_candidate"
        / "propagation_visual_review.json"
    )
    _load_pose_gate_review(
        static_review_path,
        pose_dir,
        {"pass"},
        "static pose validation",
    )
    propagation_gate = _load_pose_gate_review(
        propagation_review_path,
        pose_dir,
        {"pass_for_object_mask_stage"},
        "grasp propagation",
    )

    records, by_frame = _load_records(episode_dir)
    annotations = _load_json(annotations_path)
    default_camera = int(annotations.get("camera", 2))
    mesh_faces = np.load(MANO_RIGHT_MESH_FACES_FILE)
    mano_model = MANO(side="right").cpu().eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    sample_stems: list[str] = []

    for grasp_index, annotation in enumerate(annotations.get("grasps", [])):
        camera = int(annotation.get("camera", default_camera))
        grasp_frame = str(annotation["grasp_frame"])
        if grasp_frame not in by_frame:
            raise ValueError(f"grasp frame {grasp_frame} is not in the episode")
        grasp_record = by_frame[grasp_frame]
        calib_path = calibration or episode_dir / "calib" / f"camera{camera}.npz"
        K = _load_calibration(calib_path)

        fit_path = Path(annotation["mano_fit"])
        if not fit_path.is_absolute():
            fit_path = annotations_path.parent / fit_path
        T_grasp_camera_wrist, finger_pose, shape = load_mano_fit(fit_path)

        grasp_pose_path = _resolve_override(
            episode_dir,
            pose_dir,
            _record_path(grasp_record, "T_world_camera", camera),
            grasp_frame,
            camera,
            "pose",
        )
        T_world_grasp_camera = _load_matrix(grasp_pose_path)
        T_world_wrist = T_world_grasp_camera @ T_grasp_camera_wrist

        grasp_depth_path = _resolve_override(
            episode_dir,
            depth_dir,
            _record_path(grasp_record, "depth", camera),
            grasp_frame,
            camera,
            "depth",
        )
        grasp_depth = _read_depth_mm(grasp_depth_path)
        target_world = _condition_world(
            annotation, K, grasp_depth, T_world_grasp_camera, T_grasp_camera_wrist
        )

        selected_frames = _selected_frames(annotation, records)
        reviewed_grasp_frame = str(
            propagation_gate.get("source_grasp_frame", "")
        )
        if reviewed_grasp_frame != grasp_frame:
            raise RuntimeError(
                "grasp propagation review covers source frame "
                f"{reviewed_grasp_frame!r}, not requested grasp frame "
                f"{grasp_frame!r}"
            )
        reviewed_frames = {
            str(frame) for frame in propagation_gate.get("reviewed_frames", [])
        }
        unreviewed_frames = sorted(set(selected_frames) - reviewed_frames)
        if unreviewed_frames:
            raise RuntimeError(
                "requested frames are not covered by the grasp propagation "
                f"review: {unreviewed_frames}"
            )

        for frame in selected_frames:
            if frame not in by_frame:
                raise ValueError(f"selected frame {frame} is not in the episode")
            record = by_frame[frame]
            rgb_path = _resolve_override(
                episode_dir, rgb_dir, _record_path(record, "rgb", camera), frame, camera, "rgb"
            )
            frame_depth_path = _resolve_override(
                episode_dir,
                depth_dir,
                _record_path(record, "depth", camera),
                frame,
                camera,
                "depth",
            )
            frame_pose_path = _resolve_override(
                episode_dir,
                pose_dir,
                _record_path(record, "T_world_camera", camera),
                frame,
                camera,
                "pose",
            )
            image = _read_rgb(rgb_path)
            depth = _read_depth_mm(frame_depth_path)
            if image.shape[:2] != depth.shape:
                raise ValueError(
                    f"unaligned RGB/depth at frame {frame}: {image.shape[:2]} vs {depth.shape}"
                )
            height, width = depth.shape
            T_world_camera = _load_matrix(frame_pose_path)
            T_camera_world = np.linalg.inv(T_world_camera)
            T_camera_wrist = T_camera_world @ T_world_wrist
            target_camera = (T_camera_world @ np.r_[target_world, 1.0])[:3]
            condition_uv = _project(target_camera, K)

            if mask_dir is not None:
                mask_path = _resolve_override(
                    episode_dir, mask_dir, None, frame, camera, "mask"
                )
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None or mask.shape != depth.shape:
                    raise ValueError(f"invalid object mask: {mask_path}")
            else:
                mask = np.zeros((height, width), dtype=np.uint8)

            crop_size = int(
                annotation.get("crop_size", default_crop_size or min(height, width))
            )
            crop_center = np.asarray(
                annotation.get("crop_center", condition_uv), dtype=np.float64
            )
            image_small, depth_small, mask_small, K_small, (x, y, size) = _crop_resize(
                image, depth, mask, K, crop_center, crop_size
            )
            scale = TARGET_SIZE / size
            condition_small = (condition_uv - np.array([x, y])) * scale
            if np.any(condition_small < 0) or np.any(condition_small >= TARGET_SIZE):
                raise ValueError(
                    f"condition point leaves crop at frame {frame}: {condition_small.tolist()}"
                )

            R_6d = _matrix_to_6d(T_camera_wrist[:3, :3])
            pose_6d = _pose_to_6d(finger_pose)
            mano_params = torch.from_numpy(
                np.concatenate(
                    [T_camera_wrist[:3, 3], R_6d, pose_6d.reshape(-1)]
                ).astype(np.float32)
            )
            grasp = mano_params_to_grasp_dict(
                mano_params,
                torch.from_numpy(shape.astype(np.float32)),
                mano_model,
                K_small,
                mesh_faces,
            )

            stem = f"g{grasp_index:03d}_{frame}"
            entry = {
                "object_name": str(annotation.get("object_name", "")),
                "frame_index": int(frame) if frame.isdigit() else written,
                "grasp_index": int(grasp_frame) if grasp_frame.isdigit() else grasp_index,
                "camera": {"K": K_small, "width": TARGET_SIZE, "height": TARGET_SIZE},
                "camera_original": {"K": K, "width": width, "height": height},
                "grasp": grasp,
                "image": _encode(image_small, ".jpg"),
                "depth": _encode(depth_small, ".png"),
                "object_mask": _encode(mask_small, ".png"),
                "T_world_camera": T_world_camera,
                "condition_point": condition_small.astype(np.float32),
                "source": {
                    "episode": episode_dir.name,
                    "camera": camera,
                    "grasp_frame": grasp_frame,
                    "rgb": str(rgb_path),
                    "depth": str(frame_depth_path),
                },
            }
            destination = output_dir / f"{stem}.pkl"
            temporary = destination.with_suffix(".tmp.pkl")
            with temporary.open("wb") as handle:
                pickle.dump(entry, handle)
            temporary.replace(destination)
            sample_stems.append(stem)
            written += 1

    (output_dir / "samples.txt").write_text("\n".join(sample_stems) + "\n")
    print(f"wrote {written} HUG samples to {output_dir}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rgb-dir", type=Path, default=None)
    parser.add_argument("--depth-dir", type=Path, default=None)
    parser.add_argument("--pose-dir", type=Path, default=None)
    parser.add_argument("--calibration", type=Path, default=None)
    parser.add_argument("--mask-dir", type=Path, default=None)
    parser.add_argument("--crop-size", type=int, default=None)
    parser.add_argument(
        "--pose-validation-review",
        type=Path,
        default=None,
        help=(
            "默认 <episode_dir>/pose_validation_official_candidate/"
            "static_validation_review.json"
        ),
    )
    parser.add_argument(
        "--propagation-review",
        type=Path,
        default=None,
        help=(
            "默认 <episode_dir>/propagated_grasp_official_candidate/"
            "propagation_visual_review.json"
        ),
    )
    args = parser.parse_args()
    package_episode(
        episode_dir=args.episode_dir,
        annotations_path=args.annotations,
        output_dir=args.output_dir,
        rgb_dir=args.rgb_dir,
        depth_dir=args.depth_dir,
        pose_dir=args.pose_dir,
        calibration=args.calibration,
        mask_dir=args.mask_dir,
        default_crop_size=args.crop_size,
        pose_validation_review=args.pose_validation_review,
        propagation_review=args.propagation_review,
    )


if __name__ == "__main__":
    main()
