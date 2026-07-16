#!/usr/bin/env python3
"""Convert a metric MANO fit NPZ into the schema expected by das_ego_to_hug.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def first(data: np.lib.npyio.NpzFile, *keys: str):
    for key in keys:
        if key in data:
            return np.asarray(data[key])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_npz", type=Path)
    parser.add_argument("output_npz", type=Path)
    args = parser.parse_args()

    input_path = args.input_npz.expanduser().resolve()
    output_path = args.output_npz.expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    with np.load(input_path, allow_pickle=False) as data:
        print("input keys:")
        for key in data.files:
            arr = np.asarray(data[key])
            print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")

        betas = first(data, "betas", "shape", "mano_shape")
        if betas is None:
            raise ValueError("missing betas/shape/mano_shape")
        betas = np.asarray(betas, dtype=np.float64).reshape(-1)
        if betas.size < 10:
            raise ValueError(f"betas must have at least 10 values, got {betas.shape}")
        betas = betas[:10]

        hand_pose = first(data, "hand_pose", "pose", "mano_pose")
        if hand_pose is not None:
            hand_pose = np.asarray(hand_pose, dtype=np.float64)
            if hand_pose.shape == (15, 3):
                pass
            elif hand_pose.shape == (45,):
                hand_pose = hand_pose.reshape(15, 3)
            elif hand_pose.shape == (15, 3, 3):
                hand_pose = Rotation.from_matrix(hand_pose).as_rotvec()
            else:
                raise ValueError(
                    f"unsupported hand_pose/pose shape {hand_pose.shape}"
                )
        else:
            hand_pose_rotmat = first(
                data,
                "hand_pose_rotmat",
                "hand_pose_rotmats",
                "pose_rotmat",
                "pose_rotmats",
            )
            if hand_pose_rotmat is None:
                raise ValueError(
                    "missing hand pose; expected hand_pose/pose or hand_pose_rotmat"
                )
            hand_pose_rotmat = np.asarray(hand_pose_rotmat, dtype=np.float64)
            if hand_pose_rotmat.shape == (1, 15, 3, 3):
                hand_pose_rotmat = hand_pose_rotmat[0]
            if hand_pose_rotmat.shape != (15, 3, 3):
                raise ValueError(
                    f"hand_pose_rotmat must be (15,3,3), got {hand_pose_rotmat.shape}"
                )
            hand_pose = Rotation.from_matrix(hand_pose_rotmat).as_rotvec()

        T_camera_wrist = first(data, "T_camera_wrist", "T_cam_wrist")
        if T_camera_wrist is not None:
            T_camera_wrist = np.asarray(T_camera_wrist, dtype=np.float64)
            if T_camera_wrist.shape == (1, 4, 4):
                T_camera_wrist = T_camera_wrist[0]
            T_camera_wrist = T_camera_wrist.reshape(4, 4)
        else:
            root_rot = first(
                data,
                "global_orient_rotmat",
                "root_rotmat",
                "global_orient",
                "root_orient",
            )
            translation = first(
                data,
                "wrist_translation_m",
                "translation",
                "transl",
                "root_translation",
            )
            if root_rot is None or translation is None:
                raise ValueError(
                    "missing T_camera_wrist and cannot reconstruct it"
                )

            root_rot = np.asarray(root_rot, dtype=np.float64)
            if root_rot.shape == (1, 3, 3):
                root_rot = root_rot[0]
            elif root_rot.shape in ((3,), (1, 3)):
                root_rot = Rotation.from_rotvec(root_rot.reshape(3)).as_matrix()
            root_rot = root_rot.reshape(3, 3)

            translation = np.asarray(translation, dtype=np.float64).reshape(3)

            T_camera_wrist = np.eye(4, dtype=np.float64)
            T_camera_wrist[:3, :3] = root_rot
            T_camera_wrist[:3, 3] = translation

        for name, arr in {
            "T_camera_wrist": T_camera_wrist,
            "hand_pose": hand_pose,
            "betas": betas,
        }.items():
            if not np.isfinite(arr).all():
                raise ValueError(f"{name} contains NaN/Inf")

        payload = {key: np.asarray(data[key]) for key in data.files}
        payload.update(
            {
                "T_camera_wrist": T_camera_wrist.astype(np.float32),
                "hand_pose": hand_pose.astype(np.float32),
                "betas": betas.astype(np.float32),
            }
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)

    print("\nwritten:", output_path)
    print("T_camera_wrist:", T_camera_wrist.shape)
    print("hand_pose:", hand_pose.shape)
    print("betas:", betas.shape)


if __name__ == "__main__":
    main()
