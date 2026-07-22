#!/usr/bin/env python3
"""DAS-Ego Double Sphere 双目去畸变与极线校正（MATLAB 逻辑的 Python 版）。

该脚本对应以下 MATLAB 流程：

1. 从 camera2.npz / camera3.npz 读取 Double Sphere 标定；
2. 根据左右相机光心与平均光轴构造公共校正坐标系；
3. 为左右相机构造完全相同的针孔内参；
4. 预计算“校正针孔像素 -> 原始 Double Sphere 像素”的逆向映射；
5. 批量重映射左右图像，使极线变为水平线；
6. 更新每帧 T_world_camera，使其表示校正后相机坐标系到世界坐标系的变换；
7. 输出 S2M2 可直接使用的 K、P、baseline_m 和左右校正图像。

推荐输入目录（由 das_ego_record_episode.py 生成）：

    artifacts/recordings/<episode>/raw/
      rgb/000000_camera2.jpg
      rgb/000000_camera3.jpg
      calib/camera2.npz
      calib/camera3.npz
      poses/000000_T_world_camera2.npy   # 可选但训练数据传播需要
      poses/000000_T_world_camera3.npy
      frames.jsonl                       # 推荐

输出目录：

    artifacts/recordings/<episode>/processed/
      rgb/000000_camera2.jpg
      rgb/000000_camera3.jpg
      poses/000000_T_world_camera2.npy
      poses/000000_T_world_camera3.npy
      calib/camera2.npz
      calib/camera3.npz
      calib/calib.txt
      calib/stereo_valid_mask.png
      debug/*.jpg
      review_camera2.mp4              # 默认生成的参考相机检查视频
      review_stereo.mp4               # 使用 --stereo-video 时生成
      frames.jsonl
      rectification.json

示例：

    python tools/das_ego_rectify_stereo.py artifacts/recordings/$EPISODE/raw \
      --output-dir artifacts/recordings/$EPISODE/processed \
      --left-camera 2 --right-camera 3 \
      --focal-scale 1.4 --principal-point-mode center \
      --transform-convention cam_to_ref \
      --video-fps 30 --stereo-video

如果希望直接指定共同焦距，而不是按 MATLAB 的 P 均值乘 focalScale：

    python tools/das_ego_rectify_stereo.py artifacts/recordings/$EPISODE/raw \
      --output-dir artifacts/recordings/$EPISODE/processed \
      --focal-length 700
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import cv2
import numpy as np


TransformConvention = Literal["cam_to_ref", "ref_to_cam"]
PrincipalPointMode = Literal["center", "mean"]


@dataclass
class CameraCalibration:
    """原始 DAS-Ego Double Sphere 相机标定。"""

    K: np.ndarray
    D: np.ndarray
    R: np.ndarray
    P: np.ndarray
    T_stored: np.ndarray
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    xi: float
    alpha: float


@dataclass
class CameraPoseInReference:
    """统一为 X_ref = R_ref_cam @ X_cam + C_ref。"""

    R_ref_cam: np.ndarray
    C_ref: np.ndarray


@dataclass
class RectificationResult:
    R_rect_from_left: np.ndarray
    R_rect_from_right: np.ndarray
    R_ref_from_rect: np.ndarray
    left_pose_ref: CameraPoseInReference
    right_pose_ref: CameraPoseInReference
    baseline_m: float
    baseline_rectified: np.ndarray


def _scalar(value: np.ndarray | Any, name: str) -> float:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"{name} 应为标量，实际 shape={array.shape}")
    return float(array.reshape(()))


def _nearest_rotation(matrix: np.ndarray) -> np.ndarray:
    """使用 SVD 将矩阵投影到最近的 SO(3)。"""
    U, _, Vt = np.linalg.svd(np.asarray(matrix, dtype=np.float64))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def _unit(vector: np.ndarray, name: str) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vector))
    if norm < 1e-10:
        raise ValueError(f"{name} 接近零向量，无法归一化")
    return vector / norm


def _load_camera_npz(path: Path) -> CameraCalibration:
    """读取 MATLAB 代码所需的原始 camera*.npz。"""
    if not path.is_file():
        raise FileNotFoundError(path)

    with np.load(path, allow_pickle=False) as data:
        values = {key: np.asarray(data[key]) for key in data.files}

    # 已经校正后的文件通常带 baseline_m / R_rect_from_original，且 D 为 5 个零。
    # 它们是本脚本的输出，不能再次作为 Double Sphere 原始标定输入。
    if "baseline_m" in values or "R_rect_from_original" in values:
        distortion = np.asarray(values.get("D", []), dtype=np.float64).reshape(-1)
        if distortion.size < 6:
            raise ValueError(
                f"{path} 看起来是已经极线校正后的标定文件（含 baseline_m 或 "
                "R_rect_from_original），不是原始 Double Sphere 标定。"
                "请把 artifacts/recordings/<episode>/raw/calib/camera*.npz "
                "作为输入，而不是 processed/calib/camera*.npz。"
            )

    required = {"K", "D", "R", "P", "T_ref_cam", "width", "height"}
    missing = required.difference(values)
    if missing:
        raise ValueError(f"{path} 缺少原始标定字段：{sorted(missing)}")

    K = np.asarray(values["K"], dtype=np.float64).reshape(3, 3)
    D = np.asarray(values["D"], dtype=np.float64).reshape(-1)
    R = np.asarray(values["R"], dtype=np.float64).reshape(3, 3)
    P = np.asarray(values["P"], dtype=np.float64).reshape(3, 4)
    T = np.asarray(values["T_ref_cam"], dtype=np.float64).reshape(4, 4)
    width = int(round(_scalar(values["width"], "width")))
    height = int(round(_scalar(values["height"], "height")))

    if D.size < 6:
        raise ValueError(
            f"{path}: 原始 Double Sphere D 至少应包含 "
            f"[fx, fy, cx, cy, xi, alpha]，实际为 {D.tolist()}。\n"
            "如果 D 为 5 个零，说明你传入的是已经校正后的 npz，而不是原始标定。"
        )

    # 严格复现 MATLAB makeDoubleSphereParams：
    # fx/fy/cx/cy 读取 K，xi/alpha 读取 D(5)/D(6)。
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    xi = float(D[4])
    alpha = float(D[5])

    if not (0.0 < alpha < 1.0):
        raise ValueError(
            f"{path}: Double Sphere alpha={alpha} 无效；"
            "请确认 D 的第 5、6 项是否为 xi、alpha"
        )
    if width <= 0 or height <= 0:
        raise ValueError(f"{path}: 无效图像尺寸 {width}x{height}")

    return CameraCalibration(
        K=K,
        D=D,
        R=R,
        P=P,
        T_stored=T,
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        xi=xi,
        alpha=alpha,
    )


def _decode_camera_pose(
    T_stored: np.ndarray,
    convention: TransformConvention,
) -> CameraPoseInReference:
    """将不同外参方向统一为 X_ref = R_ref_cam X_cam + C_ref。"""
    R_stored = _nearest_rotation(T_stored[:3, :3])
    t_stored = np.asarray(T_stored[:3, 3], dtype=np.float64)

    if convention == "cam_to_ref":
        return CameraPoseInReference(R_stored, t_stored)
    if convention == "ref_to_cam":
        return CameraPoseInReference(R_stored.T, -R_stored.T @ t_stored)
    raise ValueError(f"未知 transform convention: {convention}")


def _compute_rectification(
    left: CameraCalibration,
    right: CameraCalibration,
    convention: TransformConvention,
) -> RectificationResult:
    """严格按照 MATLAB computeStereoRectificationRotations 构造校正坐标系。"""
    left_pose = _decode_camera_pose(left.T_stored, convention)
    right_pose = _decode_camera_pose(right.T_stored, convention)

    baseline_vector_ref = right_pose.C_ref - left_pose.C_ref
    baseline = float(np.linalg.norm(baseline_vector_ref))
    if baseline < 1e-10:
        raise ValueError("左右相机光心距离接近零，无法进行双目校正")

    # x：左光心指向右光心。
    x_rect_in_ref = baseline_vector_ref / baseline

    # z 候选：左右原相机前向光轴的平均方向。
    z_left_in_ref = left_pose.R_ref_cam @ np.array([0.0, 0.0, 1.0])
    z_right_in_ref = right_pose.R_ref_cam @ np.array([0.0, 0.0, 1.0])
    z_candidate = z_left_in_ref + z_right_in_ref
    z_candidate = _unit(z_candidate, "平均光轴")

    # 与 MATLAB 一致：y = z × x，并在退化时使用向下轴。
    y_rect_in_ref = np.cross(z_candidate, x_rect_in_ref)
    if np.linalg.norm(y_rect_in_ref) < 1e-8:
        y_candidate = (
            left_pose.R_ref_cam @ np.array([0.0, 1.0, 0.0])
            + right_pose.R_ref_cam @ np.array([0.0, 1.0, 0.0])
        )
        y_rect_in_ref = y_candidate - np.dot(y_candidate, x_rect_in_ref) * x_rect_in_ref
    y_rect_in_ref = _unit(y_rect_in_ref, "校正 y 轴")

    z_rect_in_ref = _unit(np.cross(x_rect_in_ref, y_rect_in_ref), "校正 z 轴")
    y_rect_in_ref = _unit(np.cross(z_rect_in_ref, x_rect_in_ref), "重新正交化 y 轴")

    # 三列是校正坐标系 x/y/z 轴在参考系中的表示。
    R_ref_from_rect = _nearest_rotation(
        np.column_stack([x_rect_in_ref, y_rect_in_ref, z_rect_in_ref])
    )

    # X_rect = R_rect_from_original @ X_original。
    R_rect_from_left = _nearest_rotation(R_ref_from_rect.T @ left_pose.R_ref_cam)
    R_rect_from_right = _nearest_rotation(R_ref_from_rect.T @ right_pose.R_ref_cam)

    baseline_rectified = R_ref_from_rect.T @ baseline_vector_ref
    left_forward_rectified = R_rect_from_left @ np.array([0.0, 0.0, 1.0])
    right_forward_rectified = R_rect_from_right @ np.array([0.0, 0.0, 1.0])

    print(
        "校正后基线向量："
        f"[{baseline_rectified[0]:.9g}, {baseline_rectified[1]:.9g}, "
        f"{baseline_rectified[2]:.9g}] m"
    )
    print(f"左目校正后光轴：{left_forward_rectified}")
    print(f"右目校正后光轴：{right_forward_rectified}")

    tolerance = max(1e-10, 1e-8 * baseline)
    if abs(baseline_rectified[1]) > tolerance or abs(baseline_rectified[2]) > tolerance:
        raise ValueError(
            "校正后基线仍存在明显 y/z 分量，请尝试切换 "
            "--transform-convention cam_to_ref/ref_to_cam"
        )

    return RectificationResult(
        R_rect_from_left=R_rect_from_left,
        R_rect_from_right=R_rect_from_right,
        R_ref_from_rect=R_ref_from_rect,
        left_pose_ref=left_pose,
        right_pose_ref=right_pose,
        baseline_m=baseline,
        baseline_rectified=baseline_rectified,
    )


def _make_common_intrinsics(
    left: CameraCalibration,
    right: CameraCalibration,
    width: int,
    height: int,
    focal_scale: float,
    principal_point_mode: PrincipalPointMode,
    focal_length: Optional[float],
) -> np.ndarray:
    if focal_scale <= 0:
        raise ValueError("focal_scale 必须为正数")

    if focal_length is not None:
        if focal_length <= 0:
            raise ValueError("focal_length 必须为正数")
        common_fx = float(focal_length)
        common_fy = float(focal_length)
    else:
        # 对应 MATLAB：mean(P(1,1)) * focalScale。
        common_fx = float(np.mean([left.P[0, 0], right.P[0, 0]]) * focal_scale)
        common_fy = float(np.mean([left.P[1, 1], right.P[1, 1]]) * focal_scale)

    if principal_point_mode == "center":
        common_cx = (width - 1) / 2.0
        common_cy = (height - 1) / 2.0
    elif principal_point_mode == "mean":
        common_cx = float(np.mean([left.P[0, 2], right.P[0, 2]]))
        common_cy = float(np.mean([left.P[1, 2], right.P[1, 2]]))
    else:
        raise ValueError(f"未知 principal point mode: {principal_point_mode}")

    K = np.array(
        [
            [common_fx, 0.0, common_cx],
            [0.0, common_fy, common_cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return K


def _build_double_sphere_map(
    calibration: CameraCalibration,
    K_rectified: np.ndarray,
    output_width: int,
    output_height: int,
    R_rect_from_original: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """复现 MATLAB buildDoubleSphereMap：输出针孔像素反向映射到原鱼眼像素。"""
    u_out, v_out = np.meshgrid(
        np.arange(output_width, dtype=np.float64),
        np.arange(output_height, dtype=np.float64),
    )

    x_rect = (u_out - K_rectified[0, 2]) / K_rectified[0, 0]
    y_rect = (v_out - K_rectified[1, 2]) / K_rectified[1, 1]
    z_rect = np.ones_like(x_rect)
    rays_rect = np.stack([x_rect, y_rect, z_rect], axis=-1)

    # MATLAB：raysSource = R.' * raysRect。
    # 行向量写法等价于 rays_rect @ R。
    rays_source = rays_rect @ R_rect_from_original
    X, Y, Z = np.moveaxis(rays_source, -1, 0)

    d1 = np.sqrt(X * X + Y * Y + Z * Z)
    z_xi = calibration.xi * d1 + Z
    d2 = np.sqrt(X * X + Y * Y + z_xi * z_xi)
    denominator = calibration.alpha * d2 + (1.0 - calibration.alpha) * z_xi

    with np.errstate(divide="ignore", invalid="ignore"):
        map_x = calibration.fx * X / denominator + calibration.cx
        map_y = calibration.fy * Y / denominator + calibration.cy

    valid = (
        np.isfinite(map_x)
        & np.isfinite(map_y)
        & (denominator > 0.0)
        & (map_x >= 0.0)
        & (map_x <= calibration.width - 1)
        & (map_y >= 0.0)
        & (map_y <= calibration.height - 1)
    )

    map_x = np.where(valid, map_x, -1.0).astype(np.float32)
    map_y = np.where(valid, map_y, -1.0).astype(np.float32)
    return map_x, map_y, valid


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number}: JSON 解析失败") from exc
    return records


def _find_image(directory: Path, frame: str, camera: int) -> Path:
    for extension in (".png", ".jpg", ".jpeg"):
        candidate = directory / f"{frame}_camera{camera}{extension}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"找不到 frame={frame}, camera={camera} 的图像：{directory}")


def _scan_records_without_jsonl(
    episode_dir: Path,
    left_camera: int,
    right_camera: int,
) -> list[dict[str, Any]]:
    """兼容没有 frames.jsonl、只有平铺 rgb 文件的输入。"""
    rgb_dir = episode_dir / "rgb"
    if not rgb_dir.is_dir():
        rgb_dir = episode_dir

    pattern = re.compile(rf"^(\d+)_camera{left_camera}\.(?:png|jpg|jpeg)$", re.I)
    frames: list[str] = []
    for path in rgb_dir.iterdir():
        match = pattern.match(path.name)
        if match:
            frames.append(match.group(1))
    frames = sorted(set(frames), key=lambda value: int(value))
    if not frames:
        raise FileNotFoundError(
            f"{episode_dir} 中没有 frames.jsonl，也没有找到 camera{left_camera} 图像"
        )

    records: list[dict[str, Any]] = []
    for frame in frames:
        left_path = _find_image(rgb_dir, frame, left_camera)
        right_path = _find_image(rgb_dir, frame, right_camera)
        record: dict[str, Any] = {
            "frame": frame,
            "rgb": {
                str(left_camera): str(left_path.relative_to(episode_dir)),
                str(right_camera): str(right_path.relative_to(episode_dir)),
            },
        }
        pose_entries: dict[str, str] = {}
        for camera in (left_camera, right_camera):
            pose_path = episode_dir / "poses" / f"{frame}_T_world_camera{camera}.npy"
            if pose_path.is_file():
                pose_entries[str(camera)] = str(pose_path.relative_to(episode_dir))
        if pose_entries:
            record["T_world_camera"] = pose_entries
        records.append(record)
    return records


def _load_records(
    episode_dir: Path,
    left_camera: int,
    right_camera: int,
) -> list[dict[str, Any]]:
    records = _read_jsonl(episode_dir / "frames.jsonl")
    if not records:
        records = _scan_records_without_jsonl(episode_dir, left_camera, right_camera)

    valid_records: list[dict[str, Any]] = []
    for record in records:
        frame = str(record.get("frame", ""))
        rgb = record.get("rgb")
        if not frame or not isinstance(rgb, dict):
            continue
        if str(left_camera) not in rgb or str(right_camera) not in rgb:
            continue
        valid_records.append(record)
    if not valid_records:
        raise ValueError("没有找到同时包含左右目图像的记录")
    return valid_records


def _rectified_world_pose(
    T_world_original: np.ndarray,
    R_rect_from_original: np.ndarray,
) -> np.ndarray:
    """已知 X_rect = R X_original，更新为 T_world_rect。"""
    T_original_from_rect = np.eye(4, dtype=np.float64)
    T_original_from_rect[:3, :3] = R_rect_from_original.T
    return np.asarray(T_world_original, dtype=np.float64).reshape(4, 4) @ T_original_from_rect


def _rectified_camera_to_reference(
    pose_ref: CameraPoseInReference,
    R_ref_from_rect: np.ndarray,
) -> np.ndarray:
    """输出统一的 camera-to-reference 外参：X_ref = T_ref_cam_rect X_rect。"""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_ref_from_rect
    T[:3, 3] = pose_ref.C_ref
    return T


def _format_matrix(matrix: np.ndarray) -> str:
    rows = []
    for row in matrix:
        rows.append(" ".join(f"{float(value):.12g}" for value in row))
    return "[" + "; ".join(rows) + "]"


def _write_calib_txt(
    path: Path,
    K: np.ndarray,
    R_rect_left: np.ndarray,
    R_rect_right: np.ndarray,
    baseline_m: float,
    width: int,
    height: int,
    ndisp: int,
) -> None:
    """写出与 MATLAB 脚本兼容的 calib.txt；baseline 使用毫米。"""
    Trect0 = np.eye(4, dtype=np.float64)
    Trect0[:3, :3] = R_rect_left
    Trect1 = np.eye(4, dtype=np.float64)
    Trect1[:3, :3] = R_rect_right
    Trect = np.eye(4, dtype=np.float64)
    Trect[0, 3] = -baseline_m * 1000.0

    text = "\n".join(
        [
            f"cam0={_format_matrix(K)}",
            f"cam1={_format_matrix(K)}",
            f"Trect0={_format_matrix(Trect0)}",
            f"Trect1={_format_matrix(Trect1)}",
            f"Trect={_format_matrix(Trect)}",
            "doffs=0",
            f"baseline={baseline_m * 1000.0:.12g}",
            f"width={width}",
            f"height={height}",
            f"ndisp={ndisp}",
            "",
        ]
    )
    path.write_text(text)


def _save_rectified_calibration(
    path: Path,
    K: np.ndarray,
    baseline_m: float,
    width: int,
    height: int,
    R_rect_from_original: np.ndarray,
    T_ref_camera_rectified: np.ndarray,
    T_ref_camera_original: np.ndarray,
    P: np.ndarray,
    common_valid_ratio: float,
) -> None:
    T_original_from_rectified = np.eye(4, dtype=np.float64)
    T_original_from_rectified[:3, :3] = R_rect_from_original.T
    np.savez(
        path,
        K=K,
        D=np.zeros(5, dtype=np.float64),
        R=np.eye(3, dtype=np.float64),
        P=P,
        T_ref_cam=T_ref_camera_rectified,
        T_ref_cam_original=T_ref_camera_original,
        R_rect_from_original=R_rect_from_original,
        T_original_from_rectified=T_original_from_rectified,
        baseline_m=np.asarray(baseline_m, dtype=np.float64),
        doffs=np.asarray(0.0, dtype=np.float64),
        width=np.asarray(width, dtype=np.int64),
        height=np.asarray(height, dtype=np.int64),
        common_valid_ratio=np.asarray(common_valid_ratio, dtype=np.float64),
    )


def _estimate_epipolar_quality(
    left_image: np.ndarray,
    right_image: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> dict[str, Any]:
    """用 ORB 粗略检查校正后匹配点的纵向误差与视差符号。"""
    gray_left = cv2.cvtColor(left_image, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right_image, cv2.COLOR_BGR2GRAY)
    mask_u8 = None
    if valid_mask is not None:
        mask_u8 = (valid_mask.astype(np.uint8) * 255)

    orb = cv2.ORB_create(nfeatures=3000, fastThreshold=10)
    kp_l, des_l = orb.detectAndCompute(gray_left, mask_u8)
    kp_r, des_r = orb.detectAndCompute(gray_right, mask_u8)
    if des_l is None or des_r is None or len(kp_l) < 8 or len(kp_r) < 8:
        return {"matches": 0, "median_vertical_error_px": None, "positive_disparity_ratio": None}

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = matcher.knnMatch(des_l, des_r, k=2)
    good = []
    for pair in knn:
        if len(pair) != 2:
            continue
        first, second = pair
        if first.distance < 0.75 * second.distance:
            good.append(first)
    if not good:
        return {"matches": 0, "median_vertical_error_px": None, "positive_disparity_ratio": None}

    vertical_errors = []
    disparities = []
    for match in good:
        ul, vl = kp_l[match.queryIdx].pt
        ur, vr = kp_r[match.trainIdx].pt
        vertical_errors.append(abs(vl - vr))
        disparities.append(ul - ur)

    vertical_errors_np = np.asarray(vertical_errors, dtype=np.float64)
    disparities_np = np.asarray(disparities, dtype=np.float64)
    return {
        "matches": int(len(good)),
        "median_vertical_error_px": float(np.median(vertical_errors_np)),
        "p90_vertical_error_px": float(np.percentile(vertical_errors_np, 90)),
        "median_disparity_px": float(np.median(disparities_np)),
        "positive_disparity_ratio": float(np.mean(disparities_np > 0.0)),
    }


def _draw_epipolar_preview(
    left: np.ndarray,
    right: np.ndarray,
    output_path: Path,
    line_spacing: int = 80,
) -> None:
    if left.shape != right.shape:
        raise ValueError("预览要求左右图像尺寸一致")
    canvas = np.concatenate([left.copy(), right.copy()], axis=1)
    height, width = left.shape[:2]
    for y in range(line_spacing // 2, height, line_spacing):
        cv2.line(canvas, (0, y), (2 * width - 1, y), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(output_path), canvas)



def _resize_video_frame(image: np.ndarray, max_width: int) -> np.ndarray:
    """按最大宽度等比例缩放视频帧，并保证编码尺寸为偶数。"""
    if max_width <= 0:
        raise ValueError("video_max_width 必须为正数")

    height, width = image.shape[:2]
    scale = min(1.0, float(max_width) / float(width))
    out_width = max(2, int(round(width * scale)))
    out_height = max(2, int(round(height * scale)))

    # 常见 MP4 编码器要求宽高为偶数。
    out_width -= out_width % 2
    out_height -= out_height % 2

    if out_width == width and out_height == height:
        return image
    return cv2.resize(
        image,
        (out_width, out_height),
        interpolation=cv2.INTER_AREA,
    )


def _annotate_video_frame(
    image: np.ndarray,
    frame: str,
    index: int,
    total: int,
    camera_label: str,
    timestamp: Optional[float] = None,
) -> np.ndarray:
    """在检查视频上标注帧号、相机编号和时间戳。"""
    output = image.copy()
    height, width = output.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.65, min(width, height) / 1200.0)
    thickness = max(1, int(round(font_scale * 2)))
    margin = max(12, int(round(min(width, height) * 0.015)))

    lines = [
        f"{camera_label}  frame={frame}",
        f"{index + 1}/{total}",
    ]
    if timestamp is not None:
        lines.append(f"timestamp={timestamp:.6f}")

    line_height = max(24, int(round(34 * font_scale)))
    box_width = max(
        cv2.getTextSize(line, font, font_scale, thickness)[0][0]
        for line in lines
    ) + 2 * margin
    box_height = line_height * len(lines) + margin

    overlay = output.copy()
    cv2.rectangle(
        overlay,
        (0, 0),
        (min(width - 1, box_width), min(height - 1, box_height)),
        (0, 0, 0),
        -1,
    )
    cv2.addWeighted(overlay, 0.55, output, 0.45, 0.0, output)

    y = margin + line_height - 8
    for line in lines:
        cv2.putText(
            output,
            line,
            (margin, y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        y += line_height
    return output


def _make_stereo_video_frame(
    left: np.ndarray,
    right: np.ndarray,
    frame: str,
    index: int,
    total: int,
    left_camera: int,
    right_camera: int,
    timestamp: Optional[float],
) -> np.ndarray:
    """生成左右目并排的检查帧，并绘制水平极线。"""
    if left.shape != right.shape:
        raise ValueError(
            f"左右视频帧尺寸不同：left={left.shape}, right={right.shape}"
        )

    left_labeled = _annotate_video_frame(
        left,
        frame,
        index,
        total,
        f"LEFT camera{left_camera}",
        timestamp,
    )
    right_labeled = _annotate_video_frame(
        right,
        frame,
        index,
        total,
        f"RIGHT camera{right_camera}",
        timestamp,
    )

    canvas = np.concatenate([left_labeled, right_labeled], axis=1)
    height, width_each = left.shape[:2]
    for y in range(40, height, 100):
        cv2.line(
            canvas,
            (0, y),
            (2 * width_each - 1, y),
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    cv2.line(
        canvas,
        (width_each, 0),
        (width_each, height - 1),
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return canvas


def _open_mp4_writer(
    path: Path,
    fps: float,
    frame: np.ndarray,
) -> cv2.VideoWriter:
    """创建 MP4 编码器，优先使用兼容性较好的 mp4v。"""
    if fps <= 0:
        raise ValueError("video_fps 必须为正数")

    height, width = frame.shape[:2]
    path.parent.mkdir(parents=True, exist_ok=True)

    attempted: list[str] = []
    for codec in ("mp4v", "avc1"):
        attempted.append(codec)
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*codec),
            float(fps),
            (width, height),
        )
        if writer.isOpened():
            print(
                f"创建视频：{path}，codec={codec}，"
                f"fps={fps:g}，size={width}x{height}"
            )
            return writer
        writer.release()

    raise RuntimeError(
        f"无法创建 MP4：{path}；尝试过编码器 {attempted}。"
        "请确认 OpenCV/FFmpeg 支持 MP4 编码。"
    )


def rectify_episode(
    episode_dir: Path,
    output_dir: Path,
    left_camera: int = 2,
    right_camera: int = 3,
    width: Optional[int] = None,
    height: Optional[int] = None,
    focal_scale: float = 1.4,
    focal_length: Optional[float] = None,
    principal_point_mode: PrincipalPointMode = "center",
    transform_convention: TransformConvention = "cam_to_ref",
    image_extension: str = ".jpg",
    jpeg_quality: int = 95,
    ndisp: int = 250,
    require_poses: bool = False,
    debug_pairs: int = 3,
    make_video: bool = True,
    video_fps: float = 30.0,
    video_max_width: int = 1600,
    stereo_video: bool = False,
) -> int:
    episode_dir = episode_dir.resolve()
    output_dir = output_dir.resolve()
    image_extension = image_extension.lower()
    if image_extension not in {".jpg", ".png"}:
        raise ValueError("image_extension 只能为 .jpg 或 .png")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("jpeg_quality 必须在 1~100")
    if video_fps <= 0:
        raise ValueError("video_fps 必须为正数")
    if video_max_width <= 0:
        raise ValueError("video_max_width 必须为正数")

    left = _load_camera_npz(episode_dir / "calib" / f"camera{left_camera}.npz")
    right = _load_camera_npz(episode_dir / "calib" / f"camera{right_camera}.npz")
    if left.width != right.width or left.height != right.height:
        raise ValueError(
            f"左右标定尺寸不同：left={left.width}x{left.height}, "
            f"right={right.width}x{right.height}"
        )

    output_width = int(width if width is not None else left.width)
    output_height = int(height if height is not None else left.height)
    if output_width <= 0 or output_height <= 0:
        raise ValueError("输出宽高必须为正数")

    rectification = _compute_rectification(left, right, transform_convention)
    K_rect = _make_common_intrinsics(
        left,
        right,
        output_width,
        output_height,
        focal_scale,
        principal_point_mode,
        focal_length,
    )

    print("校正后共同内参 KRect：")
    print(K_rect)
    print(f"baseline：{rectification.baseline_m:.9f} m")
    print("doffs：0 px")

    left_map_x, left_map_y, left_valid = _build_double_sphere_map(
        left,
        K_rect,
        output_width,
        output_height,
        rectification.R_rect_from_left,
    )
    right_map_x, right_map_y, right_valid = _build_double_sphere_map(
        right,
        K_rect,
        output_width,
        output_height,
        rectification.R_rect_from_right,
    )
    common_valid = left_valid & right_valid
    common_valid_ratio = float(common_valid.mean())
    print(f"左右共同有效像素比例：{common_valid_ratio:.2%}")
    if common_valid_ratio < 0.5:
        raise ValueError(
            f"共同有效区域仅 {common_valid_ratio:.1%}；"
            "请增大 --focal-scale 或 --focal-length，缩小输出视场"
        )

    rgb_output = output_dir / "rgb"
    pose_output = output_dir / "poses"
    calib_output = output_dir / "calib"
    debug_output = output_dir / "debug"
    for directory in (rgb_output, pose_output, calib_output, debug_output):
        directory.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(
        str(calib_output / "stereo_valid_mask.png"),
        common_valid.astype(np.uint8) * 255,
    )

    baseline = rectification.baseline_m
    P_left = np.array(
        [
            [K_rect[0, 0], 0.0, K_rect[0, 2], 0.0],
            [0.0, K_rect[1, 1], K_rect[1, 2], 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    P_right = P_left.copy()
    P_right[0, 3] = -K_rect[0, 0] * baseline

    T_ref_left_rect = _rectified_camera_to_reference(
        rectification.left_pose_ref,
        rectification.R_ref_from_rect,
    )
    T_ref_right_rect = _rectified_camera_to_reference(
        rectification.right_pose_ref,
        rectification.R_ref_from_rect,
    )

    _save_rectified_calibration(
        calib_output / f"camera{left_camera}.npz",
        K_rect,
        baseline,
        output_width,
        output_height,
        rectification.R_rect_from_left,
        T_ref_left_rect,
        left.T_stored,
        P_left,
        common_valid_ratio,
    )
    _save_rectified_calibration(
        calib_output / f"camera{right_camera}.npz",
        K_rect,
        baseline,
        output_width,
        output_height,
        rectification.R_rect_from_right,
        T_ref_right_rect,
        right.T_stored,
        P_right,
        common_valid_ratio,
    )
    _write_calib_txt(
        calib_output / "calib.txt",
        K_rect,
        rectification.R_rect_from_left,
        rectification.R_rect_from_right,
        baseline,
        output_width,
        output_height,
        ndisp,
    )

    records = _load_records(episode_dir, left_camera, right_camera)
    output_records: list[dict[str, Any]] = []
    quality_results: list[dict[str, Any]] = []
    missing_pose_count = 0

    reference_video_path = output_dir / f"review_camera{left_camera}.mp4"
    stereo_video_path = output_dir / "review_stereo.mp4"
    reference_video_writer: Optional[cv2.VideoWriter] = None
    stereo_video_writer: Optional[cv2.VideoWriter] = None

    maps = {
        left_camera: (left_map_x, left_map_y, rectification.R_rect_from_left),
        right_camera: (right_map_x, right_map_y, rectification.R_rect_from_right),
    }

    imwrite_params = (
        [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        if image_extension == ".jpg"
        else [cv2.IMWRITE_PNG_COMPRESSION, 3]
    )

    for index, record in enumerate(records):
        frame = str(record["frame"])
        new_record = dict(record)
        new_record["rgb"] = dict(record.get("rgb", {}))
        new_record["T_world_camera"] = dict(record.get("T_world_camera") or {})
        rectified_images: dict[int, np.ndarray] = {}

        for camera, (map_x, map_y, rotation) in maps.items():
            source_relative = record["rgb"][str(camera)]
            source_path = episode_dir / source_relative
            source = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
            if source is None:
                raise IOError(f"读取图像失败：{source_path}")
            expected = left if camera == left_camera else right
            if source.shape[1] != expected.width or source.shape[0] != expected.height:
                raise ValueError(
                    f"{source_path}: 图像尺寸 {source.shape[1]}x{source.shape[0]} "
                    f"与标定 {expected.width}x{expected.height} 不一致"
                )

            rectified_image = cv2.remap(
                source,
                map_x,
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            destination = rgb_output / f"{frame}_camera{camera}{image_extension}"
            if not cv2.imwrite(str(destination), rectified_image, imwrite_params):
                raise IOError(f"写入失败：{destination}")
            new_record["rgb"][str(camera)] = str(destination.relative_to(output_dir))
            rectified_images[camera] = rectified_image

            pose_dict = record.get("T_world_camera") or {}
            pose_relative = pose_dict.get(str(camera))
            if pose_relative is None:
                fallback = episode_dir / "poses" / f"{frame}_T_world_camera{camera}.npy"
                pose_path = fallback if fallback.is_file() else None
            else:
                pose_path = episode_dir / pose_relative

            if pose_path is not None and pose_path.is_file():
                T_world_original = np.load(pose_path)
                T_world_rectified = _rectified_world_pose(T_world_original, rotation)
                pose_destination = pose_output / f"{frame}_T_world_camera{camera}.npy"
                np.save(pose_destination, T_world_rectified)
                new_record["T_world_camera"][str(camera)] = str(
                    pose_destination.relative_to(output_dir)
                )
            else:
                missing_pose_count += 1
                new_record["T_world_camera"].pop(str(camera), None)

        if make_video:
            timestamp_value = record.get("timestamp")
            try:
                timestamp = (
                    float(timestamp_value)
                    if timestamp_value is not None
                    else None
                )
            except (TypeError, ValueError):
                timestamp = None

            reference_frame = _annotate_video_frame(
                rectified_images[left_camera],
                frame,
                index,
                len(records),
                f"camera{left_camera}",
                timestamp,
            )
            reference_frame = _resize_video_frame(
                reference_frame,
                video_max_width,
            )
            if reference_video_writer is None:
                reference_video_writer = _open_mp4_writer(
                    reference_video_path,
                    video_fps,
                    reference_frame,
                )
            reference_video_writer.write(reference_frame)

            if stereo_video:
                stereo_frame = _make_stereo_video_frame(
                    rectified_images[left_camera],
                    rectified_images[right_camera],
                    frame,
                    index,
                    len(records),
                    left_camera,
                    right_camera,
                    timestamp,
                )
                stereo_frame = _resize_video_frame(
                    stereo_frame,
                    video_max_width,
                )
                if stereo_video_writer is None:
                    stereo_video_writer = _open_mp4_writer(
                        stereo_video_path,
                        video_fps,
                        stereo_frame,
                    )
                stereo_video_writer.write(stereo_frame)

        if index < debug_pairs:
            preview_path = debug_output / f"{frame}_epipolar.jpg"
            _draw_epipolar_preview(
                rectified_images[left_camera],
                rectified_images[right_camera],
                preview_path,
            )
            quality = _estimate_epipolar_quality(
                rectified_images[left_camera],
                rectified_images[right_camera],
                common_valid,
            )
            quality["frame"] = frame
            quality_results.append(quality)
            print(f"frame {frame} 极线检查：{quality}")

        output_records.append(new_record)
        if (index + 1) % 100 == 0 or index + 1 == len(records):
            print(f"已校正 {index + 1}/{len(records)} 帧")

    if reference_video_writer is not None:
        reference_video_writer.release()
        print(f"参考相机检查视频已保存：{reference_video_path}")
    if stereo_video_writer is not None:
        stereo_video_writer.release()
        print(f"双目并排检查视频已保存：{stereo_video_path}")

    if require_poses and missing_pose_count > 0:
        raise FileNotFoundError(
            f"共有 {missing_pose_count} 个相机帧缺少 T_world_camera；"
            "HUG 抓取姿态传播需要完整 pose"
        )
    if missing_pose_count > 0:
        print(
            f"警告：共有 {missing_pose_count} 个相机帧缺少 pose。"
            "图像和标定已正常输出，但这些帧不能用于后续抓取姿态传播。"
        )

    with (output_dir / "frames.jsonl").open("w") as file:
        for record in output_records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    metadata = {
        "source_episode": str(episode_dir),
        "left_camera": left_camera,
        "right_camera": right_camera,
        "transform_convention": transform_convention,
        "principal_point_mode": principal_point_mode,
        "focal_scale": focal_scale,
        "focal_length_override": focal_length,
        "K_rectified": K_rect.tolist(),
        "width": output_width,
        "height": output_height,
        "baseline_m": baseline,
        "doffs_px": 0.0,
        "common_valid_ratio": common_valid_ratio,
        "R_rect_from_left_original": rectification.R_rect_from_left.tolist(),
        "R_rect_from_right_original": rectification.R_rect_from_right.tolist(),
        "baseline_rectified_m": rectification.baseline_rectified.tolist(),
        "num_frames": len(output_records),
        "missing_pose_entries": missing_pose_count,
        "epipolar_quality": quality_results,
        "review_video": (
            str(reference_video_path.relative_to(output_dir))
            if make_video
            else None
        ),
        "stereo_review_video": (
            str(stereo_video_path.relative_to(output_dir))
            if make_video and stereo_video
            else None
        ),
        "video_fps": video_fps if make_video else None,
        "video_max_width": video_max_width if make_video else None,
        "coordinate_note": (
            "R_rect_from_original satisfies X_rect = R * X_original. "
            "Output T_world_camera maps rectified camera coordinates to world. "
            "Output T_ref_cam is normalized to camera-to-reference convention."
        ),
    }
    (output_dir / "rectification.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False)
    )

    print(
        f"处理完成：{len(output_records)} 对双目图像 -> {output_dir}\n"
        f"baseline={baseline:.6f} m，公共有效区域={common_valid_ratio:.1%}"
    )
    return len(output_records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode_dir", type=Path, help="原始 episode 目录")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--left-camera", type=int, default=2)
    parser.add_argument("--right-camera", type=int, default=3)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument(
        "--focal-scale",
        type=float,
        default=1.4,
        help="MATLAB 逻辑：mean(P焦距) × focal-scale",
    )
    parser.add_argument(
        "--focal-length",
        type=float,
        default=None,
        help="直接指定共同 fx=fy；设置后忽略 focal-scale 计算结果",
    )
    parser.add_argument(
        "--principal-point-mode",
        choices=("center", "mean"),
        default="center",
    )
    parser.add_argument(
        "--transform-convention",
        choices=("cam_to_ref", "ref_to_cam"),
        default="cam_to_ref",
        help="原始 T_ref_cam 的方向",
    )
    parser.add_argument("--image-extension", choices=(".jpg", ".png"), default=".jpg")
    parser.add_argument("--jpeg-quality", type=int, default=95)
    parser.add_argument("--ndisp", type=int, default=250)
    parser.add_argument("--require-poses", action="store_true")
    parser.add_argument("--debug-pairs", type=int, default=3)
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="不生成参考相机 MP4 检查视频",
    )
    parser.add_argument(
        "--video-fps",
        type=float,
        default=30.0,
        help="检查视频帧率，默认 30",
    )
    parser.add_argument(
        "--video-max-width",
        type=int,
        default=1600,
        help="检查视频最大宽度，保持比例缩放，默认 1600",
    )
    parser.add_argument(
        "--stereo-video",
        action="store_true",
        help="额外生成左右目并排且带水平极线的 review_stereo.mp4",
    )
    args = parser.parse_args()

    rectify_episode(
        episode_dir=args.episode_dir,
        output_dir=args.output_dir,
        left_camera=args.left_camera,
        right_camera=args.right_camera,
        width=args.width,
        height=args.height,
        focal_scale=args.focal_scale,
        focal_length=args.focal_length,
        principal_point_mode=args.principal_point_mode,
        transform_convention=args.transform_convention,
        image_extension=args.image_extension,
        jpeg_quality=args.jpeg_quality,
        ndisp=args.ndisp,
        require_poses=args.require_poses,
        debug_pairs=args.debug_pairs,
        make_video=not args.no_video,
        video_fps=args.video_fps,
        video_max_width=args.video_max_width,
        stereo_video=args.stereo_video,
    )


if __name__ == "__main__":
    main()
