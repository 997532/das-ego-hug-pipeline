#!/usr/bin/env python3
"""Validate HUG samples and generate human-friendly review images.

Compared with the compact validator, this version keeps the 224x224 training
input unchanged but generates larger review artifacts:

1. <stem>_input224.png
   Clean 224x224 training input with only landmarks/query markers.

2. <stem>_review.png
   Enlarged input image plus a separate information panel. Text never covers
   the hand or object.

3. <stem>_hand_zoom.png
   Automatic close-up around the MANO landmarks for checking palm/finger detail.

4. all_samples_contact_sheet.png
   A compact overview of all review images.

The script also performs the same structural, finite-value, reprojection,
query-point, and point-cloud consistency checks as the original validator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch

try:
    from hug.dataloader.grasp_dataset import GraspDataset
except ModuleNotFoundError:  # source checkout before ``pip install -e .``
    from src.dataloader.grasp_dataset import GraspDataset


MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# BGR colors for OpenCV.
COLOR_STORED_2D = (0, 210, 0)
COLOR_PROJECTED_3D = (0, 0, 255)
COLOR_QUERY = (255, 255, 0)
COLOR_PANEL_BG = (246, 246, 246)
COLOR_PANEL_TEXT = (35, 35, 35)
COLOR_PANEL_MUTED = (95, 95, 95)


def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def denormalize_rgb(rgb_tensor: torch.Tensor) -> np.ndarray:
    rgb = to_numpy(rgb_tensor).astype(np.float32)
    if rgb.shape != (3, 224, 224):
        raise ValueError(f"expected rgb (3,224,224), got {rgb.shape}")
    rgb = np.transpose(rgb, (1, 2, 0))
    rgb = rgb * STD + MEAN
    rgb = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return rgb


def project_xyz(
    points_xyz: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    points_xyz = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    valid = np.isfinite(points_xyz).all(axis=1) & (points_xyz[:, 2] > 1e-8)
    uv = np.full((len(points_xyz), 2), np.nan, dtype=np.float64)

    if np.any(valid):
        projected = (K @ points_xyz[valid].T).T
        uv[valid] = projected[:, :2] / projected[:, 2:3]

    return uv, valid


def resize_interpolation(mode: str) -> int:
    if mode == "nearest":
        return cv2.INTER_NEAREST
    if mode == "cubic":
        return cv2.INTER_CUBIC
    if mode == "linear":
        return cv2.INTER_LINEAR
    raise ValueError(f"unsupported resize mode: {mode}")


def scale_points(points: np.ndarray, sx: float, sy: float) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    points[:, 0] *= sx
    points[:, 1] *= sy
    return points


def transform_points_to_crop(
    points: np.ndarray,
    x0: int,
    y0: int,
    scale: float,
) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2).copy()
    points[:, 0] = (points[:, 0] - x0) * scale
    points[:, 1] = (points[:, 1] - y0) * scale
    return points


def draw_landmark_overlay(
    image_bgr: np.ndarray,
    stored_2d: np.ndarray,
    projected_3d: np.ndarray,
    query_uv: np.ndarray,
    radius_outer: int = 7,
    radius_inner: int = 3,
    query_size: int = 30,
    thickness: int = 2,
) -> np.ndarray:
    """Draw landmarks without any text covering the image."""
    output = image_bgr.copy()
    h, w = output.shape[:2]

    # Stored 2D: larger green ring.
    for u, v in np.asarray(stored_2d).reshape(-1, 2):
        if not np.isfinite([u, v]).all():
            continue
        x, y = int(round(float(u))), int(round(float(v)))
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(
                output,
                (x, y),
                radius_outer,
                COLOR_STORED_2D,
                thickness,
                cv2.LINE_AA,
            )

    # Reprojected 3D: smaller red center.
    for u, v in np.asarray(projected_3d).reshape(-1, 2):
        if not np.isfinite([u, v]).all():
            continue
        x, y = int(round(float(u))), int(round(float(v)))
        if 0 <= x < w and 0 <= y < h:
            cv2.circle(
                output,
                (x, y),
                radius_inner,
                COLOR_PROJECTED_3D,
                -1,
                cv2.LINE_AA,
            )

    qx, qy = np.round(np.asarray(query_uv).reshape(2)).astype(int)
    if 0 <= qx < w and 0 <= qy < h:
        cv2.drawMarker(
            output,
            (int(qx), int(qy)),
            COLOR_QUERY,
            cv2.MARKER_CROSS,
            query_size,
            thickness,
            cv2.LINE_AA,
        )

    return output


def fit_square_crop(
    points: np.ndarray,
    image_width: int,
    image_height: int,
    margin_ratio: float,
    min_side: int,
) -> tuple[int, int, int, int]:
    """Return a square crop around finite points, clamped to the image."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    finite = np.isfinite(points).all(axis=1)
    points = points[finite]

    if len(points) == 0:
        return 0, 0, image_width, image_height

    min_xy = points.min(axis=0)
    max_xy = points.max(axis=0)
    width = max(float(max_xy[0] - min_xy[0]), 1.0)
    height = max(float(max_xy[1] - min_xy[1]), 1.0)

    side = max(width, height)
    side = max(side * (1.0 + 2.0 * margin_ratio), float(min_side))
    side = min(side, float(min(image_width, image_height)))

    cx = float((min_xy[0] + max_xy[0]) / 2.0)
    cy = float((min_xy[1] + max_xy[1]) / 2.0)

    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x1 = int(round(x0 + side))
    y1 = int(round(y0 + side))

    if x0 < 0:
        x1 -= x0
        x0 = 0
    if y0 < 0:
        y1 -= y0
        y0 = 0
    if x1 > image_width:
        shift = x1 - image_width
        x0 -= shift
        x1 = image_width
    if y1 > image_height:
        shift = y1 - image_height
        y0 -= shift
        y1 = image_height

    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(image_width, x1)
    y1 = min(image_height, y1)

    return x0, y0, x1, y1


def draw_panel_line(
    panel: np.ndarray,
    text: str,
    y: int,
    *,
    scale: float = 0.68,
    thickness: int = 1,
    color=COLOR_PANEL_TEXT,
) -> int:
    cv2.putText(
        panel,
        text,
        (28, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
    return y + int(round(34 * scale / 0.68))


def draw_legend_item(
    panel: np.ndarray,
    y: int,
    color,
    label: str,
    *,
    marker: str,
) -> int:
    x = 34
    if marker == "ring":
        cv2.circle(panel, (x, y - 5), 9, color, 2, cv2.LINE_AA)
    elif marker == "dot":
        cv2.circle(panel, (x, y - 5), 5, color, -1, cv2.LINE_AA)
    elif marker == "cross":
        cv2.drawMarker(
            panel,
            (x, y - 5),
            color,
            cv2.MARKER_CROSS,
            20,
            2,
            cv2.LINE_AA,
        )
    else:
        raise ValueError(marker)

    cv2.putText(
        panel,
        label,
        (58, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        COLOR_PANEL_TEXT,
        1,
        cv2.LINE_AA,
    )
    return y + 34


def build_information_panel(
    panel_height: int,
    panel_width: int,
    *,
    stem: str,
    median_error: float,
    p90_error: float,
    max_error: float,
    query_uvd: np.ndarray,
    query_xyz: np.ndarray,
    query_in_image: bool,
    nearest_pcl_distance: float,
    points_within_5cm: int,
    points_within_10cm: int,
    hand_crop_box: tuple[int, int, int, int],
) -> np.ndarray:
    panel = np.full(
        (panel_height, panel_width, 3),
        COLOR_PANEL_BG,
        dtype=np.uint8,
    )

    y = 52
    y = draw_panel_line(
        panel,
        stem,
        y,
        scale=0.92,
        thickness=2,
        color=(15, 15, 15),
    )
    y += 14

    cv2.line(panel, (28, y), (panel_width - 28, y), (190, 190, 190), 1)
    y += 38

    y = draw_panel_line(panel, "Legend", y, scale=0.72, thickness=2)
    y = draw_legend_item(
        panel,
        y + 10,
        COLOR_STORED_2D,
        "Stored landmarks_2d",
        marker="ring",
    )
    y = draw_legend_item(
        panel,
        y,
        COLOR_PROJECTED_3D,
        "Projection of landmarks_3d",
        marker="dot",
    )
    y = draw_legend_item(
        panel,
        y,
        COLOR_QUERY,
        "Condition point",
        marker="cross",
    )
    y += 22

    cv2.line(panel, (28, y), (panel_width - 28, y), (210, 210, 210), 1)
    y += 38

    y = draw_panel_line(panel, "Geometry checks", y, scale=0.72, thickness=2)
    y += 10
    y = draw_panel_line(
        panel,
        f"Median reprojection: {median_error:.4f} px",
        y,
    )
    y = draw_panel_line(
        panel,
        f"P90 reprojection:    {p90_error:.4f} px",
        y,
    )
    y = draw_panel_line(
        panel,
        f"Max reprojection:    {max_error:.4f} px",
        y,
    )
    y += 16

    y = draw_panel_line(
        panel,
        f"Query UV:    ({query_uvd[0]:.2f}, {query_uvd[1]:.2f}) px",
        y,
    )
    y = draw_panel_line(
        panel,
        f"Query depth: {query_uvd[2]:.4f} m",
        y,
    )
    y = draw_panel_line(
        panel,
        (
            "Query XYZ:   "
            f"({query_xyz[0]:.4f}, {query_xyz[1]:.4f}, "
            f"{query_xyz[2]:.4f}) m"
        ),
        y,
        scale=0.58,
    )
    y = draw_panel_line(
        panel,
        f"Inside 224x224: {query_in_image}",
        y,
    )
    y += 16

    y = draw_panel_line(
        panel,
        f"Nearest PCL point: {nearest_pcl_distance * 1000.0:.2f} mm",
        y,
    )
    y = draw_panel_line(
        panel,
        f"PCL points <= 5 cm:  {points_within_5cm}",
        y,
    )
    y = draw_panel_line(
        panel,
        f"PCL points <= 10 cm: {points_within_10cm}",
        y,
    )
    y += 16

    x0, y0, x1, y1 = hand_crop_box
    y = draw_panel_line(
        panel,
        f"Hand zoom crop: [{x0},{y0}] - [{x1},{y1}]",
        y,
        scale=0.58,
        color=COLOR_PANEL_MUTED,
    )

    return panel


def make_contact_sheet(
    images: Iterable[np.ndarray],
    columns: int = 2,
    max_cell_width: int = 900,
) -> np.ndarray:
    images = list(images)
    if not images:
        raise ValueError("no images for contact sheet")

    prepared = []
    for image in images:
        h, w = image.shape[:2]
        if w > max_cell_width:
            scale = max_cell_width / float(w)
            image = cv2.resize(
                image,
                (max_cell_width, int(round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        prepared.append(image)

    cell_width = max(image.shape[1] for image in prepared)
    cell_height = max(image.shape[0] for image in prepared)
    rows = int(np.ceil(len(prepared) / columns))

    sheet = np.full(
        (rows * cell_height, columns * cell_width, 3),
        235,
        dtype=np.uint8,
    )

    for idx, image in enumerate(prepared):
        row = idx // columns
        col = idx % columns
        y = row * cell_height
        x = col * cell_width
        sheet[y : y + image.shape[0], x : x + image.shape[1]] = image

    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_path", type=Path)
    parser.add_argument("--samples-filename", default="samples.txt")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--scale",
        type=int,
        default=4,
        help="Review-image enlargement factor for the 224x224 input.",
    )
    parser.add_argument(
        "--resize-mode",
        choices=("nearest", "cubic", "linear"),
        default="nearest",
        help="Interpolation used only for review images; training data is unchanged.",
    )
    parser.add_argument(
        "--panel-width",
        type=int,
        default=620,
        help="Width of the right-side information panel.",
    )
    parser.add_argument(
        "--hand-zoom-size",
        type=int,
        default=720,
        help="Output size of the square hand close-up.",
    )
    parser.add_argument(
        "--hand-margin-ratio",
        type=float,
        default=0.30,
        help="Relative margin around the landmark bounding box.",
    )
    parser.add_argument(
        "--min-hand-crop-side",
        type=int,
        default=64,
        help="Minimum hand crop side in the original 224x224 image.",
    )
    args = parser.parse_args()

    if args.scale < 1:
        raise ValueError("--scale must be >= 1")
    if args.hand_zoom_size < 224:
        raise ValueError("--hand-zoom-size must be >= 224")

    dataset_path = args.dataset_path.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else dataset_path / "dataset_validation_pretty"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = GraspDataset(
        dataset_path=str(dataset_path),
        samples_filename=args.samples_filename,
        image_size=224,
        use_rgb=True,
        use_depth=True,
        n_points_input=4096,
        pcl_crop_radius=0.3,
    )

    if len(dataset) == 0:
        raise RuntimeError("dataset is empty")

    expected_shapes = {
        "point_uv": (3,),
        "camera_K": (3, 3),
        "mano_params": (99,),
        "mano_shape": (10,),
        "landmarks_3d": (21, 3),
        "landmarks_2d": (21, 2),
        "rgb": (3, 224, 224),
        "pcl_xyz": (4096, 3),
        "pcl_rgb": (4096, 3),
    }

    report = {
        "dataset_path": str(dataset_path),
        "sample_count": len(dataset),
        "review_scale": args.scale,
        "resize_mode": args.resize_mode,
        "samples": [],
    }

    interpolation = resize_interpolation(args.resize_mode)
    review_images = []

    for index in range(len(dataset)):
        sample = dataset[index]
        stem = str(sample["stem"])
        sample_report = {
            "index": index,
            "stem": stem,
            "checks": {},
        }

        for key, expected_shape in expected_shapes.items():
            if key not in sample:
                raise KeyError(f"{stem}: missing key {key}")

            arr = to_numpy(sample[key])
            shape_ok = tuple(arr.shape) == expected_shape
            finite = bool(np.isfinite(arr).all())

            sample_report["checks"][key] = {
                "shape": list(arr.shape),
                "expected_shape": list(expected_shape),
                "shape_ok": shape_ok,
                "finite": finite,
            }

            if not shape_ok:
                raise ValueError(
                    f"{stem}: {key} shape {arr.shape}, expected {expected_shape}"
                )
            if not finite:
                raise ValueError(f"{stem}: {key} contains NaN/Inf")

        K = to_numpy(sample["camera_K"]).astype(np.float64)
        landmarks_3d = to_numpy(sample["landmarks_3d"]).astype(np.float64)
        landmarks_2d = to_numpy(sample["landmarks_2d"]).astype(np.float64)
        query_uvd = to_numpy(sample["point_uv"]).astype(np.float64).reshape(3)
        query_uv = query_uvd[:2]
        query_depth_m = float(query_uvd[2])

        if query_depth_m <= 0:
            raise ValueError(f"{stem}: query depth must be positive")

        query_xyz = query_depth_m * (
            np.linalg.inv(K)
            @ np.array([query_uv[0], query_uv[1], 1.0], dtype=np.float64)
        )

        projected_landmarks, valid_landmarks = project_xyz(landmarks_3d, K)
        if not np.all(valid_landmarks):
            raise ValueError(f"{stem}: some landmarks_3d have non-positive z")

        reprojection_error = np.linalg.norm(
            projected_landmarks - landmarks_2d,
            axis=1,
        )
        median_error = float(np.median(reprojection_error))
        p90_error = float(np.percentile(reprojection_error, 90))
        max_error = float(np.max(reprojection_error))

        query_in_image = bool(
            0 <= query_uv[0] < 224 and 0 <= query_uv[1] < 224
        )

        pcl_xyz = to_numpy(sample["pcl_xyz"]).astype(np.float64)
        pcl_distance = np.linalg.norm(pcl_xyz - query_xyz[None], axis=1)
        nearest_pcl_distance = float(np.min(pcl_distance))
        points_within_5cm = int(np.count_nonzero(pcl_distance <= 0.05))
        points_within_10cm = int(np.count_nonzero(pcl_distance <= 0.10))

        rgb = denormalize_rgb(sample["rgb"])
        image_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        # 1) Clean 224x224 overlay.
        input224 = draw_landmark_overlay(
            image_bgr,
            landmarks_2d,
            projected_landmarks,
            query_uv,
            radius_outer=4,
            radius_inner=2,
            query_size=18,
            thickness=1,
        )
        input224_path = output_dir / f"{stem}_input224.png"
        if not cv2.imwrite(str(input224_path), input224):
            raise RuntimeError(f"failed to write {input224_path}")

        # 2) Enlarged review image.
        review_size = 224 * args.scale
        enlarged = cv2.resize(
            image_bgr,
            (review_size, review_size),
            interpolation=interpolation,
        )
        enlarged_landmarks_2d = scale_points(
            landmarks_2d,
            args.scale,
            args.scale,
        )
        enlarged_projected = scale_points(
            projected_landmarks,
            args.scale,
            args.scale,
        )
        enlarged_query = scale_points(
            query_uv[None],
            args.scale,
            args.scale,
        )[0]

        enlarged_overlay = draw_landmark_overlay(
            enlarged,
            enlarged_landmarks_2d,
            enlarged_projected,
            enlarged_query,
            radius_outer=max(7, 2 * args.scale),
            radius_inner=max(3, args.scale),
            query_size=max(28, 8 * args.scale),
            thickness=max(2, args.scale // 2),
        )

        # 3) Automatic hand close-up.
        hand_crop_box = fit_square_crop(
            np.vstack([landmarks_2d, projected_landmarks]),
            image_width=224,
            image_height=224,
            margin_ratio=args.hand_margin_ratio,
            min_side=args.min_hand_crop_side,
        )
        x0, y0, x1, y1 = hand_crop_box
        hand_crop = image_bgr[y0:y1, x0:x1]

        if hand_crop.size == 0:
            raise RuntimeError(f"{stem}: empty hand crop {hand_crop_box}")

        hand_zoom = cv2.resize(
            hand_crop,
            (args.hand_zoom_size, args.hand_zoom_size),
            interpolation=interpolation,
        )
        hand_scale = args.hand_zoom_size / float(x1 - x0)

        hand_stored = transform_points_to_crop(
            landmarks_2d,
            x0,
            y0,
            hand_scale,
        )
        hand_projected = transform_points_to_crop(
            projected_landmarks,
            x0,
            y0,
            hand_scale,
        )
        hand_query = transform_points_to_crop(
            query_uv[None],
            x0,
            y0,
            hand_scale,
        )[0]

        hand_zoom_overlay = draw_landmark_overlay(
            hand_zoom,
            hand_stored,
            hand_projected,
            hand_query,
            radius_outer=9,
            radius_inner=4,
            query_size=34,
            thickness=2,
        )

        hand_zoom_path = output_dir / f"{stem}_hand_zoom.png"
        if not cv2.imwrite(str(hand_zoom_path), hand_zoom_overlay):
            raise RuntimeError(f"failed to write {hand_zoom_path}")

        # 4) Right-side information panel.
        panel = build_information_panel(
            panel_height=review_size,
            panel_width=args.panel_width,
            stem=stem,
            median_error=median_error,
            p90_error=p90_error,
            max_error=max_error,
            query_uvd=query_uvd,
            query_xyz=query_xyz,
            query_in_image=query_in_image,
            nearest_pcl_distance=nearest_pcl_distance,
            points_within_5cm=points_within_5cm,
            points_within_10cm=points_within_10cm,
            hand_crop_box=hand_crop_box,
        )

        review_canvas = np.concatenate([enlarged_overlay, panel], axis=1)
        review_path = output_dir / f"{stem}_review.png"
        if not cv2.imwrite(str(review_path), review_canvas):
            raise RuntimeError(f"failed to write {review_path}")
        review_images.append(review_canvas)

        sample_report.update(
            {
                "landmark_reprojection_error_px": {
                    "median": median_error,
                    "p90": p90_error,
                    "max": max_error,
                },
                "query_uvd": query_uvd.tolist(),
                "query_xyz_m": query_xyz.tolist(),
                "query_uv_px": query_uv.tolist(),
                "query_in_image": query_in_image,
                "point_cloud_query_support": {
                    "nearest_distance_m": nearest_pcl_distance,
                    "points_within_5cm": points_within_5cm,
                    "points_within_10cm": points_within_10cm,
                },
                "hand_crop_box_224": list(hand_crop_box),
                "previews": {
                    "input224": str(input224_path),
                    "review": str(review_path),
                    "hand_zoom": str(hand_zoom_path),
                },
            }
        )
        report["samples"].append(sample_report)

        print(
            f"{stem}: median={median_error:.3f}px, "
            f"p90={p90_error:.3f}px, "
            f"query_uvd={query_uvd.tolist()}, "
            f"query_in_image={query_in_image}, "
            f"nearest_pcl={nearest_pcl_distance:.4f}m, "
            f"hand_crop={hand_crop_box}"
        )

    contact_sheet = make_contact_sheet(review_images, columns=2)
    contact_sheet_path = output_dir / "all_samples_contact_sheet.png"
    if not cv2.imwrite(str(contact_sheet_path), contact_sheet):
        raise RuntimeError(f"failed to write {contact_sheet_path}")

    report["contact_sheet"] = str(contact_sheet_path)
    report_path = output_dir / "dataset_validation_pretty_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nvalidated {len(dataset)} samples")
    print(f"report: {report_path}")
    print(f"previews: {output_dir}")
    print(f"contact sheet: {contact_sheet_path}")


if __name__ == "__main__":
    main()