#!/usr/bin/env python3
"""Run HaMeR on stable-grasp candidate frames from an extracted DAS-Ego event.

A manual right-hand bounding box is selected for every candidate frame, so this
first pipeline test does not require Detectron2 or ViTPose detector weights.

Outputs for each frame:
    mano_candidates/<frame>/prediction_raw.npz
    mano_candidates/<frame>/bbox.json
    mano_candidates/<frame>/input_with_bbox.jpg
    mano_candidates/<frame>/overlay.jpg  (when rendering is available)

The saved pred_cam_t_full_approx is only HaMeR's monocular camera estimate.
It is not yet the final metric HUG wrist translation. A later RGB-D alignment
stage must use the calibrated K and depth map.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


def _load_hamer_from_root(load_hamer, checkpoint: Path, hamer_root: Path):
    """Load official HaMeR while its relative ``./_DATA`` paths are valid."""
    original_cwd = Path.cwd()
    try:
        os.chdir(hamer_root)
        return load_hamer(str(checkpoint))
    finally:
        os.chdir(original_cwd)


def load_annotation(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def get_candidate_frames(annotation: dict[str, Any]) -> list[str]:
    roles = annotation.get("roles", {})
    frames = [
        str(frame).zfill(6)
        for frame in roles.get("stable_grasp_candidates", [])
    ]
    if not frames and roles.get("primary_grasp_frame") is not None:
        frames = [str(roles["primary_grasp_frame"]).zfill(6)]
    if not frames:
        raise ValueError(
            "annotation_draft.json 中没有 stable_grasp_candidates "
            "或 primary_grasp_frame"
        )
    return frames


def find_rgb(event_dir: Path, frame: str, camera: int) -> Path:
    for ext in (".jpg", ".jpeg", ".png"):
        path = event_dir / "rgb" / f"{frame}_camera{camera}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(f"找不到 frame={frame} 的 camera{camera} RGB")


def select_bbox(image: np.ndarray, frame: str) -> list[float]:
    display = image.copy()
    cv2.putText(
        display,
        f"frame {frame}: select RIGHT hand, ENTER confirm, C cancel",
        (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    x, y, w, h = cv2.selectROI(
        f"HaMeR right-hand bbox - {frame}",
        display,
        showCrosshair=True,
        fromCenter=False,
    )
    cv2.destroyAllWindows()
    if w <= 0 or h <= 0:
        raise RuntimeError(f"frame {frame}: 未选择有效手部框")
    return [float(x), float(y), float(x + w), float(y + h)]


def load_bbox_map(path: Path | None) -> dict[str, list[float]]:
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    output: dict[str, list[float]] = {}
    for frame, bbox in raw.items():
        values = [float(value) for value in bbox]
        if len(values) != 4:
            raise ValueError(f"{frame}: bbox 应为 [x1,y1,x2,y2]")
        output[str(frame).zfill(6)] = values
    return output


def draw_bbox(image: np.ndarray, bbox: list[float], frame: str) -> np.ndarray:
    output = image.copy()
    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
    cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 3)
    cv2.putText(
        output,
        f"RIGHT hand | frame={frame}",
        (x1, max(32, y1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return output


def to_numpy(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


def make_overlay(
    image_bgr: np.ndarray,
    renderer: Any,
    vertices: np.ndarray,
    cam_t_full: np.ndarray,
    focal_length: float,
) -> np.ndarray:
    render_res = np.array(
        [image_bgr.shape[1], image_bgr.shape[0]],
        dtype=np.float32,
    )
    rgba = renderer.render_rgba_multiple(
        [vertices],
        cam_t=[cam_t_full],
        render_res=render_res,
        is_right=[1],
        mesh_base_color=(0.65098039, 0.74117647, 0.85882353),
        scene_bg_color=(1.0, 1.0, 1.0),
        focal_length=float(focal_length),
    )
    input_rgb = image_bgr.astype(np.float32)[:, :, ::-1] / 255.0
    alpha = rgba[:, :, 3:4]
    overlay_rgb = input_rgb * (1.0 - alpha) + rgba[:, :, :3] * alpha
    return np.clip(overlay_rgb[:, :, ::-1] * 255.0, 0, 255).astype(
        np.uint8
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_dir", type=Path)
    parser.add_argument(
        "--hamer-root",
        type=Path,
        default=Path("/home/wfs/hamer"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/home/wfs/hamer/_DATA/"
            "hamer_ckpts/checkpoints/hamer.ckpt"
        ),
    )
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument(
        "--frames",
        nargs="*",
        default=None,
        help="默认读取 annotation_draft.json 的 stable_grasp_candidates",
    )
    parser.add_argument(
        "--bbox-json",
        type=Path,
        default=None,
        help='可选 JSON：{"001075":[x1,y1,x2,y2], ...}',
    )
    parser.add_argument("--rescale-factor", type=float, default=2.0)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()

    event_dir = args.event_dir.expanduser().resolve()
    hamer_root = args.hamer_root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()

    if not event_dir.exists():
        raise FileNotFoundError(event_dir)
    if not hamer_root.exists():
        raise FileNotFoundError(hamer_root)
    if not checkpoint.exists():
        raise FileNotFoundError(checkpoint)
    if args.rescale_factor <= 0:
        raise ValueError("--rescale-factor 必须为正数")

    sys.path.insert(0, str(hamer_root))

    from hamer.datasets.vitdet_dataset import ViTDetDataset
    from hamer.models import load_hamer
    from hamer.utils import recursive_to
    from hamer.utils.renderer import cam_crop_to_full

    annotation = load_annotation(event_dir / "annotation_draft.json")
    frames = (
        [str(frame).zfill(6) for frame in args.frames]
        if args.frames
        else get_candidate_frames(annotation)
    )
    bbox_map = load_bbox_map(args.bbox_json)

    calib_path = event_dir / "calib" / f"camera{args.camera}.npz"
    if not calib_path.exists():
        raise FileNotFoundError(calib_path)
    with np.load(calib_path) as data:
        K_calibrated = np.asarray(data["K"], dtype=np.float64)
        width_calibrated = int(np.asarray(data["width"]).reshape(-1)[0])
        height_calibrated = int(np.asarray(data["height"]).reshape(-1)[0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Official HaMeR resolves MANO assets through ``./_DATA``. Load the model
    # from the HaMeR repository so direct calls and pipeline execution behave
    # identically regardless of the caller's working directory.
    model, model_cfg = _load_hamer_from_root(load_hamer, checkpoint, hamer_root)
    model = model.to(device).eval()

    renderer = None
    if not args.no_render:
        try:
            os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
            from hamer.utils.renderer import Renderer

            renderer = Renderer(model_cfg, faces=model.mano.faces)
        except Exception as exc:
            print(
                "警告：渲染器初始化失败，只保存数值预测："
                f"{type(exc).__name__}: {exc}"
            )

    output_root = event_dir / "mano_candidates"
    output_root.mkdir(parents=True, exist_ok=True)

    all_bboxes: dict[str, list[float]] = {}
    summary: list[dict[str, Any]] = []

    for frame in frames:
        image_path = find_rgb(event_dir, frame, args.camera)
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise IOError(f"读取失败：{image_path}")

        bbox = bbox_map.get(frame) or select_bbox(image_bgr, frame)
        all_bboxes[frame] = bbox

        frame_dir = output_root / frame
        frame_dir.mkdir(parents=True, exist_ok=True)

        cv2.imwrite(
            str(frame_dir / "input_with_bbox.jpg"),
            draw_bbox(image_bgr, bbox, frame),
        )
        (frame_dir / "bbox.json").write_text(
            json.dumps(
                {
                    "frame": frame,
                    "camera": args.camera,
                    "hand": "right",
                    "bbox_xyxy": bbox,
                    "rescale_factor": args.rescale_factor,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        dataset = ViTDetDataset(
            model_cfg,
            image_bgr,
            np.asarray([bbox], dtype=np.float32),
            np.asarray([1], dtype=np.float32),
            rescale_factor=args.rescale_factor,
        )
        batch = next(
            iter(
                torch.utils.data.DataLoader(
                    dataset,
                    batch_size=1,
                    shuffle=False,
                    num_workers=0,
                )
            )
        )
        batch = recursive_to(batch, device)

        with torch.no_grad():
            prediction = model(batch)

        pred_cam = prediction["pred_cam"].clone()
        multiplier = 2.0 * batch["right"] - 1.0
        pred_cam[:, 1] = multiplier * pred_cam[:, 1]

        image_size = batch["img_size"].float()
        assumed_focal = (
            float(model_cfg.EXTRA.FOCAL_LENGTH)
            / float(model_cfg.MODEL.IMAGE_SIZE)
            * image_size.max()
        )
        pred_cam_t_full = cam_crop_to_full(
            pred_cam,
            batch["box_center"].float(),
            batch["box_size"].float(),
            image_size,
            assumed_focal,
        )

        vertices_root = to_numpy(prediction["pred_vertices"][0])
        joints_root = to_numpy(prediction["pred_keypoints_3d"][0])
        cam_t_full = to_numpy(pred_cam_t_full[0])

        vertices_camera_approx = vertices_root + cam_t_full[None, :]
        joints_camera_approx = joints_root + cam_t_full[None, :]

        mano_params = prediction["pred_mano_params"]
        np.savez_compressed(
            frame_dir / "prediction_raw.npz",
            frame=np.asarray(frame),
            image_path=np.asarray(str(image_path)),
            hand=np.asarray("right"),
            bbox_xyxy=np.asarray(bbox, dtype=np.float32),
            rescale_factor=np.asarray(args.rescale_factor, dtype=np.float32),
            K_calibrated=K_calibrated,
            calibrated_width=np.asarray(width_calibrated),
            calibrated_height=np.asarray(height_calibrated),
            pred_cam=to_numpy(pred_cam[0]),
            pred_cam_t_crop=to_numpy(prediction["pred_cam_t"][0]),
            pred_cam_t_full_approx=cam_t_full,
            hamer_assumed_focal_length_px=np.asarray(
                float(assumed_focal),
                dtype=np.float32,
            ),
            pred_global_orient_rotmat=to_numpy(
                mano_params["global_orient"][0]
            ),
            pred_hand_pose_rotmat=to_numpy(mano_params["hand_pose"][0]),
            pred_betas=to_numpy(mano_params["betas"][0]),
            pred_vertices_root=vertices_root,
            pred_keypoints_3d_root=joints_root,
            pred_vertices_camera_approx=vertices_camera_approx,
            pred_keypoints_3d_camera_approx=joints_camera_approx,
            mano_faces=np.asarray(model.mano.faces),
        )

        overlay_written = False
        if renderer is not None:
            try:
                overlay = make_overlay(
                    image_bgr,
                    renderer,
                    vertices_root,
                    cam_t_full,
                    float(assumed_focal),
                )
                overlay_written = cv2.imwrite(
                    str(frame_dir / "overlay.jpg"),
                    overlay,
                )
            except Exception as exc:
                print(
                    f"{frame}: overlay 生成失败："
                    f"{type(exc).__name__}: {exc}"
                )

        summary.append(
            {
                "frame": frame,
                "bbox_xyxy": bbox,
                "pred_cam_t_full_approx": cam_t_full.tolist(),
                "hamer_assumed_focal_length_px": float(assumed_focal),
                "overlay_written": bool(overlay_written),
            }
        )
        print(
            f"{frame}: HaMeR 完成，"
            f"approx_cam_t={cam_t_full.tolist()}，"
            f"overlay={overlay_written}"
        )

    (output_root / "bboxes.json").write_text(
        json.dumps(all_bboxes, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n结果目录：{output_root}")
    print("比较各候选帧的 overlay.jpg，选择网格贴合最好的一帧。")
    print(
        "pred_cam_t_full_approx 尚未经过真实深度和标定内参的米制对齐。"
    )


if __name__ == "__main__":
    main()
