#!/usr/bin/env python3
"""Extract a small RGB-D-Pose grasp event from a processed DAS-Ego episode.

Example
-------
python tools/extract_event_frames.py \
  "artifacts/recordings/$EPISODE/processed" \
  --output-dir "artifacts/events/event_000_object/workspace" \
  --frames 000990 001010 001020 001030 001050 001065 001075 001080 001085 001090 001095 001120 \
  --depth-frames 000990 001010 001020 001030 001085 \
  --primary-grasp-frame 001085
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Iterable


def _find_rgb(rgb_dir: Path, frame: str, camera: int) -> Path:
    candidates = [
        rgb_dir / f"{frame}_camera{camera}.jpg",
        rgb_dir / f"{frame}_camera{camera}.jpeg",
        rgb_dir / f"{frame}_camera{camera}.png",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"找不到 frame={frame} 的 RGB，检查过："
        + ", ".join(str(p) for p in candidates)
    )


def _copy_required(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _load_frame_records(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}

    records: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path} 第 {line_number} 行不是合法 JSON"
                ) from exc

            frame = str(record.get("frame", "")).zfill(6)
            if frame:
                records[frame] = record
    return records


def _write_subset_jsonl(
    records: dict[str, dict],
    frames: Iterable[str],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for frame in frames:
            record = records.get(frame)
            if record is None:
                record = {"frame": frame}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _normalize_frame(value: str | int | None) -> str | None:
    if value is None:
        return None
    return str(value).zfill(6)


def _normalize_frame_list(values: Iterable[str | int]) -> list[str]:
    return [str(value).zfill(6) for value in values]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "episode_dir",
        type=Path,
        help="已完成校正和深度恢复的 recording processed 目录",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--camera", type=int, default=2)
    parser.add_argument(
        "--frames",
        nargs="+",
        required=True,
        help="需要提取的六位帧号",
    )
    parser.add_argument(
        "--depth-frames",
        nargs="+",
        default=None,
        help=(
            "需要复制深度的帧；默认复制全部 --frames。其他帧仍复制 RGB 和 Pose"
        ),
    )
    parser.add_argument(
        "--event-id",
        default=None,
        help="事件 ID；默认使用输出目录名称",
    )
    parser.add_argument(
        "--object-name",
        required=True,
        help="目标物体名称，例如 mouse、notebook、box",
    )
    parser.add_argument(
        "--hand",
        choices=("left", "right"),
        required=True,
        help="执行抓取的手",
    )
    parser.add_argument(
        "--no-hand-frames",
        nargs="+",
        required=True,
        help="作为模型输入的无手帧",
    )
    parser.add_argument("--approach-frame", default=None)
    parser.add_argument("--contact-frame", default=None)
    parser.add_argument(
        "--stable-grasp-candidates",
        nargs="+",
        required=True,
        help="稳定抓取候选帧",
    )
    parser.add_argument(
        "--primary-grasp-frame",
        required=True,
        help="主要 MANO/HUG 抓取标签帧",
    )
    parser.add_argument("--object-motion-start", default=None)
    parser.add_argument("--post-grasp-check-frame", default=None)
    parser.add_argument(
        "--notes",
        default="",
        help="写入 annotation_draft.json 的事件备注",
    )
    args = parser.parse_args()

    episode_dir = args.episode_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    camera = args.camera
    frames = _normalize_frame_list(args.frames)
    depth_frames = _normalize_frame_list(args.depth_frames or args.frames)
    no_hand_frames = _normalize_frame_list(args.no_hand_frames)
    stable_grasp_candidates = _normalize_frame_list(
        args.stable_grasp_candidates
    )
    primary_grasp_frame = _normalize_frame(args.primary_grasp_frame)
    approach_frame = _normalize_frame(args.approach_frame)
    contact_frame = _normalize_frame(args.contact_frame)
    object_motion_start = _normalize_frame(args.object_motion_start)
    post_grasp_check_frame = _normalize_frame(args.post_grasp_check_frame)

    if len(set(frames)) != len(frames):
        raise ValueError("帧号列表中存在重复项")
    if len(set(depth_frames)) != len(depth_frames):
        raise ValueError("深度帧号列表中存在重复项")
    depth_outside_frames = sorted(set(depth_frames) - set(frames))
    if depth_outside_frames:
        raise ValueError(
            f"以下 --depth-frames 未包含在 --frames 中: {depth_outside_frames}"
        )
    required_depth_frames = set(no_hand_frames)
    if primary_grasp_frame is not None:
        required_depth_frames.add(primary_grasp_frame)
    missing_required_depth = sorted(required_depth_frames - set(depth_frames))
    if missing_required_depth:
        raise ValueError(
            "--depth-frames 必须覆盖全部 --no-hand-frames 和 "
            f"--primary-grasp-frame；缺少: {missing_required_depth}"
        )

    role_frames = (
        no_hand_frames
        + stable_grasp_candidates
        + [
            frame
            for frame in (
                primary_grasp_frame,
                approach_frame,
                contact_frame,
                object_motion_start,
                post_grasp_check_frame,
            )
            if frame is not None
        ]
    )
    missing_role_frames = sorted(set(role_frames) - set(frames))
    if missing_role_frames:
        raise ValueError(
            "以下事件角色帧未包含在 --frames 中: "
            f"{missing_role_frames}"
        )
    if primary_grasp_frame not in stable_grasp_candidates:
        raise ValueError(
            "--primary-grasp-frame 必须同时包含在 "
            "--stable-grasp-candidates 中"
        )

    rgb_dir = episode_dir / "rgb"
    depth_dir = episode_dir / "depth"
    pose_dir = episode_dir / "poses"
    calib_path = episode_dir / "calib" / f"camera{camera}.npz"
    frames_jsonl = episode_dir / "frames.jsonl"

    output_dir.mkdir(parents=True, exist_ok=True)

    copied: list[dict[str, str]] = []
    depth_frame_set = set(depth_frames)
    for frame in frames:
        rgb_src = _find_rgb(rgb_dir, frame, camera)
        pose_src = pose_dir / f"{frame}_T_world_camera{camera}.npy"

        rgb_dst = output_dir / "rgb" / rgb_src.name
        pose_dst = output_dir / "poses" / pose_src.name

        _copy_required(rgb_src, rgb_dst)
        _copy_required(pose_src, pose_dst)

        copied_frame = {
            "frame": frame,
            "rgb": str(rgb_dst.relative_to(output_dir)),
            "pose": str(pose_dst.relative_to(output_dir)),
        }
        if frame in depth_frame_set:
            depth_src = depth_dir / f"{frame}_camera{camera}.png"
            depth_dst = output_dir / "depth" / depth_src.name
            _copy_required(depth_src, depth_dst)
            copied_frame["depth"] = str(depth_dst.relative_to(output_dir))
        copied.append(copied_frame)

    _copy_required(
        calib_path,
        output_dir / "calib" / f"camera{camera}.npz",
    )

    records = _load_frame_records(frames_jsonl)
    _write_subset_jsonl(
        records,
        frames,
        output_dir / "frames.jsonl",
    )

    roles = {
        "no_hand_frames": no_hand_frames,
        "approach_frame": approach_frame,
        "contact_frame": contact_frame,
        "stable_grasp_candidates": stable_grasp_candidates,
        "primary_grasp_frame": primary_grasp_frame,
        "object_motion_start": object_motion_start,
        "post_grasp_check_frame": post_grasp_check_frame,
    }

    annotation = {
        "event_id": args.event_id or output_dir.name,
        "camera": camera,
        "object_name": args.object_name,
        "hand": args.hand,
        "source_episode": str(episode_dir),
        "frames": copied,
        "roles": roles,
        "condition_point": None,
        "notes": args.notes,
    }
    (output_dir / "annotation_draft.json").write_text(
        json.dumps(annotation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"已提取 {len(frames)} 帧到：{output_dir}")
    print(f"其中包含深度：{len(depth_frames)} 帧")
    print(f"标注草稿：{output_dir / 'annotation_draft.json'}")
    print(f"主抓取帧：{roles['primary_grasp_frame']}")


if __name__ == "__main__":
    main()
