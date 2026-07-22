"""Typed loading and validation for event pipeline YAML files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

try:
    from tools._common import normalize_frame_id, normalize_frame_ids
except ModuleNotFoundError:  # direct execution from tools/
    from _common import normalize_frame_id, normalize_frame_ids


@dataclass(frozen=True)
class EventFrames:
    all: list[str]
    depth: list[str]
    no_hand: list[str]
    stable_grasp_candidates: list[str]
    primary_grasp: str
    approach: str | None = None
    contact: str | None = None
    object_motion_start: str | None = None
    post_grasp_check: str | None = None


@dataclass(frozen=True)
class EventConfig:
    source_path: Path
    repo_root: Path
    event_id: str
    object_name: str
    hand: str
    camera: int
    episode_dir: Path
    event_dir: Path
    dataset_dir: Path
    pose_txt: Path | None
    hamer_root: Path
    hamer_checkpoint: Path | None
    sam3_model_dir: Path
    frames: EventFrames
    mask_method: str
    mask_prompt: str | None
    mask_output_dir: Path
    mask_score_threshold: float | None
    mask_binary_threshold: float | None
    mask_keep_largest_component: bool
    pose_validation_source: str | None
    pose_validation_targets: list[str]
    static_point_uv: tuple[float, float] | None
    condition_reference_frame: str
    max_adjust_rotation_deg: float
    crop_size: int
    notes: str


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} 必须是 YAML mapping")
    return value


def _required(mapping: dict[str, Any], key: str, field: str) -> Any:
    value = mapping.get(key)
    if value is None or value == "":
        raise ValueError(f"缺少必填配置: {field}.{key}")
    return value


def _resolve_path(value: str | Path, repo_root: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def _optional_frame(value: Any) -> str | None:
    return None if value in (None, "") else normalize_frame_id(value)


def _optional_probability(value: Any, field: str) -> float | None:
    if value is None:
        return None
    parsed = float(value)
    if not 0.0 <= parsed <= 1.0:
        raise ValueError(f"{field} 必须位于 [0, 1]")
    return parsed


def load_event_config(path: Path, *, repo_root: Path | None = None) -> EventConfig:
    """Load and validate an event pipeline configuration."""
    source_path = path.expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"事件配置不存在: {source_path}")
    raw = yaml.safe_load(source_path.read_text(encoding="utf-8"))
    root = _mapping(raw, "root")

    if int(root.get("version", 1)) != 1:
        raise ValueError(f"不支持的配置版本: {root.get('version')}")

    resolved_repo = (repo_root or Path.cwd()).expanduser().resolve()
    event = _mapping(root.get("event"), "event")
    paths = _mapping(root.get("paths"), "paths")
    frame_raw = _mapping(root.get("frames"), "frames")
    mask = _mapping(root.get("mask", {}), "mask")
    pose_validation = _mapping(root.get("pose_validation", {}), "pose_validation")
    alignment = _mapping(root.get("alignment", {}), "alignment")
    condition = _mapping(root.get("condition", {}), "condition")
    packaging = _mapping(root.get("packaging", {}), "packaging")

    event_id = str(_required(event, "id", "event"))
    object_name = str(_required(event, "object_name", "event"))
    hand = str(_required(event, "hand", "event")).lower()
    if hand not in {"left", "right"}:
        raise ValueError("event.hand 只能是 left 或 right")
    if hand != "right":
        raise NotImplementedError(
            "当前 HUG/MANO/HaMeR 数据链仅支持右手；左手转换尚未实现"
        )
    camera = int(event.get("camera", 2))

    all_frames = normalize_frame_ids(_required(frame_raw, "all", "frames"))
    depth_frames = normalize_frame_ids(frame_raw.get("depth", all_frames))
    no_hand = normalize_frame_ids(_required(frame_raw, "no_hand", "frames"))
    candidates = normalize_frame_ids(
        _required(frame_raw, "stable_grasp_candidates", "frames")
    )
    primary = normalize_frame_id(
        _required(frame_raw, "primary_grasp", "frames")
    )
    if not all_frames:
        raise ValueError("frames.all 不能为空")
    if not depth_frames:
        raise ValueError("frames.depth 不能为空")
    if not no_hand:
        raise ValueError("frames.no_hand 不能为空")
    if not candidates:
        raise ValueError("frames.stable_grasp_candidates 不能为空")
    frames = EventFrames(
        all=all_frames,
        depth=depth_frames,
        no_hand=no_hand,
        stable_grasp_candidates=candidates,
        primary_grasp=primary,
        approach=_optional_frame(frame_raw.get("approach")),
        contact=_optional_frame(frame_raw.get("contact")),
        object_motion_start=_optional_frame(frame_raw.get("object_motion_start")),
        post_grasp_check=_optional_frame(frame_raw.get("post_grasp_check")),
    )

    role_frames = set(no_hand + candidates + [primary])
    role_frames.update(
        value
        for value in (
            frames.approach,
            frames.contact,
            frames.object_motion_start,
            frames.post_grasp_check,
        )
        if value is not None
    )
    missing = sorted(role_frames - set(all_frames))
    if missing:
        raise ValueError(f"以下角色帧未包含在 frames.all 中: {missing}")
    if primary not in candidates:
        raise ValueError("frames.primary_grasp 必须属于 stable_grasp_candidates")
    depth_outside_all = sorted(set(depth_frames) - set(all_frames))
    if depth_outside_all:
        raise ValueError(
            f"frames.depth 中存在未包含在 frames.all 的帧: {depth_outside_all}"
        )

    episode_dir = _resolve_path(
        _required(paths, "episode_dir", "paths"), resolved_repo
    )
    event_dir = _resolve_path(
        paths.get(
            "event_dir", f"artifacts/events/{event_id}/workspace"
        ),
        resolved_repo,
    )
    dataset_dir = _resolve_path(
        paths.get("dataset_dir", f"artifacts/events/{event_id}/dataset"),
        resolved_repo,
    )
    pose_txt_raw = paths.get("pose_txt")
    pose_txt = (
        _resolve_path(pose_txt_raw, resolved_repo) if pose_txt_raw else None
    )
    hamer_root = _resolve_path(paths.get("hamer_root", "~/hamer"), resolved_repo)
    hamer_checkpoint_raw = paths.get("hamer_checkpoint")
    hamer_checkpoint = (
        _resolve_path(hamer_checkpoint_raw, resolved_repo)
        if hamer_checkpoint_raw
        else None
    )
    sam3_model_dir = _resolve_path(
        paths.get("sam3_model_dir", "local_models/sam3"), resolved_repo
    )

    method = str(mask.get("method", "manual"))
    if method not in {"manual", "sam3_image", "sam3_video"}:
        raise ValueError("mask.method 必须是 manual、sam3_image 或 sam3_video")
    prompt = mask.get("text_prompt")
    if method.startswith("sam3") and not prompt:
        raise ValueError(f"mask.method={method} 时必须提供 mask.text_prompt")
    default_mask_folder = {
        "manual": "object_masks_manual_candidate",
        "sam3_image": "object_masks_sam3_candidate",
        "sam3_video": "object_masks_sam3_video_candidate",
    }[method]
    mask_output_dir = _resolve_path(
        mask.get("output_dir", event_dir / default_mask_folder), resolved_repo
    )
    mask_score_threshold = _optional_probability(
        mask.get("score_threshold"), "mask.score_threshold"
    )
    mask_binary_threshold = _optional_probability(
        mask.get("binary_threshold"), "mask.binary_threshold"
    )
    mask_keep_largest_component = bool(
        mask.get("keep_largest_component", False)
    )

    validation_source = _optional_frame(pose_validation.get("source_frame"))
    validation_targets = normalize_frame_ids(
        pose_validation.get("target_frames", candidates)
    )
    if not validation_targets:
        raise ValueError("pose_validation.target_frames 不能为空")
    if validation_source is not None and validation_source not in all_frames:
        raise ValueError("pose_validation.source_frame 必须属于 frames.all")
    required_depth_frames = set(no_hand + [primary])
    if validation_source is not None:
        required_depth_frames.add(validation_source)
    missing_required_depth = sorted(required_depth_frames - set(depth_frames))
    if missing_required_depth:
        raise ValueError(
            "frames.depth 必须覆盖全部 no_hand、primary_grasp 和 "
            f"pose_validation.source_frame；缺少: {missing_required_depth}"
        )
    missing_validation_targets = sorted(set(validation_targets) - set(all_frames))
    if missing_validation_targets:
        raise ValueError(
            "pose_validation.target_frames 中存在未提取帧: "
            f"{missing_validation_targets}"
        )
    point = pose_validation.get("static_point_uv")
    static_point_uv = None
    if point is not None:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("pose_validation.static_point_uv 必须是 [u, v]")
        static_point_uv = (float(point[0]), float(point[1]))

    condition_reference_frame = normalize_frame_id(
        condition.get("reference_frame", no_hand[-1])
    )
    if condition_reference_frame not in no_hand:
        raise ValueError("condition.reference_frame 必须属于 frames.no_hand")

    return EventConfig(
        source_path=source_path,
        repo_root=resolved_repo,
        event_id=event_id,
        object_name=object_name,
        hand=hand,
        camera=camera,
        episode_dir=episode_dir,
        event_dir=event_dir,
        dataset_dir=dataset_dir,
        pose_txt=pose_txt,
        hamer_root=hamer_root,
        hamer_checkpoint=hamer_checkpoint,
        sam3_model_dir=sam3_model_dir,
        frames=frames,
        mask_method=method,
        mask_prompt=str(prompt) if prompt is not None else None,
        mask_output_dir=mask_output_dir,
        mask_score_threshold=mask_score_threshold,
        mask_binary_threshold=mask_binary_threshold,
        mask_keep_largest_component=mask_keep_largest_component,
        pose_validation_source=validation_source,
        pose_validation_targets=validation_targets,
        static_point_uv=static_point_uv,
        condition_reference_frame=condition_reference_frame,
        max_adjust_rotation_deg=float(
            alignment.get("max_adjust_rotation_deg", 15.0)
        ),
        crop_size=int(packaging.get("crop_size", 1200)),
        notes=str(event.get("notes", "")),
    )
