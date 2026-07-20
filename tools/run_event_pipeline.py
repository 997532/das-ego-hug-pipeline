#!/usr/bin/env python3
"""Plan or execute the DAS-Ego → HUG pipeline from one YAML event config.

The command prints a reproducible stage plan by default. Add ``--execute`` to
run automatic stages. Human-review gates (HaMeR candidate selection, static
pose validation, propagated-hand inspection, and mask inspection) remain
explicit and are never marked as passed automatically.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

try:
    from tools._common import atomic_write_json
    from tools.event_config import EventConfig, load_event_config
except ModuleNotFoundError:  # direct execution
    from _common import atomic_write_json
    from event_config import EventConfig, load_event_config


@dataclass(frozen=True)
class Stage:
    name: str
    description: str
    command: list[str]
    output_check: Callable[[], bool]
    review_note: str | None = None
    overwrite_flag: str | None = None


def _python(repo_root: Path, script: str, *args: object) -> list[str]:
    return [sys.executable, str(repo_root / "tools" / script), *map(str, args)]


def _append_optional(command: list[str], flag: str, value: object | None) -> None:
    if value is not None:
        command.extend([flag, str(value)])


def _build_stages(config: EventConfig) -> list[Stage]:
    event = config.event_dir
    grasp = config.frames.primary_grasp
    metric_dir = event / "mano_candidates" / grasp / "metric_alignment_multijoint"
    raw_fit = metric_dir / "metric_fit_multijoint.npz"
    hug_fit = metric_dir / "metric_fit_multijoint_hug.npz"
    pose_dir = event / "poses_official_candidate"
    validation_dir = event / "pose_validation_official_candidate"
    propagation_dir = event / "propagated_grasp_official_candidate"

    extract = _python(
        config.repo_root,
        "extract_event_frames.py",
        config.episode_dir,
        "--output-dir",
        event,
        "--camera",
        config.camera,
        "--frames",
        *config.frames.all,
        "--event-id",
        config.event_id,
        "--object-name",
        config.object_name,
        "--hand",
        config.hand,
        "--no-hand-frames",
        *config.frames.no_hand,
        "--stable-grasp-candidates",
        *config.frames.stable_grasp_candidates,
        "--primary-grasp-frame",
        grasp,
    )
    for flag, value in (
        ("--approach-frame", config.frames.approach),
        ("--contact-frame", config.frames.contact),
        ("--object-motion-start", config.frames.object_motion_start),
        ("--post-grasp-check-frame", config.frames.post_grasp_check),
        ("--notes", config.notes or None),
    ):
        _append_optional(extract, flag, value)

    hamer = _python(
        config.repo_root,
        "run_hamer_candidates.py",
        event,
        "--hamer-root",
        config.hamer_root,
        "--camera",
        config.camera,
        "--frames",
        *config.frames.stable_grasp_candidates,
    )
    _append_optional(hamer, "--checkpoint", config.hamer_checkpoint)

    align = _python(
        config.repo_root,
        "align_mano_multijoint_depth.py",
        event,
        "--frame",
        grasp,
        "--camera",
        config.camera,
        "--max-adjust-rotation-deg",
        config.max_adjust_rotation_deg,
    )
    convert = _python(
        config.repo_root,
        "convert_metric_fit_for_hug.py",
        raw_fit,
        hug_fit,
    )

    pose = _python(
        config.repo_root,
        "build_official_camera2_pose_candidates.py",
        event,
        "--camera",
        config.camera,
        "--output-dir",
        pose_dir,
    )
    _append_optional(pose, "--pose-txt", config.pose_txt)

    validate_pose = _python(
        config.repo_root,
        "validate_pose_propagation.py",
        event,
        "--source-frame",
        config.pose_validation_source or config.frames.no_hand[-1],
        "--camera",
        config.camera,
        "--target-frames",
        *config.pose_validation_targets,
        "--pose-dir",
        pose_dir,
        "--output-dir",
        validation_dir,
    )
    if config.static_point_uv is not None:
        validate_pose.extend(
            ["--u", str(config.static_point_uv[0]), "--v", str(config.static_point_uv[1])]
        )

    propagate = _python(
        config.repo_root,
        "propagate_grasp_to_nohand.py",
        event,
        "--grasp-frame",
        grasp,
        "--camera",
        config.camera,
        "--target-frames",
        *config.frames.no_hand,
        "--pose-dir",
        pose_dir,
        "--output-dir",
        propagation_dir,
    )

    if config.mask_method == "manual":
        mask = _python(
            config.repo_root,
            "annotate_object_masks.py",
            event,
            "--camera",
            config.camera,
            "--frames",
            *config.frames.no_hand,
            "--output-dir",
            config.mask_output_dir,
        )
    elif config.mask_method == "sam3_image":
        mask = _python(
            config.repo_root,
            "annotate_object_masks_sam3.py",
            event,
            "--model-dir",
            config.sam3_model_dir,
            "--text-prompt",
            config.mask_prompt,
            "--camera",
            config.camera,
            "--frames",
            *config.frames.no_hand,
            "--output-dir",
            config.mask_output_dir,
        )
    else:
        mask = _python(
            config.repo_root,
            "annotate_object_masks_sam3_video.py",
            event,
            "--model-dir",
            config.sam3_model_dir,
            "--text-prompt",
            config.mask_prompt,
            "--camera",
            config.camera,
            "--output-dir",
            config.mask_output_dir,
        )

    annotations = _python(
        config.repo_root,
        "build_final_annotations.py",
        event,
        "--camera",
        config.camera,
        "--reference-frame",
        config.condition_reference_frame,
        "--grasp-frame",
        grasp,
        "--source-frames",
        *config.frames.no_hand,
        "--object-name",
        config.object_name,
        "--mano-fit",
        hug_fit.relative_to(event),
        "--pose-dir",
        pose_dir,
        "--mask-dir",
        config.mask_output_dir,
        "--crop-size",
        config.crop_size,
    )

    package = _python(
        config.repo_root,
        "das_ego_to_hug.py",
        event,
        "--annotations",
        event / "final_annotations.json",
        "--output-dir",
        config.dataset_dir,
        "--rgb-dir",
        event / "rgb",
        "--depth-dir",
        event / "depth",
        "--pose-dir",
        pose_dir,
        "--pose-validation-review",
        validation_dir / "static_validation_review.json",
        "--propagation-review",
        propagation_dir / "propagation_visual_review.json",
        "--calibration",
        event / "calib" / f"camera{config.camera}.npz",
        "--mask-dir",
        config.mask_output_dir,
    )

    validate_dataset = _python(
        config.repo_root,
        "validate_hug_dataset_visuals.py",
        config.dataset_dir,
    )

    return [
        Stage("extract", "提取事件 RGB/Depth/Pose/Calib", extract, lambda: (event / "annotation_draft.json").is_file()),
        Stage("hamer", "生成 HaMeR 抓取候选", hamer, lambda: (event / "mano_candidates" / "summary.json").is_file(), "人工确认主抓取帧和手部拟合质量。"),
        Stage("align", "RGB-D 多关节 MANO 米制对齐", align, raw_fit.is_file, "人工检查 overlay、三维残差和附加旋转。"),
        Stage("convert", "将 MANO 拟合转换为 HUG schema", convert, hug_fit.is_file),
        Stage(
            "pose",
            "构建 camera2 官方位姿候选",
            pose,
            lambda: (pose_dir / "pose_candidate_report.json").is_file(),
            overwrite_flag="--overwrite",
        ),
        Stage("validate_pose", "静态点跨帧位姿验证", validate_pose, lambda: (validation_dir / "pose_validation_report.json").is_file(), "人工查看投影并填写 static_validation_review.json。"),
        Stage("propagate", "传播抓取姿态到无手帧", propagate, lambda: (propagation_dir / "propagation_report.json").is_file(), "人工查看 overlay 并填写 propagation_visual_review.json。"),
        Stage(
            "mask",
            f"生成目标 Mask（{config.mask_method}）",
            mask,
            lambda: all(
                (
                    config.mask_output_dir
                    / f"{frame}_camera{config.camera}.png"
                ).is_file()
                for frame in config.frames.no_hand
            ),
            "人工检查每一帧 Mask，不得选错实例。",
            overwrite_flag="--overwrite",
        ),
        Stage("annotations", "生成 condition point 与 final_annotations", annotations, lambda: (event / "final_annotations.json").is_file()),
        Stage("package", "打包 HUG pkl", package, lambda: (config.dataset_dir / "samples.txt").is_file()),
        Stage("validate_dataset", "Dataset、几何和可视化验收", validate_dataset, lambda: (config.dataset_dir / "dataset_validation_pretty" / "dataset_validation_pretty_report.json").is_file()),
    ]


def _select_stages(
    stages: list[Stage],
    names: list[str] | None,
    from_stage: str | None,
    to_stage: str | None,
) -> list[Stage]:
    stage_names = [stage.name for stage in stages]
    if names:
        unknown = sorted(set(names) - set(stage_names))
        if unknown:
            raise ValueError(f"未知 stage: {unknown}; 可选: {stage_names}")
        return [stage for stage in stages if stage.name in set(names)]
    start = stage_names.index(from_stage) if from_stage else 0
    end = stage_names.index(to_stage) + 1 if to_stage else len(stages)
    if start >= end:
        raise ValueError("--from-stage 必须位于 --to-stage 之前")
    return stages[start:end]


def _format_command(command: list[str]) -> str:
    return " \\\n  ".join(shlex.quote(part) for part in command)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--force", action="store_true", help="不跳过已有输出")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--stages", nargs="+", default=None)
    parser.add_argument("--from-stage", default=None)
    parser.add_argument("--to-stage", default=None)
    parser.add_argument("--list-stages", action="store_true")
    args = parser.parse_args()

    config = load_event_config(args.config, repo_root=args.repo_root)
    stages = _build_stages(config)
    if args.list_stages:
        for stage in stages:
            print(f"{stage.name:16s} {stage.description}")
        return 0

    selected = _select_stages(
        stages, args.stages, args.from_stage, args.to_stage
    )
    print(f"event: {config.event_id} ({config.object_name}, {config.hand})")
    print(f"config: {config.source_path}")
    print(f"mode: {'execute' if args.execute else 'plan only'}\n")

    run_records: list[dict[str, object]] = []
    for index, stage in enumerate(selected, start=1):
        exists = stage.output_check()
        status = "skip" if exists and not args.force else "ready"
        command = list(stage.command)
        if args.force and stage.overwrite_flag is not None:
            command.append(stage.overwrite_flag)
        print(f"[{index}/{len(selected)}] {stage.name}: {stage.description} [{status}]")
        print(_format_command(command))
        if stage.review_note:
            print(f"REVIEW: {stage.review_note}")
        print()

        record: dict[str, object] = {
            "stage": stage.name,
            "command": command,
            "output_already_exists": exists,
            "started_at": None,
            "return_code": None,
        }
        if not args.execute or status == "skip":
            run_records.append(record)
            continue

        record["started_at"] = datetime.now(timezone.utc).isoformat()
        completed = subprocess.run(command, cwd=config.repo_root, check=False)
        record["return_code"] = completed.returncode
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        run_records.append(record)
        if completed.returncode != 0 and not args.continue_on_error:
            break

    log_path = config.event_dir / "pipeline_run_report.json"
    if args.execute:
        atomic_write_json(
            log_path,
            {
                "config": str(config.source_path),
                "event_id": config.event_id,
                "records": run_records,
            },
        )
        print(f"run report: {log_path}")

    return 0 if all(record.get("return_code") in (None, 0) for record in run_records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
