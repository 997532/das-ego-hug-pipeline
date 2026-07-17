from pathlib import Path

from tools.event_config import load_event_config
from tools.run_event_pipeline import _build_stages


ROOT = Path(__file__).resolve().parents[1]


def test_notebook_plan_uses_explicit_condition_reference() -> None:
    config = load_event_config(
        ROOT / "configs/events/event_001_notebook.example.yaml",
        repo_root=ROOT,
    )
    stages = {stage.name: stage for stage in _build_stages(config)}
    command = stages["annotations"].command
    index = command.index("--reference-frame")
    assert command[index + 1] == "001790"


def test_plan_contains_review_gates() -> None:
    config = load_event_config(
        ROOT / "configs/events/event_000_mouse.example.yaml",
        repo_root=ROOT,
    )
    stages = {stage.name: stage for stage in _build_stages(config)}
    assert stages["hamer"].review_note
    assert stages["validate_pose"].review_note
    assert stages["propagate"].review_note
    assert stages["mask"].review_note
