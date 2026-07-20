from pathlib import Path

import pytest

from tools.event_config import load_event_config


ROOT = Path(__file__).resolve().parents[1]


def test_example_configs_are_valid() -> None:
    for path in (ROOT / "configs" / "events").glob("*.yaml"):
        config = load_event_config(path, repo_root=ROOT)
        assert config.frames.primary_grasp in config.frames.stable_grasp_candidates
        assert set(config.frames.no_hand).issubset(config.frames.all)


def test_primary_grasp_must_be_candidate(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text(
        """
version: 1
event: {id: test, object_name: cup, hand: right}
paths: {episode_dir: processed/x}
frames:
  all: ['000001', '000002']
  no_hand: ['000001']
  stable_grasp_candidates: ['000002']
  primary_grasp: '000001'
mask: {method: manual}
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="primary_grasp"):
        load_event_config(path, repo_root=tmp_path)
