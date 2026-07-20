from pathlib import Path

import pytest

from tools._common import find_rgb, normalize_frame_id, resolve_event_frames


def test_normalize_frame_id() -> None:
    assert normalize_frame_id(85) == "000085"
    assert normalize_frame_id("001890") == "001890"


def test_resolve_frames_from_annotation(tmp_path: Path) -> None:
    (tmp_path / "annotation_draft.json").write_text(
        '{"roles": {"no_hand_frames": [1770, "001780"]}}',
        encoding="utf-8",
    )
    assert resolve_event_frames(tmp_path, None) == ["001770", "001780"]


def test_resolve_frames_rejects_duplicates(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="重复"):
        resolve_event_frames(tmp_path, ["1", "000001"])


def test_find_rgb(tmp_path: Path) -> None:
    rgb = tmp_path / "rgb"
    rgb.mkdir()
    expected = rgb / "001770_camera2.jpg"
    expected.write_bytes(b"fake")
    assert find_rgb(tmp_path, "1770", 2) == expected
