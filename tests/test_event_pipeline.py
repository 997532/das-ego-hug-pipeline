from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.run_hamer_candidates import _load_hamer_from_root
from tools.event_config import load_event_config


ROOT = Path(__file__).resolve().parents[1]


class EventPipelineCliTest(unittest.TestCase):
    def test_hamer_loader_runs_from_hamer_root_and_restores_cwd(self) -> None:
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            hamer_root = Path(directory)
            checkpoint = hamer_root / "model.ckpt"

            def fake_loader(path: str):
                self.assertEqual(Path.cwd(), hamer_root)
                self.assertEqual(Path(path), checkpoint)
                return "model", "config"

            loaded = _load_hamer_from_root(fake_loader, checkpoint, hamer_root)
        self.assertEqual(loaded, ("model", "config"))
        self.assertEqual(Path.cwd(), original)

    def test_direct_script_execution_lists_stages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "event.yaml"
            config.write_text(
                """
version: 1
event:
  id: test_event
  object_name: box
  hand: right
  camera: 2
paths:
  episode_dir: processed/test_episode
frames:
  all: ["000001", "000002", "000003"]
  no_hand: ["000001"]
  stable_grasp_candidates: ["000002"]
  primary_grasp: "000002"
pose_validation:
  source_frame: "000001"
  target_frames: ["000003"]
condition:
  reference_frame: "000001"
mask:
  method: manual
""".lstrip(),
                encoding="utf-8",
            )
            completed = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "run_event_pipeline.py"),
                    str(config),
                    "--list-stages",
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("extract", completed.stdout)
        self.assertIn("validate_dataset", completed.stdout)

    def test_default_event_outputs_use_central_artifact_layout(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "event.yaml"
            config.write_text(
                """
version: 1
event:
  id: test_event
  object_name: box
  hand: right
paths:
  episode_dir: artifacts/recordings/demo/processed
frames:
  all: ["000001", "000002"]
  no_hand: ["000001"]
  stable_grasp_candidates: ["000002"]
  primary_grasp: "000002"
condition:
  reference_frame: "000001"
mask:
  method: manual
""".lstrip(),
                encoding="utf-8",
            )
            loaded = load_event_config(config, repo_root=ROOT)

        self.assertEqual(
            loaded.event_dir,
            ROOT / "artifacts/events/test_event/workspace",
        )
        self.assertEqual(
            loaded.dataset_dir,
            ROOT / "artifacts/events/test_event/dataset",
        )
        self.assertEqual(
            loaded.mask_output_dir,
            loaded.event_dir / "object_masks_manual_candidate",
        )
        self.assertEqual(loaded.frames.depth, loaded.frames.all)

    def test_selective_depth_frames_cover_pipeline_requirements(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "event.yaml"
            config.write_text(
                """
version: 1
event:
  id: selective_depth
  object_name: box
  hand: right
paths:
  episode_dir: artifacts/recordings/demo/processed
frames:
  all: ["000001", "000002", "000003", "000004"]
  depth: ["000001", "000003"]
  no_hand: ["000001"]
  stable_grasp_candidates: ["000003", "000004"]
  primary_grasp: "000003"
pose_validation:
  source_frame: "000001"
  target_frames: ["000004"]
condition:
  reference_frame: "000001"
mask:
  method: sam3_image
  text_prompt: blue box
  score_threshold: 0.1
  binary_threshold: 0.5
  keep_largest_component: true
""".lstrip(),
                encoding="utf-8",
            )
            loaded = load_event_config(config, repo_root=ROOT)

        self.assertEqual(loaded.frames.depth, ["000001", "000003"])
        self.assertEqual(loaded.mask_score_threshold, 0.1)
        self.assertEqual(loaded.mask_binary_threshold, 0.5)
        self.assertTrue(loaded.mask_keep_largest_component)


if __name__ == "__main__":
    unittest.main()
