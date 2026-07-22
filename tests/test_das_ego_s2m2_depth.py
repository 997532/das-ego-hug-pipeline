from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "das_ego_s2m2_depth.py"
SPEC = importlib.util.spec_from_file_location("das_ego_s2m2_depth", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
S2M2_DEPTH = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = S2M2_DEPTH
SPEC.loader.exec_module(S2M2_DEPTH)


class FrameSelectionTest(unittest.TestCase):
    def test_all_frames_are_used_by_default(self) -> None:
        available = ["000000", "000001", "000002"]
        self.assertEqual(S2M2_DEPTH._select_frames(available, None), available)

    def test_requested_order_is_preserved_and_ids_are_padded(self) -> None:
        available = ["000001", "000010", "000020"]
        selected = S2M2_DEPTH._select_frames(available, ["20", "1"])
        self.assertEqual(selected, ["000020", "000001"])

    def test_missing_frame_is_rejected(self) -> None:
        with self.assertRaises(FileNotFoundError):
            S2M2_DEPTH._select_frames(["000001"], ["000002"])

    def test_duplicate_frame_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            S2M2_DEPTH._select_frames(["000001"], ["1", "000001"])


if __name__ == "__main__":
    unittest.main()
