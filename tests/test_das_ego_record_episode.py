from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "tools" / "das_ego_record_episode.py"
SPEC = importlib.util.spec_from_file_location("das_ego_record_episode", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
EXPORTER = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = EXPORTER
SPEC.loader.exec_module(EXPORTER)


def annex_b_packet(*nal_types: int) -> bytes:
    return b"".join(b"\x00\x00\x00\x01" + bytes([nal_type]) for nal_type in nal_types)


class H264TimestampAlignmentTest(unittest.TestCase):
    def test_annex_b_nal_types(self) -> None:
        packet = annex_b_packet(0x67, 0x68, 0x65)
        self.assertEqual(EXPORTER.h264_annex_b_nal_types(packet), [7, 8, 5])

    def test_leading_non_idr_packet_is_removed(self) -> None:
        packets = [
            EXPORTER.TimedValue(1.0, annex_b_packet(0x41)),
            EXPORTER.TimedValue(2.0, annex_b_packet(0x67, 0x68, 0x65)),
            EXPORTER.TimedValue(3.0, annex_b_packet(0x41)),
        ]
        trimmed, skipped = EXPORTER.trim_h264_to_first_decodable_packet(packets)
        self.assertEqual(skipped, 1)
        self.assertEqual([packet.t for packet in trimmed], [2.0, 3.0])

    def test_video_fps_is_inferred_from_timestamps(self) -> None:
        records = [{"timestamp": value} for value in (10.0, 10.04, 10.08)]
        self.assertAlmostEqual(EXPORTER.infer_video_fps(records), 25.0)

    def test_official_vio_pose_is_auto_detected_next_to_mcap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mcap = root / "recording.mcap"
            mcap.touch()
            pose = root / "output" / "recording" / "pose.txt"
            pose.parent.mkdir(parents=True)
            pose.write_text("# timestamp tx ty tz qx qy qz qw\n")
            self.assertEqual(EXPORTER.default_pose_txt_for_mcap(mcap), pose)

    def test_default_output_uses_central_artifact_layout(self) -> None:
        mcap = Path("rawdata/data/demo.mcap")
        expected = Path("artifacts/recordings/demo/raw")
        self.assertEqual(EXPORTER.default_episode_dir_for_mcap(mcap), expected)


if __name__ == "__main__":
    unittest.main()
