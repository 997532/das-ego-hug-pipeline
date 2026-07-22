"""Export DAS-Ego MCAP recordings into raw HUG episode folders.

The exporter focuses on the signals needed before HUG `.pkl` generation:

* six synchronized RGB streams
* per-camera intrinsics/extrinsics from CameraInfo-like messages
* world-camera poses from VIO
* left/right 21-point hand tracking
* optional stereo/SGBM depth for a selected reference camera
* RGB visualizations with projected hand landmarks
* per-camera MP4 review videos for the exported RGB frames

Dependencies:
    pip install mcap protobuf

Example:
    python tools/das_ego_record_episode.py rawdata/episode.mcap
    python tools/das_ego_record_episode.py rawdata/episode.mcap \
        --episode-dir artifacts/recordings/episode/raw
    python tools/das_ego_record_episode.py rawdata/episode.mcap --cameras 2 3
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


CAMERA_TOPICS = [
    f"/robot0/sensor/camera{i}/compressed" for i in range(6)
]
CAMERA_INFO_TOPICS = [
    f"/robot0/sensor/camera{i}/camera_info" for i in range(6)
]
VIO_TOPIC = "/robot0/vio/eef_pose"
LEFT_HAND_TOPIC = "/robot0/handtracking/left"
RIGHT_HAND_TOPIC = "/robot0/handtracking/right"


R_FLU_TO_OPENCV = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


@dataclass
class TimedValue:
    t: float
    value: Any


@dataclass
class CameraCalibration:
    K: np.ndarray
    D: np.ndarray
    width: int
    height: int
    R: np.ndarray
    P: np.ndarray
    T_ref_cam: np.ndarray


def import_rosbags():
    raise RuntimeError("ROS2 AnyReader is no longer used; use import_mcap_reader()")


def import_mcap_reader():
    try:
        from mcap.reader import make_reader
        from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    except ImportError as exc:
        raise SystemExit(
            "Missing dependency for Foxglove protobuf MCAP. Install it in your HUG env with:\n"
            "  pip install mcap protobuf\n"
            "Then rerun this exporter."
        ) from exc
    return make_reader, descriptor_pb2, descriptor_pool, message_factory


def build_protobuf_classes(summary: Any) -> dict[int, Any]:
    _, descriptor_pb2, descriptor_pool, message_factory = import_mcap_reader()
    classes = {}
    for schema_id, schema in summary.schemas.items():
        if schema.encoding != "protobuf":
            continue
        descriptor_set = descriptor_pb2.FileDescriptorSet()
        descriptor_set.ParseFromString(schema.data)
        pool = descriptor_pool.DescriptorPool()
        for file_descriptor in descriptor_set.file:
            try:
                pool.Add(file_descriptor)
            except Exception:
                pass
        classes[schema_id] = message_factory.GetMessageClass(
            pool.FindMessageTypeByName(schema.name)
        )
    return classes


def stamp_to_sec(msg: Any, fallback_ns: int) -> float:
    header = getattr(msg, "header", None)
    header_timestamp = getattr(header, "timestamp", None)
    if header_timestamp is not None:
        try:
            return float(header_timestamp) * 1e-9
        except Exception:
            pass

    timestamp = getattr(msg, "timestamp", None)
    if timestamp is not None:
        seconds = getattr(timestamp, "seconds", None)
        nanos = getattr(timestamp, "nanos", None)
        if seconds is not None and nanos is not None:
            return float(seconds) + float(nanos) * 1e-9

    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return fallback_ns * 1e-9
    sec = getattr(stamp, "sec", 0)
    nanosec = getattr(stamp, "nanosec", getattr(stamp, "nsec", 0))
    return float(sec) + float(nanosec) * 1e-9


def nearest(values: list[TimedValue], t: float, max_dt: float) -> Optional[TimedValue]:
    if not values:
        return None
    times = np.fromiter((item.t for item in values), dtype=np.float64)
    idx = int(np.argmin(np.abs(times - t)))
    item = values[idx]
    return item if abs(item.t - t) <= max_dt else None


def msg_to_dict(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (bytes, bytearray)):
        return f"<bytes:{len(obj)}>"
    if isinstance(obj, (list, tuple)):
        return [msg_to_dict(v) for v in obj]
    fields = getattr(obj, "__slots__", None)
    if fields is None:
        if hasattr(obj, "__dict__"):
            fields = obj.__dict__.keys()
        else:
            return str(obj)
    return {field: msg_to_dict(getattr(obj, field)) for field in fields}


def decode_compressed_image(msg: Any) -> np.ndarray:
    data = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("failed to decode compressed image")
    return bgr


def compressed_image_to_packet(msg: Any) -> bytes:
    return bytes(msg.data)


def h264_annex_b_nal_types(data: bytes) -> list[int]:
    """Return H.264 NAL unit types from an Annex-B encoded packet."""
    nal_types: list[int] = []
    index = 0
    while index + 3 < len(data):
        if data[index : index + 4] == b"\x00\x00\x00\x01":
            nal_start = index + 4
        elif data[index : index + 3] == b"\x00\x00\x01":
            nal_start = index + 3
        else:
            index += 1
            continue
        if nal_start < len(data):
            nal_types.append(data[nal_start] & 0x1F)
        index = nal_start + 1
    return nal_types


def trim_h264_to_first_decodable_packet(
    packets: list[TimedValue],
) -> tuple[list[TimedValue], int]:
    """Drop leading P-frames until an SPS/PPS-backed IDR packet is found.

    DAS-Ego recordings can begin between GOP boundaries. OpenCV/FFmpeg drops
    those leading P-frames, so keeping their timestamps would shift every
    decoded frame backwards. Starting at the first decodable IDR preserves the
    one-packet/one-frame timestamp correspondence used by the exporter.
    """
    saw_sps = False
    saw_pps = False
    for index, packet in enumerate(packets):
        nal_types = h264_annex_b_nal_types(packet.value)
        saw_sps = saw_sps or 7 in nal_types
        saw_pps = saw_pps or 8 in nal_types
        if 5 in nal_types and saw_sps and saw_pps:
            return packets[index:], index
    return packets, 0


def camera_info_to_calib(msg: Any) -> CameraCalibration:
    K = np.asarray(getattr(msg, "k", getattr(msg, "K", np.eye(3).reshape(-1))), dtype=np.float64).reshape(3, 3)
    D = np.asarray(getattr(msg, "d", getattr(msg, "D", [])), dtype=np.float64).reshape(-1)
    R = np.asarray(getattr(msg, "r", getattr(msg, "R", np.eye(3).reshape(-1))), dtype=np.float64).reshape(3, 3)
    P = np.asarray(getattr(msg, "p", getattr(msg, "P", np.zeros(12))), dtype=np.float64).reshape(3, 4)
    width = int(getattr(msg, "width", 0))
    height = int(getattr(msg, "height", 0))
    T_ref_cam = extract_transform(msg)
    return CameraCalibration(K=K, D=D, width=width, height=height, R=R, P=P, T_ref_cam=T_ref_cam)


def quat_xyzw_to_R(q: Any) -> np.ndarray:
    return Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()


def pose_to_T(msg: Any) -> np.ndarray:
    pose = getattr(msg, "pose", msg)
    position = getattr(pose, "position", None)
    orientation = getattr(pose, "orientation", None)
    if position is None or orientation is None:
        transform = getattr(msg, "transform", None)
        if transform is not None:
            position = transform.translation
            orientation = transform.rotation
    if position is None or orientation is None:
        raise ValueError(f"cannot extract pose from {type(msg)}")
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = quat_xyzw_to_R(orientation)
    T[:3, 3] = [position.x, position.y, position.z]
    return T


def extract_transform(obj: Any) -> np.ndarray:
    """Best-effort extraction of an extrinsic transform from custom CameraInfo.

    Standard ROS CameraInfo does not carry camera-to-rig extrinsics. DAS-Ego
    may store them in custom fields; this function accepts common names and
    otherwise falls back to identity.
    """
    if hasattr(obj, "T_b_c"):
        value = np.asarray(getattr(obj, "T_b_c"), dtype=np.float64).reshape(-1)
        if value.size == 7:
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = value[:3]
            T[:3, :3] = Rotation.from_quat(value[3:7]).as_matrix()
            return T
        if value.size == 16:
            return value.reshape(4, 4)

    for name in (
        "T_ref_cam",
        "T_b_c",
        "T_camera_imu",
        "T_cam_imu",
        "T_device_camera",
        "extrinsic",
        "extrinsics",
    ):
        if hasattr(obj, name):
            value = np.asarray(getattr(obj, name), dtype=np.float64).reshape(-1)
            if value.size == 16:
                return value.reshape(4, 4)
            if value.size == 12:
                T = np.eye(4, dtype=np.float64)
                T[:3] = value.reshape(3, 4)
                return T
    return np.eye(4, dtype=np.float64)


def hand_msg_to_points(msg: Any) -> Optional[np.ndarray]:
    """Extract 21x3 world-space landmarks from common handtracking messages."""
    candidates = []
    for name in ("points", "landmarks", "keypoints", "joints", "positions"):
        if hasattr(msg, name):
            candidates.append(getattr(msg, name))
    if not candidates and hasattr(msg, "data"):
        candidates.append(getattr(msg, "data"))
    for value in candidates:
        arr = points_to_array(value)
        if arr is not None:
            return arr
    return None


def points_to_array(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        arr = value.astype(np.float64).reshape(-1)
    elif isinstance(value, (list, tuple)):
        if len(value) == 0:
            return None
        if hasattr(value[0], "x"):
            arr = np.asarray([[p.x, p.y, p.z] for p in value], dtype=np.float64).reshape(-1)
        else:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
    else:
        try:
            arr = np.asarray(value, dtype=np.float64).reshape(-1)
        except Exception:
            return None
    if arr.size < 63:
        return None
    return arr[:63].reshape(21, 3)


def decode_h264_packets(packets: list[TimedValue]) -> list[TimedValue]:
    """Decode one H264 packet stream and pair decoded frames with packet stamps."""
    if not packets:
        return []
    packets, skipped_packets = trim_h264_to_first_decodable_packet(packets)
    if skipped_packets:
        print(f"skipped {skipped_packets} leading undecodable H264 packets")
    with tempfile.NamedTemporaryFile(suffix=".h264") as tmp:
        for packet in packets:
            tmp.write(packet.value)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        frames: list[TimedValue] = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= len(packets):
                break
            frames.append(TimedValue(packets[idx].t, frame))
            idx += 1
        cap.release()
    return frames


def decode_h264_packets_to_dir(
    packets: list[TimedValue],
    output_dir: Path,
    camera_idx: int,
) -> list[TimedValue]:
    """Decode H264 packets to JPEG files and return timestamp/path records."""
    if not packets:
        return []
    packets, skipped_packets = trim_h264_to_first_decodable_packet(packets)
    if skipped_packets:
        print(
            f"camera{camera_idx}: skipped {skipped_packets} leading "
            "undecodable H264 packets"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".h264") as tmp:
        for packet in packets:
            tmp.write(packet.value)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        frames: list[TimedValue] = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= len(packets):
                break
            frame_path = output_dir / f"{idx:06d}_camera{camera_idx}.jpg"
            cv2.imwrite(str(frame_path), frame)
            frames.append(TimedValue(packets[idx].t, frame_path))
            idx += 1
        cap.release()
    print(f"decoded camera{camera_idx}: {len(frames)} frames")
    return frames


def infer_video_fps(records: list[dict], fallback: float = 30.0) -> float:
    timestamps = np.asarray(
        [record["timestamp"] for record in records], dtype=np.float64
    )
    if timestamps.size < 2:
        return fallback
    deltas = np.diff(timestamps)
    deltas = deltas[np.isfinite(deltas) & (deltas > 1e-6)]
    if deltas.size == 0:
        return fallback
    return float(1.0 / np.median(deltas))


def write_rgb_videos(
    rgb_dir: Path,
    video_dir: Path,
    cameras: list[int],
    records: list[dict],
    fps: Optional[float] = None,
) -> tuple[dict[str, str], Optional[float]]:
    """Write one MP4 review video per exported RGB camera."""
    if not records:
        return {}, None
    output_fps = float(fps if fps is not None else infer_video_fps(records))
    if not np.isfinite(output_fps) or output_fps <= 0:
        raise ValueError(f"invalid video fps: {output_fps}")

    video_dir.mkdir(parents=True, exist_ok=True)
    video_paths: dict[str, str] = {}
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for camera_idx in cameras:
        relative_rgb_paths = [record["rgb"][str(camera_idx)] for record in records]
        first = cv2.imread(str(rgb_dir.parent / relative_rgb_paths[0]))
        if first is None:
            raise IOError(f"failed to read {relative_rgb_paths[0]} for video")
        height, width = first.shape[:2]
        video_path = video_dir / f"camera{camera_idx}.mp4"
        writer = cv2.VideoWriter(
            str(video_path), fourcc, output_fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError(f"failed to open MP4 writer: {video_path}")
        try:
            for relative_path in relative_rgb_paths:
                frame = cv2.imread(str(rgb_dir.parent / relative_path))
                if frame is None:
                    raise IOError(f"failed to read {relative_path} for video")
                if frame.shape[:2] != (height, width):
                    raise ValueError(
                        f"video frame size changed for camera{camera_idx}: "
                        f"{frame.shape[1]}x{frame.shape[0]} != {width}x{height}"
                    )
                writer.write(frame)
        finally:
            writer.release()
        video_paths[str(camera_idx)] = f"videos/{video_path.name}"
        print(
            f"wrote camera{camera_idx} video: {video_path} "
            f"({len(records)} frames at {output_fps:.3f} fps)"
        )
    return video_paths, output_fps


def load_bgr(value: Any) -> np.ndarray:
    if isinstance(value, Path):
        image = cv2.imread(str(value), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"failed to read image: {value}")
        return image
    return value


def project_points(
    points_world: np.ndarray,
    T_world_camera: np.ndarray,
    calib: CameraCalibration,
    use_flu_to_opencv: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    T_cam_world = np.linalg.inv(T_world_camera)
    points_h = np.concatenate(
        [points_world.astype(np.float64), np.ones((points_world.shape[0], 1))],
        axis=1,
    )
    points_camera = (T_cam_world @ points_h.T).T[:, :3]
    points_cam = (
        points_camera @ R_FLU_TO_OPENCV.T if use_flu_to_opencv else points_camera
    )
    z = points_cam[:, 2]
    valid = z > 1e-4
    uvw = (calib.K @ points_cam.T).T
    uv = uvw[:, :2] / np.maximum(uvw[:, 2:3], 1e-8)
    valid &= (
        (uv[:, 0] >= 0)
        & (uv[:, 0] < calib.width)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < calib.height)
    )
    return uv, valid


HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def draw_hand(image: np.ndarray, uv: np.ndarray, valid: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = image.copy()
    for a, b in HAND_EDGES:
        if valid[a] and valid[b]:
            pa = tuple(np.round(uv[a]).astype(int))
            pb = tuple(np.round(uv[b]).astype(int))
            cv2.line(out, pa, pb, color, 2, cv2.LINE_AA)
    for idx, point in enumerate(uv):
        if valid[idx]:
            cv2.circle(out, tuple(np.round(point).astype(int)), 3, color, -1, cv2.LINE_AA)
    return out


def estimate_depth_sgbm(
    left_bgr: np.ndarray,
    right_bgr: np.ndarray,
    left_calib: CameraCalibration,
    right_calib: CameraCalibration,
    min_depth: float = 0.15,
    max_depth: float = 4.0,
) -> np.ndarray:
    """Estimate depth for a rectified or near-rectified horizontal stereo pair.

    This is a pragmatic bootstrap backend. For production quality DAS-Ego
    depth, replace it with a calibrated multi-view stereo backend
    (COLMAP/OpenMVS/CREStereo/RAFT-Stereo) and keep the same output contract.
    """
    gray_l = cv2.cvtColor(left_bgr, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(right_bgr, cv2.COLOR_BGR2GRAY)
    num_disp = 16 * 8
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disp,
        blockSize=5,
        P1=8 * 3 * 5 * 5,
        P2=32 * 3 * 5 * 5,
        disp12MaxDiff=1,
        uniquenessRatio=8,
        speckleWindowSize=80,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disp = stereo.compute(gray_l, gray_r).astype(np.float32) / 16.0
    baseline = abs(right_calib.P[0, 3] / right_calib.P[0, 0]) if abs(right_calib.P[0, 0]) > 1e-8 else 0.0
    if baseline <= 1e-6:
        T_l_r = np.linalg.inv(left_calib.T_ref_cam) @ right_calib.T_ref_cam
        baseline = float(np.linalg.norm(T_l_r[:3, 3]))
    fx = float(left_calib.K[0, 0])
    depth = np.zeros_like(disp, dtype=np.float32)
    valid = disp > 1.0
    depth[valid] = fx * baseline / disp[valid]
    depth[(depth < min_depth) | (depth > max_depth)] = 0.0
    return depth


def save_depth_png(path: Path, depth_m: np.ndarray) -> None:
    depth_mm = np.clip(depth_m * 1000.0, 0, 65534).astype(np.uint16)
    cv2.imwrite(str(path), depth_mm)


def load_pose_txt(path: Path) -> list[TimedValue]:
    if not path.is_file():
        raise FileNotFoundError(f"pose trajectory not found: {path}")
    stream = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            vals = [float(v) for v in line.split()]
            if len(vals) < 8:
                continue
            t, tx, ty, tz, qx, qy, qz, qw = vals[:8]
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [tx, ty, tz]
            T[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            stream.append(TimedValue(t, T))
    if not stream:
        raise ValueError(f"pose trajectory contains no valid rows: {path}")
    timestamps = np.asarray([item.t for item in stream], dtype=np.float64)
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError(f"pose timestamps must be strictly increasing: {path}")
    return stream


def default_pose_txt_for_mcap(path: Path) -> Optional[Path]:
    stem = path.stem
    candidates = [
        path.parent / "output" / stem / "pose.txt",
        path.parent / "output" / stem / "trajectory.txt",
        path.parent.parent / "output" / stem / "pose.txt",
        path.parent.parent / "output" / stem / "trajectory.txt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def default_episode_dir_for_mcap(path: Path) -> Path:
    """Return the standardized output directory for a new recording."""
    return Path("artifacts") / "recordings" / path.stem / "raw"


def collect_mcap(
    path: Path,
    pose_txt: Optional[Path] = None,
    max_packets_per_camera: Optional[int] = None,
    decode_cache_dir: Optional[Path] = None,
    cameras: Optional[list[int]] = None,
    collect_auxiliary: bool = True,
) -> tuple[dict[int, list[TimedValue]], dict[int, CameraCalibration], list[TimedValue], dict[str, list[TimedValue]], dict]:
    make_reader, _, _, _ = import_mcap_reader()
    selected_cameras = sorted(set(cameras if cameras is not None else range(6)))
    encoded_streams: dict[int, list[TimedValue]] = {i: [] for i in selected_cameras}
    camera_infos: dict[int, CameraCalibration] = {}
    vio_stream: list[TimedValue] = []
    hand_streams: dict[str, list[TimedValue]] = {"left": [], "right": []}
    topic_types = {}

    selected_image_topics = [CAMERA_TOPICS[i] for i in selected_cameras]
    selected_info_topics = [CAMERA_INFO_TOPICS[i] for i in selected_cameras]
    wanted = set(selected_image_topics + selected_info_topics)
    if collect_auxiliary:
        wanted.update([VIO_TOPIC, LEFT_HAND_TOPIC, RIGHT_HAND_TOPIC])
    with open(path, "rb") as f:
        reader = make_reader(f)
        summary = reader.get_summary()
        if summary is None:
            raise ValueError(f"{path} has no MCAP summary")
        classes = build_protobuf_classes(summary)
        for channel in summary.channels.values():
            schema = summary.schemas.get(channel.schema_id)
            topic_types[channel.topic] = {
                "message_encoding": channel.message_encoding,
                "schema": schema.name if schema else None,
                "schema_encoding": schema.encoding if schema else None,
            }

        for schema, channel, message in reader.iter_messages(topics=list(wanted)):
            msg_cls = classes.get(channel.schema_id)
            if msg_cls is None:
                continue
            msg = msg_cls()
            msg.ParseFromString(message.data)
            t = stamp_to_sec(msg, message.log_time)
            if channel.topic in CAMERA_TOPICS:
                cam_idx = CAMERA_TOPICS.index(channel.topic)
                if cam_idx not in encoded_streams:
                    continue
                if (
                    max_packets_per_camera is None
                    or len(encoded_streams[cam_idx]) < max_packets_per_camera
                ):
                    encoded_streams[cam_idx].append(TimedValue(t, compressed_image_to_packet(msg)))
            elif channel.topic in CAMERA_INFO_TOPICS:
                cam_idx = CAMERA_INFO_TOPICS.index(channel.topic)
                if cam_idx not in selected_cameras:
                    continue
                camera_infos[cam_idx] = camera_info_to_calib(msg)
            elif channel.topic == VIO_TOPIC:
                vio_stream.append(TimedValue(t, pose_to_T(msg)))
            elif channel.topic == LEFT_HAND_TOPIC:
                points = hand_msg_to_points(msg)
                if points is not None:
                    hand_streams["left"].append(TimedValue(t, points))
            elif channel.topic == RIGHT_HAND_TOPIC:
                points = hand_msg_to_points(msg)
                if points is not None:
                    hand_streams["right"].append(TimedValue(t, points))

    if decode_cache_dir is None:
        image_streams = {
            idx: decode_h264_packets(packets) for idx, packets in encoded_streams.items()
        }
    else:
        image_streams = {
            idx: decode_h264_packets_to_dir(
                packets,
                decode_cache_dir / f"camera{idx}",
                idx,
            )
            for idx, packets in encoded_streams.items()
        }
    for cam_idx, calib in camera_infos.items():
        if calib.width == 0 or calib.height == 0:
            if image_streams[cam_idx]:
                first_image = load_bgr(image_streams[cam_idx][0].value)
                calib.height, calib.width = first_image.shape[:2]

    if collect_auxiliary and not vio_stream:
        pose_path = pose_txt or default_pose_txt_for_mcap(path)
        if pose_path is not None:
            pose_path = pose_path.expanduser().resolve()
            vio_stream = load_pose_txt(pose_path)
            topic_types["pose_txt"] = str(pose_path)
            print(
                f"using external VIO trajectory: {pose_path} "
                f"({len(vio_stream)} poses)"
            )

    return image_streams, camera_infos, vio_stream, hand_streams, topic_types


def export_episode(
    mcap_path: Path,
    output_dir: Optional[Path] = None,
    reference_camera: int = 2,
    stereo_partner: int = 3,
    cameras: Optional[list[int]] = None,
    stride: int = 1,
    max_sync_dt: float = 0.02,
    make_depth: bool = True,
    annotate_hands: bool = True,
    rgb_calib_only: bool = False,
    pose_txt: Optional[Path] = None,
    max_frames: Optional[int] = None,
    make_videos: bool = True,
    video_fps: Optional[float] = None,
    episode_dir: Optional[Path] = None,
) -> Path:
    selected_cameras = sorted(set(cameras if cameras is not None else range(6)))
    if not selected_cameras:
        raise ValueError("at least one camera must be selected")
    invalid_cameras = [idx for idx in selected_cameras if idx < 0 or idx >= len(CAMERA_TOPICS)]
    if invalid_cameras:
        raise ValueError(f"invalid camera indices: {invalid_cameras}")
    if reference_camera not in selected_cameras:
        raise ValueError(f"reference camera{reference_camera} must be included in --cameras")
    if make_depth and stereo_partner not in selected_cameras:
        raise ValueError(f"stereo partner camera{stereo_partner} must be included in --cameras when depth is enabled")
    if rgb_calib_only:
        make_depth = False
        annotate_hands = False

    if output_dir is not None and episode_dir is not None:
        raise ValueError("output_dir and episode_dir are mutually exclusive")
    if episode_dir is None:
        episode_dir = (
            output_dir / mcap_path.stem
            if output_dir is not None
            else default_episode_dir_for_mcap(mcap_path)
        )
    rgb_dir = episode_dir / "rgb"
    depth_dir = episode_dir / "depth"
    anno_dir = episode_dir / "annotated"
    pose_dir = episode_dir / "poses"
    hand_dir = episode_dir / "hands"
    calib_dir = episode_dir / "calib"
    video_dir = episode_dir / "videos"
    cache_dir = episode_dir / "_decoded_rgb_cache"
    output_dirs = [rgb_dir, calib_dir, cache_dir]
    if make_depth:
        output_dirs.append(depth_dir)
    if annotate_hands:
        output_dirs.append(anno_dir)
    if not rgb_calib_only:
        output_dirs.extend([pose_dir, hand_dir])
    if make_videos:
        output_dirs.append(video_dir)
    for directory in output_dirs:
        directory.mkdir(parents=True, exist_ok=True)

    max_packets = max_frames * stride + 60 if max_frames is not None else None
    image_streams, camera_infos, vio_stream, hand_streams, topic_types = collect_mcap(
        mcap_path,
        pose_txt=pose_txt,
        max_packets_per_camera=max_packets,
        decode_cache_dir=cache_dir,
        cameras=selected_cameras,
        collect_auxiliary=not rgb_calib_only,
    )
    if reference_camera not in image_streams or not image_streams[reference_camera]:
        raise ValueError(f"no images found for camera{reference_camera}")
    missing_calib = [idx for idx in selected_cameras if idx not in camera_infos]
    if missing_calib:
        raise ValueError(f"missing camera_info for cameras {missing_calib}")
    if not rgb_calib_only and not vio_stream:
        raise ValueError(
            f"missing {VIO_TOPIC} and no external pose trajectory was found. "
            "Run rawdata/run.sh to generate "
            "rawdata/data/output/<episode>/pose.txt, or pass --pose-txt."
        )

    for cam_idx in selected_cameras:
        calib = camera_infos[cam_idx]
        np.savez(
            calib_dir / f"camera{cam_idx}.npz",
            K=calib.K,
            D=calib.D,
            R=calib.R,
            P=calib.P,
            T_ref_cam=calib.T_ref_cam,
            width=calib.width,
            height=calib.height,
        )

    records = []
    ref_frames = image_streams[reference_camera][::stride]
    for frame_idx, ref in enumerate(ref_frames):
        synced_images = {}
        ok = True
        for cam_idx in selected_cameras:
            item = nearest(image_streams[cam_idx], ref.t, max_sync_dt)
            if item is None:
                ok = False
                break
            synced_images[cam_idx] = item
        if not ok:
            continue

        vio = None
        left_hand = None
        right_hand = None
        if not rgb_calib_only:
            vio = nearest(vio_stream, ref.t, max_sync_dt)
            if vio is None:
                continue
            left_hand = nearest(hand_streams["left"], ref.t, max_sync_dt)
            right_hand = nearest(hand_streams["right"], ref.t, max_sync_dt)

        frame_name = f"{len(records):06d}"
        for cam_idx, item in synced_images.items():
            cv2.imwrite(
                str(rgb_dir / f"{frame_name}_camera{cam_idx}.jpg"),
                load_bgr(item.value),
            )

        pose_paths = {}
        if not rgb_calib_only:
            T_world_rig = vio.value
            for cam_idx in selected_cameras:
                calib = camera_infos[cam_idx]
                T_world_cam = T_world_rig @ calib.T_ref_cam
                pose_path = pose_dir / f"{frame_name}_T_world_camera{cam_idx}.npy"
                np.save(pose_path, T_world_cam)
                pose_paths[str(cam_idx)] = f"poses/{pose_path.name}"
            if left_hand is not None:
                np.save(hand_dir / f"{frame_name}_left.npy", left_hand.value)
            if right_hand is not None:
                np.save(hand_dir / f"{frame_name}_right.npy", right_hand.value)

        if make_depth:
            reference_bgr = load_bgr(synced_images[reference_camera].value)
            partner_bgr = load_bgr(synced_images[stereo_partner].value)
            depth = estimate_depth_sgbm(
                reference_bgr,
                partner_bgr,
                camera_infos[reference_camera],
                camera_infos[stereo_partner],
            )
            save_depth_png(depth_dir / f"{frame_name}_camera{reference_camera}.png", depth)

        if annotate_hands:
            for cam_idx, image_item in synced_images.items():
                T_world_rig = vio.value
                T_world_cam = T_world_rig @ camera_infos[cam_idx].T_ref_cam
                annotated = load_bgr(image_item.value).copy()
                if left_hand is not None:
                    uv, valid = project_points(left_hand.value, T_world_cam, camera_infos[cam_idx])
                    annotated = draw_hand(annotated, uv, valid, (255, 0, 0))
                if right_hand is not None:
                    uv, valid = project_points(right_hand.value, T_world_cam, camera_infos[cam_idx])
                    annotated = draw_hand(annotated, uv, valid, (0, 255, 255))
                cv2.imwrite(str(anno_dir / f"{frame_name}_camera{cam_idx}.jpg"), annotated)

        records.append(
            {
                "frame": frame_name,
                "timestamp": ref.t,
                "reference_camera": reference_camera,
                "stereo_partner": stereo_partner,
                "rgb": {
                    str(cam_idx): f"rgb/{frame_name}_camera{cam_idx}.jpg"
                    for cam_idx in selected_cameras
                },
                "depth": f"depth/{frame_name}_camera{reference_camera}.png" if make_depth else None,
                "T_world_camera": pose_paths if not rgb_calib_only else None,
                "left_hand": f"hands/{frame_name}_left.npy" if (left_hand is not None and not rgb_calib_only) else None,
                "right_hand": f"hands/{frame_name}_right.npy" if (right_hand is not None and not rgb_calib_only) else None,
                "annotated": {
                    str(cam_idx): f"annotated/{frame_name}_camera{cam_idx}.jpg"
                    for cam_idx in selected_cameras
                } if annotate_hands else None,
            }
        )
        if len(records) % 100 == 0:
            print(f"exported {len(records)} frames")
        if max_frames is not None and len(records) >= max_frames:
            break

    video_paths: dict[str, str] = {}
    written_video_fps: Optional[float] = None
    if make_videos:
        video_paths, written_video_fps = write_rgb_videos(
            rgb_dir,
            video_dir,
            selected_cameras,
            records,
            fps=video_fps,
        )

    metadata = {
        "source_mcap": str(mcap_path),
        "topics": topic_types,
        "reference_camera": reference_camera,
        "stereo_partner": stereo_partner,
        "cameras": selected_cameras,
        "num_frames": len(records),
        "rgb_calib_only": rgb_calib_only,
        "pose_source": (
            topic_types.get("pose_txt")
            if "pose_txt" in topic_types
            else (VIO_TOPIC if vio_stream else None)
        ),
        "num_pose_samples": len(vio_stream),
        "videos": video_paths,
        "video_fps": written_video_fps,
        "sync": {"stride": stride, "max_sync_dt": max_sync_dt},
        "coordinate_note": "T_b_c is treated as optical-camera to body. Per-camera pose is T_world_rig @ T_ref_cam; points in that camera frame project directly with K.",
    }
    (episode_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    with open(episode_dir / "frames.jsonl", "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")
    shutil.rmtree(cache_dir, ignore_errors=True)
    print(f"exported total {len(records)} frames")
    return episode_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mcap", type=Path)
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--episode-dir",
        type=Path,
        default=None,
        help=(
            "exact episode output directory; default: "
            "artifacts/recordings/<mcap-stem>/raw"
        ),
    )
    output_group.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "legacy parent output directory; the MCAP stem is appended. "
            "Prefer --episode-dir for an explicit layout."
        ),
    )
    parser.add_argument("--reference-camera", type=int, default=2)
    parser.add_argument("--stereo-partner", type=int, default=3)
    parser.add_argument("--cameras", type=int, nargs="+", default=None)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--max-sync-dt", type=float, default=0.02)
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--no-annotate", action="store_true")
    parser.add_argument("--rgb-calib-only", action="store_true")
    parser.add_argument(
        "--pose-txt",
        type=Path,
        default=None,
        help=(
            "external VIO trajectory; by default auto-detect "
            "<mcap-dir>/output/<mcap-stem>/pose.txt"
        ),
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument(
        "--video-fps",
        type=float,
        default=None,
        help="MP4 frame rate; by default infer it from exported timestamps",
    )
    args = parser.parse_args()
    rgb_calib_only = args.rgb_calib_only

    episode_dir = export_episode(
        args.mcap,
        args.output_dir,
        reference_camera=args.reference_camera,
        stereo_partner=args.stereo_partner,
        cameras=args.cameras,
        stride=args.stride,
        max_sync_dt=args.max_sync_dt,
        make_depth=not args.no_depth,
        annotate_hands=not args.no_annotate,
        rgb_calib_only=rgb_calib_only,
        pose_txt=args.pose_txt,
        max_frames=args.max_frames,
        make_videos=not args.no_video,
        video_fps=args.video_fps,
        episode_dir=args.episode_dir,
    )
    print(f"wrote {episode_dir}")


if __name__ == "__main__":
    main()
