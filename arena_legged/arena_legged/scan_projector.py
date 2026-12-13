"""Gravity-aligned 3D PointCloud2 -> 2D LaserScan projector for legged robots."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
from sensor_msgs.msg import Imu, LaserScan, PointCloud2


@dataclass(frozen=True, slots=True)
class ProjectorConfig:
    """Configuration for 3D point cloud to planar LaserScan projection."""

    num_beams: int = 1080
    range_min: float = 0.1
    range_max: float = 40.0
    z_min: float = 0.10
    z_max: float = 1.40
    imu_max_age_s: float = 0.10
    frame_id: str = "pelvis"


_DEFAULT_CONFIG = ProjectorConfig()


def _quat_to_roll_pitch(w: float, x: float, y: float, z: float) -> tuple[float, float]:
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    return roll, pitch


def _roll_pitch_matrix(roll: float, pitch: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array(
        [
            [cp, sp * sr, sp * cr],
            [0.0, cr, -sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def extract_xyz(cloud: PointCloud2) -> np.ndarray:
    """Extract (N, 3) float64 XYZ points from a PointCloud2 message."""
    offsets = {f.name: f.offset for f in cloud.fields}
    layout = np.dtype({"names": ["x", "y", "z"], "formats": ["<f4"] * 3, "offsets": [offsets["x"], offsets["y"], offsets["z"]], "itemsize": cloud.point_step})
    raw = np.frombuffer(bytes(cloud.data), dtype=layout, count=cloud.width * cloud.height)
    pts = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)
    finite = np.all(np.isfinite(pts), axis=1)
    return pts[finite]


def project_points(
    points_xyz: np.ndarray,
    imu_quat_wxyz: tuple[float, float, float, float],
    base_height: float,
    cfg: ProjectorConfig = _DEFAULT_CONFIG,
    sensor_to_base_rot: np.ndarray | None = None,
    sensor_to_base_trans: np.ndarray | None = None,
) -> np.ndarray:
    """Level 3D points with IMU roll/pitch, keep z in [z_min, z_max], and bin into 1080 beams."""
    pts = np.asarray(points_xyz, dtype=np.float64)
    if pts.size == 0:
        return np.full(cfg.num_beams, cfg.range_max, dtype=np.float32)

    if sensor_to_base_rot is not None:
        pts = pts @ sensor_to_base_rot.T
    if sensor_to_base_trans is not None:
        pts = pts + sensor_to_base_trans

    roll, pitch = _quat_to_roll_pitch(*imu_quat_wxyz)
    rot_rp = _roll_pitch_matrix(roll, pitch)
    level = pts @ rot_rp.T

    z_above_floor = level[:, 2] + base_height
    keep = (z_above_floor >= cfg.z_min) & (z_above_floor <= cfg.z_max)
    level = level[keep]

    ranges = np.full(cfg.num_beams, cfg.range_max, dtype=np.float32)
    if level.shape[0] == 0:
        return ranges

    dist = np.hypot(level[:, 0], level[:, 1])
    valid = (dist >= cfg.range_min) & (dist <= cfg.range_max)
    if not np.any(valid):
        return ranges

    level = level[valid]
    dist = dist[valid].astype(np.float32)
    angles = np.arctan2(level[:, 1], level[:, 0]) % (2.0 * math.pi)
    inc = (2.0 * math.pi) / cfg.num_beams
    idx = np.floor(angles / inc).astype(np.int64) % cfg.num_beams
    np.minimum.at(ranges, idx, dist)
    return ranges


class ScanProjectorBuffer:
    """IMU-paired PointCloud2 -> LaserScan converter that drops clouds without a timely IMU."""

    def __init__(self, cfg: ProjectorConfig = _DEFAULT_CONFIG) -> None:
        self.cfg = cfg
        self._imus: deque[tuple[float, tuple[float, float, float, float]]] = deque(maxlen=256)
        self.dropped_no_imu: int = 0

    def push_imu(self, msg: Imu) -> None:
        """Buffer a timestamped IMU orientation sample."""
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        quat = (msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z)
        self._imus.append((t, quat))

    def project(
        self,
        cloud: PointCloud2,
        base_height: float,
        sensor_to_base_rot: np.ndarray | None = None,
        sensor_to_base_trans: np.ndarray | None = None,
    ) -> LaserScan | None:
        """Level cloud with closest IMU orientation within imu_max_age_s and project to LaserScan."""
        t_cloud = cloud.header.stamp.sec + cloud.header.stamp.nanosec * 1e-9
        best_quat: tuple[float, float, float, float] | None = None
        best_dt = float("inf")
        for t_imu, quat in self._imus:
            dt = abs(t_cloud - t_imu)
            if dt < best_dt:
                best_dt = dt
                best_quat = quat

        if best_quat is None or best_dt > self.cfg.imu_max_age_s:
            self.dropped_no_imu += 1
            return None

        pts = extract_xyz(cloud)
        ranges = project_points(
            pts,
            best_quat,
            base_height,
            self.cfg,
            sensor_to_base_rot=sensor_to_base_rot,
            sensor_to_base_trans=sensor_to_base_trans,
        )
        scan = LaserScan()
        scan.header.stamp = cloud.header.stamp
        scan.header.frame_id = self.cfg.frame_id
        inc = (2.0 * math.pi) / self.cfg.num_beams
        scan.angle_min = 0.0
        scan.angle_max = 2.0 * math.pi - inc
        scan.angle_increment = inc
        scan.range_min = self.cfg.range_min
        scan.range_max = self.cfg.range_max
        scan.ranges = ranges.tolist()
        return scan


def _quat_to_mat(w: float, x: float, y: float, z: float) -> np.ndarray:
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def main(args: list[str] | None = None) -> None:
    """Run the ROS 2 scan_projector node."""
    import rclpy
    import tf2_ros
    from arena_rclpy_mixins.params import declare
    from rclpy.node import Node
    from rclpy.time import Time

    from arena_legged.params import ScanProjectorParams

    rclpy.init(args=args)
    node = Node("scan_projector")
    base_frame = declare(node, ScanProjectorParams.BASE_FRAME).value
    odom_frame = declare(node, ScanProjectorParams.ODOM_FRAME).value
    default_height = declare(node, ScanProjectorParams.DEFAULT_BASE_HEIGHT).value
    imu_topic = declare(node, ScanProjectorParams.IMU_TOPIC).value
    cloud_topic = declare(node, ScanProjectorParams.CLOUD_TOPIC).value
    scan_topic = declare(node, ScanProjectorParams.SCAN_TOPIC).value

    buf = ScanProjectorBuffer(ProjectorConfig(frame_id=base_frame))
    tf_buffer = tf2_ros.Buffer()
    tf2_ros.TransformListener(tf_buffer, node)
    pub_scan = node.create_publisher(LaserScan, scan_topic, 10)

    def _on_cloud(msg: PointCloud2) -> None:
        base_height = default_height
        try:
            tf_odom = tf_buffer.lookup_transform(odom_frame, base_frame, Time())
            base_height = float(tf_odom.transform.translation.z)
        except tf2_ros.TransformException:
            pass
        rot = None
        trans = None
        src_frame = msg.header.frame_id
        if src_frame and src_frame != base_frame:
            try:
                tf_sb = tf_buffer.lookup_transform(base_frame, src_frame, Time())
                q = tf_sb.transform.rotation
                t = tf_sb.transform.translation
                rot = _quat_to_mat(q.w, q.x, q.y, q.z)
                trans = np.array([t.x, t.y, t.z], dtype=np.float64)
            except tf2_ros.TransformException as exc:
                node.get_logger().warning(f"no {base_frame} <- {src_frame} transform, cloud dropped: {exc}", throttle_duration_sec=10.0)
                return
        scan = buf.project(msg, base_height, sensor_to_base_rot=rot, sensor_to_base_trans=trans)
        if scan is not None:
            pub_scan.publish(scan)

    node.create_subscription(Imu, imu_topic, buf.push_imu, 50)
    node.create_subscription(PointCloud2, cloud_topic, _on_cloud, 10)
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
