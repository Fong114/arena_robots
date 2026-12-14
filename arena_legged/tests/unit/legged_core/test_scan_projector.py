"""Gravity-aligned scan projection and missing-IMU drop."""

from __future__ import annotations

import math
import struct

import pytest
from arena_legged.scan_projector import ProjectorConfig, ScanProjectorBuffer, extract_xyz
from sensor_msgs.msg import Imu, PointCloud2, PointField


def _make_cloud(pts: list[tuple[float, float, float]], sec: int, nanosec: int) -> PointCloud2:
    msg = PointCloud2()
    msg.header.stamp.sec = sec
    msg.header.stamp.nanosec = nanosec
    msg.header.frame_id = "pelvis"
    msg.height = 1
    msg.width = len(pts)
    msg.point_step = 12
    msg.row_step = 12 * len(pts)
    msg.is_dense = True
    msg.fields = [
        PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
    ]
    msg.data = b"".join(struct.pack("<fff", x, y, z) for x, y, z in pts)
    return msg


def _make_imu(roll: float, pitch: float, sec: int, nanosec: int) -> Imu:
    imu = Imu()
    imu.header.stamp.sec = sec
    imu.header.stamp.nanosec = nanosec
    imu.header.frame_id = "imu_sensor_link"
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    imu.orientation.w = cr * cp
    imu.orientation.x = sr * cp
    imu.orientation.y = cr * sp
    imu.orientation.z = -sr * sp
    return imu


def test_empty_floor_and_wall_with_10_deg_tilt() -> None:
    cfg = ProjectorConfig()
    buf = ScanProjectorBuffer(cfg)
    base_h = 0.784

    floor_cloud = _make_cloud([(3.0, 0.0, -base_h)], 1, 0)
    assert buf.project(floor_cloud, base_h) is None
    assert buf.dropped_no_imu == 1

    pitch = math.radians(10.0)
    buf.push_imu(_make_imu(0.0, pitch, 1, 100_000_000))
    cp, sp = math.cos(pitch), math.sin(pitch)
    xf = 3.0 * cp - (-base_h) * sp
    zf = 3.0 * sp + (-base_h) * cp
    xw = 5.0 * cp - (0.5 - base_h) * sp
    zw = 5.0 * sp + (0.5 - base_h) * cp

    only_floor = _make_cloud([(xf, 0.0, zf)], 1, 100_000_000)
    scan_floor = buf.project(only_floor, base_h)
    assert scan_floor is not None
    assert len(scan_floor.ranges) == 1080
    assert all(r == pytest.approx(cfg.range_max) for r in scan_floor.ranges)

    wall_cloud = _make_cloud([(xf, 0.0, zf), (xw, 0.0, zw)], 1, 100_000_000)
    scan_wall = buf.project(wall_cloud, base_h)
    assert scan_wall is not None
    assert scan_wall.ranges[0] == pytest.approx(5.0, abs=0.05)


def test_points_are_read_at_their_field_offsets_and_non_finite_ones_dropped() -> None:
    pts = [(1.0, -2.0, 0.5), (math.nan, 0.0, 0.0), (3.25, 4.5, -1.0)]
    msg = PointCloud2()
    msg.height = 1
    msg.width = len(pts)
    msg.point_step = 20
    msg.row_step = 20 * len(pts)
    msg.fields = [
        PointField(name="intensity", offset=0, datatype=PointField.FLOAT32, count=1),
        PointField(name="x", offset=4, datatype=PointField.FLOAT32, count=1),
        PointField(name="y", offset=8, datatype=PointField.FLOAT32, count=1),
        PointField(name="z", offset=12, datatype=PointField.FLOAT32, count=1),
    ]
    msg.data = b"".join(struct.pack("<ffffI", 7.0, x, y, z, 0xFFFFFFFF) for x, y, z in pts)
    assert extract_xyz(msg).tolist() == [[1.0, -2.0, 0.5], [3.25, 4.5, -1.0]]
