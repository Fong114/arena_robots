"""Identity of the Unitree humanoids and the z offset that puts their standing feet on the ground."""

from __future__ import annotations

import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml
from arena_robots import served_urdf
from arena_robots.Robot import RobotIdentifier, RobotView

TOLERANCE_M = 0.005

FEET = {
    "g1": (("left_ankle_roll_link", "right_ankle_roll_link"), "sphere"),
    "h1": (("left_ankle_link", "right_ankle_link"), "box"),
    "h1_2": (("left_ankle_roll_link", "right_ankle_roll_link"), "mesh"),
}


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm == 0.0 or angle == 0.0:
        return np.eye(3, dtype=float)
    ux, uy, uz = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    return np.array(
        [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy],
            [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux],
            [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c],
        ],
        dtype=float,
    )


def _transform(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = _rpy_matrix(*rpy)
    mat[:3, 3] = xyz
    return mat


def _parse_vec(text: str | None) -> tuple[float, float, float]:
    parts = [float(v) for v in (text or "0 0 0").split()]
    return (parts[0], parts[1], parts[2])


def _stl_vertices(path: Path) -> np.ndarray:
    """The triangle vertices of a binary STL file, as an (n, 3) array."""
    data = path.read_bytes()
    count = struct.unpack("<I", data[80:84])[0]
    records = np.frombuffer(data[84 : 84 + count * 50], dtype=np.dtype([("normal", "<3f4"), ("vertices", "<9f4"), ("attr", "<H")]))
    return records["vertices"].reshape(-1, 3).astype(float)


def _collision_lowest_z(geometry: ET.Element, col_tf: np.ndarray) -> float:
    """Lowest world z of a sphere's pole, a box's bottom-face center or a mesh's vertices."""
    sphere = geometry.find("sphere")
    if sphere is not None:
        return float(col_tf[2, 3]) - float(sphere.get("radius", "0"))
    box = geometry.find("box")
    if box is not None:
        lowest = -float(box.get("size", "0 0 0").split()[2]) / 2.0
        return float((col_tf @ np.array([0.0, 0.0, lowest, 1.0], dtype=float))[2])
    mesh = geometry.find("mesh")
    assert mesh is not None, f"unexpected foot collision geometry {geometry!r}"
    path = Path(str(mesh.get("filename")).removeprefix("file://"))
    if not path.is_file():
        pytest.skip(f"foot mesh {path.name} is not available, initialize the mesh submodules to run this check")
    vertices = _stl_vertices(path)
    return float((col_tf @ np.hstack([vertices, np.ones((len(vertices), 1))]).T).T[:, 2].min())


def _standing_urdf(view: RobotView, foot_geometry: str) -> ET.Element:
    if foot_geometry == "mesh":
        return ET.fromstring(served_urdf.serve(view, {}).description)
    return ET.fromstring(view.caps.rendered_urdf())


@pytest.mark.parametrize("robot", FEET)
def test_identity_and_standing_z_offset(robot: str) -> None:
    pytest.importorskip("xacro", reason="xacro CLI required to render URDF")
    view = RobotIdentifier(robot).resolve_sync()
    params = yaml.safe_load((view.caps.robot_dir / "model_params.yaml").read_text())
    assert params["robot_model"] == robot
    assert params["base_frame"] == "pelvis"
    z_offset = float(params["z_offset"])

    feet, foot_geometry = FEET[robot]
    root = _standing_urdf(view, foot_geometry)
    initial_q: dict[str, float] = {}
    for control in root.findall("ros2_control"):
        for joint in control.findall("joint"):
            name = joint.get("name", "")
            for state in joint.findall("state_interface"):
                if state.get("name") == "position":
                    for param in state.findall("param"):
                        if param.get("name") == "initial_value" and param.text:
                            initial_q[name] = float(param.text)

    children_by_link: dict[str, tuple[str, np.ndarray]] = {}
    for joint in root.findall("joint"):
        parent = joint.find("parent").get("link")
        child = joint.find("child").get("link")
        origin = joint.find("origin")
        xyz = _parse_vec(origin.get("xyz") if origin is not None else None)
        rpy = _parse_vec(origin.get("rpy") if origin is not None else None)
        tf = _transform(xyz, rpy)
        if joint.get("type") in {"revolute", "continuous"}:
            axis_el = joint.find("axis")
            axis = np.array(_parse_vec(axis_el.get("xyz") if axis_el is not None else "1 0 0"), dtype=float)
            rot = np.eye(4, dtype=float)
            rot[:3, :3] = _axis_angle_matrix(axis, initial_q.get(joint.get("name", ""), 0.0))
            tf = tf @ rot
        children_by_link[child] = (parent, tf)

    def link_pose(link_name: str) -> np.ndarray:
        pose = np.eye(4, dtype=float)
        cur = link_name
        while cur != "pelvis":
            parent, tf = children_by_link[cur]
            pose = tf @ pose
            cur = parent
        return pose

    min_foot_z = float("inf")
    for foot in feet:
        pose = link_pose(foot)
        link_el = next(el for el in root.findall("link") if el.get("name") == foot)
        for col in link_el.findall("collision"):
            geometry = col.find("geometry")
            assert geometry is not None and geometry.find(foot_geometry) is not None
            origin = col.find("origin")
            xyz = _parse_vec(origin.get("xyz") if origin is not None else None)
            rpy = _parse_vec(origin.get("rpy") if origin is not None else None)
            min_foot_z = min(min_foot_z, _collision_lowest_z(geometry, pose @ _transform(xyz, rpy)))

    assert math.isfinite(min_foot_z)
    assert abs(z_offset + min_foot_z) <= TOLERANCE_M
