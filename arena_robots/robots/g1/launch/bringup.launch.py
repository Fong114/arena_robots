"""G1 bringup: policy-agnostic locomotion/WBC runner and gravity-aligned planar scan projector."""

from __future__ import annotations

from arena_robots.legged_bringup import legged_bringup_description
from launch import LaunchDescription


def generate_launch_description() -> LaunchDescription:
    return legged_bringup_description("g1")
