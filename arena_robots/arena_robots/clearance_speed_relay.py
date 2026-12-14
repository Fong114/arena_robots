"""Turn the collision detector's clearance zone into nav2's controller `speed_limit`."""

from __future__ import annotations

import rclpy
from arena_rclpy_mixins.params import Param, Range, declare
from arena_rclpy_mixins.spin import spin_node
from nav2_msgs.msg import CollisionDetectorState, SpeedLimit
from rclpy.node import Node

NO_SPEED_LIMIT = 0.0
_REFRESH_EVERY = 10


class ClearanceSpeedRelay(Node):
    def __init__(self) -> None:
        super().__init__("clearance_speed_relay")
        self._zone = declare(self, Param[str]("zone", "ClearanceZone", "Polygon of the collision detector whose obstacles slow the controller."))
        self._percentage = declare(self, Param[float]("limit_percentage", 100.0, "Speed limit while the zone holds an obstacle, in percent of the controller's top speed.", constraint=Range(lo=0.0, hi=100.0, lo_open=True)))
        self._release_after = declare(self, Param[int]("release_after", 10, "Consecutive clear detector messages after which the limit is lifted.", constraint=Range(lo=1)))
        self._clear = self._release_after.value
        self._limited = False
        self._messages = 0
        self._pub = self.create_publisher(SpeedLimit, "speed_limit", 1)
        self.create_subscription(CollisionDetectorState, "collision_detector_state", self._on_state, 1)

    def _on_state(self, msg: CollisionDetectorState) -> None:
        zone = self._zone.value
        polygons = list(msg.polygons)
        if zone not in polygons:
            return
        self._clear = 0 if list(msg.detections)[polygons.index(zone)] else self._clear + 1
        limited = self._clear < self._release_after.value
        if limited != self._limited or self._messages % _REFRESH_EVERY == 0:
            self._pub.publish(SpeedLimit(percentage=True, speed_limit=self._percentage.value if limited else NO_SPEED_LIMIT))
        self._limited = limited
        self._messages += 1


def main() -> None:
    rclpy.init()
    node = ClearanceSpeedRelay()
    try:
        spin_node(node)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
