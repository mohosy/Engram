"""
Memory Node — stores detections into persistent memory.

The only node that writes to the database. Subscribes to
detections from the perception node and stores them via
the MemoryStore.
"""

import json

import rclpy
from rclpy.node import Node
from std_msgs.msg import String

from engram.core.memory_store import MemoryStore
from engram.core.models import BoundingBox2D, Detection, Position3D
from engram.core.spatial_index import SpatialIndex


class MemoryNode(Node):
    """
    ROS2 node that persists object detections to the Engram memory store.

    Subscribes to:
        /engram/detections (std_msgs/String) — JSON-encoded detections

    Publishes to:
        /engram/memory_events (std_msgs/String) — memory update events
    """

    def __init__(self):
        super().__init__("engram_memory")

        # Parameters
        self.declare_parameter("memory_dir", "./engram_memory")

        memory_dir = self.get_parameter("memory_dir").value

        # Core memory store
        self._store = MemoryStore(persist_dir=memory_dir)
        self._spatial = SpatialIndex()
        self._spatial.rebuild(self._store.get_all_objects())

        # Subscriber
        self.create_subscription(
            String, "/engram/detections",
            self._detection_callback, 10,
        )

        # Publisher for memory events
        self._event_pub = self.create_publisher(String, "/engram/memory_events", 10)

        # Periodic stats logging
        self.create_timer(10.0, self._log_stats)

        self.get_logger().info(
            f"Engram Memory Node started — {self._store.get_object_count()} "
            f"objects loaded from {memory_dir}"
        )

    @property
    def store(self) -> MemoryStore:
        return self._store

    @property
    def spatial(self) -> SpatialIndex:
        return self._spatial

    def _detection_callback(self, msg: String):
        """Process incoming detections and store them."""
        try:
            det_dicts = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().error("Invalid JSON in detection message")
            return

        for d in det_dicts:
            detection = Detection(
                label=d["label"],
                confidence=d["confidence"],
                bbox=BoundingBox2D(**d["bbox"]),
                position=Position3D(**d["position"]),
                embedding=d["embedding"],
                robot_id=d.get("robot_id", "default"),
            )

            obj = self._store.store_detection(detection)

            # Publish memory event
            event = json.dumps({
                "event": "object_stored",
                "object_id": obj.object_id,
                "label": obj.label,
                "position": obj.position.to_tuple(),
                "seen_count": obj.seen_count,
            })
            event_msg = String()
            event_msg.data = event
            self._event_pub.publish(event_msg)

        # Rebuild spatial index after new detections
        self._spatial.rebuild(self._store.get_all_objects())

    def _log_stats(self):
        """Periodically log memory statistics."""
        count = self._store.get_object_count()
        if count > 0:
            objects = self._store.get_all_objects()
            labels = set(obj.label for obj in objects)
            self.get_logger().info(
                f"Memory: {count} objects — labels: {sorted(labels)}"
            )


def main(args=None):
    rclpy.init(args=args)
    node = MemoryNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
