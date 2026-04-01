"""
Query Node — answers "where is X?" questions.

Exposes a ROS2 service that accepts natural language queries
and returns 3D object positions from memory. This is the node
that makes the demo work: call it with "red_mug", get a pose,
send it to Nav2.
"""

import json
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from geometry_msgs.msg import PoseStamped

from engram.core.memory_store import MemoryStore
from engram.core.models import MemoryQuery
from engram.core.semantic_labeler import SemanticLabeler


class QueryNode(Node):
    """
    ROS2 node that queries Engram memory.

    Subscribes to:
        /engram/query_request (std_msgs/String) — JSON query

    Publishes to:
        /engram/query_response (std_msgs/String) — JSON results
        /engram/goal_pose (geometry_msgs/PoseStamped) — Nav2 goal for top result
    """

    def __init__(self):
        super().__init__("engram_query")

        # Parameters
        self.declare_parameter("memory_dir", "./engram_memory")

        memory_dir = self.get_parameter("memory_dir").value

        # Core modules
        self._store = MemoryStore(persist_dir=memory_dir)
        self._labeler = SemanticLabeler()  # for text encoding

        # Subscriber for query requests
        self.create_subscription(
            String, "/engram/query_request",
            self._query_callback, 10,
        )

        # Publishers
        self._response_pub = self.create_publisher(
            String, "/engram/query_response", 10
        )
        self._goal_pub = self.create_publisher(
            PoseStamped, "/goal_pose", 10  # Nav2 goal topic
        )

        self.get_logger().info("Engram Query Node started")

    def _query_callback(self, msg: String):
        """Handle a memory query."""
        try:
            request = json.loads(msg.data)
            query_text = request.get("text", "")
            max_results = request.get("max_results", 5)
            navigate = request.get("navigate", False)  # auto-nav to top result
        except (json.JSONDecodeError, AttributeError):
            # Treat raw string as query text
            query_text = msg.data
            max_results = 5
            navigate = True

        self.get_logger().info(f"Query: '{query_text}'")

        # Encode query text with CLIP
        text_embedding = self._labeler.encode_text(query_text)

        # Search memory
        query = MemoryQuery(text=query_text, max_results=max_results)
        result = self._store.query(query, text_embedding=text_embedding)

        # Publish response
        response = {
            "query": query_text,
            "results": [
                {
                    "object_id": obj.object_id,
                    "label": obj.label,
                    "position": obj.position.to_tuple(),
                    "confidence": obj.confidence,
                    "seen_count": obj.seen_count,
                }
                for obj in result.objects
            ],
            "search_time_ms": result.search_time_ms,
        }
        response_msg = String()
        response_msg.data = json.dumps(response)
        self._response_pub.publish(response_msg)

        if result.objects:
            top = result.objects[0]
            self.get_logger().info(
                f"Top result: '{top.label}' at "
                f"({top.position.x:.2f}, {top.position.y:.2f}, {top.position.z:.2f}) "
                f"confidence={top.confidence:.2f}, seen={top.seen_count}x"
            )

            # Optionally send Nav2 goal
            if navigate:
                self._publish_nav_goal(top.position.x, top.position.y)
        else:
            self.get_logger().warn(f"No results for query: '{query_text}'")

    def _publish_nav_goal(self, x: float, y: float):
        """Publish a Nav2 goal pose to navigate to an object."""
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = x
        goal.pose.position.y = y
        goal.pose.position.z = 0.0
        # Default orientation (facing forward)
        goal.pose.orientation.w = 1.0

        self._goal_pub.publish(goal)
        self.get_logger().info(
            f"Nav2 goal published: ({x:.2f}, {y:.2f})"
        )


def main(args=None):
    rclpy.init(args=args)
    node = QueryNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
