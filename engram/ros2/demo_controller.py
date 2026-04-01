"""
Demo Controller — orchestrates the full Engram PoC demo.

Sequence:
  1. EXPLORE: Navigate to waypoints around the warehouse (robot sees objects)
  2. RETURN:  Navigate back to start position (0, 0)
  3. QUERY:   Ask memory "where is the cup?" — get 3D position
  4. NAVIGATE: Send Nav2 goal to the remembered position
  5. CONFIRM:  Robot arrives at the object. Demo complete.

This is the script that produces the PoC video.
"""

import json
import time
from enum import Enum, auto

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from nav_msgs.msg import Odometry
from action_msgs.msg import GoalStatus


class DemoState(Enum):
    WAITING = auto()
    EXPLORING = auto()
    RETURNING = auto()
    QUERYING = auto()
    NAVIGATING = auto()
    DONE = auto()


# Waypoints for exploration (visit areas where objects are placed)
EXPLORE_WAYPOINTS = [
    (-2.0, -2.0),   # Near shelf A (red cup)
    (2.0, -2.0),    # Near shelf B (bottle)
    (2.0, 2.0),     # Near work table
    (-1.0, 2.0),    # Near chair
    (0.5, 3.0),     # Near shelf C (backpack)
]

START_POSITION = (0.0, 0.0)
QUERY_TARGET = "cup"  # What we'll ask memory to find


class DemoController(Node):
    """
    Runs the Engram demo sequence autonomously.
    """

    def __init__(self):
        super().__init__("engram_demo_controller")

        self._state = DemoState.WAITING
        self._waypoint_index = 0
        self._nav_goal_active = False
        self._query_result = None

        # Publisher for Nav2 goals
        self._goal_pub = self.create_publisher(PoseStamped, "/goal_pose", 10)

        # Publisher for memory queries
        self._query_pub = self.create_publisher(String, "/engram/query_request", 10)

        # Subscriber for query responses
        self.create_subscription(
            String, "/engram/query_response",
            self._query_response_callback, 10,
        )

        # Subscriber for robot position (to know when we've arrived)
        self._current_x = 0.0
        self._current_y = 0.0
        self.create_subscription(Odometry, "/odom", self._odom_callback, 10)

        # Main loop timer
        self.create_timer(1.0, self._tick)

        # Start after a delay to let everything initialize
        self.create_timer(5.0, self._start_demo)
        self._started = False

        self.get_logger().info("=" * 60)
        self.get_logger().info("  ENGRAM AI — PoC Demo Controller")
        self.get_logger().info("=" * 60)
        self.get_logger().info("Waiting for systems to initialize...")

    def _start_demo(self):
        if not self._started:
            self._started = True
            self._state = DemoState.EXPLORING
            self.get_logger().info("")
            self.get_logger().info(">>> PHASE 1: EXPLORATION")
            self.get_logger().info("    Robot will visit waypoints and detect objects.")
            self.get_logger().info("")
            self._send_next_waypoint()

    def _odom_callback(self, msg: Odometry):
        self._current_x = msg.pose.pose.position.x
        self._current_y = msg.pose.pose.position.y

    def _query_response_callback(self, msg: String):
        try:
            self._query_result = json.loads(msg.data)
        except json.JSONDecodeError:
            pass

    def _tick(self):
        """Main state machine loop — called every second."""
        if self._state == DemoState.EXPLORING:
            self._handle_exploring()
        elif self._state == DemoState.RETURNING:
            self._handle_returning()
        elif self._state == DemoState.QUERYING:
            self._handle_querying()
        elif self._state == DemoState.NAVIGATING:
            self._handle_navigating()
        elif self._state == DemoState.DONE:
            pass

    # ------------------------------------------------------------------
    # State handlers
    # ------------------------------------------------------------------

    def _handle_exploring(self):
        """Check if robot reached current waypoint, send next."""
        if self._reached_goal():
            self._waypoint_index += 1
            if self._waypoint_index >= len(EXPLORE_WAYPOINTS):
                # All waypoints visited — return to start
                self.get_logger().info("")
                self.get_logger().info(">>> PHASE 2: RETURN TO START")
                self.get_logger().info("    All waypoints visited. Returning to origin.")
                self.get_logger().info("")
                self._state = DemoState.RETURNING
                self._send_nav_goal(START_POSITION[0], START_POSITION[1])
            else:
                self._send_next_waypoint()

    def _handle_returning(self):
        """Check if robot is back at start."""
        if self._reached_goal():
            self.get_logger().info("")
            self.get_logger().info(">>> PHASE 3: QUERY MEMORY")
            self.get_logger().info(f"    Asking Engram: 'Where is the {QUERY_TARGET}?'")
            self.get_logger().info("")
            self._state = DemoState.QUERYING
            self._query_result = None

            # Send query
            query_msg = String()
            query_msg.data = json.dumps({
                "text": QUERY_TARGET,
                "max_results": 1,
                "navigate": False,  # We'll navigate manually after seeing result
            })
            self._query_pub.publish(query_msg)

    def _handle_querying(self):
        """Wait for query response, then navigate to result."""
        if self._query_result is not None:
            results = self._query_result.get("results", [])
            if results:
                top = results[0]
                pos = top["position"]
                self.get_logger().info(
                    f"    Memory says: '{top['label']}' is at "
                    f"({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f})"
                )
                self.get_logger().info(
                    f"    Confidence: {top['confidence']:.2f}, "
                    f"Seen {top['seen_count']}x"
                )
                self.get_logger().info("")
                self.get_logger().info(">>> PHASE 4: NAVIGATE TO REMEMBERED OBJECT")
                self.get_logger().info(
                    f"    Navigating directly to the {QUERY_TARGET}..."
                )
                self.get_logger().info("")

                self._state = DemoState.NAVIGATING
                self._target_x = pos[0]
                self._target_y = pos[1]
                self._send_nav_goal(pos[0], pos[1])
            else:
                self.get_logger().warn(
                    f"No results for '{QUERY_TARGET}' — retrying..."
                )
                # Retry query
                query_msg = String()
                query_msg.data = json.dumps({
                    "text": QUERY_TARGET,
                    "max_results": 1,
                    "navigate": False,
                })
                self._query_pub.publish(query_msg)
                self._query_result = None

    def _handle_navigating(self):
        """Check if robot reached the remembered object."""
        if self._reached_goal():
            self.get_logger().info("")
            self.get_logger().info("=" * 60)
            self.get_logger().info("  DEMO COMPLETE!")
            self.get_logger().info("")
            self.get_logger().info(
                f"  Robot navigated directly to the {QUERY_TARGET}"
            )
            self.get_logger().info("  using ONLY its spatial memory — no searching.")
            self.get_logger().info("")
            self.get_logger().info("  This is Engram AI.")
            self.get_logger().info("=" * 60)
            self._state = DemoState.DONE

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _send_next_waypoint(self):
        wp = EXPLORE_WAYPOINTS[self._waypoint_index]
        self.get_logger().info(
            f"    Waypoint {self._waypoint_index + 1}/"
            f"{len(EXPLORE_WAYPOINTS)}: ({wp[0]:.1f}, {wp[1]:.1f})"
        )
        self._send_nav_goal(wp[0], wp[1])

    def _send_nav_goal(self, x: float, y: float):
        """Publish a Nav2 goal pose."""
        goal = PoseStamped()
        goal.header.frame_id = "map"
        goal.header.stamp = self.get_clock().now().to_msg()
        goal.pose.position.x = x
        goal.pose.position.y = y
        goal.pose.position.z = 0.0
        goal.pose.orientation.w = 1.0

        self._goal_pub.publish(goal)
        self._goal_x = x
        self._goal_y = y
        self._nav_goal_active = True

    def _reached_goal(self, threshold: float = 0.5) -> bool:
        """Check if robot is close enough to the current goal."""
        if not self._nav_goal_active:
            return False
        dx = self._current_x - self._goal_x
        dy = self._current_y - self._goal_y
        dist = (dx**2 + dy**2) ** 0.5
        if dist < threshold:
            self._nav_goal_active = False
            return True
        return False


def main(args=None):
    rclpy.init(args=args)
    node = DemoController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
