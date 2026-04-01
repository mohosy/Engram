"""
Perception Node — bridges robot sensors to the Engram labeler.

Subscribes to camera RGB + depth topics, runs YOLOv8 + CLIP
at a throttled rate (2 Hz), transforms detections to map frame,
and publishes them for the memory node to store.
"""

import time
from typing import Optional

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image
from geometry_msgs.msg import PointStamped
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
import tf2_geometry_msgs

from engram.core.semantic_labeler import CameraIntrinsics, SemanticLabeler
from engram.core.models import Detection

# Rate limit: process at most this many frames per second
MAX_PROCESS_HZ = 2.0


class PerceptionNode(Node):
    """
    ROS2 node that detects and labels objects from camera feeds.

    Subscribes to:
        /camera/color/image_raw (sensor_msgs/Image)
        /camera/depth/image_raw (sensor_msgs/Image)
        /camera/color/camera_info (sensor_msgs/CameraInfo)

    Publishes to:
        /engram/detections (std_msgs/String) — JSON-encoded Detection list
    """

    def __init__(self):
        super().__init__("engram_perception")

        # Parameters
        self.declare_parameter("robot_id", "robot_1")
        self.declare_parameter("yolo_model", "yolov8n.pt")
        self.declare_parameter("confidence_threshold", 0.4)
        self.declare_parameter("process_rate_hz", 2.0)

        self._robot_id = self.get_parameter("robot_id").value
        self._process_interval = 1.0 / self.get_parameter("process_rate_hz").value

        # Core labeler (lazy-loads ML models on first frame)
        self._labeler = SemanticLabeler(
            yolo_model=self.get_parameter("yolo_model").value,
            confidence_threshold=self.get_parameter("confidence_threshold").value,
        )

        # CV bridge for ROS Image -> numpy
        self._bridge = CvBridge()

        # TF2 for camera -> map transform
        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        # Latest sensor data
        self._latest_rgb: Optional[np.ndarray] = None
        self._latest_depth: Optional[np.ndarray] = None
        self._intrinsics: Optional[CameraIntrinsics] = None
        self._last_process_time = 0.0

        # QoS for sensor topics (best effort for camera streams)
        sensor_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)

        # Subscribers
        self.create_subscription(
            Image, "/camera/color/image_raw",
            self._rgb_callback, sensor_qos,
        )
        self.create_subscription(
            Image, "/camera/depth/image_raw",
            self._depth_callback, sensor_qos,
        )
        self.create_subscription(
            CameraInfo, "/camera/color/camera_info",
            self._camera_info_callback, 10,
        )

        # Publisher
        self._detection_pub = self.create_publisher(String, "/engram/detections", 10)

        # Timer to process frames at controlled rate
        timer_period = 1.0 / MAX_PROCESS_HZ
        self.create_timer(timer_period, self._process_tick)

        self.get_logger().info(
            f"Engram Perception Node started (robot_id={self._robot_id})"
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _rgb_callback(self, msg: Image):
        self._latest_rgb = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def _depth_callback(self, msg: Image):
        self._latest_depth = self._bridge.imgmsg_to_cv2(
            msg, desired_encoding="passthrough"
        ).astype(np.float32)
        # Some simulators give depth in mm, convert to meters
        if self._latest_depth.max() > 100.0:
            self._latest_depth = self._latest_depth / 1000.0

    def _camera_info_callback(self, msg: CameraInfo):
        if self._intrinsics is None:
            K = msg.k
            self._intrinsics = CameraIntrinsics(
                fx=K[0], fy=K[4], cx=K[2], cy=K[5]
            )
            self.get_logger().info(
                f"Camera intrinsics received: fx={K[0]:.1f} fy={K[4]:.1f}"
            )

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------

    def _process_tick(self):
        """Called by timer — process latest frame if enough time has passed."""
        now = time.time()
        if now - self._last_process_time < self._process_interval:
            return

        if self._latest_rgb is None or self._latest_depth is None:
            return
        if self._intrinsics is None:
            return

        self._last_process_time = now

        # Get camera -> map transform
        transform = self._get_camera_to_map_transform()

        # Run perception pipeline
        detections = self._labeler.process_frame(
            rgb=self._latest_rgb,
            depth=self._latest_depth,
            intrinsics=self._intrinsics,
            robot_id=self._robot_id,
            transform_to_map=transform,
        )

        if detections:
            # Publish as JSON
            import json
            det_dicts = [d.dict() for d in detections]
            # Convert datetime to string for JSON
            for d in det_dicts:
                d["timestamp"] = str(d["timestamp"])
                d["position"] = d["position"]
                d["bbox"] = d["bbox"]
            msg = String()
            msg.data = json.dumps(det_dicts)
            self._detection_pub.publish(msg)

            labels = [d.label for d in detections]
            self.get_logger().info(
                f"Detected {len(detections)} objects: {labels}"
            )

    def _get_camera_to_map_transform(self) -> Optional[np.ndarray]:
        """Get 4x4 transform from camera_link to map frame."""
        try:
            trans = self._tf_buffer.lookup_transform(
                "map", "camera_link", rclpy.time.Time(),
            )
            # Convert to 4x4 matrix
            t = trans.transform.translation
            r = trans.transform.rotation

            # Quaternion to rotation matrix
            from scipy.spatial.transform import Rotation
            rot = Rotation.from_quat([r.x, r.y, r.z, r.w]).as_matrix()

            transform = np.eye(4)
            transform[:3, :3] = rot
            transform[:3, 3] = [t.x, t.y, t.z]
            return transform

        except Exception:
            # TF not available yet — return None (positions stay in camera frame)
            return None


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
