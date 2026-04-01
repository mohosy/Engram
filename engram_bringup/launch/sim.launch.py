"""
Simulation Launch File — launches the full Engram stack in Gazebo.

This starts:
  1. Gazebo with the warehouse world
  2. TurtleBot3 robot with depth camera
  3. RTAB-Map for SLAM
  4. Nav2 for navigation
  5. Engram nodes (perception, memory, query)
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    # Paths — use ROS2 package share directory (works in installed workspace)
    engram_share = get_package_share_directory("engram")
    world_file = os.path.join(engram_share, "worlds", "warehouse.sdf")
    config_file = os.path.join(engram_share, "config", "engram_params.yaml")

    # TurtleBot3 model
    tb3_model = LaunchConfiguration("tb3_model", default="waffle")

    return LaunchDescription([
        # ---- Environment ----
        SetEnvironmentVariable("TURTLEBOT3_MODEL", "waffle"),

        DeclareLaunchArgument(
            "use_sim_time", default_value="true",
            description="Use simulation clock",
        ),

        # ---- Gazebo ----
        ExecuteProcess(
            cmd=[
                "gazebo", "--verbose", world_file,
                "-s", "libgazebo_ros_init.so",
                "-s", "libgazebo_ros_factory.so",
            ],
            output="screen",
        ),

        # ---- Spawn TurtleBot3 ----
        Node(
            package="gazebo_ros",
            executable="spawn_entity.py",
            arguments=[
                "-entity", "turtlebot3_waffle",
                "-topic", "robot_description",
                "-x", "0.0", "-y", "0.0", "-z", "0.01",
            ],
            output="screen",
        ),

        # ---- Robot State Publisher (for URDF/TF) ----
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                os.path.join(
                    get_package_share_directory("turtlebot3_gazebo"),
                    "launch",
                    "robot_state_publisher.launch.py",
                ),
            ]),
            launch_arguments={"use_sim_time": "true"}.items(),
        ),

        # ---- RTAB-Map (SLAM) ----
        Node(
            package="rtabmap_slam",
            executable="rtabmap",
            name="rtabmap",
            output="screen",
            parameters=[{
                "use_sim_time": True,
                "subscribe_depth": True,
                "subscribe_rgb": True,
                "subscribe_scan": True,
                "approx_sync": True,
                "frame_id": "base_footprint",
                "odom_frame_id": "odom",
                "queue_size": 10,
                # Use RGB-D SLAM
                "Rtabmap/DetectionRate": "2",
                "RGBD/NeighborLinkRefining": "true",
                "RGBD/OptimizeFromGraphEnd": "false",
            }],
            remappings=[
                ("rgb/image", "/camera/color/image_raw"),
                ("depth/image", "/camera/depth/image_raw"),
                ("rgb/camera_info", "/camera/color/camera_info"),
                ("scan", "/scan"),
                ("odom", "/odom"),
            ],
        ),

        # ---- Nav2 (Navigation) ----
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                os.path.join(
                    get_package_share_directory("nav2_bringup"),
                    "launch",
                    "navigation_launch.py",
                ),
            ]),
            launch_arguments={
                "use_sim_time": "true",
            }.items(),
        ),

        # ---- Engram Perception Node ----
        Node(
            package="engram",
            executable="perception_node",
            name="engram_perception",
            output="screen",
            parameters=[config_file, {"use_sim_time": True}],
        ),

        # ---- Engram Memory Node ----
        Node(
            package="engram",
            executable="memory_node",
            name="engram_memory",
            output="screen",
            parameters=[config_file, {"use_sim_time": True}],
        ),

        # ---- Engram Query Node ----
        Node(
            package="engram",
            executable="query_node",
            name="engram_query",
            output="screen",
            parameters=[config_file, {"use_sim_time": True}],
        ),
    ])
