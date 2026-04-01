"""
Demo Launch File — runs the full PoC demo.

Launches the simulation stack, then runs the demo controller
that orchestrates: explore → return to start → query → navigate to object.

Usage:
    ros2 launch engram_bringup demo.launch.py
"""

import os

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    engram_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sim_launch = os.path.join(engram_dir, "engram_bringup", "launch", "sim.launch.py")

    return LaunchDescription([
        # Start the full simulation stack
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(sim_launch),
        ),

        # Wait 15 seconds for everything to come up, then run the demo
        TimerAction(
            period=15.0,
            actions=[
                Node(
                    package="engram",
                    executable="demo_controller",
                    name="engram_demo",
                    output="screen",
                    parameters=[{"use_sim_time": True}],
                ),
            ],
        ),
    ])
