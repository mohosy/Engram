#!/bin/bash
set -e

# Source ROS2 and workspace
source /opt/ros/humble/setup.bash
source /engram_ws/install/setup.bash

echo ""
echo "============================================"
echo "  Engram AI — Development Environment"
echo "  ROS2 Humble | Gazebo | Nav2 | RTAB-Map"
echo "============================================"
echo ""
echo "Quick commands:"
echo "  Run demo:     ros2 launch engram demo.launch.py"
echo "  Run sim:      ros2 launch engram sim.launch.py"
echo "  Run tests:    cd /engram_ws/src/engram && pytest tests/"
echo "  Query memory: ros2 topic pub /engram/query_request std_msgs/String \"data: 'cup'\""
echo ""

exec "$@"
