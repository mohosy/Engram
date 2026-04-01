"""ROS2 package setup for Engram AI."""

from setuptools import find_packages, setup

package_name = "engram"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/engram"]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/launch", [
            "engram_bringup/launch/sim.launch.py",
            "engram_bringup/launch/demo.launch.py",
        ]),
        ("share/" + package_name + "/config", [
            "engram_bringup/config/engram_params.yaml",
        ]),
        ("share/" + package_name + "/worlds", [
            "simulation/worlds/warehouse.sdf",
        ]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Engram AI",
    maintainer_email="dev@engram.ai",
    description="Spatial memory engine for robot fleets",
    license="Proprietary",
    entry_points={
        "console_scripts": [
            "perception_node = engram.ros2.perception_node:main",
            "memory_node = engram.ros2.memory_node:main",
            "query_node = engram.ros2.query_node:main",
            "demo_controller = engram.ros2.demo_controller:main",
        ],
    },
)
