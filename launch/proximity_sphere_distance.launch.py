"""Distance-only validation of proximity ranges against fused obstacle spheres."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    package_dir = Path(get_package_share_directory("rmp_camera"))
    return LaunchDescription([
        DeclareLaunchArgument(
            "config_file", default_value=str(package_dir / "config" /
                                             "proximity_sphere_distance.yaml")
        ),
        DeclareLaunchArgument(
            "urdf_path", default_value=str(package_dir / "urdf" / "rb10_1300e.urdf")
        ),
        DeclareLaunchArgument(
            "joint_state_topic", default_value="/rmp_camera/joint_states_urdf"
        ),
        DeclareLaunchArgument("run_robot_tf", default_value="true"),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="proximity_sphere_robot_state_publisher",
            parameters=[{
                "robot_description": ParameterValue(
                    Command(["cat ", LaunchConfiguration("urdf_path")]),
                    value_type=str,
                ),
            }],
            remappings=[("/joint_states", LaunchConfiguration("joint_state_topic"))],
            condition=IfCondition(LaunchConfiguration("run_robot_tf")),
        ),
        Node(
            package="rmp_camera",
            executable="proximity_sphere_distance_node",
            name="proximity_sphere_distance_node",
            output="screen",
            parameters=[LaunchConfiguration("config_file")],
        ),
    ])
