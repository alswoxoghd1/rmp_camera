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
    default_config = str(package_dir / "config" / "proximity_esdf_bearing.yaml")
    default_urdf = str(package_dir / "urdf" / "rb10_1300e.urdf")
    return LaunchDescription(
        [
            DeclareLaunchArgument("config_file", default_value=default_config),
            DeclareLaunchArgument("urdf_path", default_value=default_urdf),
            DeclareLaunchArgument(
                "joint_state_topic", default_value="/rmp_camera/joint_states_urdf"
            ),
            DeclareLaunchArgument("run_robot_tf", default_value="true"),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="proximity_robot_state_publisher",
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
                executable="proximity_esdf_bearing_node",
                name="proximity_esdf_bearing_node",
                output="screen",
                parameters=[LaunchConfiguration("config_file")],
            ),
        ]
    )
