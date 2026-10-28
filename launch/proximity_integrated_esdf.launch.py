"""Compare new range messages against existing static and dynamic 3D ESDFs."""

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
        DeclareLaunchArgument("config_file", default_value=str(
            package_dir / "config" / "proximity_integrated_esdf.yaml")),
        DeclareLaunchArgument("comparison_rate_hz", default_value="5.0",
                             description="Total query limit across all four sensors"),
        DeclareLaunchArgument("run_robot_tf", default_value="true"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("urdf_path", default_value=str(package_dir / "urdf" / "rb10_1300e.urdf")),
        DeclareLaunchArgument("joint_state_topic", default_value="/rmp_camera/joint_states_urdf"),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             name="proximity_integrated_robot_state_publisher",
             parameters=[{"robot_description": ParameterValue(
                 Command(["cat ", LaunchConfiguration("urdf_path")]), value_type=str),
                 "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}],
             remappings=[("/joint_states", LaunchConfiguration("joint_state_topic"))],
             condition=IfCondition(LaunchConfiguration("run_robot_tf"))),
        Node(package="rmp_camera", executable="proximity_integrated_esdf_node",
             name="proximity_integrated_esdf_node", output="screen",
             parameters=[LaunchConfiguration("config_file"), {
                 "comparison_rate_hz": ParameterValue(LaunchConfiguration("comparison_rate_hz"), value_type=float),
                 "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}]),
    ])
