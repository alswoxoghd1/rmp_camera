"""Record and summarize the already-running voxel distance experiment."""

from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("sensor_id", default_value="3", choices=["0", "1", "2", "3", "4"],
                             description="3=tof6_1_R, 0=all four sensors"),
        DeclareLaunchArgument("duration_sec", default_value="0.0",
                             description="0: stop with Ctrl+C; positive: automatically finish after seconds"),
        DeclareLaunchArgument("output_dir", default_value=str(
            Path.home() / "rb_ws/src/rmp_camera/experiment_records/proximity_distance")),
        DeclareLaunchArgument("status_topic", default_value="/rmp_camera/proximity_voxel_distance/status"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        Node(package="rmp_camera", executable="proximity_distance_analysis_node",
             name="proximity_distance_analysis_node", output="screen", parameters=[{
                 "sensor_id": ParameterValue(LaunchConfiguration("sensor_id"), value_type=int),
                 "duration_sec": ParameterValue(LaunchConfiguration("duration_sec"), value_type=float),
                 "output_dir": LaunchConfiguration("output_dir"),
                 "status_topic": LaunchConfiguration("status_topic"),
                 "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
             }]),
    ])
