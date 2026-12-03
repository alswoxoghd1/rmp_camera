"""Continuous voxel distances, optional sensor TF publisher and dedicated RViz."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from rmp_camera.launch_guard import hold_single_launch


def _guard_launch(context):
    hold_single_launch("proximity_distance")
    return []


def _distance_node(context):
    hold_single_launch("proximity_distance")
    parameters = [LaunchConfiguration("config_file"), {
        name: ParameterValue(LaunchConfiguration(name), value_type=float)
        for name in ("distance_rate_hz", "static_query_rate_hz", "robot_radius_shrink_m",
                     "huber_local_radius_m", "huber_delta_m", "huber_region_match_distance_m",
                     "huber_switch_margin_m", "huber_track_max_gap_s", "max_dynamic_cloud_age_s")
    }, {"min_component_voxels": ParameterValue(
            LaunchConfiguration("min_component_voxels"), value_type=int),
        "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool),
        "use_point_representatives": ParameterValue(
            LaunchConfiguration("use_point_representatives"), value_type=bool),
        "cloud_distance_method": ParameterValue(
            LaunchConfiguration("cloud_distance_method"), value_type=str),
        "huber_min_points": ParameterValue(
            LaunchConfiguration("huber_min_points"), value_type=int),
        "huber_track_region": ParameterValue(
            LaunchConfiguration("huber_track_region"), value_type=bool),
        "huber_switch_frames": ParameterValue(
            LaunchConfiguration("huber_switch_frames"), value_type=int)}]
    search_half_fov_deg = LaunchConfiguration("search_half_fov_deg").perform(context).strip()
    if search_half_fov_deg:
        parameters.append({"search_half_fov_deg": float(search_half_fov_deg)})
    fusion_mode = LaunchConfiguration("fusion_mode").perform(context).strip()
    if fusion_mode:
        parameters.append({"fusion_mode": fusion_mode})
    fusion_delay_ticks = LaunchConfiguration("fusion_delay_ticks").perform(context)
    if fusion_delay_ticks:
        parameters.append({"fusion_delay_ticks": int(fusion_delay_ticks)})
    source = LaunchConfiguration("range_source").perform(context)
    depth_topic = LaunchConfiguration("depth_topic").perform(context).strip()
    if depth_topic:
        parameters.append({"depth_topic": depth_topic})
    parameters.append({'target_tracking_enabled': ParameterValue(
        LaunchConfiguration('target_tracking_enabled'), value_type=bool)})
    parameters.append({'target_motion_enabled': ParameterValue(
        LaunchConfiguration('target_motion_enabled'), value_type=bool)})
    parameters.append({key: ParameterValue(LaunchConfiguration(key), value_type=float)
                       for key in ('target_jump_threshold_m', 'target_jump_wait_s',
                                   'target_forget_after_s', 'target_tf_gap_grace_s',
                                   'target_motion_max_gap_s', 'target_motion_max_speed_mps',
                                   'target_motion_tolerance_m')})
    if source != "config":
        parameters.append({"range_topics": [f"/{source}_distance{i}" for i in range(1, 5)]})
    return [Node(package="rmp_camera", executable="proximity_voxel_distance_node",
                 name="proximity_voxel_distance_node", output="screen", parameters=parameters)]


def generate_launch_description():
    package_dir = Path(get_package_share_directory("rmp_camera"))
    return LaunchDescription([
        DeclareLaunchArgument("config_file", default_value=str(
            package_dir / "config" / "proximity_voxel_distance.yaml")),
        DeclareLaunchArgument("range_source", default_value="config",
                             choices=["config", "proximity", "tof"],
                             description="config: YAML range_topics; proximity/tof: distance1..4 topics"),
        DeclareLaunchArgument("depth_topic", default_value="",
                             description="Optional current-depth freshness topic; empty uses YAML"),
        DeclareLaunchArgument('target_tracking_enabled', default_value='true'),
        DeclareLaunchArgument('target_jump_threshold_m', default_value='0.10'),
        DeclareLaunchArgument('target_jump_wait_s', default_value='0.8'),
        DeclareLaunchArgument('target_forget_after_s', default_value='1.0'),
        DeclareLaunchArgument('target_motion_enabled', default_value='true'),
        DeclareLaunchArgument('target_motion_max_gap_s', default_value='0.4'),
        DeclareLaunchArgument('target_motion_max_speed_mps', default_value='1.5'),
        DeclareLaunchArgument('target_motion_tolerance_m', default_value='0.05'),
        DeclareLaunchArgument('target_tf_gap_grace_s', default_value='0.2',
                             description='Preserve pending confirmations across short TF-only outages; 0 disables'),
        DeclareLaunchArgument("distance_rate_hz", default_value="20.0"),
        DeclareLaunchArgument("search_half_fov_deg", default_value="",
                             description="Override the forward vision search cone half-angle in degrees (0, 90]"),
        DeclareLaunchArgument("fusion_mode", default_value="",
                             choices=["", "causal", "delayed"],
                             description="Override the sensor fusion mode (causal or delayed)"),
        DeclareLaunchArgument("fusion_delay_ticks", default_value="",
                             description="Override the fusion lookahead in distance ticks"),
        DeclareLaunchArgument("static_query_rate_hz", default_value="2.0"),
        DeclareLaunchArgument("max_dynamic_cloud_age_s", default_value="0.8",
                             description="Dynamic cloud age limit; human retains its configured limit"),
        DeclareLaunchArgument("min_component_voxels", default_value="5"),
        DeclareLaunchArgument("use_point_representatives", default_value="true",
                             description="Use observed cloud points; false uses voxel centers"),
        DeclareLaunchArgument("cloud_distance_method", default_value="huber",
                             choices=["huber", "nearest_centroid"],
                             description="Local Huber on original points, or earlier nearest centroid"),
        DeclareLaunchArgument("huber_local_radius_m", default_value="0.05"),
        DeclareLaunchArgument("huber_delta_m", default_value="0.01"),
        DeclareLaunchArgument("huber_min_points", default_value="3"),
        DeclareLaunchArgument("huber_track_region", default_value="true"),
        DeclareLaunchArgument("huber_region_match_distance_m", default_value="0.08"),
        DeclareLaunchArgument("huber_switch_margin_m", default_value="0.0",
                             description="Deprecated and ignored; closer regions switch immediately"),
        DeclareLaunchArgument("huber_switch_frames", default_value="1",
                             description="Deprecated and ignored; no frame-confirmation delay"),
        DeclareLaunchArgument("huber_track_max_gap_s", default_value="0.5"),
        DeclareLaunchArgument("robot_radius_shrink_m", default_value="0.0"),
        DeclareLaunchArgument("run_robot_tf", default_value="true"),
        DeclareLaunchArgument("run_rviz", default_value="true"),
        DeclareLaunchArgument("use_sim_time", default_value="false"),
        DeclareLaunchArgument("urdf_path", default_value=str(package_dir / "urdf" / "rb10_1300e.urdf")),
        DeclareLaunchArgument("joint_state_topic", default_value="/rmp_camera/joint_states_urdf"),
        OpaqueFunction(function=_guard_launch),
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             name="proximity_voxel_robot_state_publisher", output="screen",
             parameters=[{"robot_description": ParameterValue(
                 Command(["cat ", LaunchConfiguration("urdf_path")]), value_type=str),
                 "use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}],
             remappings=[("/joint_states", LaunchConfiguration("joint_state_topic"))],
             condition=IfCondition(LaunchConfiguration("run_robot_tf"))),
        OpaqueFunction(function=_distance_node),
        Node(package="rviz2", executable="rviz2", name="proximity_voxel_rviz",
             arguments=["-d", str(package_dir / "config" / "proximity_voxel_distance.rviz")],
             parameters=[{"use_sim_time": ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)}],
             condition=IfCondition(LaunchConfiguration("run_rviz"))),
    ])
