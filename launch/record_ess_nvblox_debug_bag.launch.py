"""Record the live ESS, Nvblox and proximity RViz pipeline to one rosbag."""

from datetime import datetime
import math
from pathlib import Path
import shutil

import yaml
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo, OpaqueFunction,
    RegisterEventHandler, TimerAction,
)
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration


CAMERA = "/camera0/camera"
ESS = "/rmp_camera/ess"
DISTANCE = "/rmp_camera/proximity_voxel_distance"
MIB = 1024 * 1024

CAMERA_TIMING_TOPICS = tuple(
    f"{CAMERA}/{stream}/{topic}"
    for stream in ("infra1", "infra2", "depth", "color")
    for topic in ("camera_info", "metadata")
) + (
    f"{ESS}/left/camera_info",
    f"{ESS}/right/camera_info",
    f"{ESS}/camera_info",  # Companion info from the ESS disparity graph.
    f"{ESS}/depth/camera_info",
)

IMAGE_TOPICS = (
    f"{CAMERA}/infra1/image_rect_raw",
    f"{CAMERA}/infra2/image_rect_raw",
    f"{CAMERA}/depth/image_rect_raw",
    f"{CAMERA}/color/image_raw",
    f"{ESS}/left/image_rect",
    f"{ESS}/right/image_rect",
    f"{ESS}/disparity",
    f"{ESS}/depth/image_rect_raw",
    "/rmp_camera/edge_filtered_depth/image_rect_raw",
    "/rmp_camera/robot_surface_filtered_depth/image_rect_raw",
    "/camera0/segmentation/people_mask",
)

RANGES = tuple(f"/proximity_distance{i}" for i in range(1, 5))
DIAGNOSTIC_TOPICS = (
    "/rmp_camera/depth_edge_filter/status",
    "/nvblox_node/dynamic_points",
    "/nvblox_node/static_map_slice",
    "/nvblox_node/dynamic_map_slice",
    "/nvblox_node/combined_map_slice",
    "/rmp_camera/esdf_medial_query_bounds",
    "/rmp_camera/static_sphere_result_status",
    "/rmp_camera/rb10_measured_joint_states",
    "/rmp_camera/joint_states_urdf",
    "/rmp_camera/robot_collision_sphere_markers",
    "/rmp_camera/human_points",
    f"{DISTANCE}/status",
    f"{DISTANCE}/distance_m",
    f"{DISTANCE}/sensor_distance_m",
    f"{DISTANCE}/distance_error_m",
    f"{DISTANCE}/voxels",
    f"{DISTANCE}/markers",
    f"{DISTANCE}/sensor_tf_markers",
    "/tf",
    "/tf_static",
    "/rosout",
    "/parameter_events",
) + RANGES + tuple(f"{DISTANCE}/sensor{i}/fusion" for i in range(1, 5))


def _qos_overrides(record_images):
    best_effort = {
        "history": "keep_last", "depth": 10,
        "reliability": "best_effort", "durability": "volatile",
    }
    topics = CAMERA_TIMING_TOPICS + RANGES + (
        "/nvblox_node/dynamic_points", "/rmp_camera/human_points",
    )
    if record_images:
        topics += IMAGE_TOPICS
    overrides = {topic: best_effort.copy() for topic in topics}
    overrides["/tf_static"] = {
        "history": "keep_last", "depth": 100,
        "reliability": "reliable", "durability": "transient_local",
    }
    return overrides


def _check_disk(_, bag_dir, reserve):
    if shutil.disk_usage(bag_dir).free < reserve:
        return [EmitEvent(event=Shutdown(reason="Bag disk space is low; finalizing recording"))]
    return [_disk_timer(bag_dir, reserve)]


def _disk_timer(bag_dir, reserve):
    return TimerAction(period=1.0, actions=[
        OpaqueFunction(function=_check_disk, args=[bag_dir, reserve]),
    ])


def _record(context):
    bag_dir = Path(LaunchConfiguration("bag_dir").perform(context)).expanduser().resolve()
    name = LaunchConfiguration("bag_name").perform(context).strip()
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError("bag_name must be a single non-empty directory name")
    duration = float(LaunchConfiguration("duration_sec").perform(context))
    if not math.isfinite(duration) or duration < 0.0:
        raise ValueError("duration_sec must be finite and non-negative")
    profile = LaunchConfiguration("profile").perform(context)
    record_images = profile == "full"
    bag_dir.mkdir(parents=True, exist_ok=True)
    output = bag_dir / name
    if output.exists():
        raise FileExistsError(f"Bag output already exists: {output}")
    # Keep space for queued messages and clean SQLite finalization when stopping.
    reserve_mib = 2048 if record_images else 128
    if shutil.disk_usage(bag_dir).free < reserve_mib * MIB:
        raise RuntimeError(f"Less than {reserve_mib} MiB free in {bag_dir}; choose another bag_dir")

    qos_path = bag_dir / f"{name}_qos.yaml"
    with qos_path.open("x") as config:
        yaml.safe_dump(_qos_overrides(record_images), config, sort_keys=False)

    topics = CAMERA_TIMING_TOPICS + DIAGNOSTIC_TOPICS
    if record_images:
        topics += IMAGE_TOPICS
    recorder = ExecuteProcess(
        cmd=["ros2", "bag", "record", "--storage", "sqlite3", "--output", str(output),
             "--include-unpublished-topics", "--max-bag-size", str(2048 * MIB),
             "--max-cache-size", str((256 if record_images else 64) * MIB),
             "--qos-profile-overrides-path", str(qos_path), *topics],
        output="screen", sigterm_timeout="20",
    )
    actions = [
        LogInfo(msg=f"Recording ESS/Nvblox diagnostics ({profile}) to {output}"),
        RegisterEventHandler(OnProcessExit(target_action=recorder, on_exit=[
            EmitEvent(event=Shutdown(reason="rosbag recorder exited")),
        ])),
        recorder,
        _disk_timer(bag_dir, reserve_mib * MIB),
    ]
    if duration:
        actions.append(TimerAction(period=duration, actions=[
            EmitEvent(event=Shutdown(reason="Requested recording duration reached")),
        ]))
    return actions


def generate_launch_description():
    default_dir = "/media/son_rb/새 볼륨/CAMERA_rmp"
    default_name = datetime.now().strftime("ess_nvblox_%Y%m%d_%H%M%S_%f")
    return LaunchDescription([
        DeclareLaunchArgument("bag_dir", default_value=default_dir),
        DeclareLaunchArgument("bag_name", default_value=default_name),
        DeclareLaunchArgument("profile", default_value="full", choices=["full", "timing"],
                              description="full: images and diagnostics; timing: skip image payloads"),
        DeclareLaunchArgument("duration_sec", default_value="0",
                              description="0: stop with Ctrl+C; positive: stop after this many seconds"),
        OpaqueFunction(function=_record),
    ])
