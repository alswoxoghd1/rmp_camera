#!/usr/bin/env bash
set -e
RMP_ESS_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$RMP_ESS_SCRIPT_DIR/ess_env.sh"
exec ros2 launch rmp_camera d435_nvblox_dynamic_spheres.launch.py \
    depth_backend:=ess ess_pipeline:=bridge ess_camera_fps:=30 ess_max_rate_hz:=20.0 \
    ess_enable_color:=true source:=camera use_sim_time:=false run_realsense:=true \
    run_rb10_joint_state_source:=true run_robot_collision_spheres:=true \
    run_robot_self_filter:=false run_robot_obstacle_filters:=false \
    run_people_segmentation:=false run_human_obstacle_spheres:=false \
    integrated_sphere_cover:=false sphere_observation_guard:=off \
    esdf_trim_z_min_cm:=10 run_rviz:=false record_debug_data:=false "$@"
