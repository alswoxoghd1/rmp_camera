#!/usr/bin/env bash
set -e
RMP_ESS_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$RMP_ESS_SCRIPT_DIR/ess_env.sh"
exec ros2 launch rmp_camera proximity_voxel_distance.launch.py \
    depth_topic:=/rmp_camera/ess/depth/image_rect_raw range_source:=proximity \
    fusion_mode:=causal distance_rate_hz:=20.0 static_query_rate_hz:=2.0 \
    min_component_voxels:=5 huber_min_points:=3 target_tracking_enabled:=true \
    run_robot_tf:=true run_rviz:=true "$@"
