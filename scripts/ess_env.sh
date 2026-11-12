#!/usr/bin/env bash
# Source this file to use the isolated ESS packages and existing CUDA 12 libraries.
source /opt/ros/humble/setup.bash
source /home/son_rb/rb_ws/install/setup.bash
if [[ -f /tmp/rmp_integrated_esdf_build/install/setup.bash ]]; then
    source /tmp/rmp_integrated_esdf_build/install/setup.bash
fi
export RMP_ESS_RUNTIME="${RMP_ESS_RUNTIME:-/home/son_rb/rb_ws/.ess_runtime}"
export ROS_LOG_DIR="$RMP_ESS_RUNTIME/logs/ros"
mkdir -p "$ROS_LOG_DIR"
RMP_ESS_PREFIX="$RMP_ESS_RUNTIME/overlay/opt/ros/humble"
if [[ ! -f "$RMP_ESS_PREFIX/share/isaac_ros_ess/package.xml" ]]; then
    echo "ESS packages are missing under $RMP_ESS_PREFIX" >&2
    return 1
fi
export AMENT_PREFIX_PATH="$RMP_ESS_PREFIX:${AMENT_PREFIX_PATH:-}"
export CMAKE_PREFIX_PATH="$RMP_ESS_PREFIX:${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="$RMP_ESS_PREFIX/lib:${LD_LIBRARY_PATH:-}"
for RMP_ESS_GXF_LIB in "$RMP_ESS_PREFIX"/share/*/gxf/lib; do
    [[ -d "$RMP_ESS_GXF_LIB" ]] && export LD_LIBRARY_PATH="$RMP_ESS_GXF_LIB:$LD_LIBRARY_PATH"
done
for RMP_ESS_CUDA_LIB in "$HOME"/.local/lib/python3.10/site-packages/nvidia/*/lib; do
    [[ -d "$RMP_ESS_CUDA_LIB" ]] && export LD_LIBRARY_PATH="$RMP_ESS_CUDA_LIB:$LD_LIBRARY_PATH"
done
unset RMP_ESS_CUDA_LIB RMP_ESS_GXF_LIB
