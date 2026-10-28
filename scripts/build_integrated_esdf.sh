#!/usr/bin/env bash
# Build into /tmp, leaving the existing rb_ws installation intact.
set -e
task_package_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_build_root="${1:-/tmp/rmp_integrated_esdf_build}"
source /opt/ros/humble/setup.bash
source "${task_package_dir}/../../install/setup.bash"
task_cmake_args=(-DBUILD_TESTING=OFF)
task_rosdeps_root="${HOME}/.local/opt/rosdeps_nv/root/usr"
if [[ -d "${task_rosdeps_root}/lib/x86_64-linux-gnu/cmake/glog" ]]; then
  task_cmake_args+=("-Dglog_DIR=${task_rosdeps_root}/lib/x86_64-linux-gnu/cmake/glog")
fi
if [[ -d "${task_rosdeps_root}/lib/x86_64-linux-gnu/cmake/gflags" ]]; then
  task_cmake_args+=("-Dgflags_DIR=${task_rosdeps_root}/lib/x86_64-linux-gnu/cmake/gflags")
fi
if ! command -v nvcc >/dev/null 2>&1 && [[ -x /usr/local/cuda-11.7/bin/nvcc ]]; then
  task_cmake_args+=(-DCUDAToolkit_ROOT=/usr/local/cuda-11.7)
fi
colcon --log-base "${task_build_root}/log" build \
  --base-paths "${task_package_dir}" --packages-select rmp_camera \
  --allow-overriding rmp_camera --build-base "${task_build_root}/build" \
  --install-base "${task_build_root}/install" --cmake-args "${task_cmake_args[@]}"
printf '\nSource this overlay in each experiment terminal:\nsource %s/install/setup.bash\n' "${task_build_root}"
