from glob import glob
from pathlib import Path

from setuptools import setup

package_name = "rmp_camera"


def existing_files(pattern):
    """Ignore stale broken symlinks left in an ament_python build tree."""
    return [path for path in glob(pattern) if Path(path).is_file()]


setup(
    name=package_name,
    version="0.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (
            f"share/{package_name}/config",
            existing_files("config/*.yaml") + existing_files("config/*.rviz"),
        ),
        (f"share/{package_name}/launch", existing_files("launch/*.launch.py")),
        (f"share/{package_name}/urdf", existing_files("urdf/*.urdf")),
        (f"share/{package_name}/urdf/stl", existing_files("urdf/stl/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="son_rb",
    maintainer_email="user@example.com",
    description="Camera-side obstacle processing package for RMPflow.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "robot_collision_sphere_node = rmp_camera.robot_collision_sphere_node:main",
            "robot_sphere_marker_correction_node = "
            "rmp_camera.robot_sphere_marker_correction_node:main",
            "esdf_query_debug_node = rmp_camera.esdf_query_debug_node:main",
            "esdf_collision_query_node = rmp_camera.esdf_collision_query_node:main",
            "proximity_esdf_bearing_node = rmp_camera.proximity_esdf_bearing_node:main",
            "proximity_sphere_distance_node = rmp_camera.proximity_sphere_distance_node:main",
            "proximity_vision_distance_node = rmp_camera.proximity_vision_distance_node:main",
            "proximity_integrated_esdf_node = rmp_camera.proximity_integrated_esdf_node:main",
            "proximity_voxel_distance_node = rmp_camera.proximity_voxel_distance_node:main",
            "proximity_distance_analysis_node = rmp_camera.proximity_distance_analysis_node:main",
            "analyze_ess_nvblox_bag = rmp_camera.ess_nvblox_bag_analysis:main",
            "esdf_obstacle_sphere_node = rmp_camera.esdf_obstacle_sphere_node:main",
            "esdf_medial_sphere_node = rmp_camera.esdf_medial_sphere_node:main",
            "dynamic_obstacle_sphere_node = rmp_camera.dynamic_obstacle_sphere_node:main",
            "human_depth_projection_node = rmp_camera.human_depth_projection_node:main",
            "obstacle_sphere_fusion_node = rmp_camera.obstacle_sphere_fusion_node:main",
            "nvblox_esdf_slice_obstacle_sphere_node = "
            "rmp_camera.nvblox_esdf_slice_obstacle_sphere_node:main",
            "joint_state_normalizer_node = rmp_camera.joint_state_normalizer_node:main",
            "rb10_measured_joint_state_node = rmp_camera.rb10_measured_joint_state_node:main",
            "charuco_board_generator = rmp_camera.charuco_board_generator:main",
            "charuco_eye_to_hand_calibrator_node = "
            "rmp_camera.charuco_eye_to_hand_calibrator_node:main",
            "robot_pointcloud_filter_node = rmp_camera.robot_pointcloud_filter_node:main",
            "robot_depth_mask_node = rmp_camera.robot_depth_mask_node:main",
            "depth_edge_filter_node = rmp_camera.depth_edge_filter_node:main",
            "ess_depth_node = rmp_camera.ess_depth_node:main",
            "depth_to_pointcloud_node = rmp_camera.depth_to_pointcloud_node:main",
            "vision_closest_obstacle_node = rmp_camera.vision_closest_obstacle_node:main",
            "obstacle_body_sphere_node = rmp_camera.obstacle_body_sphere_node:main",
            "camera_obstacle_sphere_echo = rmp_camera.camera_obstacle_sphere_echo:main",
            "validate_robot_self_filter_bag = "
            "rmp_camera.robot_self_filter_bag_validator:main",
            "calibrate_robot_depth_extrinsic = "
            "rmp_camera.robot_depth_extrinsic_calibrator:main",
            "calibrate_tcp_click_extrinsic = "
            "rmp_camera.tcp_click_extrinsic_calibrator:main",
        ],
    },
)
