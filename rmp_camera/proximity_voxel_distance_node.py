"""Continuous distances to static voxel centers or robust cloud observations.

Distance calculation is independent of optional proximity range comparison.
No mapper edits, shape clearing, or forced ESDF updates.
Static geometry is a current-map approximation; individual observation ages
cannot be recovered from the legacy dense ESDF service.
"""

from array import array
from collections import deque
import math
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Point, Vector3
from nvblox_msgs.srv import EsdfAndGradients
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2, PointField, Range
from std_msgs.msg import Float32, Float32MultiArray, Header, MultiArrayDimension, MultiArrayLayout
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from rmp_camera.pointcloud_numpy import read_numeric_cloud
from rmp_camera.proximity_esdf_bearing_core import normalize_vector, quaternion_to_rotation_matrix
from rmp_camera.proximity_fusion import (
    CausalFusionConfig, CausalLinkFusion, VisionHistory, VisionObservation, vision_fraction,
)
from rmp_camera.proximity_time_sync_core import CloudComparisonGate, StampedRangeBuffer
from rmp_camera.proximity_target_tracking import (
    DistanceJumpGuard, TargetCandidate,
)
from rmp_camera.proximity_voxel_distance_core import (
    SOURCE_BITS, centers_of, crop_indices, filter_small_components_6, front_voxel_mask,
    HuberRegionTracker, HuberTrackingResult, huber_observation,
    merge_sources, nearest_center, nearest_observation, observation_rows,
    occupied_static_centers, outside_robot, outside_robot_mask, search_aabb, source_names, voxelize,
    voxel_observations, workspace_voxel_mask,
)


def seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def stamp_ns(stamp):
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


class ProximityVoxelDistanceNode(Node):
    def __init__(self):
        super().__init__("proximity_voxel_distance_node")
        defaults = {
            "target_frame": "base_link",
            "sensor_frames": ["tof6_1_L", "tof6_1_F", "tof6_1_R", "tof6_1_U"],
            "range_topics": [f"/proximity_distance{i}" for i in range(1, 5)],
            "range_scale": 0.001,
            "max_range_age_s": 0.5,
            "max_comparison_stamp_delta_s": 0.2,
            "range_history_s": 2.0,
            "range_history_max_samples": 2000,
            "max_cloud_range_stamp_delta_s": 0.03,
            "cloud_history_max_frames": 32,
            # L/R: symmetric inward 5 mm correction for measured 11 cm separation.
            "sensor_surface_offsets_m": [-0.005, 0.0, 0.0, 0.0, 0.0, 0.0,
                                         -0.005, 0.0, 0.0, 0.0, 0.0, 0.0],
            "sensor_forward_axis": [1.0, 0.0, 0.0],
            "search_half_fov_deg": 60.0,
            "voxel_size_m": 0.05,
            "use_point_representatives": True,
            "cloud_distance_method": "huber",
            "huber_local_radius_m": 0.05,
            "huber_delta_m": 0.01,
            "huber_min_points": 3,
            "huber_track_region": True,
            "huber_region_match_distance_m": 0.08,
            # Deprecated: accepted by saved configs; closer regions switch immediately.
            "huber_switch_margin_m": 0.0,
            "huber_switch_frames": 1,
            "huber_track_max_gap_s": 0.5,
            "grid_origin_m": [0.0, 0.0, 0.0],
            "distance_rate_hz": 20.0,
            "fusion_mode": "causal",
            "fusion_delay_ticks": 2,
            "fusion_max_span_s": 0.32,
            "fusion_max_step_m": 0.10,
            "fusion_angle_scale_deg": 15.0,
            "fusion_proximity_half_fov_deg": 90.0,
            "fusion_proximity_saturation_m": 0.95,
            "fusion_mismatch_gate_m": 0.15,
            "fusion_max_vision_age_s": 0.45,
            "fusion_static_vision_weight_scale": 0.5,
            "fusion_process_noise_var_per_s": 0.25,
            "fusion_kalman_smoothing": True,
            "rviz_marker_clear_grace_s": 0.20,
            "static_query_rate_hz": 2.0,
            "max_search_distance_m": 1.5,
            "min_component_voxels": 5,
            "workspace_min_m": [-0.5, -1.0, 0.1],
            "workspace_max_m": [1.4, 1.0, 1.8],
            "workspace_bounds_topic": "/rmp_camera/esdf_medial_query_bounds",
            "static_service_name": "/nvblox_node/get_esdf_and_gradient",
            "dynamic_points_topic": "/nvblox_node/dynamic_points",
            "human_points_topic": "/rmp_camera/human_points",
            "depth_topic": "/camera0/realsense_splitter_node/output/depth",
            "target_tracking_enabled": True,
            "target_jump_threshold_m": 0.10,
            "target_jump_wait_s": 0.8,
            "target_forget_after_s": 1.0,
            "target_tf_gap_grace_s": 0.2,
            "target_motion_enabled": True,
            "target_motion_max_gap_s": 0.4,
            "target_motion_max_speed_mps": 1.5,
            "target_motion_tolerance_m": 0.05,
            "robot_marker_topic": "/rmp_camera/robot_collision_sphere_markers",
            "max_sensor_tf_age_s": 0.15,
            "max_cloud_age_s": 0.5,
            "max_dynamic_cloud_age_s": 0.8,
            "max_depth_age_s": 0.5,
            "max_static_cache_age_s": 1.0,
            "max_source_sensor_delta_s": 0.35,
            "max_robot_age_s": 0.3,
            "max_robot_source_delta_s": 0.12,
            "robot_history_s": 1.5,
            "required_robot_sphere_count": 35,
            "robot_radius_shrink_m": 0.0,
            "robot_filter_margin_m": 0.0,
            "static_query_timeout_s": 0.75,
            "max_esdf_grid_voxels": 1000000,
            "unobserved_distance_value": -1000.0,
            "static_inside_epsilon_m": 0.005,
            "future_stamp_tolerance_s": 0.05,
            "publish_merged_voxels": True,
            "topic_prefix": "/rmp_camera/proximity_voxel_distance",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
            setattr(self, name, self.get_parameter(name).value)
        # Record effective behavior even when an old YAML/launch supplies 3 frames.
        self.huber_switch_margin_m = 0.0
        self.huber_switch_frames = 1
        self.offsets = np.asarray(self.sensor_surface_offsets_m, dtype=float).reshape(4, 3)
        self.forward_local = normalize_vector(self.sensor_forward_axis)
        self.origin = np.asarray(self.grid_origin_m, dtype=float)
        self.workspace_min = np.asarray(self.workspace_min_m, dtype=float)
        self.workspace_max = np.asarray(self.workspace_max_m, dtype=float)
        positive = (self.fusion_max_span_s, self.fusion_max_step_m, self.fusion_angle_scale_deg,
                    self.voxel_size_m, self.distance_rate_hz, self.static_query_rate_hz,
                    self.max_search_distance_m, self.max_sensor_tf_age_s, self.max_cloud_age_s,
                    self.max_dynamic_cloud_age_s,
                    self.max_depth_age_s, self.max_static_cache_age_s, self.max_robot_age_s,
                    self.static_query_timeout_s, self.robot_history_s,
                    self.max_source_sensor_delta_s, self.max_robot_source_delta_s,
                    self.range_scale, self.max_range_age_s, self.max_comparison_stamp_delta_s,
                    self.range_history_s, self.max_cloud_range_stamp_delta_s,
                    self.huber_local_radius_m, self.huber_delta_m,
                    self.huber_region_match_distance_m, self.huber_track_max_gap_s)
        if (len(self.sensor_frames) != 4 or len(self.range_topics) != 4
                or self.origin.shape != (3,)
                or not np.isfinite(self.origin).all() or not np.isfinite(self.offsets).all()
                or self.workspace_min.shape != (3,) or self.workspace_max.shape != (3,)
                or not np.isfinite(self.workspace_min).all() or not np.isfinite(self.workspace_max).all()
                or np.any(self.workspace_max <= self.workspace_min)
                or any(not math.isfinite(v) or v <= 0 for v in positive)
                or self.required_robot_sphere_count <= 0 or self.max_esdf_grid_voxels <= 0
                or self.min_component_voxels < 1
                or self.range_history_max_samples < 1
                or self.fusion_mode not in ("causal", "delayed")
                or self.fusion_delay_ticks < 1
                or not (math.isfinite(self.search_half_fov_deg) and 0 < self.search_half_fov_deg <= 90.)
                or not (math.isfinite(self.fusion_proximity_half_fov_deg) and 0 < self.fusion_proximity_half_fov_deg <= 90.)
                or not math.isfinite(self.rviz_marker_clear_grace_s) or self.rviz_marker_clear_grace_s < 0
                or self.cloud_history_max_frames < 1
                or self.cloud_distance_method not in ("huber", "nearest_centroid")
                or self.huber_min_points < 1
                or min(self.robot_radius_shrink_m, self.robot_filter_margin_m,
                       self.static_inside_epsilon_m, self.future_stamp_tolerance_s) < 0):
            raise ValueError("Invalid voxel distance configuration")
        self.tf_buffer = Buffer()
        # Spin TF listener in its own thread so heavy distance ticks never starve /tf callbacks.
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.client = self.create_client(EsdfAndGradients, self.static_service_name)
        self.clouds = {}
        self.cloud_histories = {}
        self.latest_ranges = [None] * 4
        self.range_histories = [StampedRangeBuffer(self.range_history_s, self.range_history_max_samples)
                                for _ in range(4)]
        from rmp_camera.msg import LinkDistance
        self.fusion_type = LinkDistance
        self.fusion_pubs = [self.create_publisher(
            LinkDistance, f"{self.topic_prefix}/sensor{i+1}/fusion", 10) for i in range(4)]
        self.fusion_ticks = deque(maxlen=self.fusion_delay_ticks + 1)
        self.fusion_histories = [VisionHistory(self.range_history_s, self.range_history_max_samples)
                                 for _ in range(4)]
        causal_cfg = CausalFusionConfig(
            angle_scale_deg=float(self.fusion_angle_scale_deg),
            proximity_half_fov_deg=float(self.fusion_proximity_half_fov_deg),
            proximity_saturation_m=float(self.fusion_proximity_saturation_m),
            max_vision_age_s=float(self.fusion_max_vision_age_s),
            max_proximity_age_s=float(self.max_range_age_s),
            mismatch_gate_m=float(self.fusion_mismatch_gate_m),
            static_vision_weight_scale=float(self.fusion_static_vision_weight_scale),
            process_noise_var_per_s=float(self.fusion_process_noise_var_per_s),
            use_kalman_smoothing=bool(self.fusion_kalman_smoothing),
        )
        self.causal_fusions = [CausalLinkFusion(causal_cfg) for _ in range(4)]
        self.latest_vision_obs = [(0, None)] * 4
        self._last_causal_tick_ns = None
        self._huber_result_cache = {}
        self._last_nonempty_rviz_wall = 0.0
        self.cloud_comparison_gate = CloudComparisonGate()
        self.huber_trackers = {}
        self.target_trackers = [DistanceJumpGuard(self.target_jump_threshold_m,
            self.target_jump_wait_s, self.target_forget_after_s,
            self.target_tf_gap_grace_s, self.target_motion_enabled,
            self.target_motion_max_gap_s, self.target_motion_max_speed_mps,
            self.target_motion_tolerance_m) for _ in range(4)]
        self.target_reset_service = self.create_service(Trigger, '~/reset_target_tracking', self._reset_targets)
        self.robot_history = deque()
        self.depth = None
        self.static = None
        self.static_status = "not_queried"
        self.pending = None
        self.next_static_query = 0.0
        self.last_log = 0.0
        self.sequence = 0
        self.workspace_bounds_source = "config"
        self.workspace_bounds_stamp = float("nan")
        self.subscriptions_keep = [self.create_subscription(
            PointCloud2, topic, lambda msg, source=source: self._cloud(source, msg),
            qos_profile_sensor_data)
            for source, topic in (("dynamic", self.dynamic_points_topic),
                                  ("human", self.human_points_topic))]
        self.subscriptions_keep += [
            self.create_subscription(MarkerArray, self.robot_marker_topic, self._robot, 2),
            self.create_subscription(Image, self.depth_topic, self._depth, qos_profile_sensor_data)]
        self.subscriptions_keep += [self.create_subscription(
            Range, topic, lambda msg, index=index: self._range(index, msg), qos_profile_sensor_data)
            for index, topic in enumerate(self.range_topics)]
        if self.workspace_bounds_topic:
            self.subscriptions_keep.append(self.create_subscription(
                MarkerArray, self.workspace_bounds_topic, self._workspace_bounds, 2))
        self.distance_pub = self.create_publisher(
            Float32MultiArray, self.topic_prefix + "/distance_m", 2)
        self.scalar_pubs = [self.create_publisher(
            Float32, f"{self.topic_prefix}/sensor{i+1}/distance_m", 2) for i in range(4)]
        self.range_distance_pub = self.create_publisher(
            Float32MultiArray, self.topic_prefix + "/sensor_distance_m", 2)
        self.error_pub = self.create_publisher(
            Float32MultiArray, self.topic_prefix + "/distance_error_m", 2)
        self.range_scalar_pubs = [self.create_publisher(
            Float32, f"{self.topic_prefix}/sensor{i+1}/sensor_distance_m", 2) for i in range(4)]
        self.error_scalar_pubs = [self.create_publisher(
            Float32, f"{self.topic_prefix}/sensor{i+1}/distance_error_m", 2) for i in range(4)]
        self.raw_min_scalar_pubs = [self.create_publisher(
            Float32, f"{self.topic_prefix}/sensor{i+1}/raw_min_distance_m", 2) for i in range(4)]
        self.raw_min_error_scalar_pubs = [self.create_publisher(
            Float32, f"{self.topic_prefix}/sensor{i+1}/raw_min_distance_error_m", 2) for i in range(4)]
        self.status_pub = self.create_publisher(DiagnosticArray, self.topic_prefix + "/status", 2)
        self.marker_pub = self.create_publisher(MarkerArray, self.topic_prefix + "/markers", 2)
        self.sensor_tf_marker_pub = self.create_publisher(
            MarkerArray, self.topic_prefix + "/sensor_tf_markers", 2)
        self.voxel_pub = self.create_publisher(PointCloud2, self.topic_prefix + "/voxels", 2)
        self.timer = self.create_timer(1.0 / self.distance_rate_hz, self._tick)
        self.get_logger().info(
            f"Continuous voxel distances: {self.voxel_size_m:g}m grid, "
            f"cloud points={self.use_point_representatives}, method={self.cloud_distance_method}, "
            f"Huber radius={self.huber_local_radius_m:g}m delta={self.huber_delta_m:g}m "
            f"minimum points={self.huber_min_points}; static voxel centers; "
            f"region tracking={self.huber_track_region} "
            f"match={self.huber_region_match_distance_m:g}m, "
            "closer supported regions switch immediately without confirmation; "
            f"all four sensors at up to {self.distance_rate_hz:g}Hz, "
            f"read-only static query {self.static_query_rate_hz:g}Hz. "
            f"Cloud age limits: dynamic={self.max_dynamic_cloud_age_s:g}s, "
            f"human={self.max_cloud_age_s:g}s. "
            f"Distance jump guard={self.target_tracking_enabled}: "
            f"outward jump={self.target_jump_threshold_m:g}m, wait={self.target_jump_wait_s:g}s; "
            f"TF confirmation grace={self.target_tf_gap_grace_s:g}s; "
            f"continuous motion early acceptance={self.target_motion_enabled}; "
            f"Cloud comparisons match nearest buffered range within {self.max_cloud_range_stamp_delta_s:g}s; "
            f"static comparisons use latest fresh range (scale={self.range_scale:g}); "
            "error=vision_distance-range_distance. "
            f"Forward half-space only, local axis={self.forward_local.tolist()}. "
            f"6-connected components require >= {self.min_component_voxels} unique voxels. "
            f"Workspace fallback={self.workspace_min.tolist()}..{self.workspace_max.tolist()}, "
            f"following sphere bounds={self.workspace_bounds_topic or 'disabled'}. "
            f"Surface offsets local XYZ [m]={self.offsets.tolist()}; "
            "robot radii may include collision inflation.")

    def _reset_targets(self, request, response):
        for tracker in self.target_trackers:
            tracker.clear()
        self.huber_trackers.clear()
        if hasattr(self, "_huber_result_cache"):
            self._huber_result_cache.clear()
        self._clear_fusion()
        response.success = True
        response.message = 'Distance jump guard and Huber tracking reset for all four sensors'
        return response

    def _workspace_bounds(self, message):
        """Follow the exact static-sphere query box, including launch trims."""
        for marker in message.markers:
            if (marker.ns != "esdf_medial_query_bounds" or marker.type != Marker.CUBE
                    or marker.action != Marker.ADD or marker.header.frame_id != self.target_frame):
                continue
            p, q, scale = marker.pose.position, marker.pose.orientation, marker.scale
            center = np.asarray((p.x, p.y, p.z))
            size = np.asarray((scale.x, scale.y, scale.z))
            try:
                rotation = quaternion_to_rotation_matrix((q.x, q.y, q.z, q.w))
            except ValueError:
                continue
            if (not np.isfinite(center).all() or not np.isfinite(size).all()
                    or np.any(size <= 0) or not np.allclose(rotation, np.eye(3), atol=1e-8)):
                continue
            lo, hi = center - size / 2.0, center + size / 2.0
            changed = (not np.allclose(lo, self.workspace_min, atol=1e-9, rtol=0.0)
                       or not np.allclose(hi, self.workspace_max, atol=1e-9, rtol=0.0))
            self.workspace_min, self.workspace_max = lo, hi
            self.workspace_bounds_source = "sphere_query_bounds"
            self.workspace_bounds_stamp = seconds(marker.header.stamp)
            if changed:
                self._clear_fusion()
                self.huber_trackers.clear()
                if hasattr(self, "_huber_result_cache"):
                    self._huber_result_cache.clear()
                for tracker in self.target_trackers:
                    tracker.clear()
                # Invalidate old coverage, including in-flight replies from the old box.
                if self.pending is not None:
                    future = self.pending["future"]
                    self.pending = None
                    self.client.remove_pending_request(future)
                self.static = None
                self.static_status = "workspace_changed_waiting_for_query"
                self.next_static_query = 0.0
                self.get_logger().info(
                    f"Following sphere workspace: {lo.tolist()}..{hi.tolist()} ({self.target_frame})")
            return

    def _cloud_age_limit(self, source):
        return self.max_dynamic_cloud_age_s if source == "dynamic" else self.max_cloud_age_s

    def _cloud(self, source, message):
        history = self.cloud_histories.setdefault(source, deque(maxlen=self.cloud_history_max_frames))
        previous = history[-1] if history else None
        if previous is not None and stamp_ns(message.header.stamp) <= stamp_ns(previous["message"].header.stamp):
            return  # Same/reordered frames do not refresh observation freshness.
        entry = {"message": message, "received": time.monotonic()}
        history.append(entry)
        while len(history) > 1 and entry["received"] - history[0]["received"] > self._cloud_age_limit(source):
            history.popleft()
        self.clouds[source] = entry

    def _cloud_sensor_poses(self, ros_now, now):
        """Use the freshest received frame whose historical TF is available.

        Keep recent frames so a newest-frame future extrapolation cannot starve
        all comparisons while newer camera frames keep arriving.
        """
        result = {}
        for source, history in self.cloud_histories.items():
            age_limit = self._cloud_age_limit(source)
            newest_poses = None
            for entry in reversed(history):
                stamp = entry["message"].header.stamp
                if not self._fresh(seconds(stamp), entry["received"], now, ros_now, age_limit):
                    continue
                poses = self._sensors(ros_now, stamp, max_age_s=age_limit)
                if newest_poses is None:
                    newest_poses = poses
                if any(p["position"] is not None for p in poses):
                    self.clouds[source] = entry
                    result[source] = poses
                    break
            else:
                self.clouds[source] = history[-1]
                if newest_poses is not None:
                    result[source] = newest_poses
        return result

    def _range(self, index, message):
        entry = {"message": message, "received": time.monotonic()}
        self.latest_ranges[index] = entry
        message_ns = stamp_ns(message.header.stamp)
        if 0 < message_ns <= self.get_clock().now().nanoseconds + int(self.future_stamp_tolerance_s * 1e9):
            self.range_histories[index].add(message_ns, entry)

    def _compare_range(self, index, vision_distance, ros_now, now):
        """Preserve the original static/latest-tick comparison policy."""
        report = self._range_report(index, vision_distance, ros_now, now, self.latest_ranges[index],
                                    ros_now, self.max_comparison_stamp_delta_s,
                                    "latest_fresh_range_at_distance_tick")
        report["comparison_sample_is_new"] = True
        return report

    def _compare_cloud_range(self, index, vision_distance, ros_now, now, source):
        message = self.clouds[source]["message"]
        vision_ns = stamp_ns(message.header.stamp)
        vision_stamp = seconds(message.header.stamp)
        entry = self.range_histories[index].nearest(vision_ns)
        report = self._range_report(index, vision_distance, ros_now, now, entry, vision_stamp,
                                    self.max_cloud_range_stamp_delta_s,
                                    "nearest_buffered_range_at_cloud_stamp")
        report.update(vision_sample_id=f"{source}:{vision_ns}", vision_stamp_s=vision_stamp,
                      vision_stamp_ns=vision_ns,
                      range_vision_stamp_delta_s=report["range_stamp_s"] - vision_stamp,
                      range_vision_abs_stamp_delta_s=abs(report["range_stamp_s"] - vision_stamp))
        is_new = self.cloud_comparison_gate.is_new(index, source, vision_ns, report["comparison_status"])
        report["comparison_sample_is_new"] = is_new
        if not is_new:
            report["comparison_attempt_status"] = report["comparison_status"]
            report["comparison_status"] = "reused_vision_frame"
            report["distance_error_m"] = float("nan")
        return report

    def _range_report(self, index, vision_distance, ros_now, now, entry, reference_stamp, max_delta, policy, *, max_age_s=None):
        report = {"comparison_status": "no_range", "range_topic": self.range_topics[index],
                  "range_message_frame": "", "sensor_distance_m": float("nan"),
                  "distance_error_m": float("nan"), "range_stamp_s": float("nan"),
                  "range_receive_age_s": float("nan"), "range_message_age_s": float("nan"),
                  "range_calculation_stamp_delta_s": float("nan"),
                  "comparison_reference_stamp_s": reference_stamp,
                  "comparison_policy": policy,
                  "range_scale": self.range_scale}
        if entry is None:
            return report
        message = entry["message"]
        distance = float(message.range) * self.range_scale
        lower = float(message.min_range) * self.range_scale
        upper = float(message.max_range) * self.range_scale
        stamp = seconds(message.header.stamp)
        receive_age, stamp_age = now - entry["received"], ros_now - stamp
        age_limit = self.max_range_age_s if max_age_s is None else max_age_s
        report.update(sensor_distance_m=distance if math.isfinite(distance) else float("nan"),
                      range_message_frame=message.header.frame_id, range_stamp_s=stamp,
                      range_receive_age_s=receive_age, range_message_age_s=stamp_age,
                      range_calculation_stamp_delta_s=abs(stamp_age),
                      range_min_m=lower, range_max_m=upper)
        if not math.isfinite(distance):
            status = "invalid_range"
        elif not math.isfinite(lower) or not math.isfinite(upper) or upper <= lower:
            status = "invalid_range_limits"
        elif distance <= 0.0 or not lower <= distance <= upper:
            status = "range_out_of_bounds"
        elif stamp <= 0.0:
            status = "invalid_range_stamp"
        elif stamp_age < -self.future_stamp_tolerance_s:
            status = "range_stamp_in_future"
        elif receive_age > age_limit or stamp_age > age_limit:
            status = "stale_range"
        elif abs(stamp - reference_stamp) > max_delta:
            status = ("range_vision_time_mismatch" if policy == "nearest_buffered_range_at_cloud_stamp"
                      else "range_calculation_time_mismatch")
        elif not math.isfinite(vision_distance):
            status = "vision_distance_unavailable"
        else:
            status = "valid"
            report["distance_error_m"] = vision_distance - distance
        report["comparison_status"] = status
        return report

    def _depth(self, message):
        self.depth = (seconds(message.header.stamp), time.monotonic())

    def _robot(self, message):
        markers = [m for m in message.markers if m.type == Marker.SPHERE and m.action == Marker.ADD]
        if (len(markers) != self.required_robot_sphere_count
                or any(m.header.frame_id != self.target_frame for m in markers)):
            return
        stamps = [seconds(m.header.stamp) for m in markers]
        if min(stamps) <= 0 or max(stamps) - min(stamps) > 0.001:
            return
        centers = np.asarray([(m.pose.position.x, m.pose.position.y, m.pose.position.z)
                              for m in markers], dtype=float)
        radii = np.asarray([max(m.scale.x, m.scale.y, m.scale.z) / 2.0 for m in markers])
        radii = radii - self.robot_radius_shrink_m + self.robot_filter_margin_m
        if not np.isfinite(centers).all() or not np.isfinite(radii).all() or np.any(radii <= 0):
            return
        now = time.monotonic()
        self.robot_history.append((stamps[0], now, centers, radii))
        while self.robot_history and now - self.robot_history[0][1] > self.robot_history_s:
            self.robot_history.popleft()

    def _fresh(self, stamp, received, now, ros_now, age_limit):
        return (stamp > 0 and now - received <= age_limit
                and -self.future_stamp_tolerance_s <= ros_now - stamp <= age_limit)

    def _geometry_at(self, stamp):
        if not self.robot_history:
            return None
        geometry = min(self.robot_history, key=lambda item: abs(item[0] - stamp))
        return geometry if abs(geometry[0] - stamp) <= self.max_robot_source_delta_s else None

    def _sensors(self, ros_now, at_stamp=None, *, max_age_s=None):
        sensors = []
        for index, frame in enumerate(self.sensor_frames):
            state = {"frame": frame, "position": None, "status": "missing_sensor_tf"}
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.target_frame, frame, Time.from_msg(at_stamp) if at_stamp is not None else Time(),
                    timeout=Duration(seconds=0.0))
                stamp = seconds(at_stamp) if at_stamp is not None else seconds(transform.header.stamp)
                age_limit = self.max_sensor_tf_age_s
                if at_stamp is not None:
                    age_limit = self.max_cloud_age_s if max_age_s is None else max_age_s
                if stamp > 0 and not -self.future_stamp_tolerance_s <= ros_now - stamp <= age_limit:
                    raise ValueError("stale_sensor_tf")
                t, q = transform.transform.translation, transform.transform.rotation
                rotation = quaternion_to_rotation_matrix((q.x, q.y, q.z, q.w))
                tf_origin = np.asarray((t.x, t.y, t.z))
                position = tf_origin + rotation @ self.offsets[index]
                if not np.isfinite(position).all():
                    raise ValueError("invalid_sensor_position")
                state.update(position=position, forward=rotation @ self.forward_local,
                             tf_origin=tf_origin, rotation=rotation,
                             stamp=stamp or ros_now, status="ready")
            except (TransformException, ValueError) as error:
                state["status"] = f"missing_sensor_tf: {error}"
            sensors.append(state)
        return sensors

    def _tick(self):
        started = now = time.monotonic()
        stamp_msg = self.get_clock().now().to_msg()
        ros_now = seconds(stamp_msg)
        self.sequence += 1
        sensors = self._sensors(ros_now)
        source_sensors = self._cloud_sensor_poses(ros_now, now)
        positions = np.asarray([s["position"] for s in sensors if s["position"] is not None]).reshape(-1, 3)
        depth_ok = self.depth is not None and self._fresh(
            *self.depth, now, ros_now, self.max_depth_age_s)
        latest_robot = self.robot_history[-1] if self.robot_history else None
        robot_ok = latest_robot is not None and self._fresh(
            latest_robot[0], latest_robot[1], now, ros_now, self.max_robot_age_s)
        if self.pending is not None and now - self.pending["started"] > self.static_query_timeout_s:
            self.client.remove_pending_request(self.pending["future"])
            self.pending = None
            self.static_status = "static_query_timeout"
        if len(positions) and depth_ok and robot_ok:
            self._query_static(positions, now, ros_now)
        reports = {}
        source_indices = {}
        if len(positions) and robot_ok:
            for source in SOURCE_BITS:
                crop_positions = positions
                if source != "static":
                    historical = [s["position"] for s in source_sensors.get(source, [])
                                  if s["position"] is not None]
                    if historical:
                        crop_positions = np.asarray(historical).reshape(-1, 3)
                indices, report = self._source(source, crop_positions, now, ros_now, depth_ok)
                reports[source] = report
                if indices is not None:
                    source_indices[source] = indices
        else:
            reports = {name: {"status": "robot_geometry_unavailable" if not robot_ok else "no_sensor_tf"}
                       for name in SOURCE_BITS}
        removed = 0
        # Static keeps its original current-robot exclusion. Clouds were already
        # excluded against robot geometry at each cloud timestamp in _source().
        static_indices = source_indices.get("static")
        if static_indices is not None and len(static_indices) and robot_ok:
            keep = outside_robot_mask(static_indices, self.voxel_size_m, self.origin,
                                      latest_robot[2], latest_robot[3])
            removed = int(np.count_nonzero(~keep))
            source_indices["static"] = static_indices[keep]
        indices, masks = merge_sources(source_indices)
        header = Header(stamp=stamp_msg, frame_id=self.target_frame)
        observations = self._publish(header, sensors, indices, masks, reports, robot_ok, removed,
                                     time.monotonic() - started, source_sensors)
        self._publish_fusion(header, observations)

    def _query_static(self, positions, now, ros_now):
        if self.pending is not None or now < self.next_static_query:
            return
        self.next_static_query = now + 1.0 / self.static_query_rate_hz
        if not self.client.service_is_ready():
            self.static_status = "static_service_unavailable"
            return
        padding = self.max_search_distance_m + self.voxel_size_m
        bounds = search_aabb(positions, padding, self.workspace_min, self.workspace_max)
        if bounds is None:
            self.static = None
            self.static_status = "static_search_outside_workspace"
            return
        lo, hi = bounds
        estimated = int(np.prod(np.ceil((hi - lo) / self.voxel_size_m).astype(np.int64) + 2))
        if estimated > self.max_esdf_grid_voxels:
            self.static_status = "static_query_roi_size_limit"
            return
        request = EsdfAndGradients.Request()
        request.update_esdf = False
        request.visualize_esdf = False
        request.use_aabb = True
        request.frame_id = self.target_frame
        request.aabb_min_m = Point(x=float(lo[0]), y=float(lo[1]), z=float(lo[2]))
        request.aabb_size_m = Vector3(x=float(hi[0]-lo[0]), y=float(hi[1]-lo[1]), z=float(hi[2]-lo[2]))
        # Clearing arrays are deliberately empty: this is a read-only query.
        future = self.client.call_async(request)
        job = {"future": future, "started": now, "pose_stamp": ros_now,
               "lo": lo, "hi": hi, "positions": positions.copy()}
        self.pending = job
        future.add_done_callback(lambda done, job=job: self._static_response(done, job))

    def _static_response(self, future, job):
        if self.pending is not job:
            return
        self.pending = None
        try:
            points, h, observed_count = occupied_static_centers(
                future.result(), self.unobserved_distance_value,
                self.static_inside_epsilon_m, self.max_esdf_grid_voxels)
            if not math.isclose(h, self.voxel_size_m, abs_tol=1e-6):
                raise ValueError("static_voxel_size_mismatch")
            indices = voxelize(points, self.voxel_size_m, self.origin)
            self.static = {"indices": indices, "received": time.monotonic(),
                           "stamp": job["pose_stamp"], "lo": job["lo"], "hi": job["hi"],
                           "observed_count": observed_count,
                           "query_elapsed_s": time.monotonic() - job["started"]}
            self.static_status = "ready" if observed_count else "static_roi_unobserved"
        except Exception as error:
            self.static = None
            self.static_status = f"static_query_error: {error}"

    def _source(self, source, positions, now, ros_now, depth_ok):
        report = {"status": "missing_input"}
        if source == "static":
            report["last_query_status"] = self.static_status
            report["surface_observation_age_s"] = "unknown"
            report["esdf_snapshot_stamp"] = "unavailable_in_legacy_service"
            if not depth_ok:
                report["status"] = "no_fresh_depth"
                return None, report
            entry = self.static
            if entry is None:
                report["status"] = self.static_status
                return None, report
            report.update(cache_age_s=now-entry["received"], query_elapsed_s=entry["query_elapsed_s"],
                          observed_voxel_count=entry["observed_count"])
            if now - entry["received"] > self.max_static_cache_age_s:
                report["status"] = "stale_static_cache"
                return None, report
            if not entry["observed_count"]:
                report["status"] = "static_roi_unobserved"
                return None, report
            indices = entry["indices"]
        else:
            age_limit = self._cloud_age_limit(source)
            report["max_age_s"] = age_limit
            entry = self.clouds.get(source)
            if entry is None:
                return None, report
            message = entry["message"]
            stamp = seconds(message.header.stamp)
            report.update(stamp_s=stamp, header_age_s=ros_now-stamp,
                          receive_age_s=now-entry["received"])
            if not self._fresh(stamp, entry["received"], now, ros_now, age_limit):
                report["status"] = "stale_cloud"
                return None, report
            if "indices" not in entry:
                try:
                    if not message.header.frame_id:
                        raise ValueError("missing_cloud_frame")
                    points = read_numeric_cloud(message, ("x", "y", "z"))
                    points = points[np.isfinite(points).all(axis=1)]
                    report["input_point_count"] = len(points)
                    if message.header.frame_id != self.target_frame:
                        transform = self.tf_buffer.lookup_transform(
                            self.target_frame, message.header.frame_id,
                            Time.from_msg(message.header.stamp), timeout=Duration(seconds=0.0))
                        t, q = transform.transform.translation, transform.transform.rotation
                        rotation = quaternion_to_rotation_matrix((q.x, q.y, q.z, q.w))
                        points = points @ rotation.T + (t.x, t.y, t.z)
                    points = points[np.isfinite(points).all(axis=1)]
                    # Keep the original base-frame coordinates for this source frame.
                    entry["points"] = points
                    entry["indices"], entry["representatives"], entry["point_counts"] = voxel_observations(
                        points, self.voxel_size_m, self.origin)
                    # Cache original point -> source cell membership once per frame.
                    point_cells = np.floor((points - self.origin) / self.voxel_size_m).astype(np.int64)
                    entry["point_rows"] = observation_rows(point_cells, entry["indices"])
                    entry["input_point_count"] = len(points)
                except (TransformException, ValueError, TypeError, BufferError) as error:
                    report["status"] = f"cloud_or_tf_error: {error}"
                    return None, report
            indices = entry["indices"]
            report["input_point_count"] = entry["input_point_count"]
        report["input_voxel_count"] = len(indices)
        inside = workspace_voxel_mask(indices, self.voxel_size_m, self.origin,
                                      self.workspace_min, self.workspace_max)
        report["workspace_removed_voxel_count"] = int(np.count_nonzero(~inside))
        indices = indices[inside]
        report["workspace_voxel_count"] = len(indices)
        indices = crop_indices(indices, positions, self.voxel_size_m, self.origin,
                               self.max_search_distance_m)
        report["roi_voxel_count"] = len(indices)
        geometry = self._geometry_at(entry["stamp"] if source == "static" else stamp)
        if geometry is None:
            report["status"] = "unsynchronized_robot_geometry"
            return None, report
        indices = outside_robot(indices, self.voxel_size_m, self.origin, geometry[2], geometry[3])
        report.update(status="ready" if len(indices) else "empty_after_filter",
                      filtered_voxel_count=len(indices), robot_stamp_delta_s=abs(
                          geometry[0] - (entry["stamp"] if source == "static" else stamp)))
        return indices, report

    def _select_target(self, index, eligible, reports, now, *, tf_unavailable=False):
        candidates = []
        for name, hit in eligible.items():
            if hit is not None:
                # Repeating a cached query must not create new confirmations.
                stamp = self.static['stamp'] if name == 'static' else reports[name]['stamp_s']
                candidates.append(TargetCandidate(name, hit, stamp))
        candidate = min(candidates, key=lambda c: c.hit.distance_m, default=None)
        chosen, report = self.target_trackers[index].select(
            candidate, now, tf_unavailable=tf_unavailable)
        details = {'target_status': report['status'],
            'target_guard_mode': 'outward_distance_jump',
            'target_jump_threshold_m': self.target_trackers[index].jump_m,
            'target_jump_wait_s': self.target_trackers[index].wait_s,
            'target_forget_after_s': self.target_trackers[index].forget_s,
            'target_tf_gap_grace_s': self.target_trackers[index].tf_gap_s,
            'target_reference_distance_m': report['reference_distance_m'],
            'target_pending_distance_m': report['pending_distance_m'],
            'target_pending_elapsed_s': report['pending_elapsed_s'],
            'target_confirmations': report['confirmations'],
            'target_observation_is_new': report['observation_is_new'],
            'target_tf_gap_status': report['tf_gap_status'],
            'target_tf_gap_elapsed_s': report['tf_gap_elapsed_s'],
            'target_motion_enabled': self.target_trackers[index].motion_enabled,
            'target_motion_max_gap_s': self.target_trackers[index].motion_max_gap_s,
            'target_motion_max_speed_mps': self.target_trackers[index].motion_max_speed_mps,
            'target_motion_tolerance_m': self.target_trackers[index].motion_tolerance_m,
            'target_motion_status': report['motion_status'],
            'target_motion_samples': report['motion_samples'],
            'target_motion_speed_mps': report['motion_speed_mps'],
            'target_motion_residual_m': report['motion_residual_m']}
        # Separate upstream silence from selecting an older TF-compatible frame.
        # These stamps describe cloud publication, not camera exposure latency.
        for source, history in getattr(self, 'cloud_histories', {}).items():
            if history:
                latest_stamp = seconds(history[-1]['message'].header.stamp)
                selected_stamp = reports.get(source, {}).get('stamp_s', float('nan'))
                details[source+'_latest_input_stamp_s'] = latest_stamp
                details[source+'_latest_input_age_s'] = now-latest_stamp
                details[source+'_selected_history_lag_s'] = latest_stamp-selected_stamp
        return chosen, details

    def _publish(self, header, sensors, indices, masks, reports, robot_ok, removed, elapsed, source_sensors=None):
        source_sensors = source_sensors or {}
        observations = []
        distances = []
        range_distances = []
        errors = []
        comparison_now, comparison_ros_now = time.monotonic(), seconds(header.stamp)
        target_enabled = getattr(self, 'target_tracking_enabled', False)
        diagnostics = []
        markers = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
        self._workspace_marker(markers, header)
        component_cache = {}
        merged_bits = int(np.bitwise_or.reduce(masks, initial=np.uint8(0)))

        def component_candidates(source_bits):
            # Reuse one result for sensors with the same eligible source set.
            # Ineligible sources cannot make a small candidate meet the floor.
            source_bits &= merged_bits
            if source_bits not in component_cache:
                started = time.monotonic()
                subset = (masks & source_bits) != 0
                candidate_indices = indices[subset]
                candidate_masks = masks[subset] & source_bits
                result = filter_small_components_6(candidate_indices, self.min_component_voxels)
                component_cache[source_bits] = {
                    "indices": candidate_indices[result.keep], "masks": candidate_masks[result.keep],
                    "sizes": result.sizes[result.keep], "input_voxel_count": len(candidate_indices),
                    "labels": result.labels[result.keep],
                    "removed_voxel_count": int(np.count_nonzero(~result.keep)),
                    "component_count": result.component_count,
                    "removed_component_count": result.removed_component_count,
                    "elapsed_s": time.monotonic() - started,
                }
            return component_cache[source_bits]

        merged = component_candidates(merged_bits)
        available = [name for name, report in reports.items()
                     if report["status"] in ("ready", "empty_after_filter")]
        for i, sensor in enumerate(sensors):
            distance_sensor = sensor
            hit = None
            selected_source = None
            per_source = {}
            target_details = {}
            huber_results = {}
            front_count = 0
            components = None
            selected_component_size = None
            status = sensor["status"]
            if sensor["position"] is not None and robot_ok:
                eligible = {}
                poses = {}
                for name in available:
                    report = reports[name]
                    if name == "static":
                        # Only the search envelope inside the allowed workspace needs
                        # cache coverage. Sensor positions may lie outside that box.
                        bounds = search_aabb([sensor["position"]],
                                             self.max_search_distance_m + self.voxel_size_m / 2.0,
                                             self.workspace_min, self.workspace_max)
                        if bounds is None:
                            per_source[name + "_sensor_status"] = "search_outside_workspace"
                            continue
                        lo, hi = bounds
                        if (np.any(lo < self.static["lo"] - 1e-9)
                                or np.any(hi > self.static["hi"] + 1e-9)):
                            per_source[name + "_sensor_status"] = "sensor_outside_cached_roi"
                            continue
                    else:
                        historical = source_sensors.get(name)
                        if historical is None or historical[i]["position"] is None:
                            per_source[name + "_sensor_status"] = (
                                historical[i]["status"] if historical is not None
                                else "missing_sensor_tf_at_cloud_stamp")
                            continue
                        delta = abs(historical[i]["stamp"] - report["stamp_s"])
                        per_source[name + "_sensor_stamp_delta_s"] = delta
                        if delta > self.max_source_sensor_delta_s:
                            per_source[name + "_sensor_status"] = "unsynchronized_sensor_pose"
                            continue
                    per_source[name + "_sensor_status"] = "eligible"
                    eligible[name] = None
                    poses[name] = sensor if name == "static" else historical[i]
                eligible_bits = sum(SOURCE_BITS[name] for name in eligible)
                components = component_candidates(eligible_bits)
                candidate_indices, candidate_masks = components["indices"], components["masks"]
                # Size is measured on the complete eligible union before the
                # per-sensor forward cut, preserving supported surface endpoints.
                front_union = np.zeros(len(candidate_indices), dtype=bool)
                for name in eligible:
                    pose = poses[name]
                    bit = SOURCE_BITS[name]
                    front = ((candidate_masks & bit) != 0) & front_voxel_mask(
                        pose["position"], pose["forward"], candidate_indices,
                        self.voxel_size_m, self.origin,
                        half_fov_deg=float(getattr(self, "search_half_fov_deg", 90.0)))
                    front_union |= front
                    front_indices = candidate_indices[front]
                    front_labels = components['labels'][front]
                    count = len(front_indices)
                    per_source[name + "_front_voxel_count"] = count
                    per_source[name + "_sensor_position_m"] = pose["position"].tolist()
                    per_source[name + "_sensor_tf_stamp_s"] = pose["stamp"]
                    center_candidate = nearest_center(
                        pose["position"], front_indices,
                        np.full(count, bit, dtype=np.uint8),
                        self.voxel_size_m, self.origin, self.max_search_distance_m)
                    per_source[name + "_voxel_center_distance_m"] = (
                        center_candidate.distance_m if center_candidate else float("nan"))
                    if name != "static" and self.use_point_representatives:
                        entry = self.clouds[name]
                        rows = observation_rows(front_indices, entry["indices"])
                        centroid_candidate = nearest_observation(
                            pose["position"], pose["forward"], front_indices,
                            np.full(count, bit, dtype=np.uint8),
                            entry["representatives"][rows], entry["point_counts"][rows],
                            self.voxel_size_m, self.origin, self.max_search_distance_m,
                            self.workspace_min, self.workspace_max)
                        per_source[name + "_legacy_centroid_distance_m"] = (
                            centroid_candidate.distance_m if centroid_candidate else float("nan"))
                        if self.cloud_distance_method == "huber":
                            huber_started = time.monotonic()
                            # Only points belonging to retained/front source voxels
                            # can contribute. They retain their original coordinates.
                            cell_to_front = np.full(len(entry["indices"]), -1, dtype=np.int64)
                            cell_to_front[rows] = np.arange(count)
                            inputs = dict(
                                sensor=pose["position"], forward=pose["forward"], indices=front_indices,
                                source_masks=np.full(count, bit, dtype=np.uint8),
                                component_labels=front_labels, points=entry["points"],
                                point_cell_rows=cell_to_front[entry["point_rows"]],
                                voxel_size=self.voxel_size_m, origin=self.origin,
                                max_distance=self.max_search_distance_m,
                                workspace_min=self.workspace_min, workspace_max=self.workspace_max,
                                local_radius=self.huber_local_radius_m,
                                huber_delta=self.huber_delta_m, min_points=self.huber_min_points)
                            if self.huber_track_region:
                                key = (i, name)
                                if key not in self.huber_trackers:
                                    self.huber_trackers[key] = HuberRegionTracker(
                                        match_distance=self.huber_region_match_distance_m,
                                        max_gap=self.huber_track_max_gap_s)
                                cloud_ns = stamp_ns(entry["message"].header.stamp)
                                cache = getattr(self, "_huber_result_cache", None)
                                cache_key = (
                                    cloud_ns,
                                    tuple(np.round(pose["position"], 6)),
                                    tuple(np.round(pose["forward"], 6)),
                                    len(front_indices),
                                )
                                cached_entry = cache.get(key) if cache is not None else None
                                if cached_entry is not None and cached_entry[0] == cache_key:
                                    tracking = HuberTrackingResult(cached_entry[1], "reused_frame", False)
                                else:
                                    tracking = self.huber_trackers[key].select(cloud_ns, **inputs)
                                    if cache is not None:
                                        cache[key] = (cache_key, tracking.observation)
                                result = tracking.observation
                                per_source.update({name + "_" + k: v for k, v in {
                                    "huber_tracking_status": tracking.status,
                                    "huber_tracking_new_frame": tracking.is_new_frame,
                                    "huber_pending_switch_frames": tracking.pending_switch_frames,
                                }.items()})
                            else:
                                result = huber_observation(**inputs)
                                per_source[name + "_huber_tracking_status"] = "disabled"
                            huber_results[name] = result
                            candidate = result.hit
                            per_source.update({name + "_" + k: v for k, v in {
                                "huber_status": result.status,
                                "huber_elapsed_s": time.monotonic()-huber_started,
                                "huber_local_point_count": result.local_point_count,
                                "huber_local_voxel_count": result.local_voxel_count,
                                "raw_min_distance_m": (result.minimum_hit.distance_m
                                                       if result.minimum_hit else float("nan")),
                                "huber_estimate_distance_m": (result.estimate.distance_m
                                                              if result.estimate else float("nan")),
                            }.items()})
                        else:
                            candidate = centroid_candidate
                    else:
                        candidate = center_candidate
                    eligible[name] = candidate
                    per_source[name + "_distance_m"] = candidate.distance_m if candidate else float("nan")
                front_count = int(np.count_nonzero(front_union))
                valid_hits = [(name, candidate) for name, candidate in eligible.items() if candidate is not None]
                original_valid_hits = bool(valid_hits)
                if target_enabled:
                    # Preserve evidence only when the last confirming source is
                    # specifically excluded by historical sensor TF, not by
                    # Huber, component size, stale clouds or robot geometry.
                    confirming_source = self.target_trackers[i].confirm_source
                    missing_tf = str(per_source.get(
                        str(confirming_source) + '_sensor_status', '')).startswith('missing_sensor_tf')
                    chosen, target_details = self._select_target(
                        i, eligible, reports, comparison_ros_now,
                        tf_unavailable=not original_valid_hits and missing_tf)
                    valid_hits = [(chosen.source, chosen.hit)] if chosen is not None else []
                if valid_hits:
                    selected_source, hit = min(valid_hits, key=lambda item: item[1].distance_m)
                    distance_sensor = poses[selected_source]
                    row = int(np.flatnonzero(np.all(candidate_indices == hit.index, axis=1))[0])
                    selected_component_size = int(components["sizes"][row])
                    status = ("valid" if len(eligible) == 3
                              and all(r.status in ("ready", "no_retained_points")
                                      for r in huber_results.values()) else "partial_sources")
                else:
                    if target_enabled and original_valid_hits:
                        status = target_details['target_status']
                    elif eligible and components["input_voxel_count"] and not len(candidate_indices):
                        status = "no_component_meets_min_size"
                    elif any(r.status in ("insufficient_local_points", "huber_not_converged")
                             for r in huber_results.values()):
                        status = "no_usable_cloud_representative"
                    else:
                        status = "no_obstacle_voxel_in_front_range" if eligible else "no_usable_sources"
            elif sensor["position"] is not None:
                status = "robot_geometry_unavailable"
            if target_enabled and not target_details:
                # Age/reset the guard even when TF or robot geometry is unavailable.
                _, target_details = self._select_target(
                    i, {}, reports, comparison_ros_now,
                    tf_unavailable=robot_ok and str(sensor['status']).startswith('missing_sensor_tf'))
            distance = hit.distance_m if hit else float("nan")
            observation = VisionObservation.from_hit(selected_source, hit, distance_sensor) if hit else None
            observation_stamp = (self.clouds[selected_source]["message"].header.stamp
                                 if selected_source in ("dynamic", "human") else header.stamp)
            observations.append((stamp_ns(observation_stamp), observation))
            distances.append(distance)
            self.scalar_pubs[i].publish(Float32(data=distance))
            comparison = (self._compare_cloud_range(i, distance, comparison_ros_now, comparison_now, selected_source)
                          if selected_source in ("dynamic", "human") else
                          self._compare_range(i, distance, comparison_ros_now, comparison_now))
            range_distances.append(comparison["sensor_distance_m"])
            errors.append(comparison["distance_error_m"])
            if comparison["comparison_sample_is_new"]:
                self.range_scalar_pubs[i].publish(Float32(data=range_distances[-1]))
                self.error_scalar_pubs[i].publish(Float32(data=errors[-1]))
            robust = huber_results.get(selected_source)
            raw_min = (robust.minimum_hit.distance_m if robust and robust.minimum_hit
                       else float("nan"))
            raw_error = (raw_min - comparison["sensor_distance_m"]
                         if comparison["comparison_status"] == "valid" else float("nan"))
            self.raw_min_scalar_pubs[i].publish(Float32(data=raw_min))
            if comparison["comparison_sample_is_new"]:
                self.raw_min_error_scalar_pubs[i].publish(Float32(data=raw_error))
            values = {"sensor_frame": sensor["frame"], "distance_m": distance,
                      "depth_topic": getattr(self, "depth_topic", ""),
                      "target_tracking_enabled": target_enabled,
                      "distance_definition": ("sensor_surface_reference_point_to_huber_selected_observation"
                                              if robust and hit else
                                              "sensor_surface_reference_point_to_observation_centroid"
                                              if hit and hit.observation_point is not None
                                              else "sensor_surface_reference_point_to_voxel_center"),
                      "use_point_representatives": self.use_point_representatives,
                      "cloud_distance_method": self.cloud_distance_method,
                      "huber_local_radius_m": self.huber_local_radius_m,
                      "huber_delta_m": self.huber_delta_m,
                      "huber_min_points": self.huber_min_points,
                      "huber_track_region": self.huber_track_region,
                      "huber_region_match_distance_m": self.huber_region_match_distance_m,
                      "huber_switch_margin_m": self.huber_switch_margin_m,
                      "huber_switch_frames": self.huber_switch_frames,
                      "huber_track_max_gap_s": self.huber_track_max_gap_s,
                      "raw_min_distance_m": raw_min, "raw_min_distance_error_m": raw_error,
                      "legacy_centroid_distance_m": per_source.get(
                          str(selected_source) + "_legacy_centroid_distance_m", float("nan")),
                      "voxel_size_m": self.voxel_size_m, "grid_origin_m": self.origin.tolist(),
                      "surface_offset_local_m": self.offsets[i].tolist(),
                      "sequence": self.sequence, "merged_voxel_count": len(merged["indices"]),
                      "merged_voxel_count_before_component_filter": len(indices),
                      "merged_component_removed_voxel_count": merged["removed_voxel_count"],
                      "component_connectivity": 6,
                      "min_component_voxels": self.min_component_voxels,
                      "search_region": (
                          "sphere_workspace_and_forward_half_space_by_voxel_center"
                          if self.search_half_fov_deg >= 90.0
                          else "sphere_workspace_and_forward_cone_by_voxel_center"
                      ),
                      "search_half_fov_deg": self.search_half_fov_deg,
                      "front_voxel_count": front_count,
                      "workspace_min_m": self.workspace_min.tolist(),
                      "workspace_max_m": self.workspace_max.tolist(),
                      "workspace_bounds_source": self.workspace_bounds_source,
                      "workspace_bounds_topic": self.workspace_bounds_topic,
                      "workspace_bounds_marker_stamp_s": self.workspace_bounds_stamp,
                      "current_robot_removed_voxel_count": removed, "compute_elapsed_s": elapsed,
                      "robot_radius_shrink_m": self.robot_radius_shrink_m,
                      "robot_filter_margin_m": self.robot_filter_margin_m,
                      **per_source, **comparison, **target_details}
            if components is not None:
                values.update(component_input_voxel_count=components["input_voxel_count"],
                              component_kept_voxel_count=len(components["indices"]),
                              component_removed_voxel_count=components["removed_voxel_count"],
                              component_count=components["component_count"],
                              component_removed_count=components["removed_component_count"],
                              component_filter_elapsed_s=components["elapsed_s"])
            if sensor["position"] is not None:
                values.update(sensor_position_m=distance_sensor["position"].tolist(),
                              sensor_tf_stamp_s=distance_sensor["stamp"],
                              sensor_forward_base_link=distance_sensor["forward"].tolist(),
                              latest_sensor_position_m=sensor["position"].tolist(),
                              latest_sensor_tf_stamp_s=sensor["stamp"],
                              sensor_forward_local=self.forward_local.tolist())
            if hit:
                values.update(selected_source=selected_source, source_mask=hit.source_mask & eligible_bits,
                              voxel_sources=source_names(int(candidate_masks[row])),
                              voxel_index=hit.index.tolist(), voxel_center_m=hit.center.tolist(),
                              distance_endpoint_m=hit.endpoint.tolist(),
                              representative_point_count=hit.observation_count,
                              representative_method=("observed_point_nearest_local_huber_distance"
                                                     if robust else "mean_of_finite_source_frame_points"
                                                     if hit.observation_point is not None else "voxel_center"),
                              selected_voxel_center_distance_m=float(np.linalg.norm(
                                  hit.center - distance_sensor["position"])),
                              endpoint_minus_voxel_center_m=(hit.endpoint - hit.center).tolist(),
                              selected_component_voxel_count=selected_component_size)
            if robust and robust.estimate:
                values.update(huber_status=robust.status,
                              huber_estimate_distance_m=robust.estimate.distance_m,
                              huber_local_point_count=robust.local_point_count,
                              huber_local_voxel_count=robust.local_voxel_count,
                              huber_downweighted_point_count=robust.estimate.downweighted_count,
                              huber_weight_sum=robust.estimate.weight_sum,
                              huber_iterations=robust.estimate.iterations,
                              huber_endpoint_snap_m=distance-robust.estimate.distance_m,
                              huber_region_anchor_m=robust.region_anchor.tolist(),
                              huber_region_center_m=robust.region_center.tolist(),
                              huber_region_association_distance_m=robust.association_distance_m,
                              huber_tracking_status=per_source.get(str(selected_source) + "_huber_tracking_status", "disabled"),
                              huber_pending_switch_frames=per_source.get(
                                  str(selected_source) + "_huber_pending_switch_frames", 0),
                              raw_min_endpoint_m=robust.minimum_hit.endpoint.tolist())
            for name, report in reports.items():
                values.update({name + "_" + key: value for key, value in report.items()})
            diagnostics.append(DiagnosticStatus(
                name=f"proximity_voxel_distance/sensor_{i+1}", hardware_id=sensor["frame"],
                level=DiagnosticStatus.OK if status == "valid" else DiagnosticStatus.WARN,
                message=status, values=[KeyValue(key=k, value=str(v)) for k, v in values.items()]))
            self._sensor_markers(markers, header, i, distance_sensor, hit, status)
        self.distance_pub.publish(Float32MultiArray(
            layout=self._layout(), data=distances))
        self.range_distance_pub.publish(Float32MultiArray(
            layout=self._layout(), data=range_distances))
        self.error_pub.publish(Float32MultiArray(layout=self._layout(), data=errors))
        self.status_pub.publish(DiagnosticArray(header=header, status=diagnostics))
        now = time.monotonic()
        any_hit = any(math.isfinite(d) for d in distances)
        if len(merged["indices"]) > 0 or any_hit:
            self._last_nonempty_rviz_wall = now
        transient_outage = (not robot_ok) or all(
            str(s.get("status", "")).startswith("missing_sensor_tf") for s in sensors
        )
        grace_s = float(getattr(self, "rviz_marker_clear_grace_s", 0.0))
        hold_rviz = (
            grace_s > 0.0
            and len(merged["indices"]) == 0
            and not any_hit
            and transient_outage
            and (now - getattr(self, "_last_nonempty_rviz_wall", 0.0)) <= grace_s
        )
        if not hold_rviz:
            self.marker_pub.publish(markers)
            if self.publish_merged_voxels and self.voxel_pub.get_subscription_count():
                centers = centers_of(merged["indices"], self.voxel_size_m, self.origin)
                fields = [PointField(name=name, offset=4*j, datatype=PointField.FLOAT32, count=1)
                          for j, name in enumerate(("x", "y", "z", "source_mask"))]
                rows = np.ascontiguousarray(
                    np.column_stack((centers, merged["masks"].astype(float))), dtype="<f4"
                )
                self.voxel_pub.publish(PointCloud2(
                    header=header,
                    height=1,
                    width=len(rows),
                    fields=fields,
                    is_bigendian=False,
                    point_step=16,
                    row_step=16 * len(rows),
                    is_dense=True,
                    data=array("B", rows.tobytes()),
                ))
        self.sensor_tf_marker_pub.publish(self._sensor_tf_markers(header, sensors))
        if now - self.last_log >= 2.0:
            self.last_log = now
            self.get_logger().info("Voxel distances [m]: " + ", ".join(
                f"{s['frame']}={d:.3f}" for s, d in zip(sensors, distances)) +
                f"; voxels={len(merged['indices'])}; small_component_removed={merged['removed_voxel_count']}; sources=" + ",".join(
                    f"{name}:{report['status']}" for name, report in reports.items()))

        return observations

    def _clear_fusion(self):
        self.fusion_ticks.clear()
        for history in self.fusion_histories:
            history.clear()
        for fusion in getattr(self, "causal_fusions", ()):
            fusion.reset()
        if hasattr(self, "latest_vision_obs"):
            self.latest_vision_obs = [(0, None)] * 4
        self._last_causal_tick_ns = None

    def _publish_fusion(self, header, observations):
        tick = stamp_ns(header.stamp)
        mode = getattr(self, "fusion_mode", "delayed")
        if mode == "causal":
            last_tick = getattr(self, "_last_causal_tick_ns", None)
            if last_tick is not None and tick <= last_tick:
                if tick == last_tick:
                    return
                self._clear_fusion()
                for history in self.range_histories:
                    history.clear()
            self._last_causal_tick_ns = tick
            if not hasattr(self, "causal_fusions"):
                self.causal_fusions = [CausalLinkFusion() for _ in range(4)]
            if not hasattr(self, "latest_vision_obs"):
                self.latest_vision_obs = [(0, None)] * 4
            now_ros = seconds(header.stamp)
            now_wall = time.monotonic()
            for i, (obs_stamp_ns, obs) in enumerate(observations):
                if obs is not None and obs_stamp_ns >= self.latest_vision_obs[i][0]:
                    self.latest_vision_obs[i] = (obs_stamp_ns, obs)
                v_stamp_ns, v_obs = self.latest_vision_obs[i]
                entry = self.latest_ranges[i] if hasattr(self, "latest_ranges") else None
                report = self._range_report(
                    i, math.nan, now_ros, now_wall, entry, now_ros,
                    self.max_range_age_s, "causal_latest_range",
                )
                prox_valid = report["comparison_status"] in ("valid", "vision_distance_unavailable")
                p_stamp_ns = stamp_ns(entry["message"].header.stamp) if entry else 0
                result = self.causal_fusions[i].update(
                    tick, v_obs, v_stamp_ns,
                    report["sensor_distance_m"], p_stamp_ns, prox_valid,
                )
                self.fusion_pubs[i].publish(self.fusion_type(
                    header=Header(stamp=header.stamp, frame_id=self.sensor_frames[i]),
                    status=result.status,
                    vision_method=result.vision_method,
                    vision_source=result.vision_source,
                    fused_distance_m=result.fused_distance_m,
                    vision_distance_m=result.vision_distance_m,
                    proximity_distance_m=result.proximity_distance_m,
                    bearing_deg=result.bearing_deg,
                    vision_fraction=result.vision_fraction,
                    vision_before=Time(nanoseconds=result.vision_stamp_ns).to_msg(),
                    vision_after=Time(nanoseconds=result.vision_stamp_ns).to_msg(),
                    proximity_stamp=Time(nanoseconds=result.prox_stamp_ns).to_msg(),
                ))
            return

        if self.fusion_ticks and tick <= self.fusion_ticks[-1]:
            if tick == self.fusion_ticks[-1]:
                return
            self._clear_fusion()
            # Drop range samples from the previous ROS clock epoch.
            for history in self.range_histories:
                history.clear()
        self.fusion_ticks.append(tick)
        for history, (stamp, observation) in zip(self.fusion_histories, observations):
            if observation is not None:
                history.add(stamp, observation)
        if len(self.fusion_ticks) < self.fusion_ticks.maxlen:
            return
        frame_ns = self.fusion_ticks[0]
        frame_stamp = Time(nanoseconds=frame_ns).to_msg()
        tolerance = int(self.max_cloud_range_stamp_delta_s * 1e9)
        now = time.monotonic()
        delay_s = max(0.0, seconds(header.stamp) - frame_ns * 1e-9)
        delay_age_limit = self.max_range_age_s + delay_s
        for i, history in enumerate(self.fusion_histories):
            vision = history.sample(frame_ns, tolerance, int(self.fusion_max_span_s * 1e9),
                                    self.fusion_max_step_m)
            # A nearby direct observation uses its own stamp. An interpolated
            # estimate belongs to the delayed tick, including when the raw tick was invalid.
            reference = vision.before_ns if vision.method == "observed" else frame_ns
            entry = self.range_histories[i].nearest(reference)
            report = self._range_report(i, vision.distance, seconds(header.stamp), now, entry,
                                        reference * 1e-9, self.max_cloud_range_stamp_delta_s,
                                        "nearest_buffered_range_at_cloud_stamp",
                                        max_age_s=delay_age_limit)
            status = report["comparison_status"]
            range_ns = stamp_ns(entry["message"].header.stamp) if entry else 0
            if status == "valid" and abs(range_ns - frame_ns) > tolerance:
                status = "range_frame_time_mismatch"
            fused = fraction = math.nan
            if vision.bearing_deg > self.fusion_proximity_half_fov_deg:
                fused, fraction, status = vision.distance, 1., "vision_only_outside_fov"
            elif status == "valid":
                fraction = vision_fraction(vision.bearing_deg, self.fusion_angle_scale_deg)
                fused = fraction * vision.distance + (1. - fraction) * report["sensor_distance_m"]
                status = "fused"
            self.fusion_pubs[i].publish(self.fusion_type(
                header=Header(stamp=frame_stamp, frame_id=self.sensor_frames[i]),
                status=status, vision_method=vision.method, vision_source=vision.source,
                fused_distance_m=fused, vision_distance_m=vision.distance,
                proximity_distance_m=report["sensor_distance_m"], bearing_deg=vision.bearing_deg,
                vision_fraction=fraction, vision_before=Time(nanoseconds=vision.before_ns).to_msg(),
                vision_after=Time(nanoseconds=vision.after_ns).to_msg(),
                proximity_stamp=Time(nanoseconds=range_ns).to_msg()))

    def _layout(self):
        return MultiArrayLayout(dim=[MultiArrayDimension(
            label="sensor_frames=" + ",".join(self.sensor_frames), size=4, stride=4)])

    def _sensor_tf_markers(self, header, sensors):
        """Render only configured sensor TF origins and their full XYZ axes."""
        array = MarkerArray(markers=[Marker(header=header, action=Marker.DELETEALL)])
        for index, sensor in enumerate(sensors):
            if sensor["position"] is None:
                continue
            origin, rotation = sensor["tf_origin"], sensor["rotation"]
            for axis, color in enumerate(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))):
                marker = Marker(header=header, ns=f"{sensor['frame']}/sensor_tf_axes", id=3 * index + axis,
                                type=Marker.ARROW, action=Marker.ADD)
                marker.pose.orientation.w = 1.0
                marker.scale = Vector3(x=0.003, y=0.007, z=0.012)
                marker.color.r, marker.color.g, marker.color.b = color
                marker.color.a = 1.0
                marker.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                                 for p in (origin, origin + 0.07 * rotation[:, axis])]
                marker.lifetime = Duration(seconds=max(0.3, 3.0 / self.distance_rate_hz)).to_msg()
                array.markers.append(marker)
            label = Marker(header=header, ns=f"{sensor['frame']}/sensor_tf_names", id=index,
                           type=Marker.TEXT_VIEW_FACING, action=Marker.ADD)
            label.pose.orientation.w = 1.0
            position = origin + (0.0, 0.0, 0.08)
            label.pose.position = Point(x=float(position[0]), y=float(position[1]), z=float(position[2]))
            label.scale.z = 0.025
            label.color.r = label.color.g = label.color.b = label.color.a = 1.0
            label.text = sensor["frame"]
            label.lifetime = Duration(seconds=max(0.3, 3.0 / self.distance_rate_hz)).to_msg()
            array.markers.append(label)
        return array

    def _workspace_marker(self, array, header):
        marker = Marker(header=header, ns="workspace_bounds", id=0,
                        type=Marker.LINE_LIST, action=Marker.ADD)
        marker.pose.orientation.w = 1.0
        marker.scale.x = 0.012
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.05, 0.85, 1.0, 0.8
        marker.lifetime = Duration(seconds=max(0.3, 3.0 / self.distance_rate_hz)).to_msg()
        corners = [(x, y, z)
                   for x in (self.workspace_min[0], self.workspace_max[0])
                   for y in (self.workspace_min[1], self.workspace_max[1])
                   for z in (self.workspace_min[2], self.workspace_max[2])]
        marker.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                         for i in range(8) for j in (i ^ 1, i ^ 2, i ^ 4) if i < j
                         for p in (corners[i], corners[j])]
        array.markers.append(marker)

    def _sensor_markers(self, array, header, index, sensor, hit, status):
        if sensor["position"] is None:
            return
        position = sensor["position"]
        color = ((0.2, 0.7, 1.0), (1.0, 0.55, 0.1), (0.95, 0.2, 0.85), (0.3, 1.0, 0.4))[index]
        def make(ns, kind, point):
            # RViz can toggle each sensor without altering calculations or topics.
            marker = Marker(header=header, ns=f"{sensor['frame']}/{ns}", id=index,
                            type=kind, action=Marker.ADD)
            marker.pose.orientation.w = 1.0
            marker.pose.position = Point(x=float(point[0]), y=float(point[1]), z=float(point[2]))
            marker.color.r, marker.color.g, marker.color.b = color
            marker.color.a = 0.9
            marker.lifetime = Duration(seconds=max(0.3, 3.0/self.distance_rate_hz)).to_msg()
            array.markers.append(marker)
            return marker
        origin = make("sensor_surface", Marker.SPHERE, position)
        origin.scale = Vector3(x=0.025, y=0.025, z=0.025)
        forward = make("sensor_forward", Marker.ARROW, np.zeros(3))
        forward.scale = Vector3(x=0.008, y=0.02, z=0.03)
        forward.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                          for p in (position, position + 0.15 * sensor["forward"])]
        text = make("distance_labels", Marker.TEXT_VIEW_FACING, position + (0, 0, 0.06))
        text.scale.z = 0.04
        text.text = (f"{index+1}: {hit.distance_m:.3f} m" if hit else
                     f"{index+1}: checking farther distance" if status == "target_jump_pending" else
                     f"{index+1}: {status}")
        if hit is None:
            return
        cube = make("nearest_voxel", Marker.CUBE, hit.center)
        cube.scale = Vector3(x=self.voxel_size_m, y=self.voxel_size_m, z=self.voxel_size_m)
        cube.color.a = 0.65
        end = make("distance_endpoint", Marker.SPHERE, hit.endpoint)
        end.scale = Vector3(x=0.015, y=0.015, z=0.015)
        line = make("distance_segments", Marker.LINE_LIST, np.zeros(3))
        line.scale.x = 0.007
        line.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                       for p in (position, hit.endpoint)]


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ProximityVoxelDistanceNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
