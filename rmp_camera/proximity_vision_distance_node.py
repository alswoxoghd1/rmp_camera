"""Compare event-driven ToF ranges with static ESDF and observed point surfaces."""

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
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, Range
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32MultiArray, MultiArrayDimension
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from rmp_camera.esdf_collision_query_node import EsdfGrid
from rmp_camera.proximity_esdf_bearing_core import (
    normalize_vector, quaternion_to_rotation_matrix,
)
from rmp_camera.proximity_vision_distance_core import (
    nearest_supported_surface, static_esdf_surface_points, without_robot_points,
)


SOURCES = ("static_esdf", "dynamic_points", "human_points")


def _stamp_seconds(stamp):
    return float(stamp.sec) + 1e-9 * float(stamp.nanosec)


class ProximityVisionDistanceNode(Node):
    def __init__(self):
        super().__init__("proximity_vision_distance_node")
        defaults = {
            "service_name": "/nvblox_node/get_esdf_and_gradient",
            "dynamic_points_topic": "/nvblox_node/dynamic_points",
            "human_points_topic": "/rmp_camera/human_points",
            "robot_marker_topic": "/rmp_camera/robot_collision_sphere_markers",
            "target_frame": "base_link",
            "range_topics": [f"/proximity_distance{i}" for i in range(1, 5)],
            "sensor_frames": ["tof6_1_L", "tof6_1_F", "tof6_1_R", "tof6_1_U"],
            "sensor_forward_axis": [1.0, 0.0, 0.0],
            "sensor_surface_offsets_m": [0.0] * 12,
            "range_scale": 0.001,
            "range_change_epsilon_m": 0.001,
            "min_valid_range_m": 0.02,
            "max_valid_range_m": 0.999,
            "max_search_distance_m": 1.5,
            "axis_tube_radius_m": 0.075,
            "point_support_depth_m": 0.05,
            "min_point_support": 3,
            "static_surface_band_m": 0.10,
            "max_cloud_receive_age_s": 0.5,
            "max_cloud_stamp_delta_s": 0.35,
            "max_marker_receive_age_s": 0.3,
            "max_marker_stamp_delta_s": 0.12,
            "required_robot_sphere_count": 35,
            "max_sensor_tf_stamp_delta_s": 0.05,
            "max_range_receive_age_s": 0.5,
            "robot_filter_margin_m": 0.0,
            "agreement_tolerance_m": 0.10,
            "comparison_rate_hz": 5.0,
            "esdf_service_timeout_s": 0.75,
            "max_esdf_grid_voxels": 500000,
            "unobserved_distance_value": -1000.0,
            "sensor_distance_topic": "/rmp_camera/proximity_vision_sensor_distance_m",
            "vision_distance_topic": "/rmp_camera/proximity_vision_distance_m",
            "distance_error_topic": "/rmp_camera/proximity_vision_distance_error_m",
            "diagnostic_topic": "/rmp_camera/proximity_vision_distance_status",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        for name in defaults:
            setattr(self, name, self.get_parameter(name).value)
        self.range_topics = list(self.range_topics)
        self.sensor_frames = list(self.sensor_frames)
        count = len(self.range_topics)
        if count != 4 or len(self.sensor_frames) != count:
            raise ValueError("This experiment requires four range topics and frames")
        self.forward_local = normalize_vector(self.sensor_forward_axis)
        offsets = np.asarray(self.sensor_surface_offsets_m, dtype=np.float64)
        if offsets.size != 3 * count or not np.isfinite(offsets).all():
            raise ValueError("sensor_surface_offsets_m must have three finite values per sensor")
        self.offsets = offsets.reshape(count, 3)
        if not (0 < self.min_valid_range_m < self.max_valid_range_m
                < self.max_search_distance_m and self.axis_tube_radius_m > 0
                and self.min_point_support >= 1 and self.point_support_depth_m > 0
                and self.static_surface_band_m > 0 and self.range_scale > 0
                and self.range_change_epsilon_m >= 0 and self.comparison_rate_hz > 0
                and self.esdf_service_timeout_s > 0
                and self.max_sensor_tf_stamp_delta_s >= 0):
            raise ValueError("Invalid proximity vision distance parameters")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.esdf_client = self.create_client(EsdfAndGradients, self.service_name)
        self.latest_ranges = {}
        self.last_compared = [None] * count
        self.dirty = set()
        self.next_sensor = 0
        self.clouds = {}
        self.robot_geometry = None
        self.pending = None
        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.range_subs = [
            self.create_subscription(
                Range, topic, lambda msg, i=i: self._range_callback(i, msg), sensor_qos
            ) for i, topic in enumerate(self.range_topics)
        ]
        self.dynamic_sub = self.create_subscription(
            PointCloud2, self.dynamic_points_topic,
            lambda msg: self._cloud_callback("dynamic_points", msg), sensor_qos)
        self.human_sub = self.create_subscription(
            PointCloud2, self.human_points_topic,
            lambda msg: self._cloud_callback("human_points", msg), sensor_qos)
        self.marker_sub = self.create_subscription(
            MarkerArray, self.robot_marker_topic, self._marker_callback, 2)
        self.sensor_pub = self.create_publisher(
            Float32MultiArray, self.sensor_distance_topic, 2)
        self.vision_pub = self.create_publisher(
            Float32MultiArray, self.vision_distance_topic, 2)
        self.error_pub = self.create_publisher(
            Float32MultiArray, self.distance_error_topic, 2)
        self.diagnostic_pub = self.create_publisher(
            DiagnosticArray, self.diagnostic_topic, 2)
        self.timer = self.create_timer(1.0 / self.comparison_rate_hz, self._tick)
        self.get_logger().info(
            "ToF/vision distance experiment started: "
            f"frames={self.sensor_frames}, sources={SOURCES}, "
            f"diagnostic_axis_tube_radius={self.axis_tube_radius_m:.3f} m"
        )

    def _range_callback(self, index, message):
        distance = float(message.range) * self.range_scale
        self.latest_ranges[index] = {
            "distance": distance, "stamp": _stamp_seconds(message.header.stamp),
            "stamp_msg": message.header.stamp, "message_frame": message.header.frame_id,
            "received": time.monotonic(),
        }
        previous = self.last_compared[index]
        if previous is None or not math.isfinite(distance) or not math.isfinite(previous):
            self.dirty.add(index)
        elif abs(distance - previous) >= self.range_change_epsilon_m:
            self.dirty.add(index)

    def _cloud_callback(self, source, message):
        self.clouds[source] = (message, time.monotonic())

    def _marker_callback(self, message):
        centers, radii = [], []
        stamp = 0.0
        for marker in message.markers:
            if marker.type != Marker.SPHERE or marker.action != Marker.ADD:
                continue
            if marker.header.frame_id != self.target_frame:
                self.robot_geometry = None
                return
            if stamp == 0.0:
                stamp = _stamp_seconds(marker.header.stamp)
            centers.append((marker.pose.position.x, marker.pose.position.y,
                            marker.pose.position.z))
            radii.append(0.5 * max(marker.scale.x, marker.scale.y, marker.scale.z))
        self.robot_geometry = (
            np.asarray(centers, dtype=np.float64).reshape(-1, 3),
            np.asarray(radii, dtype=np.float64), stamp, time.monotonic(),
        ) if centers else None

    def _tick(self):
        now = time.monotonic()
        if self.pending is not None:
            if now - self.pending["started"] > self.esdf_service_timeout_s:
                state = self.pending
                self.pending = None
                state["report"]["source_status"]["static_esdf"] = "service_timeout"
                state["report"]["esdf_query_elapsed_s"] = now - state["started"]
                self._publish(state["report"])
            return
        if not self.dirty:
            return
        index = min(self.dirty, key=lambda i: (i - self.next_sensor) % len(self.range_topics))
        self.dirty.remove(index)
        self.next_sensor = (index + 1) % len(self.range_topics)
        latest = self.latest_ranges[index]
        self.last_compared[index] = latest["distance"]
        report = {
            "index": index, "sensor_m": latest["distance"],
            "range_stamp": latest["stamp"],
            "message_frame": latest["message_frame"],
            "hits": {}, "source_status": {},
            "source_age": {}, "source_delta": {}, "status": "",
        }
        if now - latest["received"] > self.max_range_receive_age_s or not math.isfinite(latest["distance"]):
            report["status"] = "no_valid_range"
            self._publish(report)
            return
        if not self.min_valid_range_m <= latest["distance"] <= self.max_valid_range_m:
            report["status"] = "range_out_of_bounds"
            self._publish(report)
            return
        if self.robot_geometry is None:
            report["status"] = "no_robot_geometry"
            self._publish(report)
            return
        centers, radii, marker_stamp, marker_received = self.robot_geometry
        if len(centers) != self.required_robot_sphere_count:
            report["status"] = "incomplete_robot_geometry"
            self._publish(report)
            return
        if now - marker_received > self.max_marker_receive_age_s:
            report["status"] = "stale_robot_geometry"
            self._publish(report)
            return
        if latest["stamp"] <= 0 or marker_stamp <= 0 or abs(latest["stamp"] - marker_stamp) > self.max_marker_stamp_delta_s:
            report["status"] = "unsynchronized_robot_geometry"
            self._publish(report)
            return
        try:
            transform, tf_mode, tf_delta = self._lookup_sensor_transform(
                self.sensor_frames[index], latest["stamp_msg"], latest["stamp"])
            q, t = transform.transform.rotation, transform.transform.translation
            rotation = quaternion_to_rotation_matrix((q.x, q.y, q.z, q.w))
            sensor = np.asarray((t.x, t.y, t.z), dtype=np.float64)
            sensor += rotation @ self.offsets[index]
            forward = normalize_vector(rotation @ self.forward_local)
        except (TransformException, ValueError) as exc:
            report["status"] = f"missing_sensor_tf: {exc}"
            self._publish(report)
            return
        report["sensor_xyz"] = sensor
        report["forward_xyz"] = forward
        report["sensor_tf_lookup_mode"] = tf_mode
        report["sensor_tf_stamp_delta_s"] = tf_delta
        for source in ("dynamic_points", "human_points"):
            self._point_source(source, report, sensor, forward, centers, radii, now)
        if not self.esdf_client.service_is_ready():
            report["source_status"]["static_esdf"] = "service_unavailable"
            self._publish(report)
            return
        endpoint = sensor + forward * self.max_search_distance_m
        padding = self.axis_tube_radius_m + self.static_surface_band_m + 0.05
        aabb_min = np.minimum(sensor, endpoint) - padding
        aabb_max = np.maximum(sensor, endpoint) + padding
        request = EsdfAndGradients.Request()
        request.update_esdf = False
        request.visualize_esdf = False
        request.use_aabb = True
        request.frame_id = self.target_frame
        request.aabb_min_m = Point(x=float(aabb_min[0]), y=float(aabb_min[1]), z=float(aabb_min[2]))
        size = aabb_max - aabb_min
        request.aabb_size_m = Vector3(x=float(size[0]), y=float(size[1]), z=float(size[2]))
        state = {"report": report, "sensor": sensor, "forward": forward,
                 "centers": centers.copy(), "radii": radii.copy(), "started": now}
        try:
            future = self.esdf_client.call_async(request)
        except Exception as exc:
            report["source_status"]["static_esdf"] = f"service_call_error: {exc}"
            self._publish(report)
            return
        self.pending = state
        future.add_done_callback(lambda done, state=state: self._esdf_response(done, state))

    def _lookup_sensor_transform(self, frame, stamp_msg, stamp_sec):
        """Use an exact TF when available, otherwise a tightly bounded latest TF."""
        exact_error = None
        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame, frame, Time.from_msg(stamp_msg),
                timeout=Duration(seconds=0.0))
            tf_stamp = _stamp_seconds(transform.header.stamp)
            return transform, "exact", abs(stamp_sec - tf_stamp)
        except TransformException as exc:
            exact_error = exc
        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame, frame, Time(), timeout=Duration(seconds=0.0))
        except TransformException as latest_error:
            raise TransformException(
                f"exact lookup failed ({exact_error}); latest lookup failed ({latest_error})")
        tf_stamp = _stamp_seconds(transform.header.stamp)
        delta = abs(stamp_sec - tf_stamp) if tf_stamp > 0.0 else float("inf")
        if delta > self.max_sensor_tf_stamp_delta_s:
            raise TransformException(
                f"exact lookup failed ({exact_error}); latest TF differs by "
                f"{delta:.6f}s, limit={self.max_sensor_tf_stamp_delta_s:.6f}s")
        return transform, "latest_bounded_fallback", delta

    def _point_source(self, source, report, sensor, forward, centers, radii, now):
        cached = self.clouds.get(source)
        if cached is None:
            report["source_status"][source] = "no_cloud"
            return
        message, received = cached
        age = now - received
        delta = abs(report["range_stamp"] - _stamp_seconds(message.header.stamp))
        report["source_age"][source] = age
        report["source_delta"][source] = delta
        if age > self.max_cloud_receive_age_s:
            report["source_status"][source] = "stale_cloud"
            return
        if _stamp_seconds(message.header.stamp) <= 0 or delta > self.max_cloud_stamp_delta_s:
            report["source_status"][source] = "unsynchronized_cloud"
            return
        if not {"x", "y", "z"}.issubset({field.name for field in message.fields}):
            report["source_status"][source] = "invalid_cloud_fields"
            return
        if not message.header.frame_id:
            report["source_status"][source] = "missing_cloud_frame"
            return
        try:
            points = point_cloud2.read_points_numpy(
                message, field_names=["x", "y", "z"], skip_nans=True)
            points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
            if message.header.frame_id != self.target_frame:
                transform = self.tf_buffer.lookup_transform(
                    self.target_frame, message.header.frame_id,
                    Time.from_msg(message.header.stamp),
                    timeout=Duration(seconds=0.02),
                )
                t, q = transform.transform.translation, transform.transform.rotation
                rotation = quaternion_to_rotation_matrix((q.x, q.y, q.z, q.w))
                points = points @ rotation.T + (t.x, t.y, t.z)
        except (TransformException, ValueError, TypeError, BufferError) as exc:
            report["source_status"][source] = f"invalid_cloud_or_tf: {exc}"
            return
        # Crop before robot exclusion to bound the work for large source clouds.
        offset = points - sensor
        axial = offset @ forward
        lateral_sq = np.maximum(0.0, np.sum(offset * offset, axis=1) - axial * axial)
        points = points[(axial >= self.min_valid_range_m - 0.05)
                        & (axial <= self.max_search_distance_m + 0.05)
                        & (lateral_sq <= self.axis_tube_radius_m ** 2)]
        report.setdefault("source_points_before_robot_filter", {})[source] = len(points)
        points = without_robot_points(points, centers, radii, self.robot_filter_margin_m)
        report.setdefault("source_points_after_robot_filter", {})[source] = len(points)
        hit = nearest_supported_surface(
            points, sensor, forward, self.axis_tube_radius_m,
            self.min_valid_range_m, self.max_search_distance_m,
            self.min_point_support, self.point_support_depth_m,
        )
        report["source_status"][source] = "surface_found" if hit else "no_surface_in_axis_tube"
        if hit:
            report["hits"][source] = hit

    def _esdf_response(self, future, state):
        if self.pending is not state:
            return
        self.pending = None
        report = state["report"]
        report["esdf_query_elapsed_s"] = time.monotonic() - state["started"]
        try:
            response = future.result()
            if response is None or not response.success:
                raise ValueError("ESDF service returned no successful grid")
            grid = EsdfGrid(response, self.unobserved_distance_value)
            if not grid.valid:
                raise ValueError("invalid ESDF grid")
            if int(np.prod(grid.size, dtype=np.int64)) > self.max_esdf_grid_voxels:
                raise ValueError("ESDF query grid exceeds max_esdf_grid_voxels")
            points = static_esdf_surface_points(
                grid, state["sensor"], state["forward"],
                self.axis_tube_radius_m, self.min_valid_range_m,
                self.max_search_distance_m, self.static_surface_band_m,
            )
            points = without_robot_points(
                points, state["centers"], state["radii"], self.robot_filter_margin_m)
            hit = nearest_supported_surface(
                points, state["sensor"], state["forward"],
                self.axis_tube_radius_m, self.min_valid_range_m,
                self.max_search_distance_m,
            )
            report["source_status"]["static_esdf"] = (
                "surface_found" if hit else "no_observed_static_surface_in_axis_tube")
            if hit:
                report["hits"]["static_esdf"] = hit
                report["static_voxel_size_m"] = grid.voxel_size
        except Exception as exc:
            report["source_status"]["static_esdf"] = f"service_or_grid_error: {exc}"
        self._publish(report)

    def _array(self, index, value):
        msg = Float32MultiArray()
        msg.layout.dim = [MultiArrayDimension(
            label="sensor_frames=" + ",".join(self.sensor_frames),
            size=len(self.sensor_frames), stride=len(self.sensor_frames),
        )]
        msg.data = [float("nan")] * len(self.sensor_frames)
        msg.data[index] = float(value)
        return msg

    def _publish(self, report):
        index = report["index"]
        hits = report["hits"]
        selected_source = min(
            hits, key=lambda name: (hits[name].distance_m,
                                    SOURCES.index(name))) if hits else "none"
        vision_m = hits[selected_source].distance_m if hits else float("nan")
        error_m = vision_m - report["sensor_m"] if hits else float("nan")
        distance_spread = (
            max(hit.distance_m for hit in hits.values())
            - min(hit.distance_m for hit in hits.values())
            if len(hits) > 1 else 0.0
        )
        if not report["status"]:
            report["status"] = (
                "no_vision_surface" if not hits else
                "sources_disagree" if distance_spread > self.agreement_tolerance_m else
                "distance_agree" if abs(error_m) <= self.agreement_tolerance_m
                else "distance_mismatch"
            )
        self.sensor_pub.publish(self._array(index, report["sensor_m"]))
        self.vision_pub.publish(self._array(index, vision_m))
        self.error_pub.publish(self._array(index, error_m))
        values = {
            "sensor_frame": self.sensor_frames[index],
            "range_message_frame": report["message_frame"],
            "sensor_distance_m": report["sensor_m"],
            "vision_surface_distance_m": vision_m,
            "vision_minus_sensor_m": error_m,
            "vision_source_distance_spread_m": distance_spread,
            "selected_source": selected_source,
            "axis_tube_radius_m": self.axis_tube_radius_m,
            "axis_tube_is_calibrated_fov": False,
            "range_stamp_s": report["range_stamp"],
            "static_esdf_observation_age_s": "unknown",
        }
        if "sensor_xyz" in report:
            for axis, value in zip("xyz", report["sensor_xyz"]):
                values[f"sensor_{axis}_m"] = value
            for axis, value in zip("xyz", report["forward_xyz"]):
                values[f"forward_{axis}"] = value
            values["sensor_tf_lookup_mode"] = report["sensor_tf_lookup_mode"]
            values["sensor_tf_stamp_delta_s"] = report["sensor_tf_stamp_delta_s"]
        for source in SOURCES:
            hit = hits.get(source)
            values[f"{source}_status"] = report["source_status"].get(source, "not_queried")
            values[f"{source}_distance_m"] = hit.distance_m if hit else float("nan")
            values[f"{source}_minus_sensor_m"] = (
                hit.distance_m - report["sensor_m"] if hit else float("nan"))
            if hit:
                values[f"{source}_support_points"] = hit.support_count
                values[f"{source}_lateral_m"] = hit.lateral_m
                for axis, value in zip("xyz", hit.point):
                    values[f"{source}_point_{axis}_m"] = value
            if source in report["source_age"]:
                values[f"{source}_receive_age_s"] = report["source_age"][source]
                values[f"{source}_stamp_delta_s"] = report["source_delta"][source]
            if source in report.get("source_points_before_robot_filter", {}):
                values[f"{source}_points_before_robot_filter"] = (
                    report["source_points_before_robot_filter"][source])
                values[f"{source}_points_after_robot_filter"] = (
                    report["source_points_after_robot_filter"][source])
        if "static_voxel_size_m" in report:
            values["static_esdf_voxel_size_m"] = report["static_voxel_size_m"]
        if "esdf_query_elapsed_s" in report:
            values["static_esdf_query_elapsed_s"] = report["esdf_query_elapsed_s"]
        status = DiagnosticStatus()
        status.name = f"proximity_vision_distance/sensor_{index + 1}"
        status.hardware_id = self.range_topics[index]
        status.message = report["status"]
        status.level = (DiagnosticStatus.OK if report["status"] == "distance_agree"
                        else DiagnosticStatus.WARN)
        status.values = [KeyValue(key=key, value=str(value)) for key, value in values.items()]
        diagnostics = DiagnosticArray()
        diagnostics.header.stamp = self.get_clock().now().to_msg()
        diagnostics.status = [status]
        self.diagnostic_pub.publish(diagnostics)
        self.get_logger().info(
            f"{self.sensor_frames[index]} ToF={report['sensor_m']:.3f}m "
            f"vision={vision_m:.3f}m error={error_m:+.3f}m "
            f"source={selected_source} status={report['status']}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = ProximityVisionDistanceNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
