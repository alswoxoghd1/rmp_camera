"""Publish ESDF obstacle bearings for robot-mounted proximity sensors."""

import math
import time
from typing import Dict, List

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import Point, Vector3
from nvblox_msgs.srv import EsdfAndGradients
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField, Range
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32MultiArray, Header, MultiArrayDimension
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from rmp_camera.esdf_collision_query_node import EsdfGrid
from rmp_camera.proximity_esdf_bearing_core import (
    association_status,
    first_valid_bearing,
    normalize_vector,
    quaternion_to_rotation_matrix,
)


STATUS_CODES = {
    "matched": 0,
    "no_range": 1,
    "range_out_of_bounds": 2,
    "missing_tf": 3,
    "no_esdf_bearing": 4,
    "range_mismatch": 5,
    "behind_sensor": 6,
}


class ProximityEsdfBearingNode(Node):
    def __init__(self):
        super().__init__("proximity_esdf_bearing_node")

        self.declare_parameter("service_name", "/nvblox_node/get_esdf_and_gradient")
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter(
            "range_topics",
            [
                "/proximity_distance1",
                "/proximity_distance2",
                "/proximity_distance3",
                "/proximity_distance4",
            ],
        )
        self.declare_parameter(
            "sensor_frames",
            ["tof6_1_L", "tof6_1_F", "tof6_1_R", "tof6_1_U"],
        )
        self.declare_parameter("sensor_ids", [1, 2, 3, 4])
        self.declare_parameter("sensor_forward_axis", [1.0, 0.0, 0.0])
        self.declare_parameter("sensor_surface_offsets_m", [0.0] * 12)
        self.declare_parameter("range_scale", 0.001)
        self.declare_parameter("max_range_age_s", 0.5)
        self.declare_parameter("min_valid_range_m", 0.02)
        self.declare_parameter("max_valid_range_m", 0.999)
        self.declare_parameter("max_range_error_m", 0.10)
        self.declare_parameter("default_sensor_fov_rad", 0.1)
        self.declare_parameter("query_rate_hz", 5.0)
        self.declare_parameter("query_padding_m", 0.15)
        self.declare_parameter("probe_offsets_m", [0.0])
        self.declare_parameter("update_esdf", False)
        self.declare_parameter("unobserved_distance_value", -1000.0)
        self.declare_parameter("min_gradient_norm", 1e-3)
        self.declare_parameter("angles_topic", "/rmp_camera/proximity_esdf_angles_deg")
        self.declare_parameter(
            "diagnostic_topic", "/rmp_camera/proximity_esdf_bearing_status"
        )
        self.declare_parameter("result_cloud_topic", "/rmp_camera/proximity_esdf_bearings")
        self.declare_parameter("marker_topic", "/rmp_camera/proximity_esdf_bearing_markers")
        self.declare_parameter("forward_arrow_length_m", 0.15)
        self.declare_parameter("obstacle_arrow_max_length_m", 0.60)

        self.service_name = str(self.get_parameter("service_name").value)
        self.target_frame = str(self.get_parameter("target_frame").value)
        self.range_topics = [str(value) for value in self.get_parameter("range_topics").value]
        self.sensor_frames = [str(value) for value in self.get_parameter("sensor_frames").value]
        self.sensor_ids = [int(value) for value in self.get_parameter("sensor_ids").value]
        self.sensor_forward_axis = normalize_vector(
            self.get_parameter("sensor_forward_axis").value
        )
        self.sensor_surface_offsets_m = np.asarray(
            self.get_parameter("sensor_surface_offsets_m").value, dtype=np.float64
        )
        self.range_scale = float(self.get_parameter("range_scale").value)
        self.max_range_age_s = float(self.get_parameter("max_range_age_s").value)
        self.min_valid_range_m = float(self.get_parameter("min_valid_range_m").value)
        self.max_valid_range_m = float(self.get_parameter("max_valid_range_m").value)
        self.max_range_error_m = float(self.get_parameter("max_range_error_m").value)
        self.default_sensor_fov_rad = float(
            self.get_parameter("default_sensor_fov_rad").value
        )
        self.query_rate_hz = float(self.get_parameter("query_rate_hz").value)
        self.query_padding_m = max(0.01, float(self.get_parameter("query_padding_m").value))
        self.probe_offsets_m = sorted(
            max(0.0, float(value)) for value in self.get_parameter("probe_offsets_m").value
        )
        self.update_esdf = self._as_bool(self.get_parameter("update_esdf").value)
        self.unobserved_distance_value = float(
            self.get_parameter("unobserved_distance_value").value
        )
        self.min_gradient_norm = float(self.get_parameter("min_gradient_norm").value)
        self.angles_topic = str(self.get_parameter("angles_topic").value)
        self.diagnostic_topic = str(self.get_parameter("diagnostic_topic").value)
        self.result_cloud_topic = str(self.get_parameter("result_cloud_topic").value)
        self.marker_topic = str(self.get_parameter("marker_topic").value)
        self.forward_arrow_length_m = float(
            self.get_parameter("forward_arrow_length_m").value
        )
        self.obstacle_arrow_max_length_m = float(
            self.get_parameter("obstacle_arrow_max_length_m").value
        )

        count = len(self.sensor_frames)
        if count == 0 or len(self.range_topics) != count or len(self.sensor_ids) != count:
            raise ValueError(
                "range_topics, sensor_frames, and sensor_ids must have "
                "equal non-zero lengths"
            )
        if self.sensor_surface_offsets_m.size != 3 * count:
            raise ValueError("sensor_surface_offsets_m must contain x,y,z for each sensor")
        if not np.isfinite(self.sensor_surface_offsets_m).all():
            raise ValueError("sensor_surface_offsets_m must be finite")
        self.sensor_surface_offsets_m = self.sensor_surface_offsets_m.reshape(count, 3)
        if not self.probe_offsets_m:
            raise ValueError("probe_offsets_m must contain at least one offset")
        if self.range_scale <= 0.0:
            raise ValueError("range_scale must be positive")
        if not 0.0 <= self.min_valid_range_m < self.max_valid_range_m:
            raise ValueError("Invalid proximity range bounds")
        if self.max_range_error_m <= 0.0:
            raise ValueError("max_range_error_m must be positive")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.client = self.create_client(EsdfAndGradients, self.service_name)
        self.latest_ranges: Dict[int, Dict[str, float]] = {}
        self.dirty_sensors = set()
        self.pending = False
        self.last_log_time = 0.0
        self.last_warn_time = 0.0

        range_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.range_subscriptions = []
        for index, topic in enumerate(self.range_topics):
            self.range_subscriptions.append(
                self.create_subscription(
                    Range,
                    topic,
                    lambda msg, sensor_index=index: self._range_callback(sensor_index, msg),
                    range_qos,
                )
            )

        self.angles_pub = self.create_publisher(Float32MultiArray, self.angles_topic, 2)
        self.diagnostic_pub = self.create_publisher(
            DiagnosticArray, self.diagnostic_topic, 2
        )
        self.cloud_pub = self.create_publisher(PointCloud2, self.result_cloud_topic, 2)
        self.marker_pub = self.create_publisher(MarkerArray, self.marker_topic, 2)

        period = 0.2 if self.query_rate_hz <= 0.0 else max(0.05, 1.0 / self.query_rate_hz)
        self.timer = self.create_timer(period, self._tick)
        self.get_logger().info(
            "Proximity/ESDF bearing node started: "
            f"sensors={count}, frame={self.target_frame}, service={self.service_name}, "
            f"rate={1.0 / period:.1f} Hz, update_esdf={self.update_esdf}"
        )

    def _range_callback(self, sensor_index: int, msg: Range):
        scaled_range = float(msg.range) * self.range_scale
        field_of_view = float(msg.field_of_view)
        if not math.isfinite(field_of_view) or field_of_view <= 0.0:
            field_of_view = self.default_sensor_fov_rad
        self.latest_ranges[sensor_index] = {
            "range_m": scaled_range,
            "field_of_view": field_of_view,
            "received_at": time.monotonic(),
        }
        self.dirty_sensors.add(sensor_index)

    def _tick(self):
        if self.pending or not self.dirty_sensors:
            return
        if not self.client.service_is_ready():
            self._log_throttled(f"Waiting for ESDF service {self.service_name}")
            return

        sensor_states = []
        statuses = {}
        now = time.monotonic()
        pending_indices = sorted(self.dirty_sensors)
        self.dirty_sensors.difference_update(pending_indices)
        for index in pending_indices:
            frame = self.sensor_frames[index]
            latest = self.latest_ranges[index]
            measured_range = latest["range_m"]
            if now - latest["received_at"] > self.max_range_age_s:
                statuses[index] = "no_range"
                continue
            if not math.isfinite(measured_range):
                statuses[index] = "no_range"
                continue
            if not self.min_valid_range_m <= measured_range <= self.max_valid_range_m:
                statuses[index] = "range_out_of_bounds"
                continue
            try:
                transform = self.tf_buffer.lookup_transform(self.target_frame, frame, Time())
                translation = transform.transform.translation
                rotation_msg = transform.transform.rotation
                frame_origin = np.array(
                    [translation.x, translation.y, translation.z], dtype=np.float64
                )
                rotation = quaternion_to_rotation_matrix(
                    [rotation_msg.x, rotation_msg.y, rotation_msg.z, rotation_msg.w]
                )
                position = frame_origin + rotation @ self.sensor_surface_offsets_m[index]
                forward = normalize_vector(rotation @ self.sensor_forward_axis)
            except (TransformException, ValueError) as exc:
                statuses[index] = "missing_tf"
                self._log_throttled(
                    f"Missing/invalid TF {self.target_frame} <- {frame}: {exc}", warn=True
                )
                continue
            sensor_states.append(
                {
                    "index": index,
                    "sensor_id": self.sensor_ids[index],
                    "frame": frame,
                    "position": position,
                    "rotation": rotation,
                    "forward": forward,
                    "measured_range_m": measured_range,
                    "field_of_view": latest["field_of_view"],
                }
            )

        if not sensor_states:
            self._publish_angles({})
            stamp = self.get_clock().now().to_msg()
            self._publish_status(stamp, statuses, {}, {})
            self._publish_cloud(stamp, [], {}, statuses)
            self._clear_markers(pending_indices)
            self._log_status({}, statuses)
            return

        query_points = np.asarray(
            [
                state["position"] + state["forward"] * offset
                for state in sensor_states
                for offset in self.probe_offsets_m
            ],
            dtype=np.float64,
        )
        aabb_min = np.min(query_points, axis=0) - self.query_padding_m
        aabb_max = np.max(query_points, axis=0) + self.query_padding_m

        request = EsdfAndGradients.Request()
        request.update_esdf = self.update_esdf
        request.visualize_esdf = False
        request.use_aabb = True
        request.frame_id = self.target_frame
        request.aabb_min_m = Point(
            x=float(aabb_min[0]), y=float(aabb_min[1]), z=float(aabb_min[2])
        )
        size = aabb_max - aabb_min
        request.aabb_size_m = Vector3(x=float(size[0]), y=float(size[1]), z=float(size[2]))

        future = self.client.call_async(request)
        future.add_done_callback(
            lambda completed, states=sensor_states, initial=statuses:
            self._handle_response(completed, states, initial)
        )
        self.pending = True

    def _handle_response(self, future, sensor_states: List[dict], statuses: dict):
        self.pending = False
        try:
            response = future.result()
        except Exception as exc:
            self._log_throttled(f"ESDF bearing query failed: {exc}", warn=True)
            self._publish_angles({})
            self._publish_status(
                self.get_clock().now().to_msg(),
                {state["index"]: "esdf_service_error" for state in sensor_states},
                {}, {state["index"]: state["measured_range_m"] for state in sensor_states},
            )
            self._clear_markers([state["index"] for state in sensor_states])
            return
        if response is None or not response.success:
            self._log_throttled("ESDF bearing query returned success=false", warn=True)
            self._publish_angles({})
            self._publish_status(
                self.get_clock().now().to_msg(),
                {state["index"]: "esdf_service_error" for state in sensor_states},
                {}, {state["index"]: state["measured_range_m"] for state in sensor_states},
            )
            self._clear_markers([state["index"] for state in sensor_states])
            return

        grid = EsdfGrid(response, self.unobserved_distance_value)
        if not grid.valid:
            self._log_throttled("ESDF bearing query returned an invalid grid", warn=True)
            self._publish_angles({})
            self._publish_status(
                self.get_clock().now().to_msg(),
                {state["index"]: "invalid_esdf_grid" for state in sensor_states},
                {}, {state["index"]: state["measured_range_m"] for state in sensor_states},
            )
            self._clear_markers([state["index"] for state in sensor_states])
            return

        raw_estimates = {}
        matched_estimates = {}
        for state in sensor_states:
            samples = []
            for offset in self.probe_offsets_m:
                query = state["position"] + state["forward"] * offset
                samples.append(
                    (
                        offset,
                        query,
                        grid.value_at_point(query),
                        grid.gradient_at_point(query),
                    )
                )
            estimate = first_valid_bearing(
                state["position"],
                state["rotation"],
                samples,
                measured_range_m=state["measured_range_m"],
                sensor_fov_rad=state["field_of_view"],
                sensor_forward_axis=self.sensor_forward_axis,
                unobserved_distance_value=self.unobserved_distance_value,
                min_gradient_norm=self.min_gradient_norm,
            )
            index = state["index"]
            raw_estimates[index] = estimate
            statuses[index] = association_status(
                estimate,
                state["measured_range_m"],
                min_range_m=self.min_valid_range_m,
                max_range_m=self.max_valid_range_m,
                max_range_error_m=self.max_range_error_m,
            )
            if statuses[index] == "matched":
                matched_estimates[index] = estimate

        stamp = self.get_clock().now().to_msg()
        measured_ranges = {
            state["index"]: state["measured_range_m"] for state in sensor_states
        }
        self._publish_angles(matched_estimates)
        self._publish_status(
            stamp, statuses, raw_estimates, measured_ranges,
        )
        self._publish_cloud(stamp, sensor_states, raw_estimates, statuses)
        self._publish_markers(stamp, sensor_states, matched_estimates, statuses)
        self._log_status(matched_estimates, statuses, raw_estimates, measured_ranges)

    def _publish_angles(self, estimates: dict):
        message = Float32MultiArray()
        message.layout.dim = [
            MultiArrayDimension(
                label="sensor_frames=" + ",".join(self.sensor_frames),
                size=len(self.sensor_frames),
                stride=len(self.sensor_frames),
            )
        ]
        message.data = [
            float(math.degrees(estimates[index].bearing_rad))
            if estimates.get(index) is not None
            else float("nan")
            for index in range(len(self.sensor_frames))
        ]
        self.angles_pub.publish(message)

    def _publish_status(self, stamp, statuses: dict, estimates: dict,
                        measured_ranges: dict):
        message = DiagnosticArray()
        message.header.stamp = stamp
        for index in sorted(statuses):
            status = DiagnosticStatus()
            status.name = f"proximity_esdf_bearing/sensor_{self.sensor_ids[index]}"
            status.hardware_id = self.range_topics[index]
            status.message = statuses[index]
            status.level = (
                DiagnosticStatus.OK if statuses[index] == "matched"
                else DiagnosticStatus.WARN
            )
            estimate = estimates.get(index)
            measured = measured_ranges.get(index)
            if measured is None:
                latest = self.latest_ranges.get(index)
                measured = latest["range_m"] if latest else float("nan")
            values = {
                "sensor_frame": self.sensor_frames[index],
                "proximity_m": measured,
                "esdf_distance_m": (
                    estimate.obstacle_distance_m if estimate is not None
                    else float("nan")
                ),
                "range_residual_m": (
                    estimate.range_error_m if estimate is not None
                    else float("nan")
                ),
                "bearing_deg": (
                    math.degrees(estimate.bearing_rad) if estimate is not None
                    else float("nan")
                ),
                "valid": int(statuses[index] == "matched"),
            }
            status.values = [
                KeyValue(key=key, value=str(value)) for key, value in values.items()
            ]
            message.status.append(status)
        self.diagnostic_pub.publish(message)

    def _publish_cloud(self, stamp, sensor_states: List[dict], estimates: dict,
                       statuses: dict):
        fields = [
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="sensor_id", offset=12, datatype=PointField.INT32, count=1),
            PointField(name="measured_range_m", offset=16, datatype=PointField.FLOAT32, count=1),
            PointField(name="esdf_distance_m", offset=20, datatype=PointField.FLOAT32, count=1),
            PointField(
                name="obstacle_distance_m", offset=24,
                datatype=PointField.FLOAT32, count=1,
            ),
            PointField(name="bearing_deg", offset=28, datatype=PointField.FLOAT32, count=1),
            PointField(name="azimuth_deg", offset=32, datatype=PointField.FLOAT32, count=1),
            PointField(name="elevation_deg", offset=36, datatype=PointField.FLOAT32, count=1),
            PointField(name="cosine", offset=40, datatype=PointField.FLOAT32, count=1),
            PointField(name="probe_offset_m", offset=44, datatype=PointField.FLOAT32, count=1),
            PointField(name="in_sensor_fov", offset=48, datatype=PointField.INT32, count=1),
            PointField(name="range_error_m", offset=52, datatype=PointField.FLOAT32, count=1),
            PointField(name="closest_x", offset=56, datatype=PointField.FLOAT32, count=1),
            PointField(name="closest_y", offset=60, datatype=PointField.FLOAT32, count=1),
            PointField(name="closest_z", offset=64, datatype=PointField.FLOAT32, count=1),
            PointField(name="forward_x", offset=68, datatype=PointField.FLOAT32, count=1),
            PointField(name="forward_y", offset=72, datatype=PointField.FLOAT32, count=1),
            PointField(name="forward_z", offset=76, datatype=PointField.FLOAT32, count=1),
            PointField(name="valid", offset=80, datatype=PointField.INT32, count=1),
            PointField(name="status_code", offset=84, datatype=PointField.INT32, count=1),
        ]
        rows = []
        states_by_index = {state["index"]: state for state in sensor_states}
        for index in sorted(statuses):
            state = states_by_index.get(index)
            if state is None:
                latest = self.latest_ranges.get(index)
                state = {
                    "index": index,
                    "sensor_id": self.sensor_ids[index],
                    "position": np.full(3, float("nan")),
                    "forward": np.full(3, float("nan")),
                    "measured_range_m": (
                        latest["range_m"] if latest else float("nan")
                    ),
                }
            position = state["position"]
            forward = state["forward"]
            estimate = estimates.get(index)
            status = statuses[index]
            if estimate is None:
                nan = float("nan")
                rows.append(
                    (
                        float(position[0]), float(position[1]), float(position[2]),
                        int(state["sensor_id"]), float(state["measured_range_m"]),
                        nan, nan, nan, nan, nan, nan, nan,
                        0, nan, nan, nan, nan,
                        float(forward[0]), float(forward[1]), float(forward[2]), 0,
                        STATUS_CODES[status],
                    )
                )
                continue
            closest = estimate.closest_point
            rows.append(
                (
                    float(position[0]), float(position[1]), float(position[2]),
                    int(state["sensor_id"]), float(estimate.measured_range_m),
                    float(estimate.esdf_distance_m), float(estimate.obstacle_distance_m),
                    float(math.degrees(estimate.bearing_rad)),
                    float(math.degrees(estimate.azimuth_rad)),
                    float(math.degrees(estimate.elevation_rad)), float(estimate.cosine),
                    float(estimate.probe_offset_m), int(estimate.in_sensor_fov),
                    float(estimate.range_error_m), float(closest[0]), float(closest[1]),
                    float(closest[2]), float(forward[0]), float(forward[1]),
                    float(forward[2]), int(status == "matched"), STATUS_CODES[status],
                )
            )
        header = Header(stamp=stamp, frame_id=self.target_frame)
        self.cloud_pub.publish(point_cloud2.create_cloud(header, fields, rows))

    def _publish_markers(self, stamp, sensor_states: List[dict], estimates: dict,
                         statuses: dict):
        markers = MarkerArray()
        for state in sensor_states:
            index = state["index"]
            position = state["position"]
            forward = state["forward"]
            estimate = estimates.get(index)

            forward_arrow = self._arrow_marker(
                stamp,
                "sensor_forward",
                index,
                position,
                position + forward * self.forward_arrow_length_m,
                (0.1, 0.45, 1.0, 0.95),
            )
            markers.markers.append(forward_arrow)

            if estimate is None:
                for namespace in ("obstacle_direction", "closest_obstacle"):
                    marker = Marker()
                    marker.header.stamp = stamp
                    marker.header.frame_id = self.target_frame
                    marker.ns = namespace
                    marker.id = index
                    marker.action = Marker.DELETE
                    markers.markers.append(marker)
                label = f"{state['frame']}: {statuses.get(index, 'no ESDF')}"
                label_color = (0.7, 0.7, 0.7, 0.9)
            else:
                draw_length = min(
                    estimate.obstacle_distance_m, self.obstacle_arrow_max_length_m
                )
                arrow_end = position + estimate.obstacle_direction_world * draw_length
                color = (
                    (0.1, 1.0, 0.25, 0.95)
                    if estimate.in_sensor_fov
                    else (1.0, 0.25, 0.05, 0.95)
                )
                markers.markers.append(
                    self._arrow_marker(
                        stamp, "obstacle_direction", index, position, arrow_end, color
                    )
                )
                obstacle = Marker()
                obstacle.header.stamp = stamp
                obstacle.header.frame_id = self.target_frame
                obstacle.ns = "closest_obstacle"
                obstacle.id = index
                obstacle.type = Marker.SPHERE
                obstacle.action = Marker.ADD
                obstacle.pose.position.x = float(estimate.closest_point[0])
                obstacle.pose.position.y = float(estimate.closest_point[1])
                obstacle.pose.position.z = float(estimate.closest_point[2])
                obstacle.pose.orientation.w = 1.0
                obstacle.scale.x = obstacle.scale.y = obstacle.scale.z = 0.035
                obstacle.color.r, obstacle.color.g, obstacle.color.b, obstacle.color.a = color
                markers.markers.append(obstacle)
                range_text = (
                    f", range={estimate.measured_range_m:.3f}m"
                    if math.isfinite(estimate.measured_range_m)
                    else ""
                )
                label = (
                    f"{state['frame']}: {math.degrees(estimate.bearing_rad):.1f} deg"
                    f"{range_text}, ESDF={estimate.obstacle_distance_m:.3f}m"
                )
                label_color = color

            text = Marker()
            text.header.stamp = stamp
            text.header.frame_id = self.target_frame
            text.ns = "bearing_text"
            text.id = index
            text.type = Marker.TEXT_VIEW_FACING
            text.action = Marker.ADD
            text.pose.position.x = float(position[0])
            text.pose.position.y = float(position[1])
            text.pose.position.z = float(position[2] + 0.05)
            text.pose.orientation.w = 1.0
            text.scale.z = 0.035
            text.color.r, text.color.g, text.color.b, text.color.a = label_color
            text.text = label
            markers.markers.append(text)

        self.marker_pub.publish(markers)

        missing_indices = set(statuses) - {state["index"] for state in sensor_states}
        if missing_indices:
            self._clear_markers(missing_indices)

    def _clear_markers(self, sensor_indices):
        markers = MarkerArray()
        for index in sensor_indices:
            for namespace in (
                "sensor_forward", "obstacle_direction", "closest_obstacle",
                "bearing_text",
            ):
                marker = Marker()
                marker.header.frame_id = self.target_frame
                marker.ns = namespace
                marker.id = int(index)
                marker.action = Marker.DELETE
                markers.markers.append(marker)
        if markers.markers:
            self.marker_pub.publish(markers)

    def _arrow_marker(self, stamp, namespace, marker_id, start, end, color):
        marker = Marker()
        marker.header.stamp = stamp
        marker.header.frame_id = self.target_frame
        marker.ns = namespace
        marker.id = marker_id
        marker.type = Marker.ARROW
        marker.action = Marker.ADD
        marker.points = [
            Point(x=float(start[0]), y=float(start[1]), z=float(start[2])),
            Point(x=float(end[0]), y=float(end[1]), z=float(end[2])),
        ]
        marker.scale.x = 0.008
        marker.scale.y = 0.018
        marker.scale.z = 0.028
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = color
        return marker

    def _log_status(self, estimates: dict, statuses: dict, raw_estimates=None,
                    measured_ranges=None):
        now = time.monotonic()
        if now - self.last_log_time < 2.0:
            return
        self.last_log_time = now
        raw_estimates = raw_estimates or {}
        measured_ranges = measured_ranges or {}
        values = []
        for index, frame in enumerate(self.sensor_frames):
            estimate = estimates.get(index)
            if estimate is None:
                status = statuses.get(index, "no_new_data")
                details = [status]
                measured = measured_ranges.get(index)
                if measured is None:
                    latest = self.latest_ranges.get(index)
                    measured = latest["range_m"] if latest else None
                if measured is not None:
                    details.append(f"range={measured:.3f}m")
                candidate = raw_estimates.get(index)
                if candidate is not None:
                    details.append(f"ESDF={candidate.obstacle_distance_m:.3f}m")
                    details.append(f"residual={candidate.range_error_m:+.3f}m")
                    details.append(
                        f"candidate_angle={math.degrees(candidate.bearing_rad):.1f}deg"
                    )
                values.append(f"{frame}=no_angle({', '.join(details)})")
            else:
                values.append(f"{frame}={math.degrees(estimate.bearing_rad):.1f}deg")
        self.get_logger().info("ESDF bearings: " + ", ".join(values))

    def _log_throttled(self, message: str, warn: bool = False):
        now = time.monotonic()
        if now - self.last_warn_time < 2.0:
            return
        self.last_warn_time = now
        if warn:
            self.get_logger().warn(message)
        else:
            self.get_logger().info(message)

    @staticmethod
    def _as_bool(value):
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in ("1", "true", "yes", "on")


def main(args=None):
    rclpy.init(args=args)
    node = ProximityEsdfBearingNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
