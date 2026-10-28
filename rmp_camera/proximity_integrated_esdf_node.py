"""Event-driven comparison with the static/dynamic ESDF at the sensor origin."""

import math
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Range
from std_msgs.msg import Float32, Float32MultiArray, MultiArrayDimension
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

from rmp_camera.proximity_esdf_bearing_core import normalize_vector, quaternion_to_rotation_matrix
from rmp_camera.srv import QueryIntegratedEsdf


def stamp_seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class ProximityIntegratedEsdfNode(Node):
    def __init__(self):
        super().__init__("proximity_integrated_esdf_node")
        defaults = {
            "service_name": "/rmp_camera/get_integrated_esdf_and_gradient",
            "target_frame": "base_link",
            "range_topics": [f"/proximity_distance{i}" for i in range(1, 5)],
            "tof_topics": [f"/tof_distance{i}" for i in range(1, 5)],
            "sensor_frames": ["tof6_1_L", "tof6_1_F", "tof6_1_R", "tof6_1_U"],
            "sensor_forward_axis": [1.0, 0.0, 0.0],
            "sensor_surface_offsets_m": [0.0] * 12,
            "range_scale": 0.001,
            "min_valid_range_m": 0.02,
            "max_valid_range_m": 0.999,
            "tof_saturation_m": 1.0,
            "max_comparison_distance_m": 1.5,
            "comparison_rate_hz": 5.0,  # Aggregate across all four sensors.
            "max_range_receive_age_s": 0.5,
            "tf_wait_timeout_s": 0.10,
            "max_sensor_tf_stamp_delta_s": 0.05,
            "query_timeout_s": 0.75,
            "max_map_receive_age_s": 0.5,
            "max_range_map_stamp_delta_s": 0.35,
            "agreement_tolerance_m": 0.10,
            "result_hold_age_s": 1.5,
            "robot_marker_topic": "/rmp_camera/robot_collision_sphere_markers",
            "max_robot_geometry_age_s": 0.3,
            "max_robot_geometry_stamp_delta_s": 0.12,
            "required_robot_sphere_count": 35,
            "sensor_distance_topic": "/rmp_camera/proximity_vision_sensor_distance_m",
            "vision_distance_topic": "/rmp_camera/proximity_vision_distance_m",
            "distance_error_topic": "/rmp_camera/proximity_vision_distance_error_m",
            "diagnostic_topic": "/rmp_camera/proximity_vision_distance_status",
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
            setattr(self, name, self.get_parameter(name).value)
        if len(self.range_topics) != 4 or len(self.sensor_frames) != 4 or len(self.tof_topics) != 4:
            raise ValueError("Four sensor topics and frames are required")
        self.offsets = np.asarray(self.sensor_surface_offsets_m, dtype=float).reshape(4, 3)
        self.forward_local = normalize_vector(self.sensor_forward_axis)
        positive = (self.range_scale, self.comparison_rate_hz, self.query_timeout_s,
                    self.max_range_receive_age_s, self.max_map_receive_age_s,
                    self.result_hold_age_s, self.max_comparison_distance_m)
        if (not np.isfinite(self.offsets).all() or any(not math.isfinite(v) or v <= 0 for v in positive)
                or not 0 < self.min_valid_range_m < self.max_valid_range_m < self.max_comparison_distance_m
                or self.tf_wait_timeout_s < 0 or self.max_sensor_tf_stamp_delta_s < 0):
            raise ValueError("Invalid integrated ESDF comparison parameters")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.client = self.create_client(QueryIntegratedEsdf, self.service_name)
        self.latest = {}
        self.latest_tof = {}
        self.sequence = [0] * 4
        self.processed_sequence = [0] * 4
        self.dirty = set()
        self.next_sensor = 0
        self.pending = None
        self.next_query_time = 0.0
        self.last_wait_log = 0.0
        self.robot_geometry = None
        self.results = [None] * 4
        self.range_subs = [self.create_subscription(
            Range, topic, lambda msg, i=i: self._range(i, msg), qos_profile_sensor_data)
            for i, topic in enumerate(self.range_topics)]
        self.tof_subs = [self.create_subscription(
            Range, topic, lambda msg, i=i: self._tof(i, msg), qos_profile_sensor_data)
            for i, topic in enumerate(self.tof_topics)]
        self.marker_sub = self.create_subscription(
            MarkerArray, self.robot_marker_topic, self._markers, 2)
        self.pubs = {
            "sensor": self.create_publisher(Float32MultiArray, self.sensor_distance_topic, 2),
            "vision": self.create_publisher(Float32MultiArray, self.vision_distance_topic, 2),
            "error": self.create_publisher(Float32MultiArray, self.distance_error_topic, 2),
        }
        self.scalar_pubs = [{key: self.create_publisher(
            Float32, f"/rmp_camera/proximity_integrated_esdf/sensor{i + 1}/{suffix}", 2)
            for key, suffix in (("sensor", "sensor_distance_m"),
                                ("vision", "vision_distance_m"), ("error", "error_m"))}
            for i in range(4)]
        self.status_pub = self.create_publisher(DiagnosticArray, self.diagnostic_topic, 2)
        self.timer = self.create_timer(0.01, self._tick)
        self.get_logger().info(
            f"Integrated static/dynamic ESDF comparison: {self.service_name}; "
            f"aggregate limit={self.comparison_rate_hz:g}Hz; new-message trigger; "
            "distance is the nearest obstacle in any direction")

    def _range(self, index, message):
        self.sequence[index] += 1
        self.latest[index] = {
            "message": message, "sensor": float(message.range) * self.range_scale,
            "sequence": self.sequence[index], "received": time.monotonic(),
        }
        self.dirty.add(index)  # Equal distance in a newly received message is new data.

    def _tof(self, index, message):
        self.latest_tof[index] = (message, time.monotonic())

    def _markers(self, message):
        spheres = [m for m in message.markers if m.type == Marker.SPHERE and m.action == Marker.ADD]
        if not spheres or any(m.header.frame_id != self.target_frame for m in spheres):
            self.robot_geometry = None
            return
        self.robot_geometry = (
            np.asarray([(m.pose.position.x, m.pose.position.y, m.pose.position.z) for m in spheres]),
            np.asarray([max(m.scale.x, m.scale.y, m.scale.z) / 2 for m in spheres]),
            stamp_seconds(spheres[0].header.stamp), time.monotonic())

    def _tick(self):
        now = time.monotonic()
        if self.pending is not None:
            state = self.pending
            if state["phase"] == "tf":
                self._dispatch(state, now)
            elif now - state["query_started"] > self.query_timeout_s:
                self.client.remove_pending_request(state["future"])
                self.pending = None
                state["query_elapsed_s"] = now - state["query_started"]
                self._publish(state, "service_timeout")
            return
        if not self.dirty or now < self.next_query_time:
            return
        if not self.client.service_is_ready():
            if now - self.last_wait_log > 3.0:
                self.get_logger().warning(
                    f"Waiting for {self.service_name}; launch the camera pipeline with "
                    "run_integrated_esdf_query:=true")
                self.last_wait_log = now
            return
        index = min(self.dirty, key=lambda i: (i - self.next_sensor) % 4)
        self.dirty.remove(index)
        self.next_sensor = (index + 1) % 4
        state = dict(self.latest[index])  # Snapshot; later input never changes this query.
        state.update(index=index, started=now, phase="tf", vision=float("nan"), error=float("nan"))
        state["coalesced_messages"] = max(0, state["sequence"] - self.processed_sequence[index] - 1)
        self.processed_sequence[index] = state["sequence"]
        self.next_query_time = now + 1.0 / self.comparison_rate_hz
        stamp = stamp_seconds(state["message"].header.stamp)
        age = self.get_clock().now().nanoseconds * 1e-9 - stamp
        state.update(range_stamp_s=stamp, range_stamp_age_s=age)
        if (now - state["received"] > self.max_range_receive_age_s or stamp <= 0
                or age > self.max_range_receive_age_s or age < -self.max_sensor_tf_stamp_delta_s
                or not math.isfinite(state["sensor"])):
            self._publish(state, "no_fresh_valid_range")
        elif not self.min_valid_range_m <= state["sensor"] <= self.max_valid_range_m:
            self._publish(state, "range_out_of_bounds")
        else:
            self.pending = state
            self._dispatch(state, now)

    def _dispatch(self, state, now):
        frame = self.sensor_frames[state["index"]]
        try:
            transform = self.tf_buffer.lookup_transform(
                self.target_frame, frame, Time.from_msg(state["message"].header.stamp),
                timeout=Duration(seconds=0.0))
            mode = "exact"
        except TransformException as exact_error:
            if now - state["started"] < self.tf_wait_timeout_s:
                return
            try:
                transform = self.tf_buffer.lookup_transform(
                    self.target_frame, frame, Time(), timeout=Duration(seconds=0.0))
                delta = abs(stamp_seconds(transform.header.stamp) - state["range_stamp_s"])
                if stamp_seconds(transform.header.stamp) > 0 and delta > self.max_sensor_tf_stamp_delta_s:
                    raise TransformException(f"latest TF differs by {delta:.6f}s")
                mode = "latest_bounded_fallback"
            except TransformException as fallback_error:
                self.pending = None
                self._publish(state, f"missing_sensor_tf: {exact_error}; fallback: {fallback_error}")
                return
        try:
            rotation = quaternion_to_rotation_matrix((transform.transform.rotation.x,
                transform.transform.rotation.y, transform.transform.rotation.z, transform.transform.rotation.w))
            translation = transform.transform.translation
            position = np.asarray((translation.x, translation.y, translation.z)) + rotation @ self.offsets[state["index"]]
            if not np.isfinite(position).all():
                raise ValueError("Non-finite sensor position")
        except ValueError as error:
            self.pending = None
            self._publish(state, f"invalid_sensor_tf: {error}")
            return
        state["sensor_xyz"] = position
        state["forward_xyz"] = normalize_vector(rotation @ self.forward_local)
        state["sensor_tf_lookup_mode"] = mode
        tf_stamp = stamp_seconds(transform.header.stamp)
        state["sensor_tf_stamp_delta_s"] = abs(tf_stamp - state["range_stamp_s"]) if tf_stamp > 0 else 0.0
        request = QueryIntegratedEsdf.Request()
        request.header.frame_id = self.target_frame
        request.header.stamp = state["message"].header.stamp
        request.position.x, request.position.y, request.position.z = map(float, position)
        request.max_distance_m = self.max_comparison_distance_m
        try:
            future = self.client.call_async(request)
        except Exception as error:
            self.pending = None
            self._publish(state, f"service_call_error: {error}")
            return
        state.update(phase="query", future=future, query_started=now)
        self.next_query_time = now + 1.0 / self.comparison_rate_hz
        future.add_done_callback(lambda completed, state=state: self._response(completed, state))

    def _response(self, future, state):
        if self.pending is not state:
            return
        self.pending = None
        state["query_elapsed_s"] = time.monotonic() - state["query_started"]
        try:
            response = future.result()
        except Exception as error:
            self._publish(state, f"service_error: {error}")
            return
        if response is None:
            self._publish(state, "empty_service_response")
            return
        state["response"] = response
        if not response.success:
            self._publish(state, response.status)
            return
        clock_s = self.get_clock().now().nanoseconds * 1e-9
        map_stamp = stamp_seconds(response.map_header.stamp)
        update_stamp = stamp_seconds(response.esdf_update_stamp)
        state["map_depth_stamp_age_s"] = clock_s - map_stamp
        state["esdf_update_age_s"] = clock_s - update_stamp
        state["range_map_stamp_delta_s"] = abs(state["range_stamp_s"] - map_stamp)
        if response.map_header.frame_id != self.target_frame:
            self._publish(state, "wrong_response_frame")
            return
        if (map_stamp <= 0 or update_stamp <= 0
                or max(clock_s - map_stamp, clock_s - update_stamp) > self.max_map_receive_age_s
                or min(clock_s - map_stamp, clock_s - update_stamp) < -self.max_sensor_tf_stamp_delta_s):
            self._publish(state, "stale_esdf_snapshot")
            return
        if state["range_map_stamp_delta_s"] > self.max_range_map_stamp_delta_s:
            self._publish(state, "unsynchronized_esdf_snapshot")
            return
        if not response.integrated_observed or not math.isfinite(response.integrated_distance_m):
            self._publish(state, response.status)
            return
        state["vision"] = response.integrated_distance_m
        state["error"] = state["vision"] - state["sensor"]
        status = response.status
        if status in ("observed", "partial_observation"):
            status = "distance_agree" if abs(state["error"]) <= self.agreement_tolerance_m else "distance_mismatch"
        if response.closest_surface_valid:
            point = np.asarray((response.closest_surface.x, response.closest_surface.y, response.closest_surface.z))
            direction = point - state["sensor_xyz"]
            norm = np.linalg.norm(direction)
            if norm > 1e-9:
                state["nearest_surface_bearing_deg"] = math.degrees(math.acos(float(np.clip(
                    np.dot(direction / norm, state["forward_xyz"]), -1.0, 1.0))))
            state["nearest_surface_robot_check"] = "robot_geometry_unavailable"
            if self.robot_geometry is not None:
                centers, radii, stamp, received = self.robot_geometry
                if (len(centers) == self.required_robot_sphere_count
                        and time.monotonic() - received <= self.max_robot_geometry_age_s
                        and abs(stamp - state["range_stamp_s"]) <= self.max_robot_geometry_stamp_delta_s):
                    inside = bool(np.any(np.sum((centers - point) ** 2, axis=1) <= radii ** 2))
                    state["nearest_surface_robot_check"] = "candidate_in_robot" if inside else "candidate_outside_robot"
                    if inside:
                        status = "nearest_surface_candidate_in_robot"
        # Preserve raw ESDF diagnostics but do not publish capped/inside distances
        # as a valid physical range error.
        if response.distance_clipped or response.integrated_distance_m < 0:
            state["error"] = float("nan")
        self._publish(state, status)

    def _publish(self, state, status):
        index = state["index"]
        now = time.monotonic()
        self.results[index] = {key: state[key] for key in ("sensor", "vision", "error")}
        self.results[index]["received"] = now
        for key, publisher in self.pubs.items():
            message = Float32MultiArray()
            message.layout.dim = [MultiArrayDimension(
                label="sensor_frames=" + ",".join(self.sensor_frames) + f";updated_sensor={index + 1}",
                size=4, stride=4)]
            message.data = [result[key] if result and now - result["received"] <= self.result_hold_age_s
                            else float("nan") for result in self.results]
            publisher.publish(message)
            self.scalar_pubs[index][key].publish(Float32(data=float(state[key])))
        values = {
            "sensor_frame": self.sensor_frames[index], "range_message_frame": state["message"].header.frame_id,
            "sensor_distance_m": state["sensor"], "vision_surface_distance_m": state["vision"],
            "vision_minus_sensor_m": state["error"], "receive_sequence": state["sequence"],
            "coalesced_messages": state["coalesced_messages"],
            "query_mode": "sensor_origin_all_directions", "range_stamp_s": state["range_stamp_s"],
            "aggregate_query_limit_hz": self.comparison_rate_hz,
            "array_values": "latest_result_per_sensor_with_age_limit",
            "selected_surface_observation_age_s": "unknown",
        }
        for key in ("range_stamp_age_s", "query_elapsed_s", "sensor_tf_lookup_mode", "sensor_tf_stamp_delta_s",
                    "map_depth_stamp_age_s", "esdf_update_age_s", "range_map_stamp_delta_s",
                    "nearest_surface_bearing_deg", "nearest_surface_robot_check"):
            if key in state:
                values[key] = state[key]
        if "sensor_xyz" in state:
            for axis, value in zip("xyz", state["sensor_xyz"]):
                values[f"sensor_{axis}_m"] = value
        tof = self.latest_tof.get(index)
        if tof and now - tof[1] <= self.max_range_receive_age_s:
            tof_message = tof[0]
            delta = abs(stamp_seconds(tof_message.header.stamp) - state["range_stamp_s"])
            values["tof_range_stamp_delta_s"] = delta
            if delta <= self.max_range_map_stamp_delta_s:
                raw_tof = float(tof_message.range) * self.range_scale
                values["tof_distance_m"] = raw_tof
                values["tof_input_saturated"] = raw_tof >= self.tof_saturation_m - 0.0005
        response = state.get("response")
        if response:
            for key in ("status", "selected_source", "partial", "source_tie", "distance_clipped",
                        "voxel_size_m", "static_observed", "dynamic_observed", "static_distance_m",
                        "dynamic_distance_m", "static_max_distance_m", "dynamic_max_distance_m",
                        "static_sample_method", "dynamic_sample_method", "static_gradient_valid",
                        "dynamic_gradient_valid", "integrated_gradient_valid", "closest_surface_valid"):
                values[f"esdf_{key}"] = getattr(response, key)
            values["map_depth_stamp_s"] = stamp_seconds(response.map_header.stamp)
            values["esdf_update_stamp_s"] = stamp_seconds(response.esdf_update_stamp)
            for source in ("static", "dynamic"):
                distance = getattr(response, f"{source}_distance_m")
                values[f"{source}_esdf_minus_sensor_m"] = distance - state["sensor"]
                gradient = getattr(response, f"{source}_gradient")
                for axis in "xyz":
                    values[f"{source}_gradient_{axis}"] = getattr(gradient, axis)
            if response.closest_surface_valid:
                for axis in "xyz":
                    values[f"nearest_surface_{axis}_m"] = getattr(response.closest_surface, axis)
        item = DiagnosticStatus(name=f"proximity_integrated_esdf/sensor_{index + 1}",
            hardware_id=self.range_topics[index], message=status,
            level=DiagnosticStatus.OK if status == "distance_agree" and response and not response.partial
                  else DiagnosticStatus.WARN,
            values=[KeyValue(key=key, value=str(value)) for key, value in values.items()])
        diagnostics = DiagnosticArray()
        diagnostics.header.stamp = self.get_clock().now().to_msg()
        diagnostics.status = [item]
        self.status_pub.publish(diagnostics)
        self.get_logger().info(
            f"{self.sensor_frames[index]} sensor={state['sensor']:.3f}m "
            f"ESDF={state['vision']:.3f}m error={state['error']:+.3f}m "
            f"source={response.selected_source if response else 'none'} status={status}")


def main(args=None):
    rclpy.init(args=args)
    node = ProximityIntegratedEsdfNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
