"""Compare four proximity ranges with the fused obstacle sphere surface."""

import math
import time

import numpy as np
import rclpy
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, Range
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Float32MultiArray, MultiArrayDimension
from tf2_ros import Buffer, TransformException, TransformListener

from rmp_camera.proximity_esdf_bearing_core import (
    normalize_vector,
    quaternion_to_rotation_matrix,
)
from rmp_camera.proximity_sphere_distance_core import (
    ObstacleSphere,
    nearest_sphere_surface,
)


SOURCE_NAMES = {0: "static", 1: "dynamic", 2: "human"}


def _stamp_seconds(stamp):
    return float(stamp.sec) + float(stamp.nanosec) * 1e-9


class ProximitySphereDistanceNode(Node):
    def __init__(self):
        super().__init__("proximity_sphere_distance_node")
        self.declare_parameter(
            "sphere_cloud_topic", "/rmp_camera/combined_obstacle_sphere_cloud"
        )
        self.declare_parameter("target_frame", "base_link")
        self.declare_parameter("range_topics", [
            "/proximity_distance1", "/proximity_distance2",
            "/proximity_distance3", "/proximity_distance4",
        ])
        self.declare_parameter("sensor_frames", [
            "tof6_1_L", "tof6_1_F", "tof6_1_R", "tof6_1_U",
        ])
        self.declare_parameter("sensor_forward_axis", [1.0, 0.0, 0.0])
        self.declare_parameter("sensor_surface_offsets_m", [0.0] * 12)
        self.declare_parameter("range_scale", 0.001)
        self.declare_parameter("range_change_epsilon_m", 0.001)
        self.declare_parameter("min_valid_range_m", 0.02)
        self.declare_parameter("max_valid_range_m", 0.999)
        self.declare_parameter("max_range_age_s", 0.5)
        self.declare_parameter("max_cloud_age_s", 0.5)
        self.declare_parameter("max_stamp_delta_s", 0.2)
        self.declare_parameter("candidate_half_angle_deg", 30.0)
        self.declare_parameter("distance_agreement_m", 0.10)
        self.declare_parameter("comparison_rate_hz", 5.0)
        self.declare_parameter("log_period_s", 1.0)
        self.declare_parameter(
            "sensor_distance_topic", "/rmp_camera/proximity_sphere_sensor_distance_m"
        )
        self.declare_parameter(
            "vision_distance_topic", "/rmp_camera/proximity_sphere_vision_distance_m"
        )
        self.declare_parameter(
            "distance_error_topic", "/rmp_camera/proximity_sphere_distance_error_m"
        )
        self.declare_parameter(
            "diagnostic_topic", "/rmp_camera/proximity_sphere_distance_status"
        )

        self.sphere_cloud_topic = str(self.get_parameter("sphere_cloud_topic").value)
        self.target_frame = str(self.get_parameter("target_frame").value)
        self.range_topics = list(self.get_parameter("range_topics").value)
        self.sensor_frames = list(self.get_parameter("sensor_frames").value)
        count = len(self.range_topics)
        if count == 0 or len(self.sensor_frames) != count:
            raise ValueError("range_topics and sensor_frames must have equal nonzero length")
        self.sensor_forward_axis = normalize_vector(
            self.get_parameter("sensor_forward_axis").value
        )
        offsets = np.asarray(
            self.get_parameter("sensor_surface_offsets_m").value, dtype=np.float64
        )
        if offsets.size != 3 * count or not np.isfinite(offsets).all():
            raise ValueError("sensor_surface_offsets_m requires three finite values per sensor")
        self.sensor_surface_offsets_m = offsets.reshape(count, 3)
        self.range_scale = float(self.get_parameter("range_scale").value)
        self.range_change_epsilon_m = float(
            self.get_parameter("range_change_epsilon_m").value
        )
        self.min_valid_range_m = float(self.get_parameter("min_valid_range_m").value)
        self.max_valid_range_m = float(self.get_parameter("max_valid_range_m").value)
        self.max_range_age_s = float(self.get_parameter("max_range_age_s").value)
        self.max_cloud_age_s = float(self.get_parameter("max_cloud_age_s").value)
        self.max_stamp_delta_s = float(self.get_parameter("max_stamp_delta_s").value)
        self.half_angle_rad = math.radians(float(
            self.get_parameter("candidate_half_angle_deg").value
        ))
        self.distance_agreement_m = float(self.get_parameter("distance_agreement_m").value)
        self.comparison_rate_hz = float(self.get_parameter("comparison_rate_hz").value)
        self.log_period_s = float(self.get_parameter("log_period_s").value)
        if (
            self.range_scale <= 0.0 or self.range_change_epsilon_m < 0.0
            or self.min_valid_range_m < 0.0
            or self.max_valid_range_m <= self.min_valid_range_m
            or self.max_range_age_s <= 0.0 or self.max_cloud_age_s <= 0.0
            or self.max_stamp_delta_s < 0.0 or self.distance_agreement_m < 0.0
            or self.comparison_rate_hz <= 0.0 or self.log_period_s < 0.0
            or not 0.0 <= self.half_angle_rad <= math.pi / 2.0
        ):
            raise ValueError("Invalid proximity sphere distance comparison parameter")

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.latest_ranges = {}
        self.last_compared_ranges = [None] * count
        self.dirty_sensors = set()
        self.latest_cloud = None
        self.cloud_error = "no_sphere_cloud"
        self.last_log_time = 0.0
        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )
        self.range_subscriptions = [
            self.create_subscription(
                Range, topic,
                lambda message, index=index: self._range_callback(index, message),
                sensor_qos,
            )
            for index, topic in enumerate(self.range_topics)
        ]
        self.cloud_subscription = self.create_subscription(
            PointCloud2, self.sphere_cloud_topic, self._cloud_callback, sensor_qos
        )
        self.sensor_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("sensor_distance_topic").value), 2
        )
        self.vision_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("vision_distance_topic").value), 2
        )
        self.error_pub = self.create_publisher(
            Float32MultiArray, str(self.get_parameter("distance_error_topic").value), 2
        )
        self.diagnostic_pub = self.create_publisher(
            DiagnosticArray, str(self.get_parameter("diagnostic_topic").value), 2
        )
        self.timer = self.create_timer(1.0 / self.comparison_rate_hz, self._tick)
        self.get_logger().info(
            "Proximity/sphere distance comparison started: "
            f"{list(zip(self.range_topics, self.sensor_frames))}, "
            f"cloud={self.sphere_cloud_topic}, cone_half_angle_deg="
            f"{math.degrees(self.half_angle_rad):.1f}"
        )

    def _range_callback(self, index, message):
        distance_m = float(message.range) * self.range_scale
        self.latest_ranges[index] = {
            "distance_m": distance_m,
            "stamp_sec": _stamp_seconds(message.header.stamp),
            "received_at": time.monotonic(),
        }
        previous = self.last_compared_ranges[index]
        if self._range_value_changed(previous, distance_m):
            self.dirty_sensors.add(index)

    def _range_value_changed(self, previous, current):
        if previous is None:
            return True
        previous_finite = math.isfinite(previous)
        current_finite = math.isfinite(current)
        if previous_finite != current_finite:
            return True
        if not previous_finite:
            both_nan = math.isnan(previous) and math.isnan(current)
            return not both_nan and previous != current
        return abs(current - previous) >= self.range_change_epsilon_m

    def _cloud_callback(self, message):
        if message.header.frame_id != self.target_frame:
            self.latest_cloud = None
            self.cloud_error = "sphere_cloud_frame_mismatch"
            return
        fields = {field.name for field in message.fields}
        required = {"x", "y", "z", "raw_radius", "output_radius", "source_type"}
        if not required.issubset(fields):
            self.latest_cloud = None
            self.cloud_error = "invalid_sphere_cloud_fields"
            return
        names = ("x", "y", "z", "raw_radius", "output_radius", "source_type")
        if "track_id" in fields:
            names += ("track_id",)
        if "confidence" in fields:
            names += ("confidence",)
        spheres = []
        try:
            for row in point_cloud2.read_points_list(
                message, field_names=names, skip_nans=True
            ):
                values = dict(zip(names, row))
                center = np.asarray(
                    [values["x"], values["y"], values["z"]], dtype=np.float64
                )
                radius = float(values["raw_radius"])
                if not np.isfinite(center).all() or not math.isfinite(radius) or radius <= 0.0:
                    continue
                spheres.append(ObstacleSphere(
                    center=center,
                    raw_radius_m=radius,
                    source_type=int(values["source_type"]),
                    track_id=int(values.get("track_id", -1)),
                    confidence=float(values.get("confidence", 0.0)),
                ))
        except (ValueError, TypeError, KeyError) as exc:
            self.latest_cloud = None
            self.cloud_error = f"invalid_sphere_cloud: {exc}"
            return
        self.latest_cloud = {
            "spheres": spheres,
            "stamp_sec": _stamp_seconds(message.header.stamp),
            "received_at": time.monotonic(),
        }
        self.cloud_error = ""

    def _tick(self):
        if not self.dirty_sensors:
            return
        pending = sorted(self.dirty_sensors)
        self.dirty_sensors.difference_update(pending)
        now = time.monotonic()
        reports = [self._compare(index, now) for index in pending]
        sensor_values = [float("nan")] * len(self.range_topics)
        vision_values = [float("nan")] * len(self.range_topics)
        error_values = [float("nan")] * len(self.range_topics)
        for report in reports:
            index = report["index"]
            sensor_values[index] = report["sensor_m"]
            vision_values[index] = report["vision_m"]
            error_values[index] = report["error_m"]
        self.sensor_pub.publish(self._array(sensor_values))
        self.vision_pub.publish(self._array(vision_values))
        self.error_pub.publish(self._array(error_values))
        self._publish_diagnostics(reports)
        if self.log_period_s == 0.0 or now - self.last_log_time >= self.log_period_s:
            self.last_log_time = now
            parts = []
            for report in reports:
                name = self.sensor_frames[report["index"]]
                if math.isfinite(report["vision_m"]):
                    parts.append(
                        f"{name}: sensor={report['sensor_m']:.3f}m "
                        f"vision={report['vision_m']:.3f}m "
                        f"error={report['error_m']:+.3f}m "
                        f"{report['source']} {report['status']}"
                    )
                else:
                    parts.append(
                        f"{name}: sensor={report['sensor_m']:.3f}m "
                        f"vision=NaN {report['status']}"
                    )
            self.get_logger().info("Sphere distance comparison: " + "; ".join(parts))

    def _compare(self, index, now):
        latest = self.latest_ranges[index]
        sensor_m = latest["distance_m"]
        self.last_compared_ranges[index] = sensor_m
        report = {
            "index": index,
            "status": "",
            "sensor_m": sensor_m,
            "vision_m": float("nan"),
            "error_m": float("nan"),
            "source": "none",
            "sphere": None,
            "candidate_count": 0,
            "cloud_age_s": float("nan"),
            "stamp_delta_s": float("nan"),
        }
        if now - latest["received_at"] > self.max_range_age_s or not math.isfinite(sensor_m):
            report["status"] = "no_valid_range"
            return report
        if not self.min_valid_range_m <= sensor_m <= self.max_valid_range_m:
            report["status"] = "range_out_of_bounds"
            return report
        cloud = self.latest_cloud
        if cloud is None:
            report["status"] = self.cloud_error
            return report
        report["cloud_age_s"] = now - cloud["received_at"]
        if report["cloud_age_s"] > self.max_cloud_age_s:
            report["status"] = "stale_sphere_cloud"
            return report
        range_stamp = latest["stamp_sec"]
        cloud_stamp = cloud["stamp_sec"]
        if range_stamp > 0.0 and cloud_stamp > 0.0:
            report["stamp_delta_s"] = abs(range_stamp - cloud_stamp)
            if report["stamp_delta_s"] > self.max_stamp_delta_s:
                report["status"] = "unsynchronized_inputs"
                return report
        if not cloud["spheres"]:
            report["status"] = "no_obstacle_spheres"
            return report

        frame = self.sensor_frames[index]
        try:
            transform = self.tf_buffer.lookup_transform(self.target_frame, frame, Time())
            t = transform.transform.translation
            q = transform.transform.rotation
            rotation = quaternion_to_rotation_matrix((q.x, q.y, q.z, q.w))
            sensor = np.asarray((t.x, t.y, t.z), dtype=np.float64)
            sensor += rotation @ self.sensor_surface_offsets_m[index]
            forward = normalize_vector(rotation @ self.sensor_forward_axis)
        except (TransformException, ValueError) as exc:
            report["status"] = f"missing_tf: {exc}"
            return report

        prediction, count = nearest_sphere_surface(
            sensor, forward, cloud["spheres"], self.half_angle_rad
        )
        report["candidate_count"] = count
        if prediction is None:
            report["status"] = "no_sphere_in_cone"
            return report
        report["vision_m"] = prediction.distance_m
        report["error_m"] = prediction.distance_m - sensor_m
        report["sphere"] = prediction
        report["source"] = SOURCE_NAMES.get(
            prediction.sphere.source_type, f"source_{prediction.sphere.source_type}"
        )
        report["status"] = (
            "distance_agree"
            if abs(report["error_m"]) <= self.distance_agreement_m
            else "distance_mismatch"
        )
        return report

    def _array(self, values):
        message = Float32MultiArray()
        message.layout.dim = [MultiArrayDimension(
            label="sensor_frames=" + ",".join(self.sensor_frames),
            size=len(values), stride=len(values),
        )]
        message.data = [float(value) for value in values]
        return message

    def _publish_diagnostics(self, reports):
        message = DiagnosticArray()
        message.header.stamp = self.get_clock().now().to_msg()
        for report in reports:
            index = report["index"]
            status = DiagnosticStatus()
            status.name = f"proximity_sphere_distance/sensor_{index + 1}"
            status.hardware_id = self.range_topics[index]
            status.message = report["status"]
            status.level = (
                DiagnosticStatus.OK if report["status"] == "distance_agree"
                else DiagnosticStatus.WARN
            )
            values = {
                "sensor_frame": self.sensor_frames[index],
                "sensor_distance_m": report["sensor_m"],
                "vision_surface_distance_m": report["vision_m"],
                "vision_minus_sensor_m": report["error_m"],
                "sphere_source": report["source"],
                "candidate_sphere_count": report["candidate_count"],
                "combined_cloud_receive_age_s": report["cloud_age_s"],
                "range_cloud_stamp_delta_s": report["stamp_delta_s"],
            }
            prediction = report["sphere"]
            if prediction is not None:
                values.update({
                    "sphere_center_x_m": prediction.sphere.center[0],
                    "sphere_center_y_m": prediction.sphere.center[1],
                    "sphere_center_z_m": prediction.sphere.center[2],
                    "sphere_raw_radius_m": prediction.sphere.raw_radius_m,
                    "sphere_center_distance_m": prediction.center_distance_m,
                    "sphere_center_bearing_deg": math.degrees(
                        prediction.center_bearing_rad
                    ),
                    "sphere_track_id": prediction.sphere.track_id,
                    "sphere_confidence": prediction.sphere.confidence,
                })
            status.values = [
                KeyValue(key=key, value=str(value)) for key, value in values.items()
            ]
            message.status.append(status)
        self.diagnostic_pub.publish(message)


def main(args=None):
    rclpy.init(args=args)
    node = ProximitySphereDistanceNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
