"""Record voxel distance diagnostics and link fusion without starting hardware."""

from datetime import datetime
import math
from pathlib import Path
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time

from rmp_camera.proximity_distance_analysis_core import DistanceAnalysisRecorder
from rmp_camera.proximity_distance_plot import save_distance_plots


class ProximityDistanceAnalysisNode(Node):
    def __init__(self):
        from rmp_camera.msg import LinkDistance

        super().__init__("proximity_distance_analysis_node")
        defaults = {
            "status_topic": "/rmp_camera/proximity_voxel_distance/status",
            "sensor_id": 3,
            "output_dir": str(Path.home() / "rb_ws/src/rmp_camera/experiment_records/proximity_distance"),
            "duration_sec": 0.0,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self.sensor_id = self.get_parameter("sensor_id").value
        self.duration = float(self.get_parameter("duration_sec").value)
        if self.sensor_id not in range(5) or not math.isfinite(self.duration) or self.duration < 0:
            raise ValueError("sensor_id must be 0..4 (0=all), duration_sec must be finite and >=0")
        topic = self.get_parameter("status_topic").value
        prefix = topic[:topic.rfind("/") + 1]
        sensor_ids = range(1, 5) if self.sensor_id == 0 else (self.sensor_id,)
        fusion_topics = {i: f"{prefix}sensor{i}/fusion" for i in sensor_ids}
        directory = Path(self.get_parameter("output_dir").value).expanduser()
        name = "all" if self.sensor_id == 0 else f"sensor{self.sensor_id}"
        path = directory / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}.txt"
        self.recorder = DistanceAnalysisRecorder(path, {
            "status_topic": topic, "sensor_id": self.sensor_id, "duration_sec": self.duration,
            "fusion_topics": fusion_topics,
            "error_definition": "vision_minus_sensor", "distance_unit": "m",
        })
        self.started = time.monotonic()
        self.subscription = self.create_subscription(DiagnosticArray, topic, self._status, 100)
        self.fusion_subscriptions = [
            self.create_subscription(LinkDistance, fusion_topic,
                                     lambda message, index=i: self._fusion(index, message), 100)
            for i, fusion_topic in fusion_topics.items()
        ]
        self.progress_timer = self.create_timer(5.0, self._progress)
        self.duration_timer = self.create_timer(self.duration, self._stop) if self.duration else None
        self.get_logger().info(f"Recording sensor={name}, topic={topic}, TXT={self.recorder.path}")
        self.get_logger().info("Ctrl+C to finish and append statistics; duration_sec=0 records until stopped.")

    def _status(self, message):
        stamp = float(message.header.stamp.sec) + message.header.stamp.nanosec * 1e-9
        for status in message.status:
            prefix = "proximity_voxel_distance/sensor_"
            if not status.name.startswith(prefix):
                continue
            try:
                sensor_id = int(status.name[len(prefix):])
            except ValueError:
                continue
            if sensor_id not in range(1, 5) or self.sensor_id not in (0, sensor_id):
                continue
            values = {item.key: item.value for item in status.values}
            values.update(hardware_id=status.hardware_id, diagnostic_level=str(status.level))
            self.recorder.record(sensor_id, stamp, values, status.message, time.monotonic() - self.started)

    def _fusion(self, sensor_id, message):
        self.recorder.record_fusion(
            sensor_id, Time.from_msg(message.header.stamp).nanoseconds, {
                "sensor_frame": message.header.frame_id,
                "fusion_status": message.status,
                "vision_method": message.vision_method,
                "vision_source": message.vision_source,
                "fused_distance_m": message.fused_distance_m,
                "vision_distance_m": message.vision_distance_m,
                "proximity_distance_m": message.proximity_distance_m,
                "bearing_deg": message.bearing_deg,
                "vision_fraction": message.vision_fraction,
                "vision_before_ns": Time.from_msg(message.vision_before).nanoseconds,
                "vision_after_ns": Time.from_msg(message.vision_after).nanoseconds,
                "proximity_stamp_ns": Time.from_msg(message.proximity_stamp).nanoseconds,
            }, time.monotonic() - self.started)

    def _progress(self):
        sensor_ids = self.recorder.sensors.keys() | self.recorder.fusion_counts.keys()
        if not sensor_ids:
            self.get_logger().warn("No distance or fusion results yet. Check the distance node and topics.")
            return
        items = []
        for sensor_id in sorted(sensor_ids):
            stats = self.recorder.sensors.get(sensor_id)
            comparison = stats.summary() if stats else {"valid_samples": 0}
            fusion = self.recorder.fusion_counts.get(sensor_id, {})
            item = (f"sensor{sensor_id}: rows={stats.total if stats else 0}, "
                    f"valid={comparison['valid_samples']}")
            if comparison["valid_samples"]:
                item += f", MAE={comparison['mae_m']*100:.2f}cm"
            item += f", fusion={fusion.get('finite_distance_rows', 0)}/{fusion.get('total_rows', 0)}"
            items.append(item)
        self.get_logger().info("; ".join(items))

    def _stop(self):
        rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = None
    try:
        node = ProximityDistanceAnalysisNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.recorder.finish()
            print(f"Saved distance analysis TXT: {node.recorder.path}", flush=True)
            try:
                plots = save_distance_plots(node.recorder.path)
                if not plots:
                    print("No sensor rows received; no graph created.", flush=True)
                for plot in plots:
                    print(f"Saved distance graph PNG: {plot}", flush=True)
            except Exception as error:
                print(f"Could not create distance graph: {error}", flush=True)
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
