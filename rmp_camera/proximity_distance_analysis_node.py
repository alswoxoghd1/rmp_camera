"""Record existing voxel distance diagnostics without starting hardware."""

from datetime import datetime
import math
from pathlib import Path
import time

import rclpy
from diagnostic_msgs.msg import DiagnosticArray
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from rmp_camera.proximity_distance_analysis_core import DistanceAnalysisRecorder
from rmp_camera.proximity_distance_plot import save_distance_plots


class ProximityDistanceAnalysisNode(Node):
    def __init__(self):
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
        directory = Path(self.get_parameter("output_dir").value).expanduser()
        name = "all" if self.sensor_id == 0 else f"sensor{self.sensor_id}"
        path = directory / f"{name}_{datetime.now():%Y%m%d_%H%M%S_%f}.txt"
        self.recorder = DistanceAnalysisRecorder(path, {
            "status_topic": topic, "sensor_id": self.sensor_id, "duration_sec": self.duration,
            "error_definition": "vision_minus_sensor", "distance_unit": "m",
        })
        self.started = time.monotonic()
        self.subscription = self.create_subscription(DiagnosticArray, topic, self._status, 100)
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

    def _progress(self):
        if not self.recorder.sensors:
            self.get_logger().warn("No matching results yet. Start proximity_voxel_distance_node and check status_topic.")
            return
        items = []
        for sensor_id, stats in sorted(self.recorder.sensors.items()):
            result = stats.summary()
            items.append(f"sensor{sensor_id}: rows={stats.total}, valid={result['valid_samples']}"
                         + (f", MAE={result['mae_m']*100:.2f}cm" if result['valid_samples'] else ""))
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
