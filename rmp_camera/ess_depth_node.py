"""Feed rectified stereo into ESS and restore depth to the native depth grid.

For D435i, rectified depth and left IR have identical intrinsics/extrinsics.
Cropping preserves aspect ratio; excluded borders remain invalid, never filled.
Only the official ESS node performs learned disparity estimation.
"""

from array import array
from copy import deepcopy
import threading
import time

import cv2
import message_filters
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Header
from stereo_msgs.msg import DisparityImage

from rmp_camera.ess_depth_core import (
    centered_crop, native_depth_mm, stereo_rgb, transformed_intrinsics,
)


def image_view(message, dtype):
    dtype = np.dtype(dtype).newbyteorder('>' if message.is_bigendian else '<')
    return np.ndarray((message.height, message.width), dtype=dtype,
                      buffer=message.data, strides=(message.step, dtype.itemsize))


def stamp_key(header):
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


class EssDepthNode(Node):
    def __init__(self):
        super().__init__('ess_depth_bridge')
        cv2.setNumThreads(1)
        defaults = {
            'baseline_m': 0.04993486404418945,
            'model_width': 960,
            'model_height': 576,
            'max_depth_m': 10.,
            'max_input_rate_hz': 30.,
            'use_left_ir_as_native_info': True,
            'output_frame_id': '',
        }
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.baseline = float(self.get_parameter('baseline_m').value)
        self.model_width = int(self.get_parameter('model_width').value)
        self.model_height = int(self.get_parameter('model_height').value)
        self.max_depth = float(self.get_parameter('max_depth_m').value)
        self.input_period = 1. / max(.1, float(self.get_parameter('max_input_rate_hz').value))
        self.use_left_ir_as_native_info = bool(self.get_parameter('use_left_ir_as_native_info').value)
        self.output_frame_id = str(self.get_parameter('output_frame_id').value)
        self.info = {}
        self._info_template_cache = {}
        self.pending = {}
        self._lock = threading.Lock()
        self.last_input = 0.
        self.sent = self.received = 0
        self.last_report = time.monotonic()
        qos = qos_profile_sensor_data
        self._stereo_group = MutuallyExclusiveCallbackGroup()
        self._disparity_group = MutuallyExclusiveCallbackGroup()
        self.publishers_by_side = {}
        for side in ('left', 'right'):
            self.publishers_by_side[side] = (
                self.create_publisher(Image, f'/rmp_camera/ess/{side}/image_rect', qos),
                self.create_publisher(CameraInfo, f'/rmp_camera/ess/{side}/camera_info', qos))
        self.depth_pub = self.create_publisher(Image, '/rmp_camera/ess/depth/image_rect_raw', qos)
        self.info_pub = self.create_publisher(CameraInfo, '/rmp_camera/ess/depth/camera_info', qos)
        for name, topic in [('left', '/camera0/camera/infra1/camera_info'),
                            ('right', '/camera0/camera/infra2/camera_info'),
                            ('depth', '/camera0/camera/depth/camera_info')]:
            self.create_subscription(
                CameraInfo, topic, lambda msg, n=name: self.info.__setitem__(n, msg),
                qos, callback_group=self._stereo_group)
        self.left = message_filters.Subscriber(
            self, Image, '/camera0/camera/infra1/image_rect_raw',
            qos_profile=qos, callback_group=self._stereo_group)
        self.right = message_filters.Subscriber(
            self, Image, '/camera0/camera/infra2/image_rect_raw',
            qos_profile=qos, callback_group=self._stereo_group)
        self.sync = message_filters.TimeSynchronizer([self.left, self.right], 3)
        self.sync.registerCallback(self.stereo_callback)
        self.create_subscription(
            DisparityImage, '/rmp_camera/ess/disparity', self.disparity_callback,
            qos, callback_group=self._disparity_group)
        self.get_logger().info(f'ESS bridge: calibrated baseline={self.baseline:.9f} m, '
                               f'input limit={1 / self.input_period:.1f} Hz; native-grid output')

    def _side_info_template(self, side, width, height, crop):
        src = self.info[side]
        key = (side, width, height, tuple(src.k))
        cached = self._info_template_cache.get(key)
        if cached is not None:
            return cached
        if any(abs(x) > 1e-7 for x in src.d):
            self.get_logger().error('IR inputs must already be rectified')
            return None
        info = deepcopy(src)
        k = transformed_intrinsics(info.k, crop, self.model_width, self.model_height)
        info.width, info.height = self.model_width, self.model_height
        info.k = k.ravel().tolist()
        projection = np.zeros((3, 4))
        projection[:, :3] = k
        if side == 'right':
            projection[0, 3] = -k[0, 0] * self.baseline
        info.p = projection.ravel().tolist()
        info.binning_x = info.binning_y = 0
        info.roi.x_offset = info.roi.y_offset = 0
        info.roi.width = info.roi.height = 0
        self._info_template_cache[key] = info
        return info

    def stereo_callback(self, left, right):
        now = time.monotonic()
        if now - self.last_input < self.input_period:
            return
        if 'left' not in self.info or 'right' not in self.info:
            return
        if not self.use_left_ir_as_native_info and 'depth' not in self.info:
            return
        if left.encoding != 'mono8' or right.encoding != 'mono8':
            self.get_logger().error('ESS expects rectified mono8 IR inputs')
            return
        if (left.width, left.height) != (right.width, right.height):
            return
        if 'depth' in self.info:
            native_info = self.info['depth']
            if (native_info.width, native_info.height) != (left.width, left.height):
                self.get_logger().error('Native depth and IR resolutions differ; refusing mismatched geometry')
                return
            if not np.allclose(native_info.k, self.info['left'].k, atol=1e-4):
                self.get_logger().error('Native depth and left IR intrinsics differ')
                return
            native_frame_id = native_info.header.frame_id
        else:
            native_info = self.info['left']
            if (native_info.width, native_info.height) != (left.width, left.height):
                self.get_logger().error('Left IR info and image resolutions differ; refusing mismatched geometry')
                return
            native_frame_id = self.output_frame_id or native_info.header.frame_id
        crop = centered_crop(left.width, left.height, self.model_width, self.model_height)
        for side, image in [('left', left), ('right', right)]:
            tmpl = self._side_info_template(side, left.width, left.height, crop)
            if tmpl is None:
                return
            info = deepcopy(tmpl)
            info.header = Header(stamp=image.header.stamp, frame_id=image.header.frame_id)
            output = Image()
            output.header = Header(stamp=image.header.stamp, frame_id=image.header.frame_id)
            output.width, output.height = self.model_width, self.model_height
            output.encoding, output.step = 'rgb8', self.model_width * 3
            output.data = array('B', stereo_rgb(image_view(image, np.uint8), crop,
                                               self.model_width, self.model_height).tobytes())
            self.publishers_by_side[side][1].publish(info)
            self.publishers_by_side[side][0].publish(output)
        native_copy = deepcopy(native_info)
        native_copy.header.frame_id = native_frame_id
        with self._lock:
            self.pending[stamp_key(left.header)] = (native_copy, crop, now)
            self.pending = {key: value for key, value in self.pending.items() if now - value[2] < 3.}
            self.sent += 1
        self.last_input = now

    def disparity_callback(self, message):
        with self._lock:
            pending = self.pending.pop(stamp_key(message.header), None)
        if pending is None:
            return
        native_info, crop, started = pending
        image = message.image
        if image.encoding != '32FC1' or (image.width, image.height) != (self.model_width, self.model_height):
            self.get_logger().error('Unexpected ESS disparity encoding or resolution')
            return
        expected_f = native_info.k[0] * self.model_width / crop[2]
        if not np.isclose(message.f, expected_f, rtol=.001) or not np.isclose(message.t, self.baseline, rtol=.001):
            self.get_logger().error(f'ESS disparity geometry mismatch: f={message.f}, t={message.t}')
            return
        depth = native_depth_mm(image_view(image, np.float32), message.f, message.t,
                                native_info.width, native_info.height, crop, self.max_depth)
        out_header = Header(stamp=message.header.stamp, frame_id=native_info.header.frame_id)
        output = Image()
        output.header = out_header
        output.width, output.height = native_info.width, native_info.height
        output.encoding, output.step = '16UC1', native_info.width * 2
        output.data = array('B', depth.astype('<u2', copy=False).tobytes())
        native_info.header = out_header
        self.info_pub.publish(native_info)
        self.depth_pub.publish(output)
        now = time.monotonic()
        with self._lock:
            self.received += 1
            if now - self.last_report >= 5:
                self.get_logger().info(f'ESS depth: sent={self.sent}, received={self.received}, '
                                       f'rate={self.received / (now - self.last_report):.1f} Hz, '
                                       f'valid={np.mean(depth > 0):.1%}, latency={(now - started)*1000:.0f} ms')
                self.sent = self.received = 0
                self.last_report = now


def main(args=None):
    rclpy.init(args=args)
    node = EssDepthNode()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
