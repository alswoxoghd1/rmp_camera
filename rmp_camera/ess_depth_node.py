"""Feed rectified stereo into ESS and restore depth to the native depth grid.

For D435i, rectified depth and left IR have identical intrinsics/extrinsics.
Cropping preserves aspect ratio; excluded borders remain invalid, never filled.
Only the official ESS node performs learned disparity estimation.
"""

from array import array
from copy import deepcopy
import time

import cv2
import message_filters
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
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
        defaults = {'baseline_m': 0.04993486404418945, 'model_width': 960,
                    'model_height': 576, 'max_depth_m': 10., 'max_input_rate_hz': 15.}
        for key, value in defaults.items():
            self.declare_parameter(key, value)
        self.baseline = float(self.get_parameter('baseline_m').value)
        self.model_width = int(self.get_parameter('model_width').value)
        self.model_height = int(self.get_parameter('model_height').value)
        self.max_depth = float(self.get_parameter('max_depth_m').value)
        self.input_period = 1. / max(.1, float(self.get_parameter('max_input_rate_hz').value))
        self.info = {}
        self.pending = {}
        self.last_input = 0.
        self.sent = self.received = 0
        self.last_report = time.monotonic()
        qos = qos_profile_sensor_data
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
            self.create_subscription(CameraInfo, topic, lambda msg, n=name: self.info.__setitem__(n, msg), qos)
        self.left = message_filters.Subscriber(self, Image, '/camera0/camera/infra1/image_rect_raw', qos_profile=qos)
        self.right = message_filters.Subscriber(self, Image, '/camera0/camera/infra2/image_rect_raw', qos_profile=qos)
        self.sync = message_filters.TimeSynchronizer([self.left, self.right], 3)
        self.sync.registerCallback(self.stereo_callback)
        self.create_subscription(DisparityImage, '/rmp_camera/ess/disparity', self.disparity_callback, qos)
        self.get_logger().info(f'ESS bridge: calibrated baseline={self.baseline:.9f} m, '
                               f'input limit={1 / self.input_period:.1f} Hz; native-grid output')

    def stereo_callback(self, left, right):
        now = time.monotonic()
        if now - self.last_input < self.input_period or len(self.info) < 3:
            return
        if left.encoding != 'mono8' or right.encoding != 'mono8':
            self.get_logger().error('ESS expects rectified mono8 IR inputs')
            return
        if (left.width, left.height) != (right.width, right.height):
            return
        native_info = self.info['depth']
        if (native_info.width, native_info.height) != (left.width, left.height):
            self.get_logger().error('Native depth and IR resolutions differ; refusing mismatched geometry')
            return
        if not np.allclose(native_info.k, self.info['left'].k, atol=1e-4):
            self.get_logger().error('Native depth and left IR intrinsics differ')
            return
        crop = centered_crop(left.width, left.height, self.model_width, self.model_height)
        for side, image in [('left', left), ('right', right)]:
            info = deepcopy(self.info[side])
            if any(abs(x) > 1e-7 for x in info.d):
                self.get_logger().error('IR inputs must already be rectified')
                return
            k = transformed_intrinsics(info.k, crop, self.model_width, self.model_height)
            info.header = deepcopy(image.header)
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
            output = Image()
            output.header = deepcopy(image.header)
            output.width, output.height = self.model_width, self.model_height
            output.encoding, output.step = 'rgb8', self.model_width * 3
            output.data = array('B', stereo_rgb(image_view(image, np.uint8), crop,
                                               self.model_width, self.model_height).tobytes())
            self.publishers_by_side[side][1].publish(info)
            self.publishers_by_side[side][0].publish(output)
        self.pending[stamp_key(left.header)] = (deepcopy(native_info), crop, now)
        self.pending = {key: value for key, value in self.pending.items() if now - value[2] < 3.}
        self.sent += 1
        self.last_input = now

    def disparity_callback(self, message):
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
        output = Image()
        output.header = deepcopy(message.header)
        output.header.frame_id = native_info.header.frame_id
        output.width, output.height = native_info.width, native_info.height
        output.encoding, output.step = '16UC1', native_info.width * 2
        output.data = array('B', depth.astype('<u2', copy=False).tobytes())
        native_info.header = deepcopy(output.header)
        self.info_pub.publish(native_info)
        self.depth_pub.publish(output)
        self.received += 1
        now = time.monotonic()
        if now - self.last_report >= 5:
            self.get_logger().info(f'ESS depth: sent={self.sent}, received={self.received}, '
                                   f'rate={self.received / (now - self.last_report):.1f} Hz, '
                                   f'valid={np.mean(depth > 0):.1%}, latency={(now - started)*1000:.0f} ms')
            self.sent = self.received = 0
            self.last_report = now


def main(args=None):
    rclpy.init(args=args)
    node = EssDepthNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
