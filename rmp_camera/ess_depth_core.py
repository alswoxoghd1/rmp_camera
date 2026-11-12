"""Coordinate-preserving preparation of rectified RealSense stereo for ESS."""

import math

import cv2
import numpy as np


def centered_crop(width, height, model_width=960, model_height=576):
    divisor = math.gcd(model_width, model_height)
    unit_x, unit_y = model_width // divisor, model_height // divisor
    factor = min(width // unit_x, height // unit_y)
    if factor < 1:
        raise ValueError('Stereo image is too small for the model aspect ratio')
    crop_width, crop_height = unit_x * factor, unit_y * factor
    return ((width - crop_width) // 2, (height - crop_height) // 2,
            crop_width, crop_height)


def transformed_intrinsics(k, crop, model_width=960, model_height=576):
    """Match OpenCV's pixel-center resize convention, including the crop offset."""
    x, y, width, height = crop
    sx, sy = model_width / width, model_height / height
    result = np.array(k, dtype=float).reshape(3, 3).copy()
    result[0, 0] *= sx
    result[1, 1] *= sy
    result[0, 2] = (result[0, 2] - x + .5) * sx - .5
    result[1, 2] = (result[1, 2] - y + .5) * sy - .5
    return result


def stereo_rgb(image, crop, model_width=960, model_height=576):
    x, y, width, height = crop
    cropped = image[y:y + height, x:x + width]
    resized = cv2.resize(cropped, (model_width, model_height), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)


def native_depth_mm(disparity, focal_length_px, baseline_m, native_width,
                    native_height, crop, max_depth_m=10.):
    """Convert model disparity to optical Z; excluded native borders stay unknown."""
    if focal_length_px <= 0 or baseline_m <= 0:
        raise ValueError('A positive calibrated focal length and baseline are required')
    disparity = np.asarray(disparity, dtype=np.float32)
    valid = np.isfinite(disparity) & (disparity > 0)
    depth = np.zeros(disparity.shape, dtype=np.float32)
    np.divide(focal_length_px * baseline_m * 1000., disparity, out=depth, where=valid)
    depth[~np.isfinite(depth) | (depth <= 0) | (depth > min(65.535, max_depth_m) * 1000)] = 0
    x, y, width, height = crop
    # Depth, unlike disparity, is unchanged by resizing the image grid.
    resized = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
    result = np.zeros((native_height, native_width), dtype=np.uint16)
    result[y:y + height, x:x + width] = np.rint(resized).astype(np.uint16)
    return result
