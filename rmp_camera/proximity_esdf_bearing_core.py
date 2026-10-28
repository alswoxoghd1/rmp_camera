"""Geometry helpers for comparing proximity sensors with an ESDF map."""

from dataclasses import dataclass
import math
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class BearingEstimate:
    """Nearest-obstacle direction expressed in both world and sensor frames."""

    sensor_position: np.ndarray
    query_point: np.ndarray
    closest_point: np.ndarray
    forward_world: np.ndarray
    obstacle_direction_world: np.ndarray
    obstacle_direction_sensor: np.ndarray
    esdf_gradient_world: np.ndarray
    esdf_distance_m: float
    obstacle_distance_m: float
    bearing_rad: float
    azimuth_rad: float
    elevation_rad: float
    cosine: float
    probe_offset_m: float
    measured_range_m: float
    range_error_m: float
    in_sensor_fov: bool


def association_status(
    estimate: Optional[BearingEstimate],
    measured_range_m: float,
    *,
    min_range_m: float,
    max_range_m: float,
    max_range_error_m: float,
) -> str:
    """Check whether the nearest ESDF surface can explain a proximity range.

    A scalar proximity reading contains no bearing.  A bearing is usable only
    when its ESDF nearest-surface hypothesis agrees with that reading.
    """

    if not math.isfinite(measured_range_m):
        return "no_range"
    if not min_range_m <= measured_range_m <= max_range_m:
        return "range_out_of_bounds"
    if estimate is None:
        return "no_esdf_bearing"
    if not math.isfinite(estimate.obstacle_distance_m):
        return "no_esdf_bearing"
    # A proximity return cannot be associated with a surface behind its
    # configured forward axis, even when the two distances happen to agree.
    if estimate.cosine <= 0.0:
        return "behind_sensor"
    if abs(measured_range_m - estimate.obstacle_distance_m) > max_range_error_m:
        return "range_mismatch"
    return "matched"


def normalize_vector(vector: Sequence[float], min_norm: float = 1e-9) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("Expected a finite three-dimensional vector")
    norm = float(np.linalg.norm(value))
    if norm < min_norm:
        raise ValueError("Cannot normalize a near-zero vector")
    return value / norm


def quaternion_to_rotation_matrix(quaternion: Sequence[float]) -> np.ndarray:
    """Return the active rotation matrix for an ``(x, y, z, w)`` quaternion."""

    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("Expected a finite quaternion in x, y, z, w order")
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("Quaternion norm is zero")
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def is_observed_esdf_distance(
    distance: Optional[float], unobserved_distance_value: float = -1000.0
) -> bool:
    return bool(
        distance is not None
        and math.isfinite(float(distance))
        and float(distance) > float(unobserved_distance_value) + 1.0
    )


def compute_bearing_from_esdf_sample(
    sensor_position: Sequence[float],
    sensor_rotation: Sequence[Sequence[float]],
    query_point: Sequence[float],
    esdf_distance_m: float,
    esdf_gradient_world: Sequence[float],
    *,
    probe_offset_m: float = 0.0,
    measured_range_m: float = float("nan"),
    sensor_fov_rad: float = float("nan"),
    sensor_forward_axis: Sequence[float] = (1.0, 0.0, 0.0),
    min_gradient_norm: float = 1e-3,
    min_obstacle_distance_m: float = 1e-6,
) -> BearingEstimate:
    """Estimate the obstacle bearing from one observed ESDF sample.

    The ESDF gradient points toward increasing distance (away from the closest
    surface), so the closest surface point is ``query - distance * gradient``.
    ``sensor_rotation`` maps vectors from the sensor frame to the world frame.
    """

    sensor = np.asarray(sensor_position, dtype=np.float64)
    query = np.asarray(query_point, dtype=np.float64)
    rotation = np.asarray(sensor_rotation, dtype=np.float64)
    if sensor.shape != (3,) or query.shape != (3,):
        raise ValueError("Sensor and query positions must be three-dimensional")
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("Sensor rotation must be a finite 3x3 matrix")
    if not np.isfinite(sensor).all() or not np.isfinite(query).all():
        raise ValueError("Sensor and query positions must be finite")
    if not math.isfinite(float(esdf_distance_m)):
        raise ValueError("ESDF distance must be finite")

    gradient = normalize_vector(esdf_gradient_world, min_gradient_norm)
    local_forward = normalize_vector(sensor_forward_axis)
    forward_world = normalize_vector(rotation @ local_forward)
    closest = query - float(esdf_distance_m) * gradient
    obstacle_vector = closest - sensor
    obstacle_distance = float(np.linalg.norm(obstacle_vector))
    if obstacle_distance < min_obstacle_distance_m:
        raise ValueError("Closest obstacle point is indistinguishable from sensor origin")

    direction_world = obstacle_vector / obstacle_distance
    direction_sensor = rotation.T @ direction_world
    direction_sensor = normalize_vector(direction_sensor)
    cosine = float(np.clip(np.dot(forward_world, direction_world), -1.0, 1.0))
    bearing = math.acos(cosine)
    azimuth = math.atan2(float(direction_sensor[1]), float(direction_sensor[0]))
    elevation = math.atan2(
        float(direction_sensor[2]),
        math.hypot(float(direction_sensor[0]), float(direction_sensor[1])),
    )

    range_value = float(measured_range_m)
    if math.isfinite(range_value):
        range_error = range_value - obstacle_distance
    else:
        range_error = float("nan")
    fov = float(sensor_fov_rad)
    in_fov = not math.isfinite(fov) or fov <= 0.0 or bearing <= 0.5 * fov

    return BearingEstimate(
        sensor_position=sensor.copy(),
        query_point=query.copy(),
        closest_point=closest,
        forward_world=forward_world,
        obstacle_direction_world=direction_world,
        obstacle_direction_sensor=direction_sensor,
        esdf_gradient_world=gradient,
        esdf_distance_m=float(esdf_distance_m),
        obstacle_distance_m=obstacle_distance,
        bearing_rad=bearing,
        azimuth_rad=azimuth,
        elevation_rad=elevation,
        cosine=cosine,
        probe_offset_m=float(probe_offset_m),
        measured_range_m=range_value,
        range_error_m=range_error,
        in_sensor_fov=bool(in_fov),
    )


def first_valid_bearing(
    sensor_position: Sequence[float],
    sensor_rotation: Sequence[Sequence[float]],
    samples: Iterable[Tuple[float, Sequence[float], Optional[float], Sequence[float]]],
    *,
    measured_range_m: float = float("nan"),
    sensor_fov_rad: float = float("nan"),
    sensor_forward_axis: Sequence[float] = (1.0, 0.0, 0.0),
    unobserved_distance_value: float = -1000.0,
    min_gradient_norm: float = 1e-3,
) -> Optional[BearingEstimate]:
    """Return the first usable sample, normally the nearest forward probe."""

    for offset, query_point, distance, gradient in samples:
        if not is_observed_esdf_distance(distance, unobserved_distance_value):
            continue
        # A negative signed distance means the query is inside mapped matter.
        # Its gradient cannot be used as an external obstacle bearing here.
        if float(distance) <= 0.0:
            continue
        try:
            return compute_bearing_from_esdf_sample(
                sensor_position,
                sensor_rotation,
                query_point,
                float(distance),
                gradient,
                probe_offset_m=float(offset),
                measured_range_m=measured_range_m,
                sensor_fov_rad=sensor_fov_rad,
                sensor_forward_axis=sensor_forward_axis,
                min_gradient_norm=min_gradient_norm,
            )
        except ValueError:
            continue
    return None
