"""Compare a range sensor with the visible surface of fused obstacle spheres."""

from dataclasses import dataclass
import math
from typing import Iterable, Optional

import numpy as np


@dataclass(frozen=True)
class ObstacleSphere:
    center: np.ndarray
    raw_radius_m: float
    source_type: int
    track_id: int = -1
    confidence: float = 0.0


@dataclass(frozen=True)
class SurfacePrediction:
    sphere: ObstacleSphere
    distance_m: float
    surface_point: np.ndarray
    center_distance_m: float
    center_bearing_rad: float


def sphere_surface_in_cone(
    sensor_position: np.ndarray,
    sensor_forward: np.ndarray,
    sphere: ObstacleSphere,
    half_angle_rad: float,
) -> Optional[SurfacePrediction]:
    """Nearest intersection of a sphere with the sensor's forward cone.

    ``raw_radius_m`` describes reconstructed geometry. The fusion cloud's
    ``output_radius`` also includes collision margins and is unsuitable for a
    measured-surface distance. A sensor inside a reconstructed sphere has no
    useful first-hit distance and is skipped.
    """

    sensor = np.asarray(sensor_position, dtype=np.float64)
    forward = np.asarray(sensor_forward, dtype=np.float64)
    center = np.asarray(sphere.center, dtype=np.float64)
    radius = float(sphere.raw_radius_m)
    beta = float(half_angle_rad)
    if (
        sensor.shape != (3,) or forward.shape != (3,) or center.shape != (3,)
        or not np.isfinite(sensor).all() or not np.isfinite(forward).all()
        or not np.isfinite(center).all() or not math.isfinite(radius)
        or radius <= 0.0 or not math.isfinite(beta)
        or beta < 0.0 or beta > math.pi / 2.0
    ):
        return None

    forward_norm = float(np.linalg.norm(forward))
    if forward_norm < 1e-9:
        return None
    forward = forward / forward_norm
    offset = center - sensor
    distance = float(np.linalg.norm(offset))
    if distance <= radius + 1e-9:
        return None

    center_direction = offset / distance
    center_angle = math.acos(float(np.clip(np.dot(forward, center_direction), -1.0, 1.0)))
    angular_radius = math.asin(min(1.0, radius / distance))
    if center_angle > beta + angular_radius + 1e-9:
        return None

    if center_angle <= beta:
        ray = center_direction
        surface_distance = distance - radius
    else:
        # The nearest admissible ray lies on the cone edge toward the center.
        lateral = center_direction - math.cos(center_angle) * forward
        lateral_norm = float(np.linalg.norm(lateral))
        if lateral_norm < 1e-9:
            return None
        ray = math.cos(beta) * forward + math.sin(beta) * lateral / lateral_norm
        separation = center_angle - beta
        discriminant = radius * radius - (distance * math.sin(separation)) ** 2
        if discriminant < -1e-8:
            return None
        surface_distance = (
            distance * math.cos(separation) - math.sqrt(max(0.0, discriminant))
        )

    if not math.isfinite(surface_distance) or surface_distance < 0.0:
        return None
    return SurfacePrediction(
        sphere=sphere,
        distance_m=surface_distance,
        surface_point=sensor + surface_distance * ray,
        center_distance_m=distance,
        center_bearing_rad=center_angle,
    )


def nearest_sphere_surface(
    sensor_position: np.ndarray,
    sensor_forward: np.ndarray,
    spheres: Iterable[ObstacleSphere],
    half_angle_rad: float,
) -> tuple[Optional[SurfacePrediction], int]:
    """Choose the nearest visible sphere independently of the range reading."""

    predictions = [
        prediction
        for sphere in spheres
        if (prediction := sphere_surface_in_cone(
            sensor_position, sensor_forward, sphere, half_angle_rad
        )) is not None
    ]
    if not predictions:
        return None, 0
    return min(predictions, key=lambda item: item.distance_m), len(predictions)
