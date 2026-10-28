"""Geometry for a distance-only comparison between ToF and vision surfaces."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SurfaceHit:
    point: np.ndarray
    distance_m: float
    axial_m: float
    lateral_m: float
    support_count: int


def without_robot_points(points, centers, radii, margin_m=0.0):
    """Remove points inside the current robot collision geometry."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0 or len(centers) == 0:
        return points
    keep = np.ones(len(points), dtype=bool)
    for center, radius in zip(centers, radii):
        keep &= np.sum((points - center) ** 2, axis=1) > (radius + margin_m) ** 2
    return points[keep]


def nearest_supported_surface(
    points, sensor, forward, tube_radius_m, min_distance_m, max_distance_m,
    min_support_points=1, support_depth_m=0.05,
):
    """Find the first supported observed surface in a diagnostic axis tube.

    Selection never uses the ToF reading. The tube is a configurable spatial
    search region, not a claim about the sensor's physical field of view.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(points) == 0:
        return None
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        return None
    sensor = np.asarray(sensor, dtype=np.float64)
    forward = np.asarray(forward, dtype=np.float64)
    offset = points - sensor
    axial = offset @ forward
    lateral_sq = np.maximum(0.0, np.sum(offset * offset, axis=1) - axial * axial)
    mask = (
        (axial >= min_distance_m) & (axial <= max_distance_m)
        & (lateral_sq <= tube_radius_m * tube_radius_m)
    )
    if not np.any(mask):
        return None
    points, axial, lateral_sq = points[mask], axial[mask], lateral_sq[mask]
    order = np.argsort(axial)
    points, axial, lateral_sq = points[order], axial[order], lateral_sq[order]
    ends = np.searchsorted(axial, axial + support_depth_m, side="right")
    supported = np.flatnonzero(ends - np.arange(len(axial)) >= min_support_points)
    if len(supported) == 0:
        return None
    start = int(supported[0])
    end = int(ends[start])
    # A low quantile is less sensitive to an isolated frontmost depth sample.
    distances = np.linalg.norm(points[start:end] - sensor, axis=1)
    rank = min(len(distances) - 1, int(0.1 * len(distances)))
    selected = start + int(np.argpartition(distances, rank)[rank])
    return SurfaceHit(
        point=points[selected],
        distance_m=float(np.linalg.norm(points[selected] - sensor)),
        axial_m=float(axial[selected]),
        lateral_m=float(np.sqrt(lateral_sq[selected])),
        support_count=end - start,
    )


def static_esdf_surface_points(grid, sensor, forward, tube_radius_m,
                               min_distance_m, max_distance_m, band_m):
    """Project observed near-surface ESDF voxels onto their nearest surface."""
    indices = np.indices(tuple(grid.size), dtype=np.int32).reshape(3, -1).T
    offsets = (indices[:, 0] * grid.stride_y
               + indices[:, 1] * grid.stride_z + indices[:, 2])
    distances = np.asarray(grid.data, dtype=np.float64)[offsets]
    observed = (np.isfinite(distances)
                & (distances > grid.unobserved_distance_value + 1.0)
                & (np.abs(distances) <= band_m))
    indices, distances = indices[observed], distances[observed]
    if len(indices) == 0:
        return np.empty((0, 3), dtype=np.float64)
    voxels = grid.origin + (indices + 0.5) * grid.voxel_size
    offsets = voxels - sensor
    axial = offsets @ forward
    lateral_sq = np.maximum(0.0, np.sum(offsets * offsets, axis=1) - axial * axial)
    near_axis = ((axial >= min_distance_m - band_m)
                 & (axial <= max_distance_m + band_m)
                 & (lateral_sq <= (tube_radius_m + band_m) ** 2))
    indices, distances, voxels = (
        indices[near_axis], distances[near_axis], voxels[near_axis])
    points = []
    for index, distance, voxel in zip(indices, distances, voxels):
        gradient = grid.gradient_at_point(voxel)
        norm = float(np.linalg.norm(gradient))
        if not np.isfinite(norm) or norm < 1e-3:
            continue
        surface = voxel - distance * gradient / norm
        offset = surface - sensor
        axial = float(np.dot(offset, forward))
        if not min_distance_m <= axial <= max_distance_m:
            continue
        lateral = float(np.linalg.norm(offset - axial * forward))
        if lateral <= tube_radius_m:
            points.append(surface)
    return np.asarray(points, dtype=np.float64).reshape(-1, 3)
