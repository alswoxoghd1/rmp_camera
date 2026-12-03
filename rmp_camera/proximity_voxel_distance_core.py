"""Read-only voxel filtering and distances to centers or observed points."""

from dataclasses import dataclass
from math import cos, isfinite, prod, radians

import numpy as np
from scipy import ndimage


SOURCE_BITS = {"static": 1, "dynamic": 2, "human": 4}
_PACK_BIAS = 1 << 20
_PACK_LIMIT = 1_000_000
_PACK_MASK = (1 << 21) - 1


def _unique_sorted_cells(cells, *, return_inverse=False, return_counts=False):
    """Deduplicate 3D integer cell coordinates in exact lexicographic order."""
    if not len(cells):
        empty_idx = np.empty((0, 3), dtype=np.int64)
        out = [empty_idx]
        if return_inverse:
            out.append(np.empty(0, dtype=np.int64))
        if return_counts:
            out.append(np.empty(0, dtype=np.int64))
        return out[0] if len(out) == 1 else tuple(out)
    if int(cells.min()) >= -_PACK_LIMIT and int(cells.max()) <= _PACK_LIMIT:
        shifted = cells + _PACK_BIAS
        keys = (shifted[:, 0] << 42) | (shifted[:, 1] << 21) | shifted[:, 2]
        res = np.unique(keys, return_inverse=return_inverse, return_counts=return_counts)
        u_keys = res[0] if isinstance(res, tuple) else res
        indices = np.column_stack((
            (u_keys >> 42) - _PACK_BIAS,
            ((u_keys >> 21) & _PACK_MASK) - _PACK_BIAS,
            (u_keys & _PACK_MASK) - _PACK_BIAS,
        ))
        if isinstance(res, tuple):
            return (indices, *res[1:])
        return indices
    return np.unique(cells, axis=0, return_inverse=return_inverse, return_counts=return_counts)


def source_names(mask):
    return "+".join(name for name, bit in SOURCE_BITS.items() if int(mask) & bit)


def voxelize(points, voxel_size, origin):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return np.empty((0, 3), dtype=np.int64)
    cells = np.floor((points - origin) / voxel_size).astype(np.int64)
    return _unique_sorted_cells(cells)


def voxel_observations(points, voxel_size, origin):
    """Group finite observations, retaining their mean position and count per cell.

    Indices are lexicographically sorted, just like voxelize(). Means use only
    this source frame's observations, never observations from another source.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return (np.empty((0, 3), dtype=np.int64), np.empty((0, 3), dtype=float),
                np.empty(0, dtype=np.int64))
    cells = np.floor((points - origin) / voxel_size).astype(np.int64)
    indices, inverse, counts = _unique_sorted_cells(
        cells, return_inverse=True, return_counts=True)
    sums = np.column_stack([np.bincount(inverse, weights=points[:, axis], minlength=len(indices))
                            for axis in range(3)])
    return indices, sums / counts[:, None], counts


def observation_rows(indices, sorted_observation_indices):
    """Look up retained voxel indices in a source's sorted observation cells."""
    key_type = np.dtype([(axis, np.int64) for axis in ("x", "y", "z")])
    wanted = np.ascontiguousarray(indices, dtype=np.int64).reshape(-1, 3)
    available = np.ascontiguousarray(sorted_observation_indices, dtype=np.int64).reshape(-1, 3)
    rows = np.searchsorted(available.view(key_type).reshape(-1), wanted.view(key_type).reshape(-1))
    if np.any(rows >= len(available)) or not np.array_equal(available[rows], wanted):
        raise ValueError("Candidate voxel has no observation representative")
    return rows


def centers_of(indices, voxel_size, origin):
    return np.asarray(origin) + (np.asarray(indices) + 0.5) * voxel_size


def front_voxel_mask(sensor, forward, indices, voxel_size, origin, half_fov_deg=90.0):
    """Keep centers inside the forward cone (half_fov_deg=90 is the forward half-space).

    The sensor plane itself is excluded. A nanometre tolerance avoids classifying
    plane-aligned centers as forward after a floating-point TF rotation.
    Boxes straddling the boundary are classified by their center.
    """
    if not isfinite(half_fov_deg) or not 0.0 < half_fov_deg <= 90.0:
        raise ValueError("half_fov_deg must be finite and in (0, 90]")
    delta = centers_of(indices, voxel_size, origin) - np.asarray(sensor, dtype=float)
    if half_fov_deg >= 90.0:
        return delta @ np.asarray(forward, dtype=float) > 1e-9
    fwd = np.asarray(forward, dtype=float)
    fwd_norm = float(np.linalg.norm(fwd))
    if not isfinite(fwd_norm) or fwd_norm <= 0.0:
        return np.zeros(len(delta), dtype=bool)
    unit_fwd = fwd / fwd_norm
    proj = delta @ unit_fwd
    cos_min = cos(radians(half_fov_deg))
    dist_sq = np.einsum("ij,ij->i", delta, delta)
    return (proj > 1e-9) & ((proj * proj) >= (cos_min * cos_min) * dist_sq - 1e-12)


def workspace_voxel_mask(indices, voxel_size, origin, minimum, maximum):
    """Classify common-grid boxes by centers inside the shared workspace."""
    centers = centers_of(indices, voxel_size, origin)
    return ((centers >= np.asarray(minimum) - 1e-9).all(axis=1)
            & (centers <= np.asarray(maximum) + 1e-9).all(axis=1))


def search_aabb(sensor_positions, padding, workspace_min, workspace_max):
    """Intersect the sensor search envelope with the allowed workspace."""
    positions = np.asarray(sensor_positions).reshape(-1, 3)
    if not len(positions):
        return None
    lo = np.maximum(positions.min(axis=0) - padding, workspace_min)
    hi = np.minimum(positions.max(axis=0) + padding, workspace_max)
    return None if np.any(hi <= lo) else (lo, hi)


def crop_indices(indices, sensor_positions, voxel_size, origin, radius):
    """Keep boxes that might be within radius of at least one sensor."""
    centers = centers_of(indices, voxel_size, origin)
    keep = np.zeros(len(indices), dtype=bool)
    for sensor in sensor_positions:
        gap = np.maximum(np.abs(centers - sensor) - voxel_size / 2.0, 0.0)
        keep |= np.einsum("ij,ij->i", gap, gap) <= radius * radius
    return indices[keep]


def outside_robot_mask(indices, voxel_size, origin, robot_centers, robot_radii):
    """Reject boxes intersecting any robot sphere (including tangency)."""
    centers = centers_of(indices, voxel_size, origin)
    keep = np.ones(len(indices), dtype=bool)
    half = voxel_size / 2.0
    for robot_center, radius in zip(robot_centers, robot_radii):
        gap = np.maximum(np.abs(centers - robot_center) - half, 0.0)
        keep &= np.einsum("ij,ij->i", gap, gap) > radius * radius
    return keep


def outside_robot(indices, voxel_size, origin, robot_centers, robot_radii):
    return indices[outside_robot_mask(indices, voxel_size, origin, robot_centers, robot_radii)]


def merge_sources(sources):
    """Union common-grid indices, retaining all source bits per voxel."""
    nonempty = [(name, indices) for name, indices in sources.items() if len(indices)]
    if not nonempty:
        return np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.uint8)
    indices = np.vstack([indices for _, indices in nonempty])
    bits = np.concatenate([np.full(len(indices), SOURCE_BITS[name], dtype=np.uint8)
                           for name, indices in nonempty])
    unique, inverse = _unique_sorted_cells(indices, return_inverse=True)
    masks = np.zeros(len(unique), dtype=np.uint8)
    np.bitwise_or.at(masks, inverse, bits)
    return unique, masks


@dataclass(frozen=True)
class ComponentFilterResult:
    keep: np.ndarray
    sizes: np.ndarray
    component_count: int
    removed_component_count: int
    labels: np.ndarray


def filter_small_components_6(indices, minimum_size):
    """Keep every voxel in face-connected components meeting the size floor.

    Input indices must be unique. The usual bounded workspace uses scipy's
    dense 6-connectivity labeler; widely separated inputs use a sparse flood
    fill so their bounding box cannot cause an excessive allocation.
    """
    if minimum_size < 1:
        raise ValueError("minimum_size must be positive")
    indices = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    if not len(indices):
        return ComponentFilterResult(np.empty(0, dtype=bool), np.empty(0, dtype=np.int64),
                                     0, 0, np.empty(0, dtype=np.int64))
    minimum, maximum = indices.min(axis=0), indices.max(axis=0)
    shape = tuple(int(hi) - int(lo) + 1 for lo, hi in zip(minimum, maximum))
    if prod(shape) <= 1000000:
        local = tuple((indices - minimum).T)
        occupied = np.zeros(shape, dtype=bool)
        occupied[local] = True
        labels, component_count = ndimage.label(
            occupied, structure=ndimage.generate_binary_structure(3, 1))
        voxel_labels = labels[local]
    else:
        rows = {tuple(int(v) for v in index): row for row, index in enumerate(indices)}
        remaining = set(rows)
        voxel_labels = np.zeros(len(indices), dtype=np.int64)
        component_count = 0
        offsets = ((1, 0, 0), (-1, 0, 0), (0, 1, 0),
                   (0, -1, 0), (0, 0, 1), (0, 0, -1))
        while remaining:
            component_count += 1
            queue = [remaining.pop()]
            cursor = 0
            while cursor < len(queue):
                voxel = queue[cursor]
                cursor += 1
                voxel_labels[rows[voxel]] = component_count
                for dx, dy, dz in offsets:
                    neighbor = (voxel[0] + dx, voxel[1] + dy, voxel[2] + dz)
                    if neighbor in remaining:
                        remaining.remove(neighbor)
                        queue.append(neighbor)
    counts = np.bincount(voxel_labels, minlength=component_count + 1)
    sizes = counts[voxel_labels]
    return ComponentFilterResult(
        keep=sizes >= minimum_size, sizes=sizes, component_count=int(component_count),
        removed_component_count=int(np.count_nonzero(counts[1:] < minimum_size)),
        labels=voxel_labels)


def occupied_static_centers(response, unknown_value, inside_epsilon, max_grid_voxels):
    """Extract observed negative ESDF voxel centers, respecting array strides."""
    if not response.success:
        raise ValueError("static_query_failed")
    array = response.esdf_and_gradients
    dims = array.layout.dim
    h = float(response.voxel_size_m)
    origin = np.asarray((response.origin_m.x, response.origin_m.y, response.origin_m.z))
    if len(dims) != 3 or not np.isfinite(origin).all() or not np.isfinite(h) or h <= 0:
        raise ValueError("invalid_static_grid")
    shape = tuple(int(dim.size) for dim in dims)
    count = int(np.prod(shape, dtype=np.int64))
    if min(shape) <= 0 or count > max_grid_voxels:
        raise ValueError("static_grid_size_limit")
    strides = (int(dims[1].stride), int(dims[2].stride), 1)
    offset = int(array.layout.data_offset)
    data = np.asarray(array.data, dtype=np.float32)
    end = offset + sum((size - 1) * stride for size, stride in zip(shape, strides))
    if offset < 0 or min(strides) <= 0 or end >= len(data):
        raise ValueError("invalid_static_grid_layout")
    values = np.lib.stride_tricks.as_strided(
        data[offset:], shape=shape, strides=tuple(stride * data.itemsize for stride in strides),
        writeable=False)
    observed = np.isfinite(values) & (values > unknown_value + 1.0)
    occupied = observed & (values < -inside_epsilon)
    indices = np.argwhere(occupied)
    return origin + (indices + 0.5) * h, h, int(np.count_nonzero(observed))


@dataclass(frozen=True)
class VoxelHit:
    distance_m: float
    center: np.ndarray
    index: np.ndarray
    source_mask: int
    observation_point: np.ndarray | None = None
    observation_count: int = 0

    @property
    def endpoint(self):
        return self.center if self.observation_point is None else self.observation_point


def nearest_center(sensor, indices, source_masks, voxel_size, origin, max_distance):
    """Choose the nearest voxel center using Euclidean distance."""
    if not len(indices):
        return None
    centers = centers_of(indices, voxel_size, origin)
    sensor = np.asarray(sensor)
    delta = centers - sensor
    squared = np.einsum("ij,ij->i", delta, delta)
    selected = int(np.argmin(squared))
    distance = float(np.sqrt(squared[selected]))
    if distance > max_distance:
        return None
    return VoxelHit(distance, centers[selected], indices[selected], int(source_masks[selected]))


def nearest_observation(sensor, forward, indices, source_masks, representatives, counts,
                        voxel_size, origin, max_distance, workspace_min, workspace_max):
    """Rank all eligible cell centroids, preserving front/workspace/range limits.

    Voxel filters have already run. Test the actual endpoint too, so a centroid
    cannot cross the sensor plane or workspace boundary just because its cell
    center passed those filters.
    """
    if not len(indices):
        return None
    points = np.asarray(representatives, dtype=float)
    delta = points - np.asarray(sensor)
    squared = np.einsum("ij,ij->i", delta, delta)
    keep = (np.isfinite(points).all(axis=1) & (np.asarray(counts) > 0)
            & (delta @ np.asarray(forward) > 1e-9)
            & (points >= np.asarray(workspace_min) - 1e-9).all(axis=1)
            & (points <= np.asarray(workspace_max) + 1e-9).all(axis=1)
            & (squared <= max_distance * max_distance))
    rows = np.flatnonzero(keep)
    if not len(rows):
        return None
    selected = int(rows[np.argmin(squared[rows])])
    center = centers_of(indices[selected:selected+1], voxel_size, origin)[0]
    return VoxelHit(float(np.sqrt(squared[selected])), center, indices[selected],
                    int(source_masks[selected]), points[selected], int(counts[selected]))


@dataclass(frozen=True)
class HuberEstimate:
    distance_m: float
    iterations: int
    converged: bool
    downweighted_count: int
    weight_sum: float


def huber_location(distances, delta, max_iterations=30, tolerance=1e-6):
    """Fit one scalar distance with Huber loss using median-initialized IRLS.

    This is a spatial estimate in one cloud frame, not a temporal smoother or
    a plane fit. No range-sensor value enters the objective. Residuals beyond
    delta receive weight delta/abs(residual); smaller residuals receive 1.
    """
    values = np.asarray(distances, dtype=float).reshape(-1)
    if (not len(values) or not np.isfinite(values).all()
            or not np.isfinite(delta) or delta <= 0
            or max_iterations < 1 or not np.isfinite(tolerance) or tolerance <= 0):
        raise ValueError("Invalid Huber inputs")
    estimate = float(np.median(values))
    converged = False
    for iteration in range(1, max_iterations + 1):
        residuals = np.abs(values - estimate)
        weights = delta / np.maximum(delta, residuals)
        updated = float(np.dot(weights, values) / weights.sum())
        if abs(updated - estimate) <= tolerance:
            estimate, converged = updated, True
            break
        estimate = updated
    residuals = np.abs(values - estimate)
    weights = delta / np.maximum(delta, residuals)
    return HuberEstimate(estimate, iteration, converged,
                         int(np.count_nonzero(residuals > delta)), float(weights.sum()))


@dataclass(frozen=True)
class HuberObservationResult:
    hit: VoxelHit | None
    minimum_hit: VoxelHit | None
    local_point_count: int
    local_voxel_count: int
    estimate: HuberEstimate | None
    status: str
    region_anchor: np.ndarray | None = None
    region_center: np.ndarray | None = None
    association_distance_m: float = float("nan")


def huber_observation(sensor, forward, indices, source_masks, component_labels,
                      points, point_cell_rows, voxel_size, origin, max_distance,
                      workspace_min, workspace_max, local_radius=.05, huber_delta=.01,
                      min_points=3, reference_point=None, max_reference_distance=.08):
    """Estimate a nearest local surface distance from original observed points.

    point_cell_rows maps each input point to a row of the *retained* indices,
    or -1 if its voxel was filtered out. Labels come from the existing
    6-connected union. Use valid source-frame points within local_radius of
    the raw nearest point AND in its component. With a reference_point, seed
    the region from the current valid point nearest that prior region instead.
    Component labels are frame-local; associate by space, never label number.
    Do not blend sources/frames.
    Sparse or nonconverged estimates are unavailable, rather than silently
    reverting to the minimum.

    Choose a real region point closest to the estimated scalar distance and
    publish its actual norm, preserving distance/marker/bearing consistency.
    Keep the continuous Huber estimate and snapping difference in diagnostics.
    """
    if (not np.isfinite(local_radius) or local_radius <= 0
            or not np.isfinite(huber_delta) or huber_delta <= 0 or min_points < 1
            or not np.isfinite(max_reference_distance) or max_reference_distance <= 0):
        raise ValueError("Invalid Huber region configuration")
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    point_cell_rows = np.asarray(point_cell_rows, dtype=np.int64).reshape(-1)
    indices = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
    component_labels = np.asarray(component_labels)
    if (len(points) != len(point_cell_rows) or len(indices) != len(component_labels)
            or len(indices) != len(source_masks)
            or np.any(point_cell_rows < -1) or np.any(point_cell_rows >= len(indices))):
        raise ValueError("Invalid point-to-retained-voxel mapping")
    delta = points - np.asarray(sensor)
    squared = np.einsum("ij,ij->i", delta, delta)
    keep = ((point_cell_rows >= 0) & np.isfinite(points).all(axis=1)
            & (delta @ np.asarray(forward) > 1e-9)
            & (points >= np.asarray(workspace_min) - 1e-9).all(axis=1)
            & (points <= np.asarray(workspace_max) + 1e-9).all(axis=1)
            & (squared <= max_distance * max_distance))
    valid = np.flatnonzero(keep)
    if not len(valid):
        return HuberObservationResult(None, None, 0, 0, None, "no_retained_points")
    distances = np.sqrt(squared)

    def make_hit(point_row):
        cell_row = int(point_cell_rows[point_row])
        return VoxelHit(float(distances[point_row]),
                        centers_of(indices[[cell_row]], voxel_size, origin)[0],
                        indices[cell_row], int(source_masks[cell_row]), points[point_row],
                        int(np.count_nonzero(point_cell_rows[valid] == cell_row)))

    nearest = int(valid[np.argmin(squared[valid])])
    minimum_hit = make_hit(nearest)
    seed, association_distance = nearest, float("nan")
    if reference_point is not None:
        reference = np.asarray(reference_point, dtype=float)
        if reference.shape != (3,) or not np.isfinite(reference).all():
            raise ValueError("Invalid region reference")
        offsets = points[valid] - reference
        reference_squared = np.einsum("ij,ij->i", offsets, offsets)
        match = int(np.argmin(reference_squared))
        association_distance = float(np.sqrt(reference_squared[match]))
        if association_distance > max_reference_distance:
            return HuberObservationResult(None, minimum_hit, 0, 0, None, "no_region_match",
                                          association_distance_m=association_distance)
        seed = int(valid[match])
    region_label = component_labels[point_cell_rows[seed]]
    local_delta = points[valid] - points[seed]
    local = valid[(component_labels[point_cell_rows[valid]] == region_label)
                  & (np.einsum("ij,ij->i", local_delta, local_delta)
                     <= local_radius * local_radius + 1e-12)]
    voxel_count = len(np.unique(point_cell_rows[local]))
    if len(local) < min_points:
        return HuberObservationResult(None, minimum_hit, len(local), voxel_count,
                                      None, "insufficient_local_points", points[seed].copy(),
                                      association_distance_m=association_distance)
    estimate = huber_location(distances[local], huber_delta)
    if not estimate.converged:
        return HuberObservationResult(None, minimum_hit, len(local), voxel_count,
                                      estimate, "huber_not_converged", points[seed].copy(),
                                      association_distance_m=association_distance)
    selected = int(local[np.argmin(np.abs(distances[local] - estimate.distance_m))])
    weights = huber_delta / np.maximum(huber_delta, np.abs(distances[local] - estimate.distance_m))
    region_center = np.average(points[local], axis=0, weights=weights)
    return HuberObservationResult(make_hit(selected), minimum_hit, len(local), voxel_count,
                                  estimate, "ready", points[seed].copy(), region_center,
                                  association_distance)


@dataclass(frozen=True)
class HuberTrackingResult:
    observation: HuberObservationResult
    status: str
    is_new_frame: bool
    pending_switch_frames: int = 0  # Retained for older recorder columns; no pending state.


class HuberRegionTracker:
    """Associate current-frame patches and select a closer usable patch immediately.

    Previous points/distances never enter the Huber fit. Only the prior patch
    seed assists spatial association. All published endpoints come from the
    current filtered cloud. Independent state is required per sensor/source.
    """

    def __init__(self, match_distance=.08, switch_margin=0., switch_frames=1, max_gap=.5):
        # Legacy switch arguments are accepted for compatibility, but cannot
        # restore a distance margin or frame-confirmation delay.
        if (not np.isfinite(match_distance) or match_distance <= 0
                or not np.isfinite(max_gap) or max_gap <= 0):
            raise ValueError("Invalid Huber tracking configuration")
        self.match_distance = match_distance
        self.max_gap_ns = int(max_gap * 1e9)
        self.center = None
        self.last_seed = None
        self.last_stamp_ns = None

    def select(self, frame_stamp_ns, **observation_inputs):
        raw = huber_observation(**observation_inputs)
        is_new = self.last_stamp_ns is None or frame_stamp_ns > self.last_stamp_ns
        expired = (is_new and self.last_stamp_ns is not None
                   and frame_stamp_ns-self.last_stamp_ns > self.max_gap_ns)
        if expired:
            self.center, self.last_seed = None, None
        chosen, status = raw, "acquired" if raw.hit else "unavailable"
        if self.center is not None:
            # Associate to the prior seed, not a recentered average. Recentring
            # the neighborhood each frame would walk along an unchanged surface.
            reference = self.last_seed
            tracked = huber_observation(
                **observation_inputs, reference_point=reference,
                max_reference_distance=self.match_distance)
            if tracked.hit is not None:
                chosen, status = tracked, "tracking"
                if (raw.hit is not None
                        and raw.hit.distance_m < tracked.hit.distance_m - 1e-12):
                    # Both estimates already passed current-frame voxel/point
                    # filters. A nearer supported patch needs no confirmation,
                    # distance margin, or minimum spatial separation.
                    chosen, status = raw, "switched_to_closer_region"
            else:
                # No stale-distance hold: acquire a current usable region or NaN.
                status = "reacquired" if raw.hit else "region_lost"
        if expired and chosen.hit:
            status = "reacquired_after_gap"
        if is_new:
            self.last_stamp_ns = int(frame_stamp_ns)
            self.center = chosen.region_center.copy() if chosen.hit else None
            self.last_seed = chosen.region_anchor.copy() if chosen.hit else None
        else:
            status = "reused_frame"
        return HuberTrackingResult(chosen, status, is_new)
