"""Offline geometry and robust estimation checks; no hardware or ROS graph."""

import numpy as np
import pytest

from rmp_camera.proximity_voxel_distance_core import (
    filter_small_components_6, huber_location, huber_observation, observation_rows,
    voxel_observations,
)


def robust_hit(points, *, dropped_cells=(), **options):
    points = np.asarray(points, dtype=float)
    indices, _, _ = voxel_observations(points, .05, np.zeros(3))
    cells = np.floor((points - np.zeros(3)) / .05).astype(np.int64)
    rows = observation_rows(cells, indices)
    for cell in dropped_cells:
        rows[np.all(cells == cell, axis=1)] = -1
    components = filter_small_components_6(indices, 1)
    return huber_observation(
        options.get("sensor", np.zeros(3)), [1, 0, 0], indices,
        np.full(len(indices), 2), components.labels, points, rows, .05, np.zeros(3),
        options.get("max_distance", 1.5), options.get("minimum", [-1, -1, -1]),
        options.get("maximum", [2, 2, 2]), options.get("radius", .05),
        options.get("delta", .01), options.get("min_points", 5))


def test_huber_known_solution_limits_outlier_influence_without_plane_fit():
    estimate = huber_location([.2] * 9 + [.1], .01)
    assert estimate.converged
    assert estimate.distance_m == pytest.approx(.2 - .01 / 9, abs=1e-6)
    assert estimate.downweighted_count == 1
    assert abs(estimate.distance_m - .2) < abs(np.mean([.2] * 9 + [.1]) - .2)
    assert huber_location([.201, .202, .203], .01).distance_m == pytest.approx(.202)
    for distances, delta in (([], .01), ([np.nan], .01), ([.2], 0)):
        with pytest.raises(ValueError):
            huber_location(distances, delta)


def test_original_points_define_huber_endpoint_and_same_frame_raw_minimum():
    points = [[.17, 0, 0]] + [[.20, 0, 0]] * 20
    result = robust_hit(points)
    assert result.status == "ready"
    assert result.minimum_hit.distance_m == pytest.approx(.17)
    assert result.estimate.distance_m == pytest.approx(.1995, abs=1e-6)
    assert result.hit.distance_m == pytest.approx(.20)
    assert result.local_point_count == 21
    assert result.local_voxel_count == 2
    np.testing.assert_allclose(result.hit.endpoint, [.2, 0, 0])
    assert result.hit.distance_m == pytest.approx(np.linalg.norm(result.hit.endpoint))
    assert any(np.array_equal(result.hit.endpoint, p) for p in np.asarray(points))
    # Actual observation, rather than a synthetic mean or .225m cell center.
    assert result.hit.center[0] == pytest.approx(.225)


def test_nearby_disconnected_component_is_not_blended_into_the_local_region():
    points = [[.201, .049, .049], [.202, .049, .049], [.203, .049, .049]]
    points += [[.21, .051, .051]] * 100  # Diagonally adjacent cell, different component.
    result = robust_hit(points, min_points=3)
    assert result.status == "ready"
    assert result.local_point_count == 3
    assert result.local_voxel_count == 1
    np.testing.assert_allclose(result.hit.endpoint, points[1])


def test_filtered_cells_and_actual_point_front_workspace_range_limits_are_respected():
    # A filtered closer cell must not anchor the region even with many points.
    points = [[.011, 0, 0]] * 100 + [[.101 + i*.001, 0, 0] for i in range(5)]
    result = robust_hit(points, dropped_cells=([0, 0, 0],))
    assert result.minimum_hit.distance_m == pytest.approx(.101)
    assert result.local_point_count == 5
    # Even a retained cell cannot allow an actual point behind the sensor.
    points = [[.001, 0, 0]] * 100 + [[.031 + i*.001, 0, 0] for i in range(5)]
    result = robust_hit(points, sensor=[.02, 0, 0])
    assert result.local_point_count == 5
    assert result.hit.endpoint[0] == pytest.approx(.033)
    assert robust_hit([[.201, 0, 0]] * 5, maximum=[.2, 2, 2]).hit is None
    assert robust_hit([[.201, 0, 0]] * 5, max_distance=.2).hit is None


def test_sparse_region_has_no_silent_minimum_fallback_and_distant_points_do_not_help():
    result = robust_hit([[.2, 0, 0]] * 3 + [[.3, 0, 0]] * 100)
    assert result.status == "insufficient_local_points"
    assert result.local_point_count == 3
    assert result.hit is None and result.estimate is None
    assert result.minimum_hit.distance_m == pytest.approx(.2)
    assert robust_hit(np.empty((0, 3))).status == "no_retained_points"


def test_minimum_size_filter_cannot_be_bypassed_with_dense_original_points():
    points = np.array([[.101 + i*.05, .001, .001] for i in range(10)]
                      + [[.01, .301, .001]] * 100)
    indices, _, _ = voxel_observations(points, .05, np.zeros(3))
    components = filter_small_components_6(indices, 10)
    source_rows = observation_rows(np.floor(points/.05).astype(int), indices)
    cell_map = np.full(len(indices), -1, dtype=int)
    cell_map[components.keep] = np.arange(np.count_nonzero(components.keep))
    result = huber_observation(
        np.zeros(3), [1, 0, 0], indices[components.keep],
        np.full(np.count_nonzero(components.keep), 2), components.labels[components.keep],
        points, cell_map[source_rows], .05, np.zeros(3), 1.5,
        [-1, -1, -1], [2, 2, 2], .15, .01, 3)
    assert result.minimum_hit.distance_m == pytest.approx(np.linalg.norm(points[0]))
    assert result.hit is not None
    assert result.local_point_count <= 4
