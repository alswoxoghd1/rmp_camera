"""Offline checks for sub-voxel endpoints and retained voxel filters."""

import numpy as np
import pytest

from rmp_camera.proximity_voxel_distance_core import (
    centers_of, filter_small_components_6, nearest_center, nearest_observation,
    observation_rows, outside_robot_mask, voxel_observations,
)


def observation_hit(indices, points, counts=None, sensor=None, **limits):
    return nearest_observation(
        np.zeros(3) if sensor is None else sensor, [1, 0, 0], indices,
        np.full(len(indices), 2, dtype=np.uint8), np.asarray(points),
        np.ones(len(indices), dtype=int) if counts is None else counts,
        .05, np.zeros(3), limits.get("max_distance", 1.5),
        limits.get("minimum", [-1, -1, -1]), limits.get("maximum", [2, 2, 2]))


def test_grouping_retains_observed_mean_counts_and_ignores_nonfinite_points():
    points = np.array([[.101, .011, .001], [.109, .019, .009],
                       [-.011, .001, .001], [np.nan, 0, 0], [np.inf, 0, 0]])
    indices, representatives, counts = voxel_observations(points, .05, np.zeros(3))
    np.testing.assert_array_equal(indices, [[-1, 0, 0], [2, 0, 0]])
    np.testing.assert_allclose(representatives, [[-.011, .001, .001], [.105, .015, .005]])
    np.testing.assert_array_equal(counts, [1, 2])
    empty = voxel_observations([[np.nan, 0, 0]], .05, np.zeros(3))
    assert all(len(value) == 0 for value in empty)


def test_filtered_cells_keep_corresponding_coordinates_without_averaging_sources():
    indices, means, counts = voxel_observations(
        [[.111, 0, 0], [.211, 0, 0], [.221, 0, 0]], .05, np.zeros(3))
    rows = observation_rows(indices[[1, 0]], indices)
    np.testing.assert_allclose(means[rows], [[.216, 0, 0], [.111, 0, 0]])
    np.testing.assert_array_equal(counts[rows], [2, 1])
    other_indices, other_means, _ = voxel_observations([[.249, 0, 0]], .05, np.zeros(3))
    assert means[observation_rows(other_indices, indices)][0, 0] == pytest.approx(.216)
    assert other_means[0, 0] == pytest.approx(.249)
    assert len(observation_rows(np.empty((0, 3), dtype=int), indices)) == 0
    with pytest.raises(ValueError, match="no observation"):
        observation_rows([[999, 0, 0]], indices)


def test_ranks_all_representatives_instead_of_only_refining_nearest_center():
    indices = np.array([[1, 0, 0], [1, 1, 0]])
    center_hit = nearest_center(np.zeros(3), indices, [2, 2], .05, np.zeros(3), 1.5)
    np.testing.assert_array_equal(center_hit.index, indices[0])
    points = [[.099, .049, .049], [.051, .051, .001]]
    hit = observation_hit(indices, points, [3, 7])
    np.testing.assert_array_equal(hit.index, indices[1])
    np.testing.assert_allclose(hit.endpoint, points[1])
    np.testing.assert_allclose(hit.center, [.075, .075, .025])
    assert hit.distance_m == pytest.approx(np.linalg.norm(points[1]))
    assert hit.observation_count == 7


def test_endpoint_limits_apply_even_when_cell_center_passes():
    # Cell center at x=.025 is ahead of x=.02, but observation is behind it.
    assert observation_hit(np.array([[0, 0, 0]]), [[.001, .001, .001]],
                           sensor=np.array([.02, 0, 0])) is None
    assert observation_hit(np.array([[1, 0, 0]]), [[.099, .001, .001]],
                           maximum=[.09, 2, 2]) is None
    assert observation_hit(np.array([[1, 0, 0]]), [[.099, .049, .049]],
                           max_distance=.10) is None
    assert observation_hit(np.array([[1, 0, 0]]), [[.075, .001, .001]], [0]) is None


def test_component_size_is_voxel_count_not_observation_count_and_robot_still_excluded():
    connected = [[.051 + .05 * row, .001, .001] for row in range(10)]
    isolated = [[.001, .301, .001]] * 100
    indices, points, counts = voxel_observations(connected + isolated, .05, np.zeros(3))
    result = filter_small_components_6(indices, 10)
    assert np.count_nonzero(result.keep) == 10
    retained = indices[result.keep]
    rows = observation_rows(retained, indices)
    hit = observation_hit(retained, points[rows], counts[rows])
    np.testing.assert_allclose(hit.endpoint, connected[0])
    robot_keep = outside_robot_mask(retained, .05, np.zeros(3), [hit.center], [.001])
    assert not robot_keep[0]
    kept_rows = observation_rows(retained[robot_keep], indices)
    next_hit = observation_hit(retained[robot_keep], points[kept_rows], counts[kept_rows])
    np.testing.assert_allclose(next_hit.endpoint, connected[1])


def test_static_center_endpoint_remains_unchanged():
    indices = np.array([[2, 1, 0]])
    hit = nearest_center(np.zeros(3), indices, [1], .05, np.zeros(3), 1.5)
    np.testing.assert_allclose(hit.endpoint, centers_of(indices, .05, np.zeros(3))[0])
    assert hit.observation_point is None
    assert hit.observation_count == 0
