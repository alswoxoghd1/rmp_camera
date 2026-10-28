"""Surface association across voxel boundaries and changing nearest candidates."""

import numpy as np
import pytest

from rmp_camera.proximity_voxel_distance_core import (
    HuberRegionTracker, filter_small_components_6, huber_observation, observation_rows,
    voxel_observations,
)


def cloud_inputs(points):
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    indices, _, _ = voxel_observations(points, .05, np.zeros(3))
    cells = np.floor(points/.05).astype(np.int64)
    rows = observation_rows(cells, indices)
    labels = filter_small_components_6(indices, 1).labels
    return dict(sensor=np.zeros(3), forward=[1, 0, 0], indices=indices,
                source_masks=np.full(len(indices), 2), component_labels=labels,
                points=points, point_cell_rows=rows, voxel_size=.05, origin=np.zeros(3),
                max_distance=1.5, workspace_min=[-1, -1, -1], workspace_max=[2, 2, 2],
                local_radius=.05, huber_delta=.01, min_points=5)


def two_regions(first_x=.30, second_x=.35):
    return [[first_x, 0, .001]] * 10 + [[second_x, .12, .001]] * 10


def test_closer_region_switches_immediately_even_below_the_previous_three_cm_margin():
    tracker = HuberRegionTracker()
    initial = tracker.select(1_000_000_000, **cloud_inputs(two_regions()))
    assert initial.status == "acquired"
    # New nearest patch gets a different label/order, but is less than 3 cm closer.
    current = cloud_inputs(two_regions(second_x=.255))
    raw = huber_observation(**current)
    followed = tracker.select(1_100_000_000, **current)
    assert raw.hit.endpoint[1] == pytest.approx(.12)
    assert followed.observation.hit.endpoint[1] == pytest.approx(.12)
    assert followed.status == "switched_to_closer_region"
    assert followed.pending_switch_frames == 0
    assert followed.observation.minimum_hit.distance_m == pytest.approx(raw.hit.distance_m)
    assert followed.observation.hit.distance_m < initial.observation.hit.distance_m


def test_voxel_id_can_change_while_current_surface_motion_is_measured():
    tracker = HuberRegionTracker()
    first = tracker.select(1_000_000_000, **cloud_inputs([[.249, 0, 0]] * 10))
    next_frame = tracker.select(1_100_000_000, **cloud_inputs([[.251, 0, 0]] * 10))
    assert first.observation.hit.index[0] == 4
    assert next_frame.observation.hit.index[0] == 5
    assert next_frame.status == "tracking"
    assert next_frame.observation.hit.distance_m-first.observation.hit.distance_m == pytest.approx(.002)
    # Following a patch does not freeze an old distance or publish old observations.
    np.testing.assert_allclose(next_frame.observation.hit.endpoint, [.251, 0, 0])


def test_closer_region_has_no_pending_state_even_with_legacy_confirmation_settings():
    tracker = HuberRegionTracker(switch_frames=3, switch_margin=.03)
    tracker.select(1_000_000_000, **cloud_inputs(two_regions()))
    closer = cloud_inputs(two_regions(second_x=.24))
    switched = tracker.select(1_100_000_000, **closer)
    assert switched.status == "switched_to_closer_region"
    assert switched.pending_switch_frames == 0
    assert switched.observation.hit.endpoint[1] == pytest.approx(.12)
    assert switched.observation.hit.distance_m == pytest.approx(np.linalg.norm([.24, .12, .001]))
    current_seed = tracker.last_seed.copy()
    for _ in range(5):
        reused = tracker.select(1_100_000_000, **closer)
        assert reused.status == "reused_frame" and not reused.is_new_frame
        assert reused.pending_switch_frames == 0
        assert reused.observation.hit.endpoint[1] == pytest.approx(.12)
        np.testing.assert_allclose(tracker.last_seed, current_seed)
    older = tracker.select(1_000_000_000, **cloud_inputs(two_regions()))
    assert not older.is_new_frame and older.pending_switch_frames == 0
    assert tracker.last_stamp_ns == 1_100_000_000
    np.testing.assert_allclose(tracker.last_seed, current_seed)
    second = tracker.select(1_200_000_000, **closer)
    assert second.status == "tracking"
    assert second.pending_switch_frames == 0
    assert second.observation.hit.endpoint[1] == pytest.approx(.12)


def test_disappearing_competitor_returns_to_current_supported_surface_without_delay():
    tracker = HuberRegionTracker()
    tracker.select(1_000_000_000, **cloud_inputs(two_regions()))
    closer = cloud_inputs(two_regions(second_x=.24))
    first_switch = tracker.select(1_100_000_000, **closer)
    assert first_switch.observation.hit.endpoint[1] == pytest.approx(.12)
    reverted = tracker.select(1_200_000_000, **cloud_inputs(two_regions()))
    assert reverted.status == "reacquired"
    assert reverted.observation.hit.endpoint[1] == 0
    assert reverted.pending_switch_frames == 0
    assert tracker.select(1_300_000_000, **closer).observation.hit.endpoint[1] == pytest.approx(.12)


def test_candidates_can_change_position_every_frame_without_restarting_a_wait():
    tracker = HuberRegionTracker()
    tracker.select(1_000_000_000, **cloud_inputs([[.449, 0, 0]] * 10))
    for frame, (x, y) in enumerate(((.20, .12), (.16, -.12), (.12, .12)), 1):
        inputs = cloud_inputs([[.449, 0, 0]] * 10 + [[x, y, 0]] * 10)
        current = tracker.select(1_000_000_000+frame*100_000_000, **inputs)
        assert current.pending_switch_frames == 0
        np.testing.assert_allclose(current.observation.hit.endpoint, [x, y, 0])


def test_overlapping_local_regions_do_not_block_a_closer_supported_estimate():
    tracker = HuberRegionTracker()
    tracker.select(1_000_000_000, **cloud_inputs([[.3, 0, 0]] * 10))
    inputs = cloud_inputs([[.3, 0, 0]] * 10 + [[.26, 0, 0]] * 10 + [[.23, 0, 0]] * 10)
    raw = huber_observation(**inputs)
    current = tracker.select(1_100_000_000, **inputs)
    assert current.status == "switched_to_closer_region"
    assert current.observation.hit.distance_m == pytest.approx(raw.hit.distance_m)
    assert current.pending_switch_frames == 0


def test_missing_region_reacquires_current_points_or_reports_unavailable_without_stale_hold():
    tracker = HuberRegionTracker()
    tracker.select(1_000_000_000, **cloud_inputs([[.3, 0, 0]] * 10))
    disappeared = tracker.select(1_100_000_000, **cloud_inputs([]))
    assert disappeared.status == "region_lost"
    assert disappeared.observation.hit is None
    assert tracker.center is None
    assert tracker.select(1_200_000_000, **cloud_inputs([[.5, 0, 0]] * 10)).status == "acquired"
    moved_far = tracker.select(1_300_000_000, **cloud_inputs([[.7, 0, 0]] * 10))
    assert moved_far.status == "reacquired"
    assert moved_far.observation.hit.distance_m == pytest.approx(.7)


def test_sparse_nearest_region_does_not_displace_an_existing_supported_surface():
    tracker = HuberRegionTracker()
    tracker.select(1_000_000_000, **cloud_inputs([[.3, 0, 0]] * 10))
    inputs = cloud_inputs([[.3, 0, 0]] * 10 + [[.15, .1, 0]])
    assert huber_observation(**inputs).status == "insufficient_local_points"
    result = tracker.select(1_100_000_000, **inputs)
    assert result.status == "tracking"
    assert result.observation.hit.distance_m == pytest.approx(.3)
    assert result.observation.local_point_count == 10


def test_long_gap_reacquires_and_reused_cloud_does_not_walk_its_region_center():
    tracker = HuberRegionTracker(max_gap=.5)
    # Nonuniform surface: recentering each repeated tick could walk outward.
    original = cloud_inputs([[.3+i*.004, 0, 0] for i in range(25)])
    first = tracker.select(1_000_000_000, **original)
    for _ in range(10):
        repeated = tracker.select(1_000_000_000, **original)
        assert repeated.observation.local_point_count == first.observation.local_point_count
        np.testing.assert_allclose(repeated.observation.hit.endpoint, first.observation.hit.endpoint)
        np.testing.assert_allclose(tracker.center, first.observation.region_center)
    # A fresh timestamp alone must not recenter/walk an unchanged geometry either.
    for frame in range(1, 5):
        unchanged = tracker.select(1_000_000_000+frame*100_000_000, **original)
        assert unchanged.observation.local_point_count == first.observation.local_point_count
        np.testing.assert_allclose(unchanged.observation.hit.endpoint, first.observation.hit.endpoint)
    expired = tracker.select(2_000_000_000, **cloud_inputs(two_regions(first_x=.3, second_x=.24)))
    assert expired.status == "reacquired_after_gap"
    assert expired.observation.hit.endpoint[1] == pytest.approx(.12)


def test_actual_point_and_voxel_filters_still_apply_during_association():
    tracker = HuberRegionTracker()
    tracker.select(1_000_000_000, **cloud_inputs([[.3, 0, 0]] * 10))
    blocked = cloud_inputs([[.3, 0, 0]] * 10 + [[.5, 0, 0]] * 10)
    blocked["point_cell_rows"][blocked["points"][:, 0] == .3] = -1
    result = tracker.select(1_100_000_000, **blocked)
    assert result.status == "reacquired"
    assert result.observation.hit.distance_m == pytest.approx(.5)
