"""Tests for zero-delay CausalLinkFusion, packed voxel indexing, and delayed range gating."""
from collections import deque
import math
from types import SimpleNamespace

import numpy as np
import pytest

from rmp_camera.proximity_fusion import (
    CausalFusionConfig,
    CausalLinkFusion,
    VisionObservation,
    vision_fraction,
)
from rmp_camera.proximity_voxel_distance_core import (
    _unique_sorted_cells,
    front_voxel_mask,
    merge_sources,
    voxel_observations,
    voxelize,
)

SEC = 1_000_000_000


def _obs(distance: float, bearing_deg: float = 0.0, source: str = "dynamic") -> VisionObservation:
    rad = math.radians(bearing_deg)
    return VisionObservation(
        source=source,
        distance=distance,
        bearing_deg=bearing_deg,
        endpoint=(distance * math.cos(rad), distance * math.sin(rad), 0.0),
    )


def test_causal_config_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        CausalFusionConfig(angle_scale_deg=0.0)
    with pytest.raises(ValueError):
        CausalFusionConfig(proximity_saturation_m=-0.1)
    with pytest.raises(ValueError):
        CausalFusionConfig(proximity_half_fov_deg=95.0)
    with pytest.raises(ValueError):
        CausalFusionConfig(static_vision_weight_scale=-0.1)
    with pytest.raises(ValueError):
        CausalFusionConfig(process_noise_var_per_s=-1.0)


def test_causal_bearing_weighting_and_static_downweight():
    cfg = CausalFusionConfig(use_kalman_smoothing=False)
    fuser = CausalLinkFusion(cfg)
    t0 = 10 * SEC

    # 15 deg bearing -> vision_fraction = 1/3 with default angle_scale_deg=15.0; delta 0.06 m <= 0.15 m gate
    res_dyn = fuser.update(t0, _obs(0.42, 15.0, "dynamic"), t0 - 20_000_000, 0.36, t0 - 5_000_000, True)
    assert res_dyn.status == "fused"
    expected_frac = vision_fraction(15.0, 15.0)
    assert res_dyn.vision_fraction == pytest.approx(expected_frac)
    assert res_dyn.raw_fused_distance_m == pytest.approx(expected_frac * 0.42 + (1.0 - expected_frac) * 0.36)
    assert res_dyn.fused_distance_m == pytest.approx(res_dyn.raw_fused_distance_m)

    # Static source downweights vision odds by 0.5
    res_stat = fuser.update(t0 + 50_000_000, _obs(0.42, 15.0, "static"), t0 + 40_000_000, 0.36, t0 + 45_000_000, True)
    assert res_stat.status == "fused"
    assert res_stat.vision_fraction < res_dyn.vision_fraction
    odds = (expected_frac / (1.0 - expected_frac)) * 0.5
    assert res_stat.vision_fraction == pytest.approx(odds / (1.0 + odds))


def test_causal_fallbacks_saturation_outside_fov_and_age_limits():
    cfg = CausalFusionConfig(
        proximity_half_fov_deg=60.0,
        proximity_saturation_m=0.95,
        max_vision_age_s=0.45,
        max_proximity_age_s=0.25,
        use_kalman_smoothing=False,
    )
    fuser = CausalLinkFusion(cfg)
    t0 = 20 * SEC

    # Outside ToF FOV -> vision_only_outside_fov even when proximity is close
    res = fuser.update(t0, _obs(0.55, 70.0), t0, 0.40, t0, True)
    assert res.status == "vision_only_outside_fov"
    assert res.fused_distance_m == pytest.approx(0.55)
    assert res.vision_fraction == 1.0

    # ToF saturated (>= 0.95 m) + valid vision -> vision_only
    res = fuser.update(t0 + 50_000_000, _obs(1.05, 10.0), t0 + 50_000_000, 0.95, t0 + 50_000_000, True)
    assert res.status == "vision_only"
    assert res.fused_distance_m == pytest.approx(1.05)

    # Vision stale (> 0.45 s) + fresh valid proximity -> proximity_only
    res = fuser.update(t0 + 600_000_000, _obs(0.50, 10.0), t0 + 50_000_000, 0.32, t0 + 590_000_000, True)
    assert res.status == "proximity_only"
    assert res.fused_distance_m == pytest.approx(0.32)
    assert res.vision_fraction == 0.0

    # Vision unavailable + ToF saturated -> no_obstacle_in_range
    res = fuser.update(t0 + 700_000_000, None, 0, 1.00, t0 + 695_000_000, True)
    assert res.status == "no_obstacle_in_range"
    assert math.isnan(res.fused_distance_m)

    # Vision fresh + proximity stale (> 0.25 s) -> vision_only
    res = fuser.update(t0 + 1_100_000_000, _obs(0.72, 5.0), t0 + 1_080_000_000, 0.32, t0 + 590_000_000, True)
    assert res.status == "vision_only"
    assert res.fused_distance_m == pytest.approx(0.72)


def test_causal_safety_override_kalman_asymmetric_reset_coast_and_rewind():
    cfg = CausalFusionConfig(mismatch_gate_m=0.15, max_coast_s=0.25, use_kalman_smoothing=True)
    fuser = CausalLinkFusion(cfg)
    t0 = 30 * SEC

    # 1. Vision sees distant torso (0.85 m) while ToF sees hand (0.30 m) -> safety override
    r1 = fuser.update(t0, _obs(0.85, 5.0), t0, 0.30, t0, True)
    assert r1.status == "proximity_safety_override"
    assert r1.raw_fused_distance_m == pytest.approx(0.30)
    assert r1.fused_distance_m == pytest.approx(0.30)
    assert r1.vision_fraction == 0.0

    # 2. Gradual outward step -> KF smooths rather than snapping immediately to raw z
    r2 = fuser.update(t0 + 50_000_000, _obs(0.40, 0.0), t0 + 50_000_000, 0.40, t0 + 50_000_000, True)
    assert r2.status == "fused"
    assert r2.raw_fused_distance_m == pytest.approx(0.40)
    assert 0.30 < r2.fused_distance_m < 0.40

    # 3. Sudden close hazard (z < x - 0.15 m) -> immediate downward snap with zero lag
    r3 = fuser.update(t0 + 100_000_000, None, 0, 0.15, t0 + 100_000_000, True)
    assert r3.status == "proximity_only"
    assert r3.fused_distance_m == pytest.approx(0.15)

    # 4. Outage > max_coast_s clears filter state, next step reinitializes cleanly
    fuser.update(t0 + 400_000_000, None, 0, 1.00, t0 + 390_000_000, True)
    assert fuser.x is None
    r4 = fuser.update(t0 + 450_000_000, None, 0, 0.70, t0 + 445_000_000, True)
    assert r4.fused_distance_m == pytest.approx(0.70)

    # 5. Clock rewind resets filter state
    r5 = fuser.update(t0 - SEC, None, 0, 0.42, t0 - SEC, True)
    assert r5.fused_distance_m == pytest.approx(0.42)


def test_packed_voxel_cells_match_numpy_unique_across_ranges_and_merge():
    rng = np.random.default_rng(20261201)
    cells = rng.integers(-40, 40, size=(300, 3), dtype=np.int64)
    # Inject intentional duplicates
    cells = np.vstack([cells, cells[:50], np.array([[0, 0, 0], [-25, 19, -7]], dtype=np.int64)])

    u_fast, inv_fast, cnt_fast = _unique_sorted_cells(cells, return_inverse=True, return_counts=True)
    u_ref, inv_ref, cnt_ref = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    assert np.array_equal(u_fast, u_ref)
    assert np.array_equal(inv_fast, inv_ref)
    assert np.array_equal(cnt_fast, cnt_ref)

    # Out-of-pack-range coordinates must fall back seamlessly to numpy unique(axis=0)
    far_cells = np.array([[2_000_000, 0, -5], [-2_000_000, 3, 1], [2_000_000, 0, -5]], dtype=np.int64)
    u_far, inv_far, cnt_far = _unique_sorted_cells(far_cells, return_inverse=True, return_counts=True)
    u_far_ref, inv_far_ref, cnt_far_ref = np.unique(far_cells, axis=0, return_inverse=True, return_counts=True)
    assert np.array_equal(u_far, u_far_ref)
    assert np.array_equal(inv_far, inv_far_ref)
    assert np.array_equal(cnt_far, cnt_far_ref)

    # Empty array edge case
    u_empty, inv_empty, cnt_empty = _unique_sorted_cells(
        np.empty((0, 3), dtype=np.int64), return_inverse=True, return_counts=True
    )
    assert u_empty.shape == (0, 3)
    assert len(inv_empty) == 0 and len(cnt_empty) == 0

    # End-to-end voxelize / voxel_observations / merge_sources equivalence
    pts_a = rng.uniform(-1.5, 1.5, size=(500, 3))
    pts_b = rng.uniform(-0.5, 2.0, size=(300, 3))
    origin = np.zeros(3)
    v_a = voxelize(pts_a, 0.05, origin)
    obs_idx, obs_mean, obs_cnt = voxel_observations(pts_a, 0.05, origin)
    assert np.array_equal(v_a, obs_idx)
    assert obs_cnt.sum() == len(pts_a)
    assert obs_mean.shape == (len(obs_idx), 3)

    v_b = voxelize(pts_b, 0.05, origin)
    merged_idx, merged_masks = merge_sources({"static": v_a, "dynamic": v_b})
    assert len(merged_idx) == len(merged_masks)
    assert set(merged_masks.tolist()).issubset({1, 2, 3})


def test_front_voxel_mask_cone_angle_filtering():
    sensor = np.array([0.0, 0.0, 0.0])
    origin = np.array([-0.05, -0.05, -0.05])
    voxel_size = 0.10
    # Voxel centers sit at indices * 0.10 (index (x, y, z) -> center (x*0.1, y*0.1, z*0.1))
    # Angles from +X forward:
    #   (10, 0, 0) -> 0 deg
    #   (10, 5, 0) -> atan2(5, 10) = 26.57 deg
    #   (6, 10, 0) -> atan2(10, 6) = 59.04 deg (inside 60 deg)
    #   (5, 10, 0) -> atan2(10, 5) = 63.43 deg (outside 60 deg, inside 90 deg)
    #   (1, 7, 0)  -> atan2(7, 1)  = 81.87 deg (edge spike case, outside 60 deg)
    #   (0, 5, 0)  -> on plane (90 deg, always excluded)
    #   (-5, 0, 0) -> behind plane (180 deg, always excluded)
    indices = np.array([
        [10, 0, 0],
        [10, 5, 0],
        [6, 10, 0],
        [5, 10, 0],
        [1, 7, 0],
        [0, 5, 0],
        [-5, 0, 0],
    ], dtype=np.int64)

    mask_90 = front_voxel_mask(sensor, np.array([1.0, 0.0, 0.0]), indices, voxel_size, origin, half_fov_deg=90.0)
    assert np.array_equal(mask_90, [True, True, True, True, True, False, False])

    mask_60 = front_voxel_mask(sensor, np.array([1.0, 0.0, 0.0]), indices, voxel_size, origin, half_fov_deg=60.0)
    assert np.array_equal(mask_60, [True, True, True, False, False, False, False])

    # Non-unit forward vector must work identically
    mask_60_scaled = front_voxel_mask(sensor, np.array([5.0, 0.0, 0.0]), indices, voxel_size, origin, half_fov_deg=60.0)
    assert np.array_equal(mask_60_scaled, mask_60)

    for bad_angle in (0.0, -15.0, 90.1, float("nan")):
        with pytest.raises(ValueError):
            front_voxel_mask(sensor, np.array([1.0, 0.0, 0.0]), indices, voxel_size, origin, half_fov_deg=bad_angle)


def test_delayed_mode_range_report_respects_custom_max_age_s():
    pytest.importorskip("rclpy")
    from builtin_interfaces.msg import Time as TimeMsg
    from sensor_msgs.msg import Range
    from std_msgs.msg import Header
    from rmp_camera.proximity_voxel_distance_node import ProximityVoxelDistanceNode

    class Harness:
        _range_report = ProximityVoxelDistanceNode._range_report
        range_topics = ["/proximity_distance3"]
        range_scale = 0.001
        max_range_age_s = 0.5
        future_stamp_tolerance_s = 0.05
        fusion_ticks = deque()

    h = Harness()
    frame_s = 100.0
    now_s = 101.2  # 1.2 s delayed (e.g., 11-tick backlog > 0.5 s)
    stamp = TimeMsg(sec=100, nanosec=10_000_000)
    entry = {
        "message": Range(header=Header(stamp=stamp, frame_id="tof"), min_range=0.0, max_range=8000.0, range=450.0),
        "received": now_s - 1.19,
    }
    # Without override (0.5 s default) -> stale_range
    r_old = h._range_report(0, 0.46, now_s, now_s, entry, frame_s, 0.03, "nearest_buffered_range_at_cloud_stamp")
    assert r_old["comparison_status"] == "stale_range"

    # With delay-compensated max_age_s -> accepted valid match
    r_fixed = h._range_report(
        0, 0.46, now_s, now_s, entry, frame_s, 0.03,
        "nearest_buffered_range_at_cloud_stamp", max_age_s=0.5 + 1.2,
    )
    assert r_fixed["comparison_status"] == "valid"

    # Beyond delay-compensated limit -> still rejected as stale_range
    too_old = {"message": entry["message"], "received": now_s - 3.0}
    r_stale = h._range_report(
        0, 0.46, now_s + 2.0, now_s, too_old, frame_s, 0.03,
        "nearest_buffered_range_at_cloud_stamp", max_age_s=0.5 + 1.2,
    )
    assert r_stale["comparison_status"] == "stale_range"
