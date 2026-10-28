import math

import numpy as np
import pytest

from rmp_camera.proximity_esdf_bearing_core import (
    association_status,
    compute_bearing_from_esdf_sample,
    first_valid_bearing,
    is_observed_esdf_distance,
    quaternion_to_rotation_matrix,
)


def test_obstacle_on_sensor_forward_axis_has_zero_bearing():
    result = compute_bearing_from_esdf_sample(
        [0.0, 0.0, 0.0],
        np.eye(3),
        [0.1, 0.0, 0.0],
        0.4,
        [-1.0, 0.0, 0.0],
        measured_range_m=0.52,
        sensor_fov_rad=0.2,
    )
    assert np.allclose(result.closest_point, [0.5, 0.0, 0.0])
    assert result.obstacle_distance_m == pytest.approx(0.5)
    assert result.bearing_rad == pytest.approx(0.0)
    assert result.azimuth_rad == pytest.approx(0.0)
    assert result.elevation_rad == pytest.approx(0.0)
    assert result.range_error_m == pytest.approx(0.02)
    assert result.in_sensor_fov


def test_side_obstacle_has_ninety_degree_bearing_and_azimuth():
    result = compute_bearing_from_esdf_sample(
        [0.0, 0.0, 0.0],
        np.eye(3),
        [0.0, 0.1, 0.0],
        0.4,
        [0.0, -2.0, 0.0],
        sensor_fov_rad=math.radians(20.0),
    )
    assert math.degrees(result.bearing_rad) == pytest.approx(90.0)
    assert math.degrees(result.azimuth_rad) == pytest.approx(90.0)
    assert math.degrees(result.elevation_rad) == pytest.approx(0.0)
    assert not result.in_sensor_fov


def test_sensor_rotation_is_applied_to_forward_axis_and_local_angles():
    half = math.sqrt(0.5)
    rotation = quaternion_to_rotation_matrix([0.0, 0.0, half, half])
    result = compute_bearing_from_esdf_sample(
        [1.0, 2.0, 0.0],
        rotation,
        [1.0, 2.1, 0.0],
        0.4,
        [0.0, -1.0, 0.0],
    )
    assert np.allclose(result.forward_world, [0.0, 1.0, 0.0], atol=1e-12)
    assert result.bearing_rad == pytest.approx(0.0)
    assert result.azimuth_rad == pytest.approx(0.0, abs=1e-12)


def test_negative_signed_distance_projects_to_surface():
    result = compute_bearing_from_esdf_sample(
        [0.0, 0.0, 0.0],
        np.eye(3),
        [0.2, 0.0, 0.0],
        -0.1,
        [1.0, 0.0, 0.0],
    )
    assert np.allclose(result.closest_point, [0.3, 0.0, 0.0])
    assert result.bearing_rad == pytest.approx(0.0)


def test_first_valid_bearing_skips_unobserved_and_bad_gradient():
    samples = [
        (0.0, [0.0, 0.0, 0.0], -1000.0, [1.0, 0.0, 0.0]),
        (0.03, [0.03, 0.0, 0.0], 0.2, [0.0, 0.0, 0.0]),
        (0.06, [0.06, 0.0, 0.0], 0.2, [-1.0, 0.0, 0.0]),
    ]
    result = first_valid_bearing([0.0, 0.0, 0.0], np.eye(3), samples)
    assert result is not None
    assert result.probe_offset_m == pytest.approx(0.06)
    assert np.allclose(result.closest_point, [0.26, 0.0, 0.0])


def test_first_valid_bearing_skips_inside_obstacle_samples():
    samples = [
        (0.0, [0.0, 0.0, 0.0], -0.1, [1.0, 0.0, 0.0]),
        (0.03, [0.03, 0.0, 0.0], 0.2, [-1.0, 0.0, 0.0]),
    ]
    result = first_valid_bearing([0.0, 0.0, 0.0], np.eye(3), samples)
    assert result is not None
    assert result.probe_offset_m == pytest.approx(0.03)


def test_unobserved_distance_detection():
    assert not is_observed_esdf_distance(None)
    assert not is_observed_esdf_distance(float("nan"))
    assert not is_observed_esdf_distance(-1000.0)
    assert is_observed_esdf_distance(-0.2)
    assert is_observed_esdf_distance(0.4)


def test_zero_quaternion_is_rejected():
    with pytest.raises(ValueError):
        quaternion_to_rotation_matrix([0.0, 0.0, 0.0, 0.0])


def test_range_must_agree_with_esdf_before_bearing_is_associated():
    estimate = compute_bearing_from_esdf_sample(
        [0.0, 0.0, 0.0], np.eye(3), [0.0, 0.0, 0.0],
        0.3, [-1.0, 0.0, 0.0],
    )
    bounds = dict(min_range_m=0.02, max_range_m=0.999, max_range_error_m=0.1)
    assert association_status(estimate, 0.32, **bounds) == "matched"
    assert association_status(estimate, 0.55, **bounds) == "range_mismatch"
    assert association_status(estimate, float("nan"), **bounds) == "no_range"
    assert association_status(estimate, 1.0, **bounds) == "range_out_of_bounds"
    assert association_status(None, 0.3, **bounds) == "no_esdf_bearing"


def test_matching_distance_behind_sensor_cannot_publish_an_angle():
    estimate = compute_bearing_from_esdf_sample(
        [0.0, 0.0, 0.0], np.eye(3), [0.0, 0.0, 0.0],
        0.05, [1.0, 0.0, 0.0],
    )
    assert math.degrees(estimate.bearing_rad) == pytest.approx(180.0)
    assert association_status(
        estimate, 0.05,
        min_range_m=0.02, max_range_m=0.999, max_range_error_m=0.1,
    ) == "behind_sensor"
