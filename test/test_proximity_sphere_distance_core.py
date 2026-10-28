import math

import numpy as np
import pytest

from rmp_camera.proximity_sphere_distance_core import (
    ObstacleSphere,
    nearest_sphere_surface,
    sphere_surface_in_cone,
)


SENSOR = np.zeros(3)
FORWARD = np.array([1.0, 0.0, 0.0])


def test_on_axis_surface_distance_uses_radius_instead_of_center_distance():
    sphere = ObstacleSphere(np.array([0.4, 0.0, 0.0]), 0.1, 2)
    result = sphere_surface_in_cone(SENSOR, FORWARD, sphere, math.radians(30.0))
    assert result is not None
    assert result.distance_m == pytest.approx(0.3)
    np.testing.assert_allclose(result.surface_point, [0.3, 0.0, 0.0])


def test_partly_visible_sphere_intersects_cone_edge_farther_than_center_ray():
    angle = math.radians(40.0)
    sphere = ObstacleSphere(np.array([math.cos(angle), math.sin(angle), 0.0]), 0.3, 1)
    result = sphere_surface_in_cone(SENSOR, FORWARD, sphere, math.radians(30.0))
    expected = math.cos(math.radians(10.0)) - math.sqrt(
        0.3 ** 2 - math.sin(math.radians(10.0)) ** 2
    )
    assert result is not None
    assert result.distance_m == pytest.approx(expected)
    assert result.distance_m > 1.0 - sphere.raw_radius_m
    assert math.atan2(result.surface_point[1], result.surface_point[0]) == pytest.approx(
        math.radians(30.0)
    )


def test_sphere_outside_cone_and_sphere_containing_sensor_are_not_candidates():
    outside = ObstacleSphere(np.array([0.0, 0.5, 0.0]), 0.1, 1)
    containing = ObstacleSphere(np.array([0.05, 0.0, 0.0]), 0.1, 0)
    assert sphere_surface_in_cone(SENSOR, FORWARD, outside, math.radians(30)) is None
    assert sphere_surface_in_cone(SENSOR, FORWARD, containing, math.radians(30)) is None


def test_vision_nearest_sphere_is_selected_without_using_sensor_range():
    near = ObstacleSphere(np.array([0.3, 0.0, 0.0]), 0.1, 0)
    far = ObstacleSphere(np.array([0.7, 0.0, 0.0]), 0.1, 2)
    prediction, count = nearest_sphere_surface(
        SENSOR, FORWARD, [far, near], math.radians(30)
    )
    assert count == 2
    assert prediction is not None
    assert prediction.sphere is near
    assert prediction.distance_m == pytest.approx(0.2)
