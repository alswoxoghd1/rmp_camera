import numpy as np

from rmp_camera.ess_depth_core import centered_crop, native_depth_mm, transformed_intrinsics


def test_native_ray_is_unchanged_by_model_crop_and_resize():
    k = np.array([[422.859558, 0., 423.614807], [0., 422.859558, 231.729446], [0., 0., 1.]])
    crop = centered_crop(848, 480)
    assert crop == (24, 0, 800, 480)
    scaled = transformed_intrinsics(k, crop)
    point = np.array([.12, -.18, 1.7])
    pixel = k @ point / point[2]
    model_pixel = ((pixel[:2] - np.array(crop[:2]) + .5) * 1.2 - .5)
    ray = np.linalg.inv(scaled) @ [*model_pixel, 1.]
    np.testing.assert_allclose(ray * point[2], point, atol=1e-12)


def test_known_plane_depth_returns_to_native_grid_without_border_hallucination():
    f, b, z = 507.43147, .049934864, 2.
    disparity = np.full((576, 960), f * b / z, dtype=np.float32)
    depth = native_depth_mm(disparity, f, b, 848, 480, centered_crop(848, 480))
    assert depth.dtype == np.uint16
    assert np.all(depth[:, 24:824] == 2000)
    assert not np.any(depth[:, :24])
    assert not np.any(depth[:, 824:])


def test_invalid_disparity_and_far_values_remain_unknown():
    disparity = np.full((3, 5), np.nan, dtype=np.float32)
    disparity[0] = [0, -1, np.inf, 1e-9, 5]
    depth = native_depth_mm(disparity, 100., .05, 5, 3, (0, 0, 5, 3), max_depth_m=10)
    assert np.count_nonzero(depth) == 1
    assert depth[0, 4] == 1000
