#pragma once

#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace rmp_camera {

struct DenseEsdfSample {
  bool observed = false;
  bool gradient_valid = false;
  double distance = std::numeric_limits<double>::quiet_NaN();
  std::array<double, 3> gradient{};
  std::string method = "unobserved";
};

// Interpolate only fully observed cells. A nearest observed voxel is an explicit
// fallback when interpolation is unavailable; unknown values never become free.
inline DenseEsdfSample sampleDenseEsdf(
    const std::vector<float>& data, const std::array<int, 3>& size,
    const std::array<double, 3>& origin, double voxel_size,
    const std::array<double, 3>& point, float unknown) {
  DenseEsdfSample sample;
  if (!(voxel_size > 0.0) || size[0] <= 0 || size[1] <= 0 || size[2] <= 0 ||
      data.size() != static_cast<size_t>(size[0]) * size[1] * size[2]) return sample;
  auto value = [&](int x, int y, int z) -> double {
    if (x < 0 || y < 0 || z < 0 || x >= size[0] || y >= size[1] || z >= size[2])
      return std::numeric_limits<double>::quiet_NaN();
    return data[(static_cast<size_t>(x) * size[1] + y) * size[2] + z];
  };
  auto observed = [&](double d) { return std::isfinite(d) && d > unknown + 1.0; };
  std::array<int, 3> cell{};
  std::array<double, 3> fraction{};
  for (int axis = 0; axis < 3; ++axis) {
    const double coordinate = (point[axis] - origin[axis]) / voxel_size - 0.5;
    cell[axis] = static_cast<int>(std::floor(coordinate));
    fraction[axis] = coordinate - cell[axis];
  }
  double values[2][2][2];
  bool all_observed = true;
  for (int x = 0; x < 2; ++x) for (int y = 0; y < 2; ++y) for (int z = 0; z < 2; ++z) {
    values[x][y][z] = value(cell[0] + x, cell[1] + y, cell[2] + z);
    all_observed = all_observed && observed(values[x][y][z]);
  }
  if (all_observed) {
    sample.distance = 0.0;
    for (int x = 0; x < 2; ++x) for (int y = 0; y < 2; ++y) for (int z = 0; z < 2; ++z) {
      const std::array<int, 3> corner{x, y, z};
      std::array<double, 3> weight{};
      for (int axis = 0; axis < 3; ++axis)
        weight[axis] = corner[axis] ? fraction[axis] : 1.0 - fraction[axis];
      const double d = values[x][y][z];
      sample.distance += d * weight[0] * weight[1] * weight[2];
      for (int axis = 0; axis < 3; ++axis) {
        const int b = (axis + 1) % 3, c = (axis + 2) % 3;
        sample.gradient[axis] += d * (corner[axis] ? 1.0 : -1.0) *
            weight[b] * weight[c] / voxel_size;
      }
    }
    sample.observed = true;
    sample.method = "trilinear";
    double norm_sq = 0.0;
    for (const double g : sample.gradient) norm_sq += g * g;
    sample.gradient_valid = std::isfinite(norm_sq) && norm_sq > 1e-6;
    return sample;
  }
  std::array<int, 3> index{};
  for (int axis = 0; axis < 3; ++axis)
    index[axis] = static_cast<int>(std::floor((point[axis] - origin[axis]) / voxel_size));
  const double center = value(index[0], index[1], index[2]);
  if (!observed(center)) return sample;
  sample.distance = center;
  sample.observed = true;
  sample.method = "nearest_voxel";
  bool valid_gradient = true;
  double norm_sq = 0.0;
  for (int axis = 0; axis < 3; ++axis) {
    auto minus = index, plus = index;
    --minus[axis]; ++plus[axis];
    const double a = value(minus[0], minus[1], minus[2]);
    const double b = value(plus[0], plus[1], plus[2]);
    if (observed(a) && observed(b)) sample.gradient[axis] = (b - a) / (2.0 * voxel_size);
    else if (observed(b)) sample.gradient[axis] = (b - center) / voxel_size;
    else if (observed(a)) sample.gradient[axis] = (center - a) / voxel_size;
    else valid_gradient = false;
    norm_sq += sample.gradient[axis] * sample.gradient[axis];
  }
  sample.gradient_valid = valid_gradient && std::isfinite(norm_sq) && norm_sq > 1e-6;
  return sample;
}

}  // namespace rmp_camera
