#include <nvblox_ros/nvblox_node.hpp>
#include <rclcpp_components/register_node_macro.hpp>

#include <atomic>
#include <chrono>
#include <deque>
#include <future>
#include <limits>
#include <mutex>

#include "rmp_camera/dense_esdf_sample.hpp"
#include "rmp_camera/srv/query_integrated_esdf.hpp"

namespace rmp_camera {

class IntegratedEsdfNvbloxNode : public nvblox::NvbloxNode {
 public:
  using Query = srv::QueryIntegratedEsdf;
  explicit IntegratedEsdfNvbloxNode(const rclcpp::NodeOptions& options)
      : nvblox::NvbloxNode(options) {
    service_name_ = declare_parameter<std::string>("integrated_esdf_service_name",
        "/rmp_camera/get_integrated_esdf_and_gradient");
    timeout_s_ = declare_parameter<double>("integrated_esdf_request_timeout_s", 0.5);
    tie_tolerance_m_ = declare_parameter<double>("integrated_esdf_tie_tolerance_m", 0.01);
    if (!(timeout_s_ > 0.0) || tie_tolerance_m_ < 0.0)
      throw std::invalid_argument("Invalid integrated ESDF query parameters");
    query_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
    query_service_ = create_service<Query>(service_name_,
        [this](const Query::Request::SharedPtr request, Query::Response::SharedPtr response) {
          auto job = std::make_shared<Job>();
          job->request = request;
          auto result = job->completion.get_future();
          {
            std::lock_guard<std::mutex> lock(queue_mutex_);
            if (queue_.size() >= 4) {
              response->status = "query_queue_full";
              return;
            }
            queue_.push_back(job);
          }
          if (result.wait_for(std::chrono::duration<double>(timeout_s_)) != std::future_status::ready) {
            job->cancelled = true;
            response->status = "query_processing_timeout";
            return;
          }
          *response = result.get();
        }, rmw_qos_profile_services_default, query_group_);
    RCLCPP_INFO(get_logger(), "Read-only static + dynamic 3D ESDF service: %s", service_name_.c_str());
  }

 protected:
  void processEsdf() override {
    nvblox::NvbloxNode::processEsdf();
    snapshot_depth_stamp_ = newest_integrated_depth_time_;
    snapshot_update_stamp_ = get_clock()->now();
  }

  void processServiceRequestTaskQueue() override {
    // Both base services and this query execute in the existing mapping tick.
    // No concurrent access to map updates or the CUDA conversion buffers.
    nvblox::NvbloxNode::processServiceRequestTaskQueue();
    std::shared_ptr<Job> job;
    {
      std::lock_guard<std::mutex> lock(queue_mutex_);
      if (queue_.empty()) return;
      job = queue_.front();
      queue_.pop_front();
    }
    if (job->cancelled) return;
    Query::Response response;
    try {
      response = readSnapshot(*job->request);
    } catch (const std::exception& error) {
      response.status = std::string("query_error: ") + error.what();
      RCLCPP_ERROR(get_logger(), "%s", response.status.c_str());
    }
    job->completion.set_value(std::move(response));
  }

 private:
  struct Job {
    Query::Request::SharedPtr request;
    std::promise<Query::Response> completion;
    std::atomic<bool> cancelled{false};
  };

  DenseEsdfSample readLayer(const nvblox::EsdfLayer& layer,
      const std::array<double, 3>& point, float unknown) {
    const double h = layer.voxel_size();
    auto request = std::make_shared<nvblox_msgs::srv::EsdfAndGradients::Request>();
    request->use_aabb = true;
    request->frame_id = params_.global_frame.get();
    request->aabb_min_m.x = point[0] - 2.5 * h;
    request->aabb_min_m.y = point[1] - 2.5 * h;
    request->aabb_min_m.z = point[2] - 2.5 * h;
    request->aabb_size_m.x = request->aabb_size_m.y = request->aabb_size_m.z = 5.0 * h;
    auto response = std::make_shared<nvblox_msgs::srv::EsdfAndGradients::Response>();
    query_converter_.getEsdfAndGradientResponse(layer, unknown, request, response, *cuda_stream_);
    const auto& dims = response->esdf_and_gradients.layout.dim;
    if (!response->success || dims.size() != 3) return {};
    return sampleDenseEsdf(response->esdf_and_gradients.data,
        {static_cast<int>(dims[0].size), static_cast<int>(dims[1].size), static_cast<int>(dims[2].size)},
        {response->origin_m.x, response->origin_m.y, response->origin_m.z},
        response->voxel_size_m, point, unknown);
  }

  static geometry_msgs::msg::Vector3 vectorMessage(const std::array<double, 3>& vector) {
    geometry_msgs::msg::Vector3 message;
    message.x = vector[0]; message.y = vector[1]; message.z = vector[2];
    return message;
  }

  Query::Response readSnapshot(const Query::Request& request) {
    Query::Response response;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    response.static_distance_m = response.dynamic_distance_m = response.integrated_distance_m = nan;
    response.selected_source = "none";
    response.map_header.frame_id = params_.global_frame.get();
    response.map_header.stamp = snapshot_depth_stamp_;
    response.esdf_update_stamp = snapshot_update_stamp_;
    if (params_.esdf_mode != nvblox::EsdfMode::k3D) {
      response.status = "requires_3d_esdf";
      return response;
    }
    if (!nvblox::isUsingHumanOrDynamicMapper(params_.mapping_type)) {
      response.status = "requires_dynamic_or_human_mapper";
      return response;
    }
    if (request.header.frame_id != params_.global_frame.get()) {
      response.status = "wrong_query_frame";
      return response;
    }
    const std::array<double, 3> point{request.position.x, request.position.y, request.position.z};
    if (!std::isfinite(point[0]) || !std::isfinite(point[1]) || !std::isfinite(point[2]) ||
        !std::isfinite(request.max_distance_m) || request.max_distance_m <= 0.0) {
      response.status = "invalid_query";
      return response;
    }
    if (snapshot_update_stamp_.nanoseconds() <= 0 || snapshot_depth_stamp_.nanoseconds() <= 0) {
      response.status = "no_integrated_depth_snapshot";
      return response;
    }
    const float unknown = params_.esdf_and_gradients_unobserved_value;
    const auto background = readLayer(static_mapper_->esdf_layer(), point, unknown);
    const auto foreground = readLayer(dynamic_mapper_->esdf_layer(), point, unknown);
    response.voxel_size_m = static_mapper_->esdf_layer().voxel_size();
    response.static_max_distance_m = get_parameter("static_mapper.esdf_integrator_max_distance_m").as_double();
    response.dynamic_max_distance_m = get_parameter("dynamic_mapper.esdf_integrator_max_distance_m").as_double();
    response.static_observed = background.observed;
    response.dynamic_observed = foreground.observed;
    response.static_distance_m = background.distance;
    response.dynamic_distance_m = foreground.distance;
    response.static_sample_method = background.method;
    response.dynamic_sample_method = foreground.method;
    response.static_gradient = vectorMessage(background.gradient);
    response.dynamic_gradient = vectorMessage(foreground.gradient);
    response.static_gradient_valid = background.gradient_valid;
    response.dynamic_gradient_valid = foreground.gradient_valid;
    response.success = true;
    response.partial = background.observed != foreground.observed;
    if (!background.observed && !foreground.observed) {
      response.status = "unobserved_in_both_layers";
      return response;
    }
    const bool use_static = background.observed &&
        (!foreground.observed || background.distance <= foreground.distance);
    const auto& selected = use_static ? background : foreground;
    const double cap = use_static ? response.static_max_distance_m : response.dynamic_max_distance_m;
    response.integrated_observed = true;
    response.integrated_distance_m = selected.distance;
    response.selected_source = use_static ? "static_esdf" : "dynamic_esdf";
    response.source_tie = background.observed && foreground.observed &&
        std::abs(background.distance - foreground.distance) <= tie_tolerance_m_;
    response.distance_clipped = selected.distance >= cap - 1e-4;
    response.integrated_gradient = vectorMessage(selected.gradient);
    response.integrated_gradient_valid = selected.gradient_valid && !response.source_tie;
    response.status = selected.distance < 0.0 ? "sensor_inside_occupied" :
        response.distance_clipped ? "esdf_distance_clipped" :
        selected.distance > request.max_distance_m ? "beyond_comparison_distance" :
        response.partial ? "partial_observation" : "observed";
    // A gradient projection is a local, voxel-approximate candidate, not a
    // recovered physical nearest-point identity. Ties have no stable direction.
    if (response.integrated_gradient_valid && selected.distance >= 0.0 && !response.distance_clipped) {
      double norm = 0.0;
      for (const double g : selected.gradient) norm += g * g;
      norm = std::sqrt(norm);
      response.closest_surface.x = point[0] - selected.distance * selected.gradient[0] / norm;
      response.closest_surface.y = point[1] - selected.distance * selected.gradient[1] / norm;
      response.closest_surface.z = point[2] - selected.distance * selected.gradient[2] / norm;
      response.closest_surface_valid = true;
    }
    return response;
  }

  std::string service_name_;
  double timeout_s_, tie_tolerance_m_;
  rclcpp::Time snapshot_depth_stamp_{0, 0, RCL_ROS_TIME};
  rclcpp::Time snapshot_update_stamp_{0, 0, RCL_ROS_TIME};
  nvblox::conversions::EsdfAndGradientsConverter query_converter_;
  std::mutex queue_mutex_;
  std::deque<std::shared_ptr<Job>> queue_;
  rclcpp::CallbackGroup::SharedPtr query_group_;
  rclcpp::Service<Query>::SharedPtr query_service_;
};

}  // namespace rmp_camera

RCLCPP_COMPONENTS_REGISTER_NODE(rmp_camera::IntegratedEsdfNvbloxNode)
