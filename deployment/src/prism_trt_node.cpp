#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <mavros_msgs/msg/position_target.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/range.hpp>
#include <std_msgs/msg/bool.hpp>

namespace prism_nav {

struct Vec3 {
  float x{0.0f}, y{0.0f}, z{0.0f};
};

struct Quat {
  float x{0.0f}, y{0.0f}, z{0.0f}, w{1.0f};
};

// Rotate vector v by quaternion q (body -> world ENU)
static inline Vec3 rotateByQuat(const Quat& q, const Vec3& v) {
  const float tx = 2.0f * (q.y * v.z - q.z * v.y);
  const float ty = 2.0f * (q.z * v.x - q.x * v.z);
  const float tz = 2.0f * (q.x * v.y - q.y * v.x);
  return {
      v.x + q.w * tx + (q.y * tz - q.z * ty),
      v.y + q.w * ty + (q.z * tx - q.x * tz),
      v.z + q.w * tz + (q.x * ty - q.y * tx),
  };
}

// Rotate vector v by conjugate(q) (world ENU -> body FLU)
static inline Vec3 rotateByQuatInv(const Quat& q, const Vec3& v) {
  return rotateByQuat({-q.x, -q.y, -q.z, q.w}, v);
}

class TrtLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity <= Severity::kWARNING) {
      RCLCPP_WARN(rclcpp::get_logger("prism_trt"), "%s", msg);
    }
  }
};

static inline void checkCuda(cudaError_t err, const char* ctx) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(ctx) + ": " + cudaGetErrorString(err));
  }
}

class PrismTrtNode : public rclcpp::Node {
 public:
  PrismTrtNode() : Node("prism_trt_node") {
    engine_path_ = declare_parameter<std::string>("engine_path", "prism_fp16.engine");
    control_rate_hz_ = declare_parameter<double>("control_rate_hz", 80.0);
    dt_ctrl_ = static_cast<float>(1.0 / std::max(1.0, control_rate_hz_));
    cruise_speed_ = static_cast<float>(declare_parameter<double>("cruise_speed_mps", 5.0));
    max_vel_xy_ = static_cast<float>(declare_parameter<double>("max_vel_xy_mps", 5.0));
    max_vel_z_ = static_cast<float>(declare_parameter<double>("max_vel_z_mps", 1.5));
    goal_dist_ = static_cast<float>(declare_parameter<double>("goal_distance_m", 25.0));
    target_height_ = static_cast<float>(declare_parameter<double>("target_height_m", 1.5));
    depth_timeout_s_ = declare_parameter<double>("depth_timeout_s", 0.5);
    bottom_crop_ = static_cast<float>(declare_parameter<double>("bottom_crop_ratio", 0.35));
    d_max_ = static_cast<float>(declare_parameter<double>("d_max_m", 10.0));
    c_near_ = static_cast<float>(declare_parameter<double>("closeness_near_m", 0.5));
    c_far_ = static_cast<float>(declare_parameter<double>("closeness_far_m", 4.5));
    use_local_min_ = declare_parameter<bool>("use_local_min_3x3", true);
    enable_climb_gate_ = declare_parameter<bool>("enable_climb_gate", true);

    const std::string depth_topic = declare_parameter<std::string>("depth_topic", "/camera/camera/depth/image_rect_raw");
    const std::string imu_topic = declare_parameter<std::string>("imu_topic", "/mavros/imu/data");
    const std::string vel_topic = declare_parameter<std::string>("vel_topic", "/mavros/local_position/velocity_local");
    const std::string pose_topic = declare_parameter<std::string>("pose_topic", "/mavros/local_position/pose");
    const std::string range_topic = declare_parameter<std::string>("range_topic", "/mavros/px4flow/ground_distance");
    const std::string sp_topic = declare_parameter<std::string>("setpoint_topic", "/mavros/setpoint_raw/local");
    const std::string enable_topic = declare_parameter<std::string>("enable_topic", "/prism/enable");

    initTensorRT(engine_path_);

    auto qos = rclcpp::SensorDataQoS();
    depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
        depth_topic, qos, std::bind(&PrismTrtNode::onDepth, this, std::placeholders::_1));
    imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
        imu_topic, qos, std::bind(&PrismTrtNode::onImu, this, std::placeholders::_1));
    vel_sub_ = create_subscription<geometry_msgs::msg::TwistStamped>(
        vel_topic, qos, std::bind(&PrismTrtNode::onVel, this, std::placeholders::_1));
    pose_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
        pose_topic, qos, std::bind(&PrismTrtNode::onPose, this, std::placeholders::_1));
    range_sub_ = create_subscription<sensor_msgs::msg::Range>(
        range_topic, qos, std::bind(&PrismTrtNode::onRange, this, std::placeholders::_1));
    enable_sub_ = create_subscription<std_msgs::msg::Bool>(
        enable_topic, 10, std::bind(&PrismTrtNode::onEnable, this, std::placeholders::_1));

    sp_pub_ = create_publisher<mavros_msgs::msg::PositionTarget>(sp_topic, 10);

    const auto period_us = static_cast<int64_t>(1e6 / std::max(1.0, control_rate_hz_));
    timer_ = create_wall_timer(
        std::chrono::microseconds(period_us), std::bind(&PrismTrtNode::controlStep, this));

    RCLCPP_INFO(get_logger(), "PRISM TensorRT C++ node ready (%.1f Hz, engine=%s)",
                control_rate_hz_, engine_path_.c_str());
  }

  ~PrismTrtNode() override {
    if (stream_) cudaStreamDestroy(stream_);
    if (d_obs_) cudaFree(d_obs_);
    if (d_imu_) cudaFree(d_imu_);
    if (d_st_) cudaFree(d_st_);
    if (d_vgoal_) cudaFree(d_vgoal_);
    if (d_hin_) cudaFree(d_hin_);
    if (d_gprev_) cudaFree(d_gprev_);
    if (d_unet_) cudaFree(d_unet_);
    if (d_gout_) cudaFree(d_gout_);
    if (d_hout_) cudaFree(d_hout_);
  }

 private:
  static constexpr int kGridH = 32;
  static constexpr int kGridW = 24;
  static constexpr int kObsElems = 2 * kGridH * kGridW;
  static constexpr int kHiddenDim = 16;
  static constexpr float kRangeMin = 0.08f;
  static constexpr float kRangeMax = 5.0f;

  void initTensorRT(const std::string& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open TensorRT engine: " + path);
    const std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> blob(static_cast<size_t>(size));
    if (!file.read(blob.data(), size)) throw std::runtime_error("Failed reading TensorRT engine: " + path);

    runtime_.reset(nvinfer1::createInferRuntime(trt_logger_));
    engine_.reset(runtime_->deserializeCudaEngine(blob.data(), blob.size()));
    if (!engine_) throw std::runtime_error("Failed to deserialize TensorRT engine: " + path);
    context_.reset(engine_->createExecutionContext());

    checkCuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
    checkCuda(cudaMalloc(&d_obs_, kObsElems * sizeof(float)), "malloc obs_t");
    checkCuda(cudaMalloc(&d_imu_, 6 * sizeof(float)), "malloc imu");
    checkCuda(cudaMalloc(&d_st_, 4 * sizeof(float)), "malloc st");
    checkCuda(cudaMalloc(&d_vgoal_, 3 * sizeof(float)), "malloc v_goal");
    checkCuda(cudaMalloc(&d_hin_, kHiddenDim * sizeof(float)), "malloc h_in");
    checkCuda(cudaMalloc(&d_gprev_, sizeof(float)), "malloc gate_prev");
    checkCuda(cudaMalloc(&d_unet_, 3 * sizeof(float)), "malloc u_net");
    checkCuda(cudaMalloc(&d_gout_, sizeof(float)), "malloc gate_out");
    checkCuda(cudaMalloc(&d_hout_, kHiddenDim * sizeof(float)), "malloc h_out");

    context_->setTensorAddress("obs_t", d_obs_);
    context_->setTensorAddress("imu", d_imu_);
    context_->setTensorAddress("st", d_st_);
    context_->setTensorAddress("v_goal", d_vgoal_);
    context_->setTensorAddress("h_in", d_hin_);
    context_->setTensorAddress("gate_prev", d_gprev_);
    context_->setTensorAddress("u_net", d_unet_);
    context_->setTensorAddress("gate_out", d_gout_);
    context_->setTensorAddress("h_out", d_hout_);

    resetState();
    runInference();  // single warmup step eliminates first-tick CUDA allocation spike
  }

  void resetState() {
    h_state_.fill(0.0f);
    gate_prev_ = 0.0f;
    p_hat_ = {0.0f, 0.0f, 0.0f};
    at_height_ = false;
    has_z_ref_ = false;
    has_rng_ref_ = false;
  }

  void onEnable(const std_msgs::msg::Bool::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(mtx_);
    const bool was_enabled = enabled_;
    enabled_ = msg->data;
    if (enabled_ && !was_enabled) {
      resetState();
      Vec3 fwd = rotateByQuat(quat_, {1.0f, 0.0f, 0.0f});
      fwd.z = 0.0f;
      const float nrm = std::sqrt(fwd.x * fwd.x + fwd.y * fwd.y);
      if (nrm > 1e-4f) {
        fwd.x /= nrm;
        fwd.y /= nrm;
      } else {
        fwd = {1.0f, 0.0f, 0.0f};
      }
      p_goal_ = {goal_dist_ * fwd.x, goal_dist_ * fwd.y, target_height_};
      RCLCPP_INFO(get_logger(), "PRISM ENABLED (goal=[%.1f, %.1f, %.1f])",
                  p_goal_.x, p_goal_.y, p_goal_.z);
    } else if (!enabled_ && was_enabled) {
      resetState();
      RCLCPP_INFO(get_logger(), "PRISM DISABLED");
    }
  }

  void onImu(const sensor_msgs::msg::Imu::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(mtx_);
    omega_ = {
        static_cast<float>(msg->angular_velocity.x),
        static_cast<float>(msg->angular_velocity.y),
        static_cast<float>(msg->angular_velocity.z),
    };
    const float qn = std::sqrt(
        static_cast<float>(msg->orientation.x * msg->orientation.x +
                           msg->orientation.y * msg->orientation.y +
                           msg->orientation.z * msg->orientation.z +
                           msg->orientation.w * msg->orientation.w));
    if (qn > 1e-4f) {
      quat_ = {
          static_cast<float>(msg->orientation.x) / qn,
          static_cast<float>(msg->orientation.y) / qn,
          static_cast<float>(msg->orientation.z) / qn,
          static_cast<float>(msg->orientation.w) / qn,
      };
    }
  }

  void onVel(const geometry_msgs::msg::TwistStamped::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(mtx_);
    v_world_ = {
        static_cast<float>(msg->twist.linear.x),
        static_cast<float>(msg->twist.linear.y),
        static_cast<float>(msg->twist.linear.z),
    };
  }

  void onPose(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
    std::lock_guard<std::mutex> lock(mtx_);
    z_now_ = static_cast<float>(msg->pose.position.z);
    if (enabled_ && !has_z_ref_) {
      z_ref_ = z_now_;
      has_z_ref_ = true;
    }
  }

  void onRange(const sensor_msgs::msg::Range::SharedPtr msg) {
    const float r = msg->range;
    if (r < kRangeMin || r > kRangeMax || !std::isfinite(r)) return;
    std::lock_guard<std::mutex> lock(mtx_);
    range_m_ = r;
    last_range_time_ = now();
    has_range_ = true;
    if (enabled_ && !has_rng_ref_) {
      rng_ref_ = r;
      has_rng_ref_ = true;
    }
    if (has_z_ref_) {
      h_offset_ = (r - (has_rng_ref_ ? rng_ref_ : r)) - (z_now_ - z_ref_);
    }
  }

  float currentHeightLocked() const {
    if (has_range_ && has_rng_ref_ && (now() - last_range_time_).seconds() < 0.5) {
      return range_m_ - rng_ref_;
    }
    const float ekf_rel = has_z_ref_ ? (z_now_ - z_ref_) : 0.0f;
    return ekf_rel + h_offset_;
  }

  void onDepth(const sensor_msgs::msg::Image::SharedPtr msg) {
    if (msg->encoding != "16UC1" && msg->encoding != "mono16") return;
    const int H = static_cast<int>(msg->height);
    const int W = static_cast<int>(msg->width);
    if (H <= 0 || W <= 0) return;

    const auto* raw = reinterpret_cast<const uint16_t*>(msg->data.data());
    const int crop_row = static_cast<int>(H * (1.0f - bottom_crop_));
    const float inv_span = 1.0f / std::max(1e-3f, c_far_ - c_near_);

    std::array<float, kGridH * kGridW> c_grid{};
    for (int gy = 0; gy < kGridH; ++gy) {
      const int y0 = (gy * H) / kGridH;
      const int y1 = ((gy + 1) * H + kGridH - 1) / kGridH;
      for (int gx = 0; gx < kGridW; ++gx) {
        const int x0 = (gx * W) / kGridW;
        const int x1 = ((gx + 1) * W + kGridW - 1) / kGridW;
        float max_c = 0.0f;
        for (int y = y0; y < y1; ++y) {
          if (y >= crop_row) continue;
          const uint16_t* row_ptr = raw + y * W;
          for (int x = x0; x < x1; ++x) {
            const float d = row_ptr[x] * 0.001f;
            const float d_clean = (d > 0.05f && d < d_max_) ? d : d_max_;
            const float c = std::clamp((c_far_ - d_clean) * inv_span, 0.0f, 1.0f);
            if (c > max_c) max_c = c;
          }
        }
        c_grid[gy * kGridW + gx] = max_c;
      }
    }

    std::array<float, kGridH * kGridW> c_filt = c_grid;
    if (use_local_min_) {
      for (int y = 0; y < kGridH; ++y) {
        for (int x = 0; x < kGridW; ++x) {
          if (c_grid[y * kGridW + x] > 0.0f) continue;
          float nb = 0.0f;
          for (int dy = -1; dy <= 1; ++dy) {
            const int yy = std::clamp(y + dy, 0, kGridH - 1);
            for (int dx = -1; dx <= 1; ++dx) {
              const int xx = std::clamp(x + dx, 0, kGridW - 1);
              nb = std::max(nb, c_grid[yy * kGridW + xx]);
            }
          }
          c_filt[y * kGridW + x] = nb;
        }
      }
    }

    std::array<float, kGridH * kGridW> gx_map{};
    float max_abs_gx = 1e-6f;
    for (int y = 0; y < kGridH; ++y) {
      for (int x = 0; x < kGridW; ++x) {
        auto at = [&](int r, int c) -> float {
          if (r < 0 || r >= kGridH || c < 0 || c >= kGridW) return 0.0f;
          return c_filt[r * kGridW + c];
        };
        const float g = -at(y - 1, x - 1) + at(y - 1, x + 1)
                        - 2.0f * at(y, x - 1) + 2.0f * at(y, x + 1)
                        - at(y + 1, x - 1) + at(y + 1, x + 1);
        gx_map[y * kGridW + x] = g;
        max_abs_gx = std::max(max_abs_gx, std::fabs(g));
      }
    }

    std::lock_guard<std::mutex> lock(mtx_);
    for (int i = 0; i < kGridH * kGridW; ++i) {
      obs_[i] = c_filt[i];
      obs_[kGridH * kGridW + i] = gx_map[i] / max_abs_gx;
    }
    last_depth_time_ = now();
    has_depth_ = true;
  }

  void publishSetpoint(float vx, float vy, float vz, bool body_frame) {
    mavros_msgs::msg::PositionTarget sp;
    sp.header.stamp = now();
    sp.header.frame_id = body_frame ? "base_link" : "map";
    sp.coordinate_frame = body_frame
        ? mavros_msgs::msg::PositionTarget::FRAME_BODY_NED
        : mavros_msgs::msg::PositionTarget::FRAME_LOCAL_NED;
    sp.type_mask = 3527;  // velocity-only setpoint (ignore pos, accel, yaw, yaw_rate)
    sp.velocity.x = vx;
    sp.velocity.y = vy;
    sp.velocity.z = vz;
    sp_pub_->publish(sp);
  }

  void runInference() {
    checkCuda(cudaMemcpyAsync(d_obs_, obs_.data(), kObsElems * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D obs");
    checkCuda(cudaMemcpyAsync(d_imu_, imu_.data(), 6 * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D imu");
    checkCuda(cudaMemcpyAsync(d_st_, st_.data(), 4 * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D st");
    checkCuda(cudaMemcpyAsync(d_vgoal_, v_goal_.data(), 3 * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D v_goal");
    checkCuda(cudaMemcpyAsync(d_hin_, h_state_.data(), kHiddenDim * sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D h_in");
    checkCuda(cudaMemcpyAsync(d_gprev_, &gate_prev_, sizeof(float), cudaMemcpyHostToDevice, stream_), "H2D gate_prev");

    if (!context_->enqueueV3(stream_)) {
      throw std::runtime_error("TensorRT enqueueV3 failed");
    }

    checkCuda(cudaMemcpyAsync(u_net_.data(), d_unet_, 3 * sizeof(float), cudaMemcpyDeviceToHost, stream_), "D2H u_net");
    checkCuda(cudaMemcpyAsync(&gate_prev_, d_gout_, sizeof(float), cudaMemcpyDeviceToHost, stream_), "D2H gate_out");
    checkCuda(cudaMemcpyAsync(h_state_.data(), d_hout_, kHiddenDim * sizeof(float), cudaMemcpyDeviceToHost, stream_), "D2H h_out");
    checkCuda(cudaStreamSynchronize(stream_), "stream sync");
  }

  void controlStep() {
    std::lock_guard<std::mutex> lock(mtx_);
    if (!enabled_) {
      publishSetpoint(0.0f, 0.0f, 0.0f, false);
      return;
    }
    if (!has_depth_ || (now() - last_depth_time_).seconds() > depth_timeout_s_) {
      publishSetpoint(0.0f, 0.0f, 0.0f, false);
      return;
    }

    // Open-loop velocity integration -> drift-decoupled body-frame unit-norm goal bearing
    p_hat_.x += v_world_.x * dt_ctrl_;
    p_hat_.y += v_world_.y * dt_ctrl_;
    const float h = currentHeightLocked();
    p_hat_.z = h;
    const float z_err = target_height_ - h;

    const Vec3 d_world{p_goal_.x - p_hat_.x, p_goal_.y - p_hat_.y, p_goal_.z - p_hat_.z};
    const Vec3 d_body = rotateByQuatInv(quat_, d_world);
    const float d_nrm = std::sqrt(d_body.x * d_body.x + d_body.y * d_body.y + d_body.z * d_body.z);
    if (d_nrm > 1e-4f) {
      v_goal_[0] = cruise_speed_ * (d_body.x / d_nrm);
      v_goal_[1] = cruise_speed_ * (d_body.y / d_nrm);
    } else {
      v_goal_[0] = cruise_speed_;
      v_goal_[1] = 0.0f;
    }
    v_goal_[2] = std::clamp(0.5f * z_err, -0.5f, 0.5f);

    // Populate body-frame kinematics: imu = [omega(3), v_body(3)], st = [v_body(3), z_err(1)]
    const Vec3 v_body = rotateByQuatInv(quat_, v_world_);
    imu_ = {omega_.x, omega_.y, omega_.z, v_body.x, v_body.y, v_body.z};
    st_ = {v_body.x, v_body.y, v_body.z, z_err};

    runInference();

    float vx = std::clamp(u_net_[0], -max_vel_xy_, max_vel_xy_);
    float vy = std::clamp(u_net_[1], -max_vel_xy_, max_vel_xy_);
    float vz = std::clamp(u_net_[2], -max_vel_z_, max_vel_z_);

    if (enable_climb_gate_) {
      if (!at_height_ && std::fabs(z_err) < 0.15f) {
        at_height_ = true;
      } else if (at_height_ && std::fabs(z_err) > 0.50f) {
        at_height_ = false;
      }
      if (!at_height_) {
        vx = 0.0f;
        vy = 0.0f;
      }
    }

    publishSetpoint(vx, vy, vz, true);
  }

  TrtLogger trt_logger_;
  std::unique_ptr<nvinfer1::IRuntime> runtime_;
  std::unique_ptr<nvinfer1::ICudaEngine> engine_;
  std::unique_ptr<nvinfer1::IExecutionContext> context_;
  cudaStream_t stream_{nullptr};

  void *d_obs_{nullptr}, *d_imu_{nullptr}, *d_st_{nullptr}, *d_vgoal_{nullptr};
  void *d_hin_{nullptr}, *d_gprev_{nullptr}, *d_unet_{nullptr}, *d_gout_{nullptr}, *d_hout_{nullptr};

  std::mutex mtx_;
  std::array<float, kObsElems> obs_{};
  std::array<float, 6> imu_{};
  std::array<float, 4> st_{};
  std::array<float, 3> v_goal_{5.0f, 0.0f, 0.0f};
  std::array<float, kHiddenDim> h_state_{};
  std::array<float, 3> u_net_{};
  float gate_prev_{0.0f};

  Vec3 omega_{}, v_world_{}, p_hat_{}, p_goal_{25.0f, 0.0f, 1.5f};
  Quat quat_{};
  float z_now_{0.0f}, z_ref_{0.0f}, range_m_{0.0f}, rng_ref_{0.0f}, h_offset_{0.0f};
  bool has_depth_{false}, has_z_ref_{false}, has_range_{false}, has_rng_ref_{false};
  bool enabled_{false}, at_height_{false};
  rclcpp::Time last_depth_time_{0, 0, RCL_ROS_TIME};
  rclcpp::Time last_range_time_{0, 0, RCL_ROS_TIME};

  std::string engine_path_;
  double control_rate_hz_{80.0}, depth_timeout_s_{0.5};
  float dt_ctrl_{1.0f / 80.0f};
  float cruise_speed_{5.0f}, max_vel_xy_{5.0f}, max_vel_z_{1.5f};
  float goal_dist_{25.0f}, target_height_{1.5f};
  float bottom_crop_{0.35f}, d_max_{10.0f}, c_near_{0.5f}, c_far_{4.5f};
  bool use_local_min_{true}, enable_climb_gate_{true};

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_;
  rclcpp::Subscription<geometry_msgs::msg::TwistStamped>::SharedPtr vel_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Range>::SharedPtr range_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr enable_sub_;
  rclcpp::Publisher<mavros_msgs::msg::PositionTarget>::SharedPtr sp_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace prism_nav

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    auto node = std::make_shared<prism_nav::PrismTrtNode>();
    rclcpp::spin(node);
  } catch (const std::exception& e) {
    RCLCPP_FATAL(rclcpp::get_logger("prism_trt_node"), "Fatal error: %s", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
