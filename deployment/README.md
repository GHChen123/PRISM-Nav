# PRISM Onboard Deployment (Jetson Orin NX, ROS 2 Humble + TensorRT 10)

Standard `ament_cmake` package implementing PRISM's 80 Hz visual-inertial velocity controller on NVIDIA Jetson Orin NX (16 GB, 10 W power mode) with Intel RealSense D435i and PX4 / MAVROS.

## Package Structure

- `src/prism_trt_node.cpp`: C++17 `rclcpp` + TensorRT 10 (`enqueueV3`) 80 Hz control node with depth front-end (35% bottom crop, far-field fill, `32x24` max-pool, optional `3x3` local-min filter, Sobel), open-loop velocity-integrated goal bearing, rangefinder/EKF altitude hold, and `mavros_msgs/PositionTarget` output.
- `tensorrt/export_trt.py`: Exports `model/prism.pt` to ONNX (exact `AdaptiveMaxPool2d` decomposition, `< 1e-6` max error vs. PyTorch) and builds a native TensorRT FP16 `.engine`.
- `tensorrt/trt_runner.py`: Zero-copy TensorRT 10 Python execution wrapper.
- `config/prism_orin_nx.yaml`: Runtime parameters (control rate, crop ratio, velocity bounds, topic remappings).
- `launch/prism_bringup.launch.py`: Launches `realsense2_camera`, `mavros_node`, and `prism_trt_node`.

## 1. Set Orin NX 10 W Power Mode

```bash
sudo nvpmodel -m 1
sudo nvpmodel -q
```

## 2. Export TensorRT FP16 Engine

```bash
python3 deployment/tensorrt/export_trt.py \
  --ckpt model/prism.pt \
  --onnx prism.onnx \
  --engine prism_fp16.engine
```

## 3. Build & Launch ROS 2 Package

```bash
mkdir -p ~/prism_ws/src
ln -s "$(pwd)/deployment" ~/prism_ws/src/prism_nav
cd ~/prism_ws
source /opt/ros/humble/setup.bash
colcon build --packages-select prism_nav --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash

ros2 launch prism_nav prism_bringup.launch.py engine_path:=/path/to/prism_fp16.engine
```

Publish `true` on `/prism/enable` once pre-flight checks pass (remove propellers for benchtop HIL verification):

```bash
ros2 topic pub /prism/enable std_msgs/Bool "data: true" --once
```
