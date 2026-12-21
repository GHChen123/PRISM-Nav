# PRISM

<p align="center">
  <a href="https://KustTeamWQW.github.io/PRISM-Nav/"><img src="https://img.shields.io/badge/Project-Page-1e3a5f?style=flat-square" alt="Project Page"></a>
  <a href="docs/assets/PRISM_paper.pdf"><img src="https://img.shields.io/badge/Paper-PDF-991b1b?style=flat-square" alt="Paper"></a>
  <a href="https://KustTeamWQW.github.io/PRISM-Nav/#video"><img src="https://img.shields.io/badge/Demo-Video-1f2937?style=flat-square" alt="Video"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-15803d?style=flat-square" alt="License"></a>
</p>

Inference code, six-seed pretrained checkpoints, simulator adapters (Isaac Sim / CarlaAir), and ROS 2 Humble + TensorRT 10 C++ deployment package for **PRISM: Drift-decoupled visual-inertial autonomous navigation for GNSS-denied UAVs** (preprint).

In the manuscript, PRISM is benchmarked across six consecutive training seeds (0-5) against recent end-to-end UAV controllers (`ViT-Fly`, `DiffPhys-UAV`, `LNN-Fly`), matched-pipeline backbones (`Gated-CNN-MLP`, `Gated-CNN-LSTM`), and pose-registered volumetric mapping (`Map-MPPI`), profiled on a Jetson Orin NX (0.61 ms TensorRT FP16, 80 Hz loop at 7.34 W), and validated across 20 GNSS-free wooded-park flights alongside two strictly GNSS-free full-telemetry verification flights.

## Layout

```text
PRISM-Nav/
├── demo.py                              # 5-second out-of-the-box closed-loop demo
├── model/
│   ├── prism.pt                         # Representative pretrained PRISM checkpoint (seed 0, 112,516 params)
│   └── seeds/prism_seed{0..5}.pt        # All six training-seed PRISM checkpoints (seeds 0–5)
├── docs/                                # Project page (index.html, figures, bilingual flight video)
├── code/
│   ├── run_sim.py                       # Unified runner (analytical / Isaac Sim / CarlaAir)
│   ├── src/
│   │   ├── policy.py                    # PRISM SSM policy (112,516 params)
│   │   ├── perception.py                # Far-field fill, closeness map, max-pool, Sobel front-end
│   │   ├── physics.py                   # 80 Hz semi-implicit Euler-Maruyama SDE integrator
│   │   ├── sim_interface.py             # Backend-agnostic SimEnv interface + contract checker
│   │   ├── sim_env.py                   # Analytical Gaussian-ray corridor environment
│   │   └── sim_adapters/                # 6-DoF Isaac Sim & CarlaAir/AirSim SimEnv adapters
│   └── experiments/
│       └── eval_final_tables.py         # Benchmark suite (clean, drift, blackout, dropout, ablation)
└── deployment/                          # ROS 2 Humble (ament_cmake) + TensorRT 10 C++ package
    ├── README.md
    ├── package.xml
    ├── CMakeLists.txt
    ├── config/prism_orin_nx.yaml        # 80 Hz Orin NX / D435i / MAVROS parameters
    ├── launch/prism_bringup.launch.py
    ├── src/prism_trt_node.cpp           # C++17 TensorRT 10 (enqueueV3) 80 Hz ROS 2 flight node
    └── tensorrt/                        # ONNX -> TensorRT FP16 exporter & zero-copy runner
```

## Quickstart

```bash
conda create -n prism python=3.11 -y
conda activate prism
pip install -r requirements.txt

python demo.py
```

## Simulator Backends & Benchmarks

```bash
cd code

# Unified SimEnv runner (analytical, Isaac Sim, or CarlaAir / AirSim)
python run_sim.py --backend analytical --episodes 5
python run_sim.py --backend isaacsim --dryrun --episodes 3
python run_sim.py --backend carlaair --dryrun --episodes 3

# Benchmark evaluation (paper tables were generated on CUDA; set PRISM_DEVICE=cpu to run on CPU, or swap --ckpt for ../model/seeds/prism_seed{0..5}.pt)
python experiments/eval_final_tables.py --mode table1   --ckpt ../model/prism.pt
python experiments/eval_final_tables.py --mode table3   --ckpt ../model/prism.pt
python experiments/eval_final_tables.py --mode blackout --ckpt ../model/prism.pt
python experiments/eval_final_tables.py --mode table5b  --ckpt ../model/prism.pt
python experiments/eval_final_tables.py --mode table2   --ckpt ../model/prism.pt  # inference-time ablations (optional Stage 1-3 ckpts via PRISM_BC_CKPT / PRISM_TBPTT_CKPT)
```

This public release provides inference and closed-loop evaluation code, all six PRISM seed checkpoints, simulator adapters, and the ROS 2 + TensorRT 10 onboard deployment package. Additional multi-seed logs, outdoor flight telemetry logs, and extended stress-test scripts are available from the corresponding author on reasonable request. For TensorRT export under `deployment/tensorrt/`, install `onnx`, `onnxruntime`, and NVIDIA `tensorrt` on the target Jetson/CUDA host.

## Onboard Deployment (Jetson Orin NX, ROS 2 Humble + TensorRT 10)

See [`deployment/README.md`](deployment/README.md) for Orin NX 10 W setup, TensorRT FP16 engine export, and ROS 2 `colcon build` / `ros2 launch` instructions:

```bash
python3 deployment/tensorrt/export_trt.py --ckpt model/prism.pt --onnx prism.onnx --engine prism_fp16.engine
colcon build --packages-select prism_nav --cmake-args -DCMAKE_BUILD_TYPE=Release
ros2 launch prism_nav prism_bringup.launch.py engine_path:=/path/to/prism_fp16.engine
```

## Citation

```bibtex
@article{chen2026prism,
  title  = {{PRISM}: Drift-decoupled visual-inertial autonomous navigation for {GNSS}-denied {UAVs}},
  author = {Chen, Guanhao and Wang, Qingwang and Chen, Yaxiong and Sun, Yuxi and Shen, Tao},
  year   = {2026},
  note   = {Preprint}
}
```

## License

[MIT](LICENSE)
