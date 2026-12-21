"""NVIDIA Isaac Sim 6-DoF quadrotor adapter conforming to PRISM's SimEnv interface.

Supports two execution modes:
  1. Direct Isaac Sim / Isaac Lab Python API (`omni.isaac.core` or `isaacsim.core.api`):
     reads rigid-body pose/velocity from the UAV prim and metric depth from an attached
     `Camera` sensor (`distance_to_image_plane`), stepping the physics scene with a
     velocity-tracking outer loop.
  2. Dry-run contract mode (`dryrun=True`): validates all SimEnv tensor shapes, dtypes,
     and SO(3) conventions locally without requiring an active Isaac Sim runtime.
"""
import numpy as np
import torch
import torch.nn.functional as F

from src.sim_interface import SimEnv
from src.sim_env import GaussianRayEnv


def _quat_wxyz_to_rot(q):
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float32)


class IsaacSimEnv(SimEnv):
    """NVIDIA Isaac Sim adapter implementing PRISM's SimEnv contract (world ENU, body FLU)."""

    def __init__(
        self,
        uav_prim_path: str = "/World/Quadrotor",
        camera_prim_path: str = "/World/Quadrotor/base_link/d435i_depth",
        depth_size: tuple = (64, 48),
        corridor_length: float = 25.0,
        goal_r: float = 1.5,
        max_depth: float = 10.0,
        collision_radius: float = 0.25,
        physics_dt: float = 1.0 / 80.0,
        device=None,
        dryrun: bool = False,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.uav_prim_path = uav_prim_path
        self.camera_prim_path = camera_prim_path
        self.H, self.W = depth_size
        self.corridor_length = float(corridor_length)
        self.goal_r = float(goal_r)
        self.max_depth = float(max_depth)
        self.collision_radius = float(collision_radius)
        self.physics_dt = float(physics_dt)
        self.dryrun = bool(dryrun)
        self.scene = {}
        self.goal_pos = torch.tensor([self.corridor_length, 0.0, 1.5], dtype=torch.float32, device=self.device)

        self._world = None
        self._uav = None
        self._camera = None

        if self.dryrun:
            self._fallback = GaussianRayEnv(
                n_obstacles=8, corridor_length=self.corridor_length, device=self.device
            )
        else:
            self._bind_isaac_stage()

    def _bind_isaac_stage(self):
        try:
            from isaacsim.core.api import World
            from isaacsim.core.prims import SingleRigidPrim
            from isaacsim.sensors.camera import Camera
        except ImportError:
            from omni.isaac.core import World
            from omni.isaac.core.prims import RigidPrim as SingleRigidPrim
            from omni.isaac.sensor import Camera

        self._world = World.instance() or World(physics_dt=self.physics_dt, rendering_dt=1.0 / 30.0)
        self._uav = SingleRigidPrim(prim_path=self.uav_prim_path)
        self._camera = Camera(prim_path=self.camera_prim_path, resolution=(self.W, self.H))
        self._camera.initialize()
        self._camera.add_distance_to_image_plane_to_frame()

    def _read_state(self) -> dict:
        pos_np, quat_wxyz = self._uav.get_world_pose()
        vel_np = self._uav.get_linear_velocity()
        omg_world = self._uav.get_angular_velocity()
        rot_np = _quat_wxyz_to_rot(quat_wxyz)
        omg_body = rot_np.T @ np.asarray(omg_world, dtype=np.float32)

        return {
            "p": torch.tensor(pos_np, dtype=torch.float32, device=self.device).view(1, 3),
            "v": torch.tensor(vel_np, dtype=torch.float32, device=self.device).view(1, 3),
            "R": torch.tensor(rot_np, dtype=torch.float32, device=self.device).view(1, 3, 3),
            "omega": torch.tensor(omg_body, dtype=torch.float32, device=self.device).view(1, 3),
        }

    def reset(self, batch_size: int = 1) -> dict:
        if self.dryrun:
            st = self._fallback.reset(batch_size)
            self.goal_pos = self._fallback.goal_pos.clone()
            self.scene = self._fallback.scene
            return st
        if batch_size != 1:
            raise ValueError("Live IsaacSimEnv supports batch_size=1; use dryrun=True for batched contract tests.")
        self._world.reset()
        self._world.step(render=True)
        st = self._read_state()
        heading = st["R"][0, :, 0].clone()
        heading[2] = 0.0
        heading = heading / (heading.norm() + 1e-6)
        self.goal_pos = st["p"][0] + self.corridor_length * heading
        return st

    def observe(self, state: dict) -> tuple:
        if self.dryrun:
            return self._fallback.observe(state)
        frame = self._camera.get_current_frame()
        raw = frame.get("distance_to_image_plane", None)
        if raw is None:
            raw = np.full((self.H, self.W), self.max_depth, dtype=np.float32)
        else:
            raw = np.asarray(raw, dtype=np.float32).copy()
            invalid = (~np.isfinite(raw)) | (raw <= 0.05) | (raw > self.max_depth)
            raw[invalid] = self.max_depth

        depth_t = torch.from_numpy(raw).to(self.device).view(1, 1, raw.shape[0], raw.shape[1])
        if (raw.shape[0], raw.shape[1]) != (self.H, self.W):
            depth_t = -F.adaptive_max_pool2d(-depth_t, (self.H, self.W))

        d_min = depth_t.amin(dim=(1, 2, 3))
        hit = bool(d_min.item() < self.collision_radius)
        at_goal = bool((state["p"][0] - self.goal_pos).norm().item() < self.goal_r)
        done = torch.tensor([hit or at_goal], dtype=torch.bool, device=self.device)
        return depth_t, d_min, done

    def altitude(self, state: dict) -> torch.Tensor:
        if self.dryrun:
            return self._fallback.altitude(state)
        return state["p"][:, 2].clamp(min=0.0)

    def step_velocity(self, v_body_flu: torch.Tensor, kv: float = 3.0) -> dict:
        """Apply body-frame FLU velocity tracking inside Isaac Sim for one physics step."""
        if self.dryrun:
            raise RuntimeError("Use SDEPhysicsIntegrator.step() in dryrun mode.")
        st = self._read_state()
        v_des_world = (st["R"][0] @ v_body_flu[0].to(self.device)).detach().cpu().numpy()
        v_cur = st["v"][0].detach().cpu().numpy()
        a_cmd = np.clip(kv * (v_des_world - v_cur), -12.0, 12.0)
        v_next = v_cur + a_cmd * self.physics_dt
        self._uav.set_linear_velocity(v_next.astype(np.float32))
        self._uav.set_angular_velocity(np.zeros(3, dtype=np.float32))
        self._world.step(render=True)
        return self._read_state()
