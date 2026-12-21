"""AirSim / CarlaAir 6-DoF simulator adapter conforming to PRISM's SimEnv interface.

Frame conventions:
  - AirSim uses world NED and body FRD.
  - PRISM uses world ENU and body FLU.
  - Conversions: p_enu = [y_ned, x_ned, -z_ned]; R_enu_flu = P_ned2enu @ R_ned_frd @ diag(1, -1, -1).
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from src.sim_interface import SimEnv
from src.sim_env import GaussianRayEnv


def _quat_to_rot(w, x, y, z):
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w),       2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w),       2.0 * (y * z + x * w),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float32)


class CarlaAirEnv(SimEnv):
    """CarlaAir / AirSim multirotor adapter implementing SimEnv."""

    def __init__(
        self,
        ip: str = "127.0.0.1",
        port: int = 41451,
        camera_name: str = "0",
        depth_size: tuple = (64, 48),
        corridor_length: float = 25.0,
        goal_r: float = 1.5,
        max_depth: float = 10.0,
        device=None,
        dryrun: bool = False,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.camera_name = camera_name
        self.H, self.W = depth_size
        self.corridor_length = float(corridor_length)
        self.goal_r = float(goal_r)
        self.max_depth = float(max_depth)
        self.dryrun = bool(dryrun)
        self.scene = {}
        self.goal_pos = torch.tensor([self.corridor_length, 0.0, 1.5], dtype=torch.float32, device=self.device)
        self._col_ts0 = 0
        self._client = None
        self._airsim = None

        if self.dryrun:
            self._fallback = GaussianRayEnv(
                n_obstacles=8, corridor_length=self.corridor_length, device=self.device
            )
        else:
            import airsim
            self._airsim = airsim
            self._client = airsim.MultirotorClient(ip=ip, port=port)
            self._client.confirmConnection()
            self._client.enableApiControl(True)
            self._client.armDisarm(True)

    @staticmethod
    def _ned_to_enu_rot(q):
        r_ned = _quat_to_rot(q.w_val, q.x_val, q.y_val, q.z_val)
        p_ned2enu = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float32)
        f_frd2flu = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
        return p_ned2enu @ r_ned @ f_frd2flu

    def _read_state(self) -> dict:
        s = self._client.getMultirotorState().kinematics_estimated
        p, v, q, w = s.position, s.linear_velocity, s.orientation, s.angular_velocity
        pos = torch.tensor([[p.y_val, p.x_val, -p.z_val]], dtype=torch.float32, device=self.device)
        vel = torch.tensor([[v.y_val, v.x_val, -v.z_val]], dtype=torch.float32, device=self.device)
        rot = torch.tensor(self._ned_to_enu_rot(q), dtype=torch.float32, device=self.device).unsqueeze(0)
        omg = torch.tensor([[w.x_val, -w.y_val, -w.z_val]], dtype=torch.float32, device=self.device)
        return {"p": pos, "v": vel, "R": rot, "omega": omg}

    def reset(self, batch_size: int = 1) -> dict:
        if self.dryrun:
            st = self._fallback.reset(batch_size)
            self.goal_pos = self._fallback.goal_pos.clone()
            self.scene = self._fallback.scene
            return st
        if batch_size != 1:
            raise ValueError("Live CarlaAirEnv supports batch_size=1; use dryrun=True for batched contract tests.")
        self._client.reset()
        self._client.enableApiControl(True)
        self._client.armDisarm(True)
        self._client.takeoffAsync().join()
        self._col_ts0 = self._client.simGetCollisionInfo().time_stamp
        st = self._read_state()
        heading = st["R"][0, :, 0].clone()
        heading[2] = 0.0
        heading = heading / (heading.norm() + 1e-6)
        self.goal_pos = st["p"][0] + self.corridor_length * heading
        return st

    def observe(self, state: dict) -> tuple:
        if self.dryrun:
            return self._fallback.observe(state)
        req = self._airsim.ImageRequest(
            self.camera_name, self._airsim.ImageType.DepthPlanar, pixels_as_float=True
        )
        resp = self._client.simGetImages([req])[0]
        raw = np.array(resp.image_data_float, dtype=np.float32).reshape(resp.height, resp.width)
        invalid = (~np.isfinite(raw)) | (raw <= 0.05) | (raw > self.max_depth)
        raw[invalid] = self.max_depth

        depth_t = torch.from_numpy(raw).to(self.device).view(1, 1, resp.height, resp.width)
        if (resp.height, resp.width) != (self.H, self.W):
            depth_t = -F.adaptive_max_pool2d(-depth_t, (self.H, self.W))

        d_min = depth_t.amin(dim=(1, 2, 3))
        col = self._client.simGetCollisionInfo()
        hit = col.has_collided and (col.time_stamp > self._col_ts0)
        at_goal = (state["p"][0] - self.goal_pos).norm().item() < self.goal_r
        done = torch.tensor([bool(hit or at_goal)], dtype=torch.bool, device=self.device)
        return depth_t, d_min, done

    def altitude(self, state: dict) -> torch.Tensor:
        if self.dryrun:
            return self._fallback.altitude(state)
        return state["p"][:, 2].clamp(min=0.0)

    def step_velocity(self, v_body_flu: torch.Tensor, dt: float = 0.05) -> dict:
        """Command 6-DoF body-frame FLU velocity in AirSim / CarlaAir and return updated state."""
        if self.dryrun:
            raise RuntimeError("Use SDEPhysicsIntegrator.step() in dryrun mode.")
        vx, vy, vz = [float(x) for x in v_body_flu[0].detach().cpu().tolist()]
        # Convert FLU -> FRD for AirSim body frame
        self._client.moveByVelocityBodyFrameAsync(
            vx, -vy, -vz, duration=max(dt, 0.02),
            drivetrain=self._airsim.DrivetrainType.MaxDegreeOfFreedom,
            yaw_mode=self._airsim.YawMode(is_rate=True, yaw_or_rate=0.0),
        ).join()
        return self._read_state()
