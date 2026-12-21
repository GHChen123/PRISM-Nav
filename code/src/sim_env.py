"""
Synthetic simulation environment using Gaussian-ray obstacle rendering.

Replaces Isaac Sim for offline training: generates realistic depth images
by ray-casting against Gaussian-blob obstacles. Fully differentiable
w.r.t. obstacle positions (not used in policy gradient, but available).

Usage:
    env = GaussianRayEnv(n_obstacles=16, corridor_length=25.0)
    state = env.reset(batch_size=B)
    depth, d_obs, done = env.observe(state)
"""

import math
import torch
from src.sim_interface import SimEnv
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Gaussian-ray depth renderer
# ---------------------------------------------------------------------------

class GaussianRayDepthRenderer(nn.Module):
    """
    Renders a (H, W) depth image from the vehicle's viewpoint by casting
    rays into a scene of Gaussian-blob obstacles.

    Each obstacle is a soft sphere: depth = min over obstacles of
        d_center - r * exp(-|ray_dir × (obs - cam)|² / (2σ²))

    This gives smooth, differentiable depth images that look like real
    depth cameras in cluttered environments (trees, pillars, walls).
    """

    def __init__(self, H=64, W=48, fov_h=87.0, fov_v=58.0,
                 max_depth=10.0):
        super().__init__()
        self.H = H
        self.W = W
        self.max_depth = max_depth

        # Pre-compute ray directions (unit vectors) in body frame.
        # Standard FORWARD-LOOKING camera (body +x = optical axis):
        #   body_x = 1.0  (forward, depth direction)
        #   body_y = -(u - cx)/fx  (left +y when u < cx, right -y when u > cx)
        #   body_z = -(v - cy)/fy  (up +z when v < cy, down -z when v > cy)
        # This matches a real RealSense/ZED mounted forward on the drone.
        # rays_world = cam_R @ rays_body  (cam_R is body→world rotation matrix).
        fx = W / (2 * math.tan(math.radians(fov_h / 2)))
        fy = H / (2 * math.tan(math.radians(fov_v / 2)))
        cx, cy = W / 2, H / 2

        u = torch.arange(W, dtype=torch.float32)
        v = torch.arange(H, dtype=torch.float32)
        grid_v, grid_u = torch.meshgrid(v, u, indexing='ij')  # (H,W)

        rx = torch.ones_like(grid_u)              # body +x = forward (optical axis)
        ry = -(grid_u - cx) / fx                  # body +y = left; u<cx → +y
        rz = -(grid_v - cy) / fy                  # body +z = up;   v<cy → +z
        rays = torch.stack([rx, ry, rz], dim=-1)  # (H,W,3) in body frame
        rays = F.normalize(rays, dim=-1)
        self.register_buffer('rays', rays)         # (H,W,3)

    def forward(self, cam_pos: torch.Tensor, cam_R: torch.Tensor,
                obs_pos: torch.Tensor, obs_radius: torch.Tensor,
                obs_sigma: torch.Tensor) -> torch.Tensor:
        """
        cam_pos   : (B, 3)        camera position in world frame
        cam_R     : (B, 3, 3)     rotation matrix (body→world)
        obs_pos   : (B, K, 3)     obstacle centres in world frame
        obs_radius: (B, K)        obstacle radii
        obs_sigma : (B, K)        Gaussian softness (larger = softer edge)

        Returns depth : (B, 1, H, W)
        """
        B, K, _ = obs_pos.shape
        H, W    = self.H, self.W

        # Ray directions in world frame: (B, H*W, 3)
        rays_world = torch.bmm(
            cam_R,
            self.rays.view(-1, 3).T.unsqueeze(0).expand(B, -1, -1)
        ).permute(0, 2, 1)                                     # (B, H*W, 3)

        # Vector from camera to each obstacle: (B, 1, K, 3)
        to_obs = (obs_pos - cam_pos.unsqueeze(1)).unsqueeze(1) # (B,1,K,3)

        # Ray dirs: (B, H*W, 1, 3)
        d = rays_world.unsqueeze(2)

        # Closest point parameter along ray to obstacle centre:
        # t = dot(to_obs, d)
        t = (to_obs * d).sum(dim=-1)                           # (B, H*W, K)
        # NOTE: do NOT clamp t here — we use it to detect behind-camera obstacles

        # Closest point on ray: (B, H*W, K, 3)
        t_clamped = t.clamp(min=0.0)
        closest = cam_pos.unsqueeze(1).unsqueeze(2) + \
                  t_clamped.unsqueeze(-1) * d                  # (B, H*W, K, 3)

        # Perpendicular distance from ray to obstacle centre
        perp = (closest - obs_pos.unsqueeze(1)).norm(dim=-1)   # (B, H*W, K)

        # Gaussian soft intersection depth
        sigma2  = (obs_sigma.unsqueeze(1) ** 2 + 1e-6)        # (B,1,K)
        weight  = torch.exp(-perp ** 2 / (2 * sigma2))        # (B, H*W, K)

        # --- PHYSICS FIX (expert spec) ---
        # Bug 1: t<0 (obstacle behind camera) clamps to 0.1, poisoning min-depth.
        # Bug 2: background (weight≈0) gets depth=t (ray length), not max_depth.
        # Fix: smooth front-mask gates out behind-camera obstacles; interpolate
        #      between hit_depth (obstacle surface) and max_depth (clear sky).
        r = obs_radius.unsqueeze(1)                            # (B,1,K)

        # Smooth front mask: sigmoid gates obstacles behind camera (t < 0.1)
        front_mask   = torch.sigmoid(10.0 * (t - 0.1))        # (B, H*W, K) ∈ (0,1)
        valid_weight = (weight * front_mask).clamp(0.0, 1.0)  # (B, H*W, K)

        # hit_depth: depth to obstacle surface along this ray
        hit_depth = (t_clamped - r).clamp(0.1, self.max_depth) # (B, H*W, K)

        # depth_k: blend — background=max_depth, surface=hit_depth
        depth_k = self.max_depth * (1.0 - valid_weight) + hit_depth * valid_weight
        # (no extra clamp needed; both terms are already in [0.1, max_depth])

        # Take minimum depth across obstacles
        depth, _ = depth_k.min(dim=-1)                        # (B, H*W)
        depth     = depth.view(B, 1, H, W)
        return depth


# ---------------------------------------------------------------------------
# Scene generator
# ---------------------------------------------------------------------------

class SceneGenerator:
    """
    Generates randomised obstacle layouts for each episode.
    Supports: forest (random cylinders), corridor (two walls + random trunks)
    """

    def __init__(self, n_obstacles=16, corridor_length=25.0,
                 corridor_width=4.0, scene_type='forest'):
        self.n_obstacles      = n_obstacles
        self.corridor_length  = corridor_length
        self.corridor_width   = corridor_width
        self.scene_type       = scene_type

    def sample(self, batch_size: int, device: torch.device) -> dict:
        B, K = batch_size, self.n_obstacles
        L, W = self.corridor_length, self.corridor_width

        if self.scene_type == 'forest':
            # First min(2, K) obstacles are guaranteed to block the centre path.
            # Balance 50% left / 50% right so the policy cannot rely on a fixed bypass side.  Non-blocking lateral obstacles
            # (|c_y| ∈ [2, 3]) are injected to teach "side ≠ blocking".
            n_path   = min(2, K)
            n_lateral = min(2, max(0, K - n_path - 4))  # steal up to 2 from random
            n_random = K - n_path - n_lateral

            # Path obstacles (blocking): x ∈ [4, L-4]
            # 50 % left (+y ∈ [0.1, 0.6]),  50 % right (-y ∈ [-0.6, -0.1])
            path_x  = torch.rand(B, n_path, device=device) * max(L - 8.0, 1.0) + 4.0
            path_r  = torch.rand(B, n_path, device=device) * 0.2 + 0.3   # [0.3, 0.5]
            side    = (torch.rand(B, n_path, device=device) > 0.5).float()  # 1=left
            offset  = torch.rand(B, n_path, device=device) * 0.5 + 0.1    # [0.1, 0.6]
            path_y  = side * offset + (1.0 - side) * (-offset)            # ±[0.1, 0.6]

            pos_x = path_x
            pos_y = path_y
            radii = path_r

            # Lateral non-blocking obstacles: |c_y| ∈ [2.0, 3.0]
            # Teach "obstacle in view but off-lane → don't dodge"
            if n_lateral > 0:
                lat_x    = torch.rand(B, n_lateral, device=device) * (L - 4.0) + 2.0
                lat_sign = (torch.randint(0, 2, (B, n_lateral), device=device).float()
                            * 2.0 - 1.0)                                   # ±1
                lat_y    = lat_sign * (torch.rand(B, n_lateral, device=device) + 2.0)
                lat_r    = torch.rand(B, n_lateral, device=device) * 0.15 + 0.2
                pos_x    = torch.cat([pos_x, lat_x], dim=1)
                pos_y    = torch.cat([pos_y, lat_y], dim=1)
                radii    = torch.cat([radii, lat_r], dim=1)

            # Random fill obstacles
            if n_random > 0:
                rand_x = torch.rand(B, n_random, device=device) * (L - 2.0) + 2.0
                rand_y = (torch.rand(B, n_random, device=device) - 0.5) * 2.0 * W
                rand_r = torch.rand(B, n_random, device=device) * 0.25 + 0.25
                pos_x  = torch.cat([pos_x, rand_x], dim=1)   # (B, K)
                pos_y  = torch.cat([pos_y, rand_y], dim=1)   # (B, K)
                radii  = torch.cat([radii, rand_r], dim=1)   # (B, K)

            # All obstacles use z=1.5 (cylinder center height for depth rendering)
            pos_z = torch.ones(B, K, device=device) * 1.5
            sigma = radii * 0.6

        elif self.scene_type == 'corridor':
            # Two parallel walls + some interior pillars
            half = K // 2
            # Wall obstacles (thin, tall)
            wx   = torch.rand(B, half, device=device) * L + 1.0
            wy_l = -W / 2 * torch.ones(B, half, device=device)
            wy_r =  W / 2 * torch.ones(B, K - half, device=device)
            pos_x = torch.cat([wx, wx], dim=1)
            pos_y = torch.cat([wy_l, wy_r], dim=1)
            pos_z = torch.ones(B, K, device=device) * 1.5
            radii = torch.ones(B, K, device=device) * 0.3
            sigma = radii * 1.2

        else:
            raise ValueError(f"Unknown scene_type: {self.scene_type}")

        return {
            'pos':    torch.stack([pos_x, pos_y, pos_z], dim=-1),  # (B,K,3)
            'radius': radii,
            'sigma':  sigma,
        }


# ---------------------------------------------------------------------------
# Full environment
# ---------------------------------------------------------------------------

class GaussianRayEnv(SimEnv):
    """
    Self-contained synthetic UAV environment.

    Provides:
        reset()   → initial state dict
        observe() → depth image (B,1,H,W), nearest obstacle dist (B,), done (B,)
        step()    → apply action, advance physics (thin wrapper, real physics in SDEIntegrator)
    """

    def __init__(self, n_obstacles=16, corridor_length=25.0,
                 corridor_width=4.0, scene_type='forest',
                 H=64, W=48, max_depth=10.0, d_safe=1.6,
                 device=None):
        self.device   = device or torch.device('cpu')
        self.renderer = GaussianRayDepthRenderer(
            H=H, W=W, max_depth=max_depth).to(self.device)
        self.scene_gen = SceneGenerator(
            n_obstacles=n_obstacles,
            corridor_length=corridor_length,
            corridor_width=corridor_width,
            scene_type=scene_type)
        self.d_safe          = d_safe
        self.corridor_length = corridor_length
        # goal_pos and goal_r are set per-episode in reset()
        self.goal_pos = torch.tensor(
            [corridor_length - 2.0, 0.0, 1.5], dtype=torch.float32)
        self.goal_r   = 1.5
        self.B        = None

    def set_n_obstacles(self, n: int):
        """Curriculum: change obstacle count mid-training without rebuilding env."""
        self.scene_gen.n_obstacles = n

    def reset(self, batch_size: int) -> dict:
        self.B     = batch_size
        self.scene = self.scene_gen.sample(batch_size, self.device)

        # Random start: y ~ Uniform(-1, 1), z ~ Uniform(1.1, 1.9)
        start_y = (torch.rand(batch_size, device=self.device) - 0.5) * 2.0   # [-1, 1]
        start_z = torch.rand(batch_size, device=self.device) * 0.8 + 1.1     # [1.1, 1.9]

        state = {
            'p':     torch.zeros(batch_size, 3, device=self.device),
            'v':     torch.zeros(batch_size, 3, device=self.device),
            'R':     torch.eye(3, device=self.device)
                         .unsqueeze(0).expand(batch_size, -1, -1).clone(),
            'omega': torch.zeros(batch_size, 3, device=self.device),
        }
        state['p'][:, 1] = start_y
        state['p'][:, 2] = start_z

        # Random goal each episode
        gx = self.corridor_length - 2.0
        gy = (torch.rand(1, device=self.device) - 0.5) * 2.0    # Uniform(-1, 1)
        gz = torch.rand(1, device=self.device) * 0.6 + 1.2       # Uniform(1.2, 1.8)
        self.goal_pos = torch.tensor(
            [gx, gy.item(), gz.item()], dtype=torch.float32, device=self.device)
        self.goal_r = 1.5

        return state

    @torch.no_grad()
    def observe(self, state: dict) -> tuple:
        """
        Returns:
            depth   : (B, 1, H, W)  raw depth image
            d_obs   : (B,)          distance to nearest obstacle (XY cylinder distance)
            done    : (B,)          bool — reached goal or collided
        """
        cam_pos = state['p']                                   # (B,3)
        cam_R   = state['R']                                   # (B,3,3)

        depth = self.renderer(
            cam_pos, cam_R,
            self.scene['pos'],
            self.scene['radius'],
            self.scene['sigma'])

        # XY-only distance (2D cylinder): ignore z difference
        to_obs_xy = self.scene['pos'][:, :, :2] - cam_pos.unsqueeze(1)[:, :, :2]  # (B,K,2)
        dists     = to_obs_xy.norm(dim=-1) - self.scene['radius']                  # (B,K)
        d_obs, _  = dists.min(dim=-1)                                              # (B,)
        d_obs     = d_obs.clamp(min=0.0)

        # Done conditions — per-episode goal_pos
        goal_pos     = self.goal_pos.to(state['p'].device)             # (3,)
        dist_to_goal = (state['p'] - goal_pos.unsqueeze(0)).norm(dim=-1)  # (B,)
        reached      = dist_to_goal <= self.goal_r
        # Collision threshold: 0.25m (was 0.2)
        collided     = d_obs < 0.25
        done         = reached | collided

        return depth, d_obs, done

    def altitude(self, state: dict) -> torch.Tensor:
        """Returns (B,) height above ground (z coordinate)."""
        return state['p'][:, 2].clamp(min=0.1)
