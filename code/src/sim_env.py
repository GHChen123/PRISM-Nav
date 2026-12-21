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
import torch.nn as nn
import torch.nn.functional as F

from src.sim_interface import SimEnv


class GaussianRayDepthRenderer(nn.Module):
    """
    Renders an (H, W) depth image by ray-casting against soft cylindrical/Gaussian
    obstacles from the vehicle camera frame.
    """

    def __init__(self, H=64, W=48, fov_h=87.0, fov_v=58.0,
                 max_depth=10.0):
        super().__init__()
        self.H = H
        self.W = W
        self.max_depth = max_depth

        # Pre-compute unit ray directions in body FLU frame (+x forward, +y left, +z up).
        # World-frame rays are obtained via cam_R @ rays_body.
        fx = W / (2 * math.tan(math.radians(fov_h / 2)))
        fy = H / (2 * math.tan(math.radians(fov_v / 2)))
        cx, cy = W / 2, H / 2

        u = torch.arange(W, dtype=torch.float32)
        v = torch.arange(H, dtype=torch.float32)
        grid_v, grid_u = torch.meshgrid(v, u, indexing='ij')

        rx = torch.ones_like(grid_u)
        ry = -(grid_u - cx) / fx
        rz = -(grid_v - cy) / fy
        rays = torch.stack([rx, ry, rz], dim=-1)
        rays = F.normalize(rays, dim=-1)
        self.register_buffer('rays', rays)

    def forward(self, cam_pos: torch.Tensor, cam_R: torch.Tensor,
                obs_pos: torch.Tensor, obs_radius: torch.Tensor,
                obs_sigma: torch.Tensor) -> torch.Tensor:
        """
        cam_pos   : (B, 3)        camera position in world frame
        cam_R     : (B, 3, 3)     body-to-world rotation matrix
        obs_pos   : (B, K, 3)     obstacle centers in world frame
        obs_radius: (B, K)        obstacle radii
        obs_sigma : (B, K)        Gaussian edge softness

        Returns depth : (B, 1, H, W)
        """
        B, K, _ = obs_pos.shape
        H, W    = self.H, self.W

        rays_world = torch.bmm(
            cam_R,
            self.rays.view(-1, 3).T.unsqueeze(0).expand(B, -1, -1)
        ).permute(0, 2, 1)

        to_obs = (obs_pos - cam_pos.unsqueeze(1)).unsqueeze(1)
        d = rays_world.unsqueeze(2)

        # Projection parameter along ray (kept unclamped to mask obstacles behind camera)
        t = (to_obs * d).sum(dim=-1)
        t_clamped = t.clamp(min=0.0)
        closest = cam_pos.unsqueeze(1).unsqueeze(2) + \
                  t_clamped.unsqueeze(-1) * d

        perp = (closest - obs_pos.unsqueeze(1)).norm(dim=-1)
        sigma2  = (obs_sigma.unsqueeze(1) ** 2 + 1e-6)
        weight  = torch.exp(-perp ** 2 / (2 * sigma2))

        # Gate behind-camera obstacles (t < 0.1) and blend obstacle surface depth with max_depth
        r = obs_radius.unsqueeze(1)
        front_mask   = torch.sigmoid(10.0 * (t - 0.1))
        valid_weight = (weight * front_mask).clamp(0.0, 1.0)
        hit_depth = (t_clamped - r).clamp(0.1, self.max_depth)
        depth_k = self.max_depth * (1.0 - valid_weight) + hit_depth * valid_weight

        depth, _ = depth_k.min(dim=-1)
        depth     = depth.view(B, 1, H, W)
        return depth


class SceneGenerator:
    """
    Generates randomized obstacle layouts for each episode.
    Supports 'forest' (vertical cylinders) and 'corridor' (parallel walls).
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
            # Place min(2, K) centerline blocking trunks, up to 2 off-lane lateral trunks,
            # and random fill trunks across the corridor width.
            n_path   = min(2, K)
            n_lateral = min(2, max(0, K - n_path - 4))
            n_random = K - n_path - n_lateral

            # Centerline blocking trunks: x in [4, L-4], |y| in [0.1, 0.6]
            path_x  = torch.rand(B, n_path, device=device) * max(L - 8.0, 1.0) + 4.0
            path_r  = torch.rand(B, n_path, device=device) * 0.2 + 0.3
            side    = (torch.rand(B, n_path, device=device) > 0.5).float()
            offset  = torch.rand(B, n_path, device=device) * 0.5 + 0.1
            path_y  = side * offset + (1.0 - side) * (-offset)

            pos_x = path_x
            pos_y = path_y
            radii = path_r

            # Off-lane lateral trunks: |y| in [2.0, 3.0]
            if n_lateral > 0:
                lat_x    = torch.rand(B, n_lateral, device=device) * (L - 4.0) + 2.0
                lat_sign = (torch.randint(0, 2, (B, n_lateral), device=device).float()
                            * 2.0 - 1.0)
                lat_y    = lat_sign * (torch.rand(B, n_lateral, device=device) + 2.0)
                lat_r    = torch.rand(B, n_lateral, device=device) * 0.15 + 0.2
                pos_x    = torch.cat([pos_x, lat_x], dim=1)
                pos_y    = torch.cat([pos_y, lat_y], dim=1)
                radii    = torch.cat([radii, lat_r], dim=1)

            # Random fill trunks
            if n_random > 0:
                rand_x = torch.rand(B, n_random, device=device) * (L - 2.0) + 2.0
                rand_y = (torch.rand(B, n_random, device=device) - 0.5) * 2.0 * W
                rand_r = torch.rand(B, n_random, device=device) * 0.25 + 0.25
                pos_x  = torch.cat([pos_x, rand_x], dim=1)
                pos_y  = torch.cat([pos_y, rand_y], dim=1)
                radii  = torch.cat([radii, rand_r], dim=1)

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


class GaussianRayEnv(SimEnv):
    """
    Analytical corridor environment implementing SimEnv.

    Provides reset(), observe(), and altitude(); vehicle dynamics are stepped
    externally via SDEPhysicsIntegrator.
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
            done    : (B,)          bool (reached goal or collided)
        """
        cam_pos = state['p']
        cam_R   = state['R']

        depth = self.renderer(
            cam_pos, cam_R,
            self.scene['pos'],
            self.scene['radius'],
            self.scene['sigma'])

        # XY-only distance (2D cylinder)
        to_obs_xy = self.scene['pos'][:, :, :2] - cam_pos.unsqueeze(1)[:, :, :2]
        dists     = to_obs_xy.norm(dim=-1) - self.scene['radius']
        d_obs, _  = dists.min(dim=-1)
        d_obs     = d_obs.clamp(min=0.0)

        goal_pos     = self.goal_pos.to(state['p'].device)
        dist_to_goal = (state['p'] - goal_pos.unsqueeze(0)).norm(dim=-1)
        reached      = dist_to_goal <= self.goal_r
        collided     = d_obs < 0.25
        done         = reached | collided

        return depth, d_obs, done

    def altitude(self, state: dict) -> torch.Tensor:
        """Returns (B,) height above ground (z coordinate)."""
        return state['p'][:, 2].clamp(min=0.1)
