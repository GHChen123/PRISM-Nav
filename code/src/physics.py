"""
Semi-implicit Euler-Maruyama SDE integrator for 3-DoF translational UAV dynamics.

Models cascaded outer-inner velocity tracking with quadratic drag and
altitude-dependent ground-effect aerodynamic diffusion. Noise is
reparameterized so gradients flow cleanly through the deterministic drift.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def skew_symmetric(w: torch.Tensor) -> torch.Tensor:
    """(B,3) → (B,3,3) skew-symmetric matrix."""
    B = w.shape[0]
    z = torch.zeros(B, device=w.device, dtype=w.dtype)
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    r0 = torch.stack([z,  -wz,  wy], dim=-1)
    r1 = torch.stack([wz,   z, -wx], dim=-1)
    r2 = torch.stack([-wy, wx,   z], dim=-1)
    return torch.stack([r0, r1, r2], dim=-2)


def so3_exp(omega_dt: torch.Tensor) -> torch.Tensor:
    """Rodrigues: (B,3) ω·Δt → (B,3,3) rotation increment."""
    theta = omega_dt.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    axis  = omega_dt / theta
    K     = skew_symmetric(axis)
    I     = torch.eye(3, device=omega_dt.device, dtype=omega_dt.dtype).unsqueeze(0)
    t     = theta.unsqueeze(-1)
    return I + torch.sin(t) * K + (1 - torch.cos(t)) * (K @ K)


# ---------------------------------------------------------------------------
# Noise schedule (ground-effect aware)
# ---------------------------------------------------------------------------

class NoiseSchedule(nn.Module):
    """
    State-dependent SDE noise variances.
    Amplified near ground to model ground-effect turbulence.
    """

    def __init__(self, base_sigma_v: float = 0.15,
                 base_sigma_w: float = 0.05,
                 ge_height: float = 0.5,
                 ge_scale: float = 2.0):
        super().__init__()
        self.base_sigma_v = base_sigma_v
        self.base_sigma_w = base_sigma_w
        self.ge_height    = ge_height
        self.ge_scale     = ge_scale

    def forward(self, altitude: torch.Tensor):
        """altitude: (B,) → sigma_v (B,), sigma_w (B,)"""
        ge = 1.0 + (self.ge_scale - 1.0) * torch.exp(
            -altitude / (self.ge_height + 1e-6))
        return self.base_sigma_v * ge, self.base_sigma_w * ge


# ---------------------------------------------------------------------------
# SDE Integrator
# ---------------------------------------------------------------------------

class SDEPhysicsIntegrator(nn.Module):
    """
    Euler-Maruyama 6-DoF rigid-body SDE integrator with cascaded control.

    State  : p (B,3), v (B,3), R (B,3,3), omega (B,3)
    Action : (B,4) = [vx_des, vy_des, vz_des, yaw_rate_des]  (WORLD frame)

    A cascaded PD controller (PX4-style) converts the velocity command into
    the thrust magnitude and desired body z-axis, then an inner angular-rate
    loop tracks it. This decouples the policy from attitude dynamics:
    commanding vx directly produces forward motion regardless of yaw/tilt
    coupling, so the policy can learn reactive navigation cleanly.

    Training averages over n_samples noise draws per step for
    lower-variance policy gradients.
    """

    def __init__(self,
                 mass:        float = 0.8,
                 inertia:     list  = None,
                 drag_coeffs: list  = None,
                 dt:          float = 1.0 / 80.0,
                 n_samples:   int   = 4,
                 noise_schedule: NoiseSchedule = None,
                 Kp_v:        float = 3.0,    # velocity P gain
                 Kp_att:      float = 8.0,    # attitude P gain
                 a_max:       float = 12.0):  # accel clamp (m/s²)
        super().__init__()
        self.mass      = mass
        self.dt        = dt
        self.n_samples = n_samples
        self.Kp_v      = Kp_v
        self.Kp_att    = Kp_att
        self.a_max     = a_max

        inertia     = inertia     or [2.5e-4, 2.5e-4, 4.5e-4]
        drag_coeffs = drag_coeffs or [0.10,   0.10,   0.15]

        J_t = torch.tensor(inertia,     dtype=torch.float32)
        g_t = torch.tensor(drag_coeffs, dtype=torch.float32)
        self.register_buffer('J',     torch.diag(J_t))
        self.register_buffer('J_inv', torch.diag(1.0 / J_t))
        self.register_buffer('gamma', g_t)
        self.register_buffer('grav',  torch.tensor([0., 0., -9.81]))

        self.noise_schedule = noise_schedule or NoiseSchedule()

    # --- internal ---

    def _drag(self, v):
        """Simple isotropic drag (world frame, no rotation needed)."""
        return self.gamma.to(v.device) * v.abs() * v

    def _drift(self, state, action):
        """
        Velocity-command control: directly track desired world-frame velocity.

        action : (B,4) = [vx_des, vy_des, vz_des, ignored]

        Uses a first-order velocity model:
          dv/dt = Kp_v * (v_des - v) - drag/mass + noise
        This is equivalent to a perfect inner attitude loop (what a real
        flight controller's Position Mode provides). R and omega are kept
        for sensor realism but do not drive the translational dynamics.
        """
        v      = state['v']
        v_des  = action[:, :3]                              # (B,3) world-frame

        a_cmd  = self.Kp_v * (v_des - v)                   # (B,3)
        a_cmd  = a_cmd.clamp(-self.a_max, self.a_max)

        F_drag = self._drag(v)
        dv     = a_cmd - F_drag / self.mass                 # (B,3)

        # R and omega evolve kinematically; yaw rate from action[3] updates omega_z
        domega = torch.zeros_like(state['omega'])
        domega[:, 2] = action[:, 3].clamp(-3.0, 3.0)

        return dv, domega

    # --- public ---

    def step(self, state: dict, action: torch.Tensor,
             altitude: torch.Tensor) -> dict:
        """
        One Euler-Maruyama step, averaged over n_samples noise draws.
        Returns next state + 'dv_phys' (deterministic Δv, for PI loss).
        """
        dt = self.dt
        B  = state['v'].shape[0]
        dev = state['v'].device

        dv_drift, domega_drift = self._drift(state, action)
        sv, sw = self.noise_schedule(altitude)
        sv = sv.unsqueeze(-1); sw = sw.unsqueeze(-1)

        v_acc = torch.zeros_like(state['v'])
        w_acc = torch.zeros_like(state['omega'])
        for _ in range(self.n_samples):
            xi_v = torch.randn(B, 3, device=dev, dtype=state['v'].dtype)
            xi_w = torch.randn(B, 3, device=dev, dtype=state['omega'].dtype)
            v_acc += dv_drift    * dt + sv * math.sqrt(dt) * xi_v
            w_acc += domega_drift * dt + sw * math.sqrt(dt) * xi_w

        v_next     = (state['v']     + v_acc / self.n_samples).clamp(-30.0, 30.0)
        omega_next = (state['omega'] + w_acc / self.n_samples).clamp(-20.0, 20.0)
        p_next     = state['p']     + v_next * dt
        # Small-angle approximation: clamp omega*dt so Rodrigues is numerically safe
        omega_dt   = (omega_next * dt).clamp(-0.5, 0.5)
        R_raw  = torch.bmm(state['R'], so3_exp(omega_dt))
        # Re-orthogonalize via Gram-Schmidt
        c0 = F.normalize(R_raw[:, :, 0], dim=-1)
        c1 = R_raw[:, :, 1] - (c0 * R_raw[:, :, 1]).sum(-1, keepdim=True) * c0
        c1 = F.normalize(c1.clamp(-1e6, 1e6) + 1e-8 * torch.randn_like(c1), dim=-1)
        c2 = torch.cross(c0, c1, dim=-1)
        R_next = torch.stack([c0, c1, c2], dim=-1)

        return {'p': p_next, 'v': v_next, 'R': R_next, 'omega': omega_next,
                'dv_phys': dv_drift * dt}

    def rollout(self, state0: dict, actions: torch.Tensor,
                altitudes: torch.Tensor) -> dict:
        """
        Roll out N steps.
        actions   : (B, N, 4)
        altitudes : (B, N)
        Returns dict of stacked trajectories (B, N+1, *) and dv_phys (B, N, 3).
        """
        N     = actions.shape[1]
        state = {k: v.clone() for k, v in state0.items()}
        traj  = {k: [state[k]] for k in ('p', 'v', 'R', 'omega')}
        dvp   = []

        for k in range(N):
            ns = self.step(state, actions[:, k], altitudes[:, k])
            dvp.append(ns['dv_phys'])
            for key in ('p', 'v', 'R', 'omega'):
                traj[key].append(ns[key])
            state = {kk: ns[kk] for kk in ('p', 'v', 'R', 'omega')}

        return {
            'p':       torch.stack(traj['p'],     dim=1),
            'v':       torch.stack(traj['v'],     dim=1),
            'R':       torch.stack(traj['R'],     dim=1),
            'omega':   torch.stack(traj['omega'], dim=1),
            'dv_phys': torch.stack(dvp,           dim=1),
        }
