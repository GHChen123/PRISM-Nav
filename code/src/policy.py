"""PRISM policy network (112,516 parameters): 3-layer CNN + 8-sector max-pooling
+ 16-D diagonal selective SSM + hybrid near-field/memory gate.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

CFG = dict(tau_gate=0.2, gate_ema=0.82, rollout_steps=500)


class _MambaSSM(nn.Module):
    def __init__(self, d_model=128, d_state=16):
        super().__init__()
        self.d_state = d_state
        n = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.register_buffer("log_A_real", torch.log(n + 0.5))
        self.proj_in = nn.Linear(d_model, d_model)
        self.proj_BC = nn.Linear(d_model, 2 * d_state)
        self.proj_dt = nn.Linear(d_model, d_state)
        self.proj_u = nn.Linear(d_model, d_state)
        self.proj_y = nn.Linear(d_state, d_model)
        self.proj_out = nn.Linear(d_model, d_model)
        self.D = nn.Parameter(torch.ones(d_model))

    def forward(self, z, h):
        A = -torch.exp(self.log_A_real)
        u = self.proj_in(z)
        BC = self.proj_BC(z)
        Bk, Ck = BC[:, :self.d_state], BC[:, self.d_state:]
        dt = F.softplus(self.proj_dt(z))
        Ab = torch.exp(A.unsqueeze(0) * dt)
        hn = Ab * h + Bk * self.proj_u(z)
        ys = self.proj_y(Ck * hn)
        return self.proj_out(u + ys * self.D), hn


class _MambaSSMv2(_MambaSSM):
    def __init__(self, d_model=128, d_state=16):
        super().__init__(d_model, d_state)
        dt = torch.exp(torch.rand(d_state) * (math.log(1e-1) - math.log(1e-3)) + math.log(1e-3))
        with torch.no_grad():
            self.proj_dt.bias.copy_(dt + torch.log(-torch.expm1(-dt)))


class GatedMambaPolicy(nn.Module):
    """u_net = v_goal + g * delta_u; g = max(g_raw, gamma * g_prev, g_mem)."""

    def __init__(self, d_model=128, d_state=16, feat_dim=64, tau_gate=None):
        super().__init__()
        self.d_state = d_state
        self.tau_gate = float(CFG["tau_gate"] if tau_gate is None else tau_gate)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, feat_dim, 3, stride=1, padding=1), nn.ReLU(),
            nn.AdaptiveMaxPool2d((2, 8)),
        )
        self.cnn_proj = nn.Sequential(nn.Conv2d(feat_dim, 16, 1), nn.SiLU())
        self.vis_dim = 16 * 2 * 8
        fuse_in = self.vis_dim + 8 + 6 + 4 + 3
        self.fuse = nn.Sequential(nn.Linear(fuse_in, d_model), nn.LayerNorm(d_model), nn.SiLU())
        self.ssm = _MambaSSM(d_model, d_state)
        self.action_head = nn.Sequential(nn.Linear(d_model, 64), nn.ReLU(), nn.Linear(64, 3))

    def encode(self, obs_t):
        B, C, H, W = obs_t.shape
        u = torch.linspace(-1.0, 1.0, W, device=obs_t.device, dtype=obs_t.dtype)
        u = u.view(1, 1, 1, W).expand(B, 1, H, W)
        x = torch.cat([obs_t, u], dim=1)
        vis = self.cnn_proj(self.cnn(x)).flatten(1)
        secs = F.adaptive_max_pool2d(obs_t[:, 0:1], (1, 8)).flatten(1)
        return vis, secs

    def gate_raw(self, obs_t):
        close_max = obs_t[:, 0].flatten(1).max(dim=-1).values
        return (close_max / self.tau_gate).clamp(0.0, 1.0)

    def forward(self, obs_t, imu, st, v_goal, h, gate_prev=None):
        vis, secs = self.encode(obs_t)
        z = self.fuse(torch.cat([vis, secs, imu, st, v_goal], -1))
        y, h_next = self.ssm(z, h)
        delta_u = self.action_head(y)
        g = self.gate_raw(obs_t)
        if gate_prev is not None:
            g = torch.maximum(g, CFG["gate_ema"] * gate_prev)
        return v_goal + g.unsqueeze(-1) * delta_u, g, h_next

    def init_hidden(self, B, dev):
        return torch.zeros(B, self.d_state, device=dev)


class VariantPolicy(GatedMambaPolicy):
    supports_ablation = True

    def __init__(self, d_model=128, d_state=16, feat_dim=64, tau_gate=None):
        super().__init__(d_model, d_state, feat_dim, tau_gate=tau_gate)
        self.ssm = _MambaSSMv2(d_model, d_state)
        self.d_state = self.ssm.d_state
        self.mem_gate = nn.Linear(self.d_state, 1)
        self.has_mem_gate = True

    def forward(self, obs_t, imu, st, v_goal, h, gate_prev=None, ablation="none"):
        if ablation == "no_memory":
            h = self.init_hidden(obs_t.shape[0], obs_t.device)
        vis, secs = self.encode(obs_t)
        if ablation == "no_sectors":
            secs = torch.zeros_like(secs)
        z = self.fuse(torch.cat([vis, secs, imu, st, v_goal], -1))
        y, h_next = self.ssm(z, h)
        delta_u = self.action_head(y)

        g_raw = self.gate_raw(obs_t)
        if ablation == "gate_always1":
            g = torch.ones_like(g_raw)
        elif ablation == "no_ema":
            g = g_raw
            if self.has_mem_gate:
                g = torch.maximum(g, torch.sigmoid(self.mem_gate(h_next)).squeeze(-1))
        elif ablation == "no_mem_gate":
            g = g_raw if gate_prev is None else torch.maximum(g_raw, CFG["gate_ema"] * gate_prev)
        elif ablation == "no_ema_no_mem":
            g = g_raw
        else:
            g = g_raw if gate_prev is None else torch.maximum(g_raw, CFG["gate_ema"] * gate_prev)
            if self.has_mem_gate:
                g = torch.maximum(g, torch.sigmoid(self.mem_gate(h_next)).squeeze(-1))
        return v_goal + g.unsqueeze(-1) * delta_u, g, h_next
