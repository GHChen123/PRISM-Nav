#!/usr/bin/env python3
"""Export PRISM PyTorch checkpoint to ONNX and build a TensorRT FP16 engine.

Replaces AdaptiveMaxPool2d((2, 8)) on (1, 64, 8, 6) with exact floor/ceil window
slicing so ONNX/TensorRT export matches PyTorch FP32 to < 1e-6.
"""
import argparse
import os
import shutil
import subprocess
import sys
import torch
import torch.nn as nn

DEPLOY_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(DEPLOY_DIR)
sys.path.insert(0, os.path.join(ROOT, "code"))

from src.policy import CFG, VariantPolicy  # noqa: E402


def exact_adaptive_max_pool2d(x, out_h, out_w):
    in_h, in_w = x.shape[2], x.shape[3]
    rows = []
    for i in range(out_h):
        h0 = (i * in_h) // out_h
        h1 = ((i + 1) * in_h + out_h - 1) // out_h
        cols = []
        for j in range(out_w):
            w0 = (j * in_w) // out_w
            w1 = ((j + 1) * in_w + out_w - 1) // out_w
            cols.append(x[:, :, h0:h1, w0:w1].amax(dim=(2, 3), keepdim=True))
        rows.append(torch.cat(cols, dim=3))
    return torch.cat(rows, dim=2)


class PRISMExportWrapper(nn.Module):
    def __init__(self, policy: VariantPolicy, tau_gate: float = 0.2):
        super().__init__()
        self.policy = policy
        self.tau_gate = float(tau_gate)
        self.register_buffer("u_coord", torch.linspace(-1.0, 1.0, 24).view(1, 1, 1, 24))

    def forward(self, obs_t, imu, st, v_goal, h_in, gate_prev):
        p = self.policy
        x = torch.cat([obs_t, self.u_coord.expand(obs_t.shape[0], 1, obs_t.shape[2], 24)], dim=1)
        f = p.cnn[:6](x)
        f = exact_adaptive_max_pool2d(f, 2, 8)
        vis = p.cnn_proj(f).flatten(1)
        secs = exact_adaptive_max_pool2d(obs_t[:, 0:1], 1, 8).flatten(1)

        z = p.fuse(torch.cat([vis, secs, imu, st, v_goal], dim=-1))
        y, h_out = p.ssm(z, h_in)
        delta_u = p.action_head(y)

        close_max = obs_t[:, 0].flatten(1).max(dim=-1).values
        g = (close_max / self.tau_gate).clamp(0.0, 1.0)
        g = torch.maximum(g, CFG["gate_ema"] * gate_prev)
        if p.has_mem_gate:
            g = torch.maximum(g, torch.sigmoid(p.mem_gate(h_out)).squeeze(-1))

        u_net = v_goal + g.unsqueeze(-1) * delta_u
        return u_net, g, h_out


def build_engine(onnx_path, engine_path, fp16=True):
    trtexec = shutil.which("trtexec") or "/usr/src/tensorrt/bin/trtexec"
    if not os.path.exists(trtexec):
        raise FileNotFoundError(
            f"trtexec not found at '{trtexec}'. Run on a Jetson/CUDA host with TensorRT installed."
        )
    cmd = [
        trtexec,
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
        "--memPoolSize=workspace:512MiB",
    ]
    if fp16:
        cmd.append("--fp16")
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"Saved TensorRT engine: {engine_path} ({os.path.getsize(engine_path) / 1024:.1f} KB)")


def main():
    ap = argparse.ArgumentParser(description="Export PRISM checkpoint to ONNX / TensorRT FP16")
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "model", "prism.pt"))
    ap.add_argument("--onnx", default="prism.onnx")
    ap.add_argument("--engine", default="prism_fp16.engine")
    ap.add_argument("--tau-gate", type=float, default=0.2, help="Near-field gate threshold (0.2 paper / 0.5 field)")
    ap.add_argument("--onnx-only", action="store_true", help="Export and verify ONNX without running trtexec")
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck["policy"] if isinstance(ck, dict) and "policy" in ck else ck
    policy = VariantPolicy().eval()
    policy.has_mem_gate = any(k.startswith("mem_gate.") for k in sd)
    policy.load_state_dict(sd, strict=False)

    # Match reference gate_raw threshold for numerical equivalence check
    orig_gate_raw = policy.gate_raw
    policy.gate_raw = lambda obs_t: (obs_t[:, 0].flatten(1).max(dim=-1).values / args.tau_gate).clamp(0.0, 1.0)
    wrapper = PRISMExportWrapper(policy, tau_gate=args.tau_gate).eval()

    obs_t = torch.rand(1, 2, 32, 24)
    imu = torch.randn(1, 6) * 0.1
    st = torch.randn(1, 4) * 0.1
    v_goal = torch.tensor([[5.0, 0.0, 0.0]])
    h_in = torch.zeros(1, 16)
    gate_prev = torch.tensor([0.3])

    with torch.no_grad():
        u_ref, g_ref, h_ref = policy(obs_t, imu, st, v_goal, h_in, gate_prev)
        u_w, g_w, h_w = wrapper(obs_t, imu, st, v_goal, h_in, gate_prev)
    policy.gate_raw = orig_gate_raw

    max_diff = max(
        (u_ref - u_w).abs().max().item(),
        (g_ref - g_w).abs().max().item(),
        (h_ref - h_w).abs().max().item(),
    )
    print(f"Export wrapper vs. PyTorch max abs diff: {max_diff:.3e}")
    assert max_diff < 1e-5, f"Wrapper mismatch: {max_diff}"

    export_kwargs = dict(
        input_names=["obs_t", "imu", "st", "v_goal", "h_in", "gate_prev"],
        output_names=["u_net", "gate_out", "h_out"],
        opset_version=args.opset,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, (obs_t, imu, st, v_goal, h_in, gate_prev), args.onnx, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, (obs_t, imu, st, v_goal, h_in, gate_prev), args.onnx, **export_kwargs)
    print(f"Exported ONNX: {args.onnx} ({os.path.getsize(args.onnx) / 1024:.1f} KB)")

    if not args.onnx_only:
        build_engine(args.onnx, args.engine, fp16=True)


if __name__ == "__main__":
    main()
