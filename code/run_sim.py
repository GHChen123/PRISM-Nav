#!/usr/bin/env python3
"""Unified closed-loop PRISM simulator runner across analytical, CarlaAir, and Isaac Sim backends.

Examples (run from code/):
  python run_sim.py --backend analytical --episodes 5
  python run_sim.py --backend isaacsim --dryrun --episodes 3
  python run_sim.py --backend carlaair --dryrun --episodes 3
  python run_sim.py --backend isaacsim --uav-prim /World/Quadrotor --cam-prim /World/Quadrotor/d435i
  python run_sim.py --backend carlaair --airsim-ip 127.0.0.1
"""
import argparse
import os
import sys
import torch
import torch.nn.functional as F

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CODE_DIR)
sys.path.insert(0, CODE_DIR)

from src.sim_env import GaussianRayEnv
from src.sim_interface import check_sim_env
from src.sim_adapters import CarlaAirEnv, IsaacSimEnv
from src.physics import SDEPhysicsIntegrator
from src.perception import PerceptionPipeline
from src.policy import VariantPolicy


def build_env(args, device):
    if args.backend == "analytical":
        return GaussianRayEnv(n_obstacles=args.n_obs, corridor_length=args.corridor, device=device)
    if args.backend == "carlaair":
        return CarlaAirEnv(
            ip=args.airsim_ip,
            port=args.airsim_port,
            corridor_length=args.corridor,
            device=device,
            dryrun=args.dryrun,
        )
    if args.backend == "isaacsim":
        return IsaacSimEnv(
            uav_prim_path=args.uav_prim,
            camera_prim_path=args.cam_prim,
            corridor_length=args.corridor,
            device=device,
            dryrun=args.dryrun,
        )
    raise ValueError(f"Unknown backend: {args.backend}")


@torch.no_grad()
def run_episode(env, integrator, perception, policy, device, max_steps=600, live_sim=False):
    st = env.reset(1)
    h = policy.init_hidden(1, device)
    gate_prev = torch.zeros(1, device=device)
    goal = env.goal_pos.to(device).view(1, 3)

    for step in range(max_steps):
        depth, d_obs, done = env.observe(st)
        speed = st["v"].norm(dim=-1)
        obs, _, _ = perception(depth, speed)
        obs = F.interpolate(obs, size=(32, 24), mode="bilinear", align_corners=False)

        R_T = st["R"].transpose(1, 2)
        d_vec = goal - st["p"]
        e_g = (R_T @ d_vec.unsqueeze(-1)).squeeze(-1)
        e_g = e_g / e_g.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        v_goal = 5.0 * e_g

        v_body = (R_T @ st["v"].unsqueeze(-1)).squeeze(-1)
        z_err = (1.5 - env.altitude(st)).unsqueeze(-1)
        imu = torch.cat([st["omega"], v_body], dim=-1)
        st_in = torch.cat([v_body, z_err], dim=-1)

        u_body, gate_t, h = policy(obs, imu, st_in, v_goal, h, gate_prev)
        gate_prev = gate_t

        if live_sim:
            st = env.step_velocity(u_body)
        else:
            u_world = (st["R"] @ u_body.unsqueeze(-1)).squeeze(-1)
            a4 = torch.cat([u_world, torch.zeros(1, 1, device=device)], dim=-1)
            ns = integrator.step(st, a4, env.altitude(st))
            st = {k: ns[k] for k in ("p", "v", "R", "omega")}

        if bool(done.item()):
            reached = (st["p"][0] - env.goal_pos.to(device)).norm().item() < env.goal_r
            return reached, step + 1, float(d_obs.item())
    return False, max_steps, float(d_obs.item())


def main():
    ap = argparse.ArgumentParser(description="Run PRISM closed-loop evaluation across simulator backends")
    ap.add_argument("--backend", choices=["analytical", "carlaair", "isaacsim"], default="analytical")
    ap.add_argument("--ckpt", default=os.path.join(ROOT_DIR, "model", "prism.pt"))
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--n-obs", type=int, default=8)
    ap.add_argument("--corridor", type=float, default=25.0)
    ap.add_argument("--dryrun", action="store_true", help="Validate SimEnv adapter contract without live Isaac/AirSim")
    ap.add_argument("--airsim-ip", default="127.0.0.1")
    ap.add_argument("--airsim-port", type=int, default=41451)
    ap.add_argument("--uav-prim", default="/World/Quadrotor")
    ap.add_argument("--cam-prim", default="/World/Quadrotor/base_link/d435i_depth")
    args = ap.parse_args()

    dev_name = os.environ.get("PRISM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_name)

    env = build_env(args, device)
    check_sim_env(env, batch_size=1 if (args.backend != "analytical" and not args.dryrun) else 2)

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    perception = PerceptionPipeline().to(device).eval()
    perception.load_state_dict(ck["perception"])
    policy = VariantPolicy().to(device).eval()
    policy.has_mem_gate = any(k.startswith("mem_gate.") for k in ck["policy"])
    policy.load_state_dict(ck["policy"], strict=False)

    integrator = SDEPhysicsIntegrator(dt=1.0 / 80.0, n_samples=1).to(device)
    integrator.noise_schedule.base_sigma_v = 0.0
    integrator.noise_schedule.base_sigma_w = 0.0

    live_sim = (args.backend in ("carlaair", "isaacsim")) and (not args.dryrun)
    wins = 0
    for ep in range(args.episodes):
        ok, steps, d_end = run_episode(env, integrator, perception, policy, device, live_sim=live_sim)
        wins += int(ok)
        print(f"Episode {ep + 1}/{args.episodes}: {'SUCCESS' if ok else 'FAIL'} (steps={steps}, d_obs={d_end:.2f}m)")
    print(f"Summary ({args.backend}, dryrun={args.dryrun}): {wins}/{args.episodes} ({100.0 * wins / args.episodes:.1f}%)")


if __name__ == "__main__":
    main()
