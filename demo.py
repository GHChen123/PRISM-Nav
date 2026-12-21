#!/usr/bin/env python3
"""Quick 5-second PRISM closed-loop demo with the released checkpoint."""
import os
import sys
import time
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "code"))

from src.sim_env import GaussianRayEnv
from src.physics import SDEPhysicsIntegrator, NoiseSchedule
from src.perception import PerceptionPipeline
from src.policy import VariantPolicy


@torch.no_grad()
def main():
    device = torch.device(os.environ.get("PRISM_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(os.path.join(ROOT, "model", "prism.pt"), map_location=device, weights_only=False)

    perception = PerceptionPipeline().to(device).eval()
    perception.load_state_dict(ckpt["perception"])
    policy = VariantPolicy().to(device).eval()
    policy.has_mem_gate = any(k.startswith("mem_gate.") for k in ckpt["policy"])
    policy.load_state_dict(ckpt["policy"], strict=False)

    env = GaussianRayEnv(n_obstacles=8, corridor_length=25.0, device=device)
    integrator = SDEPhysicsIntegrator(mass=0.8, dt=1.0 / 80.0, n_samples=1,
                                      noise_schedule=NoiseSchedule(0.0, 0.0)).to(device)

    n_episodes = 5
    wins, step_ms_list, jerks = 0, [], []
    for ep in range(n_episodes):
        torch.manual_seed(20000 + ep)
        st = env.reset(1)
        goal = env.goal_pos.to(device).view(1, 3)
        h = policy.init_hidden(1, device)
        g_prev = torch.zeros(1, device=device)
        cmds = []

        for step in range(500):
            depth, d_obs, done = env.observe(st)
            t0 = time.perf_counter()
            obs, _, _ = perception(depth, st["v"].norm(dim=-1))
            obs = F.interpolate(obs, size=(32, 24), mode="bilinear", align_corners=False)
            v_goal = F.normalize(goal - st["p"], dim=-1) * 5.0
            imu = torch.cat([st["omega"], st["v"]], dim=-1)
            st_in = torch.cat([st["v"], goal[:, 2:3] - st["p"][:, 2:3]], dim=-1)
            u, g_prev, h = policy(obs, imu, st_in, v_goal, h, g_prev)
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_ms_list.append((time.perf_counter() - t0) * 1000.0)
            cmds.append(u[0].cpu())

            a4 = torch.cat([u, torch.zeros(1, 1, device=device)], dim=-1)
            ns = integrator.step(st, a4, env.altitude(st))
            st = {k: ns[k] for k in ("p", "v", "R", "omega")}
            if bool(done.item()):
                break

        ok = (st["p"][0, :2] - goal[0, :2]).norm().item() < env.goal_r
        wins += int(ok)
        u_seq = torch.stack(cmds)
        jerk = float(u_seq.diff(n=2, dim=0).norm(dim=-1).mean().item()) if len(u_seq) >= 3 else 0.0
        jerks.append(jerk)
        print(f"Episode {ep + 1}/{n_episodes} (8-obs): {'SUCCESS' if ok else 'FAIL'} | steps={step + 1} | jerk={jerk:.4f}")

    print(
        f"\nPRISM Demo ({device}): SR={wins}/{n_episodes} ({100.0 * wins / n_episodes:.0f}%) | "
        f"mean jerk={sum(jerks)/len(jerks):.4f} | mean step={sum(step_ms_list)/len(step_ms_list):.2f} ms"
    )


if __name__ == "__main__":
    main()
