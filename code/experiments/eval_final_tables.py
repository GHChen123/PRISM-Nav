"""
eval_final_tables.py

Closed-loop simulation evaluation suite for PRISM checkpoints across clean
corridors, planar odometry drift, pixel dropout encoding, visual interruptions,
zero-shot scene injections, and inference-time ablations.

Same scene (forest), same 500-step horizon, same 5.0 m/s guidance speed,
same 0.25 m collision threshold, same xy-plane success test, same 32x24
interpolation of obs_t as in training.

Run from code/:
    python experiments/eval_final_tables.py --mode val     # held-out validation split
    python experiments/eval_final_tables.py --mode table1  # test seeds 20000-20039
    python experiments/eval_final_tables.py --mode table5b # 5-obs, far vs near encoding
"""
import sys, os, time, argparse
CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)

import numpy as np
import torch
import torch.nn.functional as F

from src.sim_env import GaussianRayEnv
from src.physics import SDEPhysicsIntegrator, NoiseSchedule
from src.perception import PerceptionPipeline
from src.policy import CFG, GatedMambaPolicy, VariantPolicy

device = torch.device(os.environ.get('PRISM_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
integrator = SDEPhysicsIntegrator(mass=0.8, dt=1. / 80, n_samples=1,
                                  noise_schedule=NoiseSchedule(0., 0.)).to(device)


def make_st(state, p_goal):
    z_err = p_goal[:, 2:3] - state['p'][:, 2:3]
    return torch.cat([state['v'], z_err], -1)


def make_imu(state):
    return torch.cat([state['omega'], state['v']], -1)


def load_policy(path):
    ck = torch.load(path, map_location=device, weights_only=False)
    keys = ck['policy'].keys()
    if any(k.startswith('mem_gate') for k in keys):
        p = VariantPolicy().to(device)
        p.has_mem_gate = True
    else:
        p = GatedMambaPolicy().to(device)
    p.load_state_dict(ck['policy']); p.eval()
    pc = PerceptionPipeline().to(device)
    pc.load_state_dict(ck['perception']); pc.eval()
    return p, pc, ck


DRIFT_REF_STEPS = 300  # steps at which the RMS planar drift equals sigma


def policy_step(policy, obs_t, imu, st, v_goal, h, gate_prev, ablation):
    """GatedMambaPolicy.forward, with optional inference-time ablations."""
    if getattr(policy, 'supports_ablation', False):
        return policy(obs_t, imu, st, v_goal, h, gate_prev, ablation=ablation)
    if ablation == 'none':
        return policy(obs_t, imu, st, v_goal, h, gate_prev)
    if ablation == 'no_memory':           # hidden state reset every step
        h = policy.init_hidden(1, device)
    vis, secs = policy.encode(obs_t)
    if ablation == 'no_sectors':
        secs = torch.zeros_like(secs)
    z = policy.fuse(torch.cat([vis, secs, imu, st, v_goal], -1))
    y, h_next = policy.ssm(z, h)
    delta_u = policy.action_head(y)
    g_raw = policy.gate_raw(obs_t)
    if ablation == 'no_ema':               # gamma = 0
        g = g_raw
    elif ablation == 'gate_always1':       # near-field gate removed
        g = torch.ones_like(g_raw)
    else:
        g = torch.maximum(g_raw, CFG['gate_ema'] * gate_prev)
    return v_goal + g.unsqueeze(-1) * delta_u, g, h_next


def rollout(policy, perc, env, n_obs, seed, mask_ratio=0.0, encoding='far',
            ablation='none', drift_sigma=0.0, inject=None, blackout=None):
    """Closed-loop PRISM rollout with optional pixel dropout, inference-time
    ablations, planar odometry drift, scene injection, and action logging."""
    torch.manual_seed(seed)
    state = env.reset(1); env.set_n_obstacles(n_obs)
    state = env.reset(1)
    if inject is not None:
        inject(env, state, seed)
    bo = Blackout(*blackout, seed=seed) if blackout is not None else None
    p_goal = env.goal_pos.to(device).unsqueeze(0)
    h = policy.init_hidden(1, device)
    gate_prev = torch.zeros(1, device=device)
    traj, acts, collided = [], [], False
    drift = torch.zeros(1, 3, device=device)
    drift_step = drift_sigma / np.sqrt(2 * DRIFT_REF_STEPS)  # planar random walk
    gen = torch.Generator(device=device); gen.manual_seed(seed + 777)
    with torch.no_grad():
        for _ in range(CFG['rollout_steps']):
            depth, d_obs, done = env.observe(state)
            traj.append(state['p'][0].cpu().numpy().copy())
            if mask_ratio > 0.0:
                keep = torch.rand_like(depth) > mask_ratio
                fill = 10.0 if encoding == 'far' else 0.0
                depth = torch.where(keep, depth, torch.full_like(depth, fill))
            if bo is not None:
                depth = bo(depth, state['p'], env.scene['pos'])
            if drift_sigma > 0.0:
                drift[:, :2] += torch.randn(1, 2, device=device, generator=gen) * drift_step
            p_est = state['p'] + drift
            v_goal = F.normalize(p_goal - p_est, dim=-1) * 5.
            spd = state['v'].norm(dim=-1)
            obs_t, _, _ = perc(depth, spd)
            obs_t = F.interpolate(obs_t, size=(32, 24), mode='bilinear', align_corners=False)
            imu = make_imu(state); st = make_st(state, p_goal)
            u_net, gate_prev, h = policy_step(policy, obs_t, imu, st, v_goal,
                                              h, gate_prev, ablation)
            acts.append(u_net[0].cpu().numpy().copy())
            a4 = torch.cat([u_net, torch.zeros(1, 1, device=device)], -1)
            ns = integrator.step(state, a4, env.altitude(state))
            state = {k: ns[k] for k in ('p', 'v', 'R', 'omega')}
            if d_obs.item() < 0.25: collided = True
            if done.item():
                traj.append(state['p'][0].cpu().numpy().copy()); break
    traj = np.array(traj)
    final = state['p'][0].cpu().numpy()
    success = (np.linalg.norm(final[:2] - env.goal_pos.cpu().numpy()[:2]) <= env.goal_r) and not collided
    return traj, np.array(acts), success, collided


# Metric definitions (SPL and discrete command jerk)
def compute_spl(traj, success):
    if not success: return 0.
    L_star = np.linalg.norm(traj[-1] - traj[0])
    L_actual = sum(np.linalg.norm(traj[i + 1] - traj[i]) for i in range(len(traj) - 1))
    return L_star / max(L_actual, L_star) * 100.


def compute_jerk(acts):
    if len(acts) < 3: return 0.
    d = np.diff(np.array(acts)[:, :3], axis=0)
    j = np.linalg.norm(np.diff(d, axis=0), axis=1)
    return float(np.mean(j)) if len(j) > 0 else 0.


def wilson_ci(k, n, z=1.96):
    """95% Wilson score interval for a binomial proportion, in percent."""
    if n == 0: return (0., 0.)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * (c - half), 100 * (c + half))


def eval_cell(policy, perc, n_obs, seeds, mask_ratio=0.0, encoding='far', **kw):
    env = GaussianRayEnv(n_obstacles=2, corridor_length=25., device=device)  # same as training val_env
    k_suc = k_col = 0; spls, jerks = [], []
    for s in seeds:
        traj, acts, suc, col = rollout(policy, perc, env, n_obs, s, mask_ratio, encoding, **kw)
        k_suc += int(suc); k_col += int(col)
        spls.append(compute_spl(traj, suc))
        if suc: jerks.append(compute_jerk(acts))
    n = len(seeds)
    lo, hi = wilson_ci(k_suc, n)
    return dict(sr=100. * k_suc / n, k=k_suc, n=n, ci_lo=lo, ci_hi=hi,
                col=100. * k_col / n, spl=float(np.mean(spls)),
                jerk=float(np.mean(jerks)) if jerks else float('nan'))


class Blackout:
    """Consecutive-frame visual failure (evaluation). When an obstacle within
    |dy| < 2 m first comes closer than `trigger` metres ahead, the next k frames
    are corrupted. mode 'blank': every return -> 10 m (camera outage, encoded as
    far field); mode 'noise': 30% of the pixels -> U(0.5, 10) m (false returns).
    Deterministic given the episode seed; applied before perception."""
    def __init__(self, mode, k, trigger=3.0, seed=0):
        self.mode, self.k, self.trigger = mode, k, trigger
        self.seen = set(); self.left = 0
        self.gen = torch.Generator(device=device); self.gen.manual_seed(seed + 4242)

    def __call__(self, depth, p, obs_pos):
        dx = (obs_pos[0, :, 0] - p[0, 0]).tolist()
        dy = (obs_pos[0, :, 1] - p[0, 1]).abs().tolist()
        for i, (a, b) in enumerate(zip(dx, dy)):
            if i not in self.seen and 0 < a < self.trigger and b < 2.0:
                self.seen.add(i); self.left = max(self.left, self.k)
        if self.left == 0 or self.k == 0:
            return depth
        self.left -= 1
        if self.mode == 'blank':
            return torch.full_like(depth, 10.0)
        m = torch.rand(depth.shape, device=depth.device, generator=self.gen) < 0.3
        return torch.where(m, 0.5 + 9.5 * torch.rand(depth.shape, device=depth.device, generator=self.gen), depth)


BLACKOUT_CELLS = [('none', 0), ('blank', 5), ('blank', 10), ('blank', 20), ('blank', 40),
                  ('noise', 10), ('noise', 20), ('noise', 40)]


# Zero-shot scene injections (applied after env.reset)
def inject_poisson(env, state, seed, n_min=4, n_max=12, r=0.4, min_gap=1.3):
    rng = np.random.RandomState(seed)
    n = rng.randint(n_min, n_max + 1)
    L, W = env.corridor_length, 4.0
    pts, tries = [], 0
    while len(pts) < n and tries < 2000:
        tries += 1
        x = rng.uniform(2.0, L - 2.0); y = rng.uniform(-W / 2 + r, W / 2 - r)
        if all(np.hypot(x - px, y - py) >= 2 * r + min_gap for px, py in pts):
            pts.append((x, y))
    pos = torch.tensor([[x, y, 1.5] for x, y in pts], dtype=torch.float32, device=device).unsqueeze(0)
    rad = torch.full((1, len(pts)), r, dtype=torch.float32, device=device)
    env.scene = {'pos': pos, 'radius': rad, 'sigma': rad * 0.6}


def inject_radii(env, state, seed, r_lo=0.15, r_hi=0.90):
    rng = np.random.RandomState(seed)
    K = env.scene['pos'].shape[1]
    rad = torch.tensor(rng.uniform(r_lo, r_hi, size=(1, K)), dtype=torch.float32, device=device)
    env.scene = {'pos': env.scene['pos'], 'radius': rad, 'sigma': rad * 0.6}


def inject_diagonal(env, state, seed, span=2.5):
    rng = np.random.RandomState(seed + 999)
    state['p'][0, 1] = float(rng.uniform(-span, span))
    env.goal_pos = torch.tensor([env.corridor_length - 2., float(rng.uniform(-span, span)),
                                 env.goal_pos[2].item()], dtype=torch.float32, device=device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['val', 'table1', 'table5b', 'table2', 'table3', 'table4', 'blackout'],
                    required=True)
    ap.add_argument('--ckpt', default=os.path.join(CODE, '..', 'model', 'prism.pt'))
    ap.add_argument('--n', type=int, default=40)
    ap.add_argument('--out_dir', default=os.path.join(CODE, '..', 'results'),
                    help='output directory for evaluation logs')
    ap.add_argument('--val_base', type=int, default=10000,
                    help='first validation seed for --mode val')
    args = ap.parse_args()

    policy, perc, ck = load_policy(args.ckpt)
    out = os.path.join(args.out_dir, f"eval_final_{args.mode}.log")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fh = open(out, 'w', buffering=1)

    def log(msg=""):
        print(msg, flush=True); fh.write(msg + "\n")

    log(f"# mode={args.mode}  ckpt={args.ckpt}")
    log(f"# ckpt alpha={ck.get('alpha')}  stored val_res={ck.get('val_res')}  val_rate={ck.get('val_rate')}")
    log(f"# date={time.strftime('%Y-%m-%d %H:%M:%S')}  scene=forest  steps={CFG['rollout_steps']}  "
        f"v_goal=5.0 m/s  collision<0.25 m  success=xy within goal_r")

    if args.mode in ('val', 'table1'):
        base = args.val_base if args.mode == 'val' else 20000
        seeds = list(range(base, base + args.n))
        log(f"# seeds={seeds[0]}-{seeds[-1]} (N={len(seeds)} per density)")
        log("n_obs,sr,k,n,ci95_lo,ci95_hi,spl,jerk,collision")
        for n_obs in [2, 5, 8, 16]:
            r = eval_cell(policy, perc, n_obs, seeds)
            log(f"{n_obs},{r['sr']:.1f},{r['k']},{r['n']},{r['ci_lo']:.1f},{r['ci_hi']:.1f},"
                f"{r['spl']:.1f},{r['jerk']:.4f},{r['col']:.1f}")
    elif args.mode == 'table2':
        seeds = list(range(20000, 20000 + args.n))
        ckpt_dir = os.path.dirname(os.path.abspath(args.ckpt))
        variants = [
            (f"Full (WiSE-FT a={ck.get('alpha')})", policy, perc, 'none'),
        ]
        for label, env_key in (
            ('Stage 1/2 BC+DAgger ckpt', 'PRISM_BC_CKPT'),
            ('Stage 3 TBPTT ckpt', 'PRISM_TBPTT_CKPT'),
        ):
            stage_ref = os.environ.get(env_key, '').strip()
            if stage_ref:
                stage_path = stage_ref if os.path.isabs(stage_ref) else os.path.join(ckpt_dir, stage_ref)
                if os.path.isfile(stage_path):
                    p_st, pc_st, _ = load_policy(stage_path)
                    variants.append((label, p_st, pc_st, 'none'))
                else:
                    log(f"# note: skipping '{label}' ({env_key}={stage_path} not found)")
        variants.extend([
            ('w/o Blind-Spot Memory (h reset each step)', policy, perc, 'no_memory'),
            ('w/o EMA Gate (gamma=0)', policy, perc, 'no_ema'),
            ('w/o Near-Field Gate (g=1)', policy, perc, 'gate_always1'),
            ('w/o 8-Sector MaxPool (sectors=0)', policy, perc, 'no_sectors'),
        ])
        if getattr(policy, 'mem_gate', None) is not None:
            variants.append(('w/o Memory Gate (g_mem=0)', policy, perc, 'no_mem_gate'))
        log(f"# seeds={seeds[0]}-{seeds[-1]} (N={len(seeds)} per cell); diagnostic inference-time "
            f"ablations on final weights (pass PRISM_BC_CKPT / PRISM_TBPTT_CKPT for stage checkpoints)")
        log("variant,n_obs,sr,k,n,ci95_lo,ci95_hi,collision")
        for name, p, pc, abl in variants:
            for n_obs in [2, 5, 8, 16]:
                r = eval_cell(p, pc, n_obs, seeds, ablation=abl)
                log(f"{name},{n_obs},{r['sr']:.1f},{r['k']},{r['n']},"
                    f"{r['ci_lo']:.1f},{r['ci_hi']:.1f},{r['col']:.1f}")
    elif args.mode == 'table3':
        seeds = list(range(20000, 20000 + args.n))
        log(f"# seeds={seeds[0]}-{seeds[-1]}  n_obs=5  (N={len(seeds)} per cell); planar random-walk "
            f"drift on the odometry used for v_goal, RMS = sigma after {DRIFT_REF_STEPS} steps "
            f"({DRIFT_REF_STEPS / 80:.2f} s)")
        log("sigma_m,sr,k,n,ci95_lo,ci95_hi,collision")
        for sigma in [0.0, 0.5, 1.0, 1.5]:
            r = eval_cell(policy, perc, 5, seeds, drift_sigma=sigma)
            log(f"{sigma:.1f},{r['sr']:.1f},{r['k']},{r['n']},"
                f"{r['ci_lo']:.1f},{r['ci_hi']:.1f},{r['col']:.1f}")
    elif args.mode == 'table4':
        seeds = list(range(202600, 202600 + args.n))
        log(f"# seeds={seeds[0]}-{seeds[-1]} (N={len(seeds)} per scenario); injection applied after reset")
        log("# A: Poisson-disk, 4-12 obstacles r=0.4 m, min gap 1.3 m | B: 8 obstacles, r~U(0.15,0.90) m | "
            "C: 8 obstacles, start/goal y~U(-2.5,2.5) m (heading up to ~13 deg)")
        log("scenario,sr,k,n,ci95_lo,ci95_hi,spl,jerk,collision")
        for tag, n_obs, inj in [('A', 8, inject_poisson), ('B', 8, inject_radii), ('C', 8, inject_diagonal)]:
            r = eval_cell(policy, perc, n_obs, seeds, inject=inj)
            log(f"{tag},{r['sr']:.1f},{r['k']},{r['n']},{r['ci_lo']:.1f},{r['ci_hi']:.1f},"
                f"{r['spl']:.1f},{r['jerk']:.4f},{r['col']:.1f}")
    elif args.mode == 'blackout':
        seeds = list(range(20000, 20000 + args.n))
        log(f"# seeds={seeds[0]}-{seeds[-1]}  n_obs=8  (N={len(seeds)} per cell); "
            "per obstacle (|dy|<2 m), k corrupted frames start when it is 3.0 m ahead; 80 Hz")
        variants = [('Full', 'none'), ('w/o memory (h reset each step)', 'no_memory')]
        if getattr(policy, 'mem_gate', None) is not None:
            variants.append(('w/o memory gate', 'no_mem_gate'))
        log("variant,mode,k,sr,k_suc,n,ci95_lo,ci95_hi,collision")
        for name, abl in variants:
            for mode, kf in BLACKOUT_CELLS:
                r = eval_cell(policy, perc, 8, seeds, ablation=abl,
                              blackout=None if kf == 0 else (mode, kf))
                log(f"{name},{mode},{kf},{r['sr']:.1f},{r['k']},{r['n']},"
                    f"{r['ci_lo']:.1f},{r['ci_hi']:.1f},{r['col']:.1f}")
    else:
        seeds = list(range(20000, 20000 + args.n))
        log(f"# seeds={seeds[0]}-{seeds[-1]}  n_obs=5  (N={len(seeds)} per cell)")
        log("encoding,mask_ratio,sr,k,n,ci95_lo,ci95_hi,collision")
        for enc in ['far', 'near']:
            for mr in [0.0, 0.1, 0.2, 0.3, 0.4]:
                r = eval_cell(policy, perc, 5, seeds, mr, enc)
                log(f"{enc},{mr:.1f},{r['sr']:.1f},{r['k']},{r['n']},"
                    f"{r['ci_lo']:.1f},{r['ci_hi']:.1f},{r['col']:.1f}")
    log(f"# saved {out}")
    fh.close()


if __name__ == '__main__':
    main()
