"""
Simulator interface for PRISM.

Any simulator (Isaac Sim, AirSim, Gazebo, a real-data replay, ...) that implements
SimEnv can be used by the training and evaluation code. All tensors are batched on
`self.device`; B is the number of parallel episodes.

Conventions
-----------
World frame     : ENU-style, metres, z up. Positions p are (B, 3).
Body frame      : R (B, 3, 3) maps body vectors to world vectors (x_world = R @ x_body).
Depth image     : (B, 1, H, W) float32, metres. Invalid or out-of-range returns are
                  encoded as the far value max_depth (not NaN, not 0). The depth
                  camera geometry must be fixed for a given env instance.
Velocity        : v (B, 3) world-frame velocity in m/s.
Angular rate    : omega (B, 3) body-frame rad/s.
Obstacles       : scene['pos'] (B, K, 3), scene['radius'] (B, K). Privileged ground
                  truth, used only by the teacher and the oracle baselines. A real
                  onboard sensor must not read it.
Episode end     : observe() returns done (B,) bool, True when the goal is reached or a
                  collision happens.

Dynamics        : the simulator does not integrate the vehicle state. Callers advance the
                  state with physics.SDEPhysicsIntegrator.step(state, action, altitude).
                  The simulator only supplies reset(), observe() and altitude(), so any
                  data source (a simulator, or recorded flight data) can be plugged in.
"""
from abc import ABC, abstractmethod

import torch


class SimEnv(ABC):
    device: torch.device
    goal_pos: torch.Tensor    # (3,) world-frame goal
    goal_r: float             # goal radius in metres (success when within this)
    corridor_length: float    # metres, used by the teacher and the evaluation

    @abstractmethod
    def reset(self, batch_size: int) -> dict:
        """Start B new episodes. Returns a state dict with keys
        'p' (B,3), 'v' (B,3), 'R' (B,3,3), 'omega' (B,3)."""

    @abstractmethod
    def observe(self, state: dict) -> tuple:
        """Returns (depth (B,1,H,W), d_obs (B,), done (B,) bool).
        d_obs is the distance in metres to the nearest obstacle surface, 0 when touching."""

    @abstractmethod
    def altitude(self, state: dict) -> torch.Tensor:
        """Height above ground in metres, (B,)."""

    # Privileged obstacle ground truth {'pos': (B,K,3), 'radius': (B,K)}, set by reset().
    # Leave it empty ({}) if the simulator does not expose obstacle positions.
    scene: dict

    def set_n_obstacles(self, n: int):
        """Change the obstacle count used by later reset() calls (curriculum).
        Optional. Simulators that cannot do this may leave it unimplemented."""
        raise NotImplementedError


def check_sim_env(env: SimEnv, batch_size: int = 4, H: int = 64, W: int = 48) -> None:
    """Raises AssertionError if env breaks the contract above. Run once after writing an adapter."""
    st = env.reset(batch_size)
    B = batch_size
    assert set(st) >= {'p', 'v', 'R', 'omega'}, f'state keys {sorted(st)}'
    assert tuple(st['p'].shape) == (B, 3) and tuple(st['v'].shape) == (B, 3)
    assert tuple(st['R'].shape) == (B, 3, 3) and tuple(st['omega'].shape) == (B, 3)
    assert torch.isfinite(st['p']).all() and torch.isfinite(st['R']).all()
    eye = torch.eye(3, device=st['R'].device).expand(B, 3, 3)
    assert torch.allclose(st['R'].transpose(1, 2) @ st['R'], eye, atol=1e-4), 'R is not orthonormal'
    assert torch.allclose(torch.det(st['R']), torch.ones(B, device=st['R'].device), atol=1e-4), 'det(R) != 1'

    depth, d_obs, done = env.observe(st)
    assert tuple(depth.shape) == (B, 1, H, W), f'depth shape {tuple(depth.shape)}'
    assert depth.dtype == torch.float32
    assert torch.isfinite(depth).all(), 'depth has NaN or inf'
    assert float(depth.min()) >= 0.0, 'depth is negative'
    assert tuple(d_obs.shape) == (B,) and tuple(done.shape) == (B,)
    assert done.dtype == torch.bool

    alt = env.altitude(st)
    assert tuple(alt.shape) == (B,) and torch.isfinite(alt).all()

    gp = env.goal_pos
    assert tuple(gp.shape) == (3,), f'goal_pos shape {tuple(gp.shape)}'
    assert float(env.goal_r) > 0.0
    assert float(env.corridor_length) > 0.0

    sc = env.scene
    if sc:
        assert tuple(sc['pos'].shape[:2]) == (B, sc['radius'].shape[1])
        assert sc['pos'].shape[2] == 3
    print(f'check_sim_env: OK ({type(env).__name__}, B={B}, depth {H}x{W})')
