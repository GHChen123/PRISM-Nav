"""
Depth Perception Front-End for PRISM.

Converts raw metric depth maps into a near-field closeness channel and
normalized horizontal Sobel gradient via max-pooling so narrow vertical
obstacles remain preserved after downsampling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# Resolution ladder (H, W)
RESOLUTIONS = [(16, 12), (24, 18), (32, 24)]


class StraightThroughArgmax(torch.autograd.Function):
    """Straight-through estimator for discrete resolution selection."""
    @staticmethod
    def forward(ctx, logits):
        idx = logits.argmax(dim=-1)
        return idx
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.unsqueeze(-1).expand_as(
            torch.zeros(grad_output.shape[0], len(RESOLUTIONS),
                        device=grad_output.device, dtype=grad_output.dtype))


class AdaptiveResolutionSelector(nn.Module):
    """
    Selects a resolution tier from RESOLUTIONS based on:
      - current speed norm  ||v||
      - Sobel gradient energy of the depth map

    Uses straight-through estimator so the choice is differentiable
    end-to-end during training.
    """

    def __init__(self, speed_thresholds=(4.0, 7.0)):
        super().__init__()
        self.speed_thresholds = speed_thresholds
        # Learnable bias per resolution tier (fine-tunes selection boundary)
        self.bias = nn.Parameter(torch.zeros(len(RESOLUTIONS)))
        # Design: low speed → high resolution (precision when time permits)
        #         high speed → low resolution (latency savings for fast reaction)

    def forward(self, speed: torch.Tensor,
                sobel_energy: torch.Tensor) -> torch.Tensor:
        """
        speed        : (B,) current vehicle speed in m/s
        sobel_energy : (B,) mean Sobel gradient magnitude of depth map

        Returns resolution index (B,) in {0,1,2} — integer, STE for grad.
        """
        s0, s1 = self.speed_thresholds
        # Soft score for each tier: higher score = prefer that tier
        # Tier 0 (16x12): favoured at HIGH speed + low complexity (latency savings)
        # Tier 1 (24x18): mid range
        # Tier 2 (32x24): favoured at LOW speed or dense obstacles (precision)
        # Inverted vs naive design: the drone needs max resolution during the
        # slow acceleration phase at episode start; cruise at high speed can
        # afford lower resolution because the policy has already committed.
        score0 = torch.clamp(speed - s1, min=0.0)                       # tier 0: speed > s1
        score1 = torch.clamp(speed - s0, min=0.0) - score0             # tier 1: s0 < speed < s1
        score2 = torch.clamp(s0 - speed, min=0.0)                      # tier 2: speed < s0
        speed_score = torch.stack([score0, score1, score2], dim=-1)     # (B,3)

        complexity_score = sobel_energy.unsqueeze(-1) * torch.tensor(
            [-1.0, 0.0, 1.0], device=speed.device)         # prefer tier-2 when scene is dense

        logits = speed_score + complexity_score + self.bias
        idx    = StraightThroughArgmax.apply(logits)        # (B,) int
        return idx


class PerceptionPipeline(nn.Module):
    """
    Full adaptive perception pipeline:
      1. Bilateral-style smoothing (approximated by a fixed Gaussian kernel)
      2. Morphological closing (3x3 max-pool + min-pool)
      3. Adaptive downsampling to selected resolution tier
      4. Sobel edge extraction
      5. Concatenate depth + gradient magnitude → observation tensor

    Near-field mode: when near_field=True, output a 4.5m proximity map
    (far obstacles → 0, invisible) + its horizontal Sobel gradient, instead
    of normalized depth. This makes 16-obs frames look like 2-obs frames
    locally (only the nearest 1-2 obstacles within 4.5m are visible).

    All ops are differentiable; F.interpolate carries gradients.
    """

    def __init__(self, speed_thresholds=(4.0, 7.0), near_field=False,
                 near_field_range=4.5):
        super().__init__()
        self.selector = AdaptiveResolutionSelector(speed_thresholds)
        self.near_field = near_field
        self.near_field_range = near_field_range

        # Fixed Gaussian kernel for bilateral approximation (3x3)
        g = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]],
                          dtype=torch.float32) / 16.0
        self.register_buffer('gauss_kernel',
                             g.unsqueeze(0).unsqueeze(0))  # (1,1,3,3)

        # Sobel kernels
        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        sy = torch.tensor([[-1,-2,-1], [ 0, 0, 0], [ 1, 2, 1]],
                           dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('sobel_x', sx)
        self.register_buffer('sobel_y', sy)

    def _gaussian_smooth(self, depth: torch.Tensor) -> torch.Tensor:
        """depth: (B,1,H,W) → smoothed (B,1,H,W)"""
        return F.conv2d(depth, self.gauss_kernel, padding=1)

    def _morph_close(self, depth: torch.Tensor) -> torch.Tensor:
        """3x3 morphological closing: dilation then erosion."""
        dilated = F.max_pool2d(depth, 3, stride=1, padding=1)
        closed  = -F.max_pool2d(-dilated, 3, stride=1, padding=1)
        return closed

    def _sobel(self, depth: torch.Tensor):
        """Returns gradient magnitude and mean energy."""
        gx  = F.conv2d(depth, self.sobel_x, padding=1)
        gy  = F.conv2d(depth, self.sobel_y, padding=1)
        mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
        energy = mag.mean(dim=(-1, -2, -3))               # (B,)
        return mag, energy

    def forward(self, raw_depth: torch.Tensor,
                speed: torch.Tensor) -> tuple:
        """
        raw_depth : (B, 1, H_in, W_in)  metric depth image [0.1, 10.0] m
        speed     : (B,)                current vehicle speed (m/s)

        Converts raw depth to near-field closeness before max-pooling:
            closeness = clamp((near_field_range - depth) / (near_field_range - 0.5), 0, 1)
        and computes the normalized horizontal Sobel gradient.
        """
        span = max(self.near_field_range - 0.5, 1e-3)
        closeness = ((self.near_field_range - raw_depth) / span).clamp(0.0, 1.0)

        # Sobel energy on closeness (for resolution selection)
        _, energy = self._sobel(closeness)

        # Adaptive downsample
        res_idx  = self.selector(speed, energy)
        max_tier = int(res_idx.max().item())
        H_out, W_out = RESOLUTIONS[max_tier]

        # MaxPool on closeness — preserves peak threat per sector, no dilution
        # Use AdaptiveMaxPool via F.adaptive_max_pool2d
        c_down = F.adaptive_max_pool2d(closeness, (H_out, W_out))  # (B,1,H,W)

        # Horizontal Sobel gradient on closeness (lateral position cue)
        gx         = F.conv2d(c_down, self.sobel_x, padding=1)
        horiz_grad = gx / (gx.abs().max() + 1e-6)

        obs_tensor = torch.cat([c_down, horiz_grad], dim=1)  # (B,2,H,W)

        return obs_tensor, res_idx, energy
