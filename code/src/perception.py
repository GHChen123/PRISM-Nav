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
    """Selects a resolution tier from RESOLUTIONS using vehicle speed and Sobel gradient energy."""

    def __init__(self, speed_thresholds=(4.0, 7.0)):
        super().__init__()
        self.speed_thresholds = speed_thresholds
        self.bias = nn.Parameter(torch.zeros(len(RESOLUTIONS)))

    def forward(self, speed: torch.Tensor,
                sobel_energy: torch.Tensor) -> torch.Tensor:
        """Return resolution tier index (B,) in {0, 1, 2}."""
        s0, s1 = self.speed_thresholds
        score0 = torch.clamp(speed - s1, min=0.0)
        score1 = torch.clamp(speed - s0, min=0.0) - score0
        score2 = torch.clamp(s0 - speed, min=0.0)
        speed_score = torch.stack([score0, score1, score2], dim=-1)

        complexity_score = sobel_energy.unsqueeze(-1) * torch.tensor(
            [-1.0, 0.0, 1.0], device=speed.device)

        logits = speed_score + complexity_score + self.bias
        idx    = StraightThroughArgmax.apply(logits)
        return idx


class PerceptionPipeline(nn.Module):
    """
    Depth front-end converting metric depth maps into near-field closeness
    and normalized horizontal Sobel gradient channels via max-preserving
    adaptive downsampling.
    """

    def __init__(self, speed_thresholds=(4.0, 7.0), near_field=False,
                 near_field_range=4.5):
        super().__init__()
        self.selector = AdaptiveResolutionSelector(speed_thresholds)
        self.near_field = near_field
        self.near_field_range = near_field_range

        # Fixed 3x3 smoothing and Sobel kernels (kept as registered buffers for checkpoint compatibility)
        g = torch.tensor([[1, 2, 1], [2, 4, 2], [1, 2, 1]],
                          dtype=torch.float32) / 16.0
        self.register_buffer('gauss_kernel',
                             g.unsqueeze(0).unsqueeze(0))

        sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                           dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        sy = torch.tensor([[-1,-2,-1], [ 0, 0, 0], [ 1, 2, 1]],
                           dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        self.register_buffer('sobel_x', sx)
        self.register_buffer('sobel_y', sy)

    def _gaussian_smooth(self, depth: torch.Tensor) -> torch.Tensor:
        """Apply 3x3 Gaussian smoothing to (B, 1, H, W) depth."""
        return F.conv2d(depth, self.gauss_kernel, padding=1)

    def _morph_close(self, depth: torch.Tensor) -> torch.Tensor:
        """3x3 morphological closing: dilation then erosion."""
        dilated = F.max_pool2d(depth, 3, stride=1, padding=1)
        closed  = -F.max_pool2d(-dilated, 3, stride=1, padding=1)
        return closed

    def _sobel(self, depth: torch.Tensor):
        """Return Sobel gradient magnitude and spatial mean energy."""
        gx  = F.conv2d(depth, self.sobel_x, padding=1)
        gy  = F.conv2d(depth, self.sobel_y, padding=1)
        mag = torch.sqrt(gx ** 2 + gy ** 2 + 1e-8)
        energy = mag.mean(dim=(-1, -2, -3))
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

        _, energy = self._sobel(closeness)

        res_idx  = self.selector(speed, energy)
        max_tier = int(res_idx.max().item())
        H_out, W_out = RESOLUTIONS[max_tier]

        # Max-preserving downsampling retains thin obstacle peaks without dilution
        c_down = F.adaptive_max_pool2d(closeness, (H_out, W_out))

        gx         = F.conv2d(c_down, self.sobel_x, padding=1)
        horiz_grad = gx / (gx.abs().max() + 1e-6)

        obs_tensor = torch.cat([c_down, horiz_grad], dim=1)

        return obs_tensor, res_idx, energy
