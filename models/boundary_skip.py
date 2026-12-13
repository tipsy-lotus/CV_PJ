import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def shallow_boundary_cue(feature):
    """Extract a spatial boundary cue from shallow features, without labels."""
    signal = feature.detach().float().mean(dim=1, keepdim=True)
    dx = (signal[..., 1:] - signal[..., :-1]).abs()
    dy = (signal[..., 1:, :] - signal[..., :-1, :]).abs()
    edge = (F.pad(dx, (1, 0)) + F.pad(dx, (0, 1)) +
            F.pad(dy, (0, 0, 1, 0)) + F.pad(dy, (0, 0, 0, 1)))
    return edge / (edge + edge.mean(dim=(-2, -1), keepdim=True) + 1e-6)


class BoundarySkipGate(nn.Module):
    """Bounded residual gain, exactly the identity at initialization."""
    def __init__(self, channels):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, skip, cue):
        cue = F.interpolate(cue, size=skip.shape[-2:], mode="area")
        residual = (0.5 * self.gain.tanh()).to(skip.dtype) * cue.to(skip.dtype)
        return skip * (1 + residual)
