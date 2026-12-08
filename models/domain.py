import torch
from torch import nn

class MixStyle(nn.Module):
    """Mix channel statistics among training samples; identity during evaluation."""
    def __init__(self, probability=.5, alpha=.1):
        super().__init__()
        self.probability, self.alpha = probability, alpha
    def forward(self, x):
        if not self.training or torch.rand((), device=x.device) >= self.probability:
            return x
        mean = x.mean((2, 3), keepdim=True).detach()
        std = (x.var((2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt().detach()
        order = torch.randperm(len(x), device=x.device)
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((len(x),1,1,1)).to(x.device)
        return (x-mean)/std * (lam*std+(1-lam)*std[order]) + lam*mean+(1-lam)*mean[order]
