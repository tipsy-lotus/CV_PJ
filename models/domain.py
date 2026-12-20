import torch
from torch import nn

class MixStyle(nn.Module):
    """Mix channel statistics among training samples; identity during evaluation."""
    def __init__(self, probability=.5, alpha=.1, *, selected_clusters=None, cross_cluster=False):
        super().__init__()
        self.probability, self.alpha = probability, alpha
        self.selected_clusters = selected_clusters
        self.cross_cluster = cross_cluster

    def _cluster_donors(self, cluster_ids, device):
        first, second = self.selected_clusters
        in_first = cluster_ids == first
        in_second = cluster_ids == second
        if self.cross_cluster:
            candidates = (in_first[:, None] & in_second) | (in_second[:, None] & in_first)
        else:
            selected = in_first | in_second
            candidates = selected[:, None] & selected
            candidates.fill_diagonal_(False)
            # Apply the same batch eligibility rule in both cluster experiments.
            candidates &= in_first.any() & in_second.any()
        scores = torch.rand(candidates.shape, device=device).masked_fill(~candidates, -1)
        return scores.argmax(dim=1), candidates.any(dim=1)

    def forward(self, x, cluster_ids=None):
        if not self.training:
            return x
        if self.selected_clusters is not None and (cluster_ids is None or cluster_ids.shape != (len(x),)):
            raise ValueError("Cluster MixStyle requires one cluster ID per training image")
        if torch.rand((), device=x.device) >= self.probability:
            return x
        if self.selected_clusters is None:
            order = torch.randperm(len(x), device=x.device)
        else:
            order, eligible = self._cluster_donors(cluster_ids, x.device)
        mean = x.mean((2, 3), keepdim=True).detach()
        std = (x.var((2, 3), keepdim=True, unbiased=False) + 1e-6).sqrt().detach()
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample((len(x),1,1,1)).to(x.device)
        mixed = (x-mean)/std * (lam*std+(1-lam)*std[order]) + lam*mean+(1-lam)*mean[order]
        if self.selected_clusters is not None:
            return torch.where(eligible[:, None, None, None], mixed, x)
        return mixed
