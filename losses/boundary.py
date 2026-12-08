import torch
import torch.nn.functional as F
from constants import IGNORE_INDEX

def boundary_loss(logits, target):
    valid = target != IGNORE_INDEX
    edges = torch.zeros_like(valid)
    horizontal = (target[:,:,1:] != target[:,:,:-1]) & valid[:,:,1:] & valid[:,:,:-1]
    vertical = (target[:,1:,:] != target[:,:-1,:]) & valid[:,1:,:] & valid[:,:-1,:]
    edges[:,:,1:] |= horizontal
    edges[:,:,:-1] |= horizontal
    edges[:,1:,:] |= vertical
    edges[:,:-1,:] |= vertical
    safe = F.max_pool2d((~valid).float()[:,None],3,1,1)[:,0] == 0
    scores = logits[:,0].float()
    if not safe.any():
        return scores.sum()*0
    positive = edges[safe].sum().float()
    negative = safe.sum()-positive
    weight = (negative/positive.clamp_min(1)).clamp(1,20)
    return F.binary_cross_entropy_with_logits(scores[safe],edges[safe].float(),pos_weight=weight)
