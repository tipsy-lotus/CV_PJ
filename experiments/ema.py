from copy import deepcopy
import torch

class EMA:
    """Use real optimizer steps only, initializing from the first update."""
    def __init__(self, model, optimizer, decay):
        if not 0 < decay < 1 or any(g.get('fused') for g in optimizer.param_groups):
            raise ValueError("Invalid decay or fused optimizer")
        self.net = deepcopy(model).requires_grad_(False).eval()
        self.steps = 0
        self.decay = decay
        self.src, self.dst, self.counters = [], [], []
        shadow = self.net.state_dict()
        for k,x in model.state_dict().items():
            if x.is_floating_point():
                self.src.append(x)
                self.dst.append(shadow[k])
            else:
                self.counters.append((x,shadow[k]))
        self.handle = optimizer.register_step_post_hook(self.update)

    @torch.no_grad()
    def update(self, optimizer, args, kwargs):
        if self.steps:
            torch._foreach_lerp_(self.dst,self.src,1-self.decay)
        else:
            for y,x in zip(self.dst,self.src):
                y.copy_(x)
        for x,y in self.counters:
            y.copy_(x)
        self.steps += 1
