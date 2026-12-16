import torch
import math
from collections.abc import Iterable

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):
    eps = 1E-6
    grads = [_.grad for _ in parameters if _.grad is not None]
    norm_val = 0
    for grad in grads:
        norm_val += torch.sum(grad ** 2)
    norm_val = math.sqrt(norm_val)
    if norm_val >= max_l2_norm:
        for grad in grads:
            if grad is not None:
                grad.mul_(max_l2_norm / (norm_val + eps))



