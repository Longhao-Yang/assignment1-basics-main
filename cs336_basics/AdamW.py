import torch 
from typing import Optional
import math
from collections.abc import Callable

class AdamW(torch.optim.Optimizer):
    
    def __init__(self, params, lr, weight_decay, betas, eps):
        defaults = {"lr": lr,
                                        "eps": eps,
                                        "beta1": betas[0],
                                        "beta2": betas[1],
                                        "weight_decay": weight_decay}
        super().__init__(params, defaults)
               
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"]
            eps = group["eps"]
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # 参数p的状态字典
                g = p.grad.data # 梯度
                g_2 = g ** 2
                m = state.get("m", torch.zeros_like(g))
                m = beta1 * m + (1 - beta1) * g
                v = state.get("v", torch.zeros_like(g_2))
                v = beta2 * v + (1 - beta2) * g_2 
                
                t = state.get("t", 1)
                lr_t = lr * math.sqrt(1 - beta2 ** t) / (1 - beta1 ** t)               
                p.data = p.data - lr * weight_decay * p.data - lr_t * m / (torch.sqrt(v) + eps)

                self.state[p]["m"] = m
                self.state[p]["v"] = v
                self.state[p]["t"] = t + 1

        return loss
        

