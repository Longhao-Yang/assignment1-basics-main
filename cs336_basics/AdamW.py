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
                
                if len(state) == 0:
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["t"] = 1
                    
                
                g = p.grad.data # 梯度
                state["m"].mul_(beta1)
                state["m"].add_(g, alpha = 1 - beta1)
                
                
                state["v"].mul_(beta2)
                state["v"].addcmul_(g, g, value = 1 - beta2)            

                lr_t = lr * math.sqrt(1 - beta2 ** state["t"]) / (1 - beta1 ** state["t"])               

                p.data.mul_(1 - lr * weight_decay) 
                p.data.addcdiv_(state["m"], torch.sqrt(state["v"]) + eps, value = -lr_t)


                state["t"] += 1

        return loss
        

