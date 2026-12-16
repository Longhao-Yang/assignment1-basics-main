from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Optional
import json
import torch
import math

class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # 获取学习率。
            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p] # 获取与参数 p 关联的状态。
                t = state.get("t", 0) # 从状态中获取迭代次数，若不存在则为 0。
                grad = p.grad.data # 获取损失函数关于参数 p 的梯度。
                p.data -= lr / math.sqrt(t + 1) * grad # 原地更新权重张量。
                state["t"] = t + 1 # 递增迭代次数。

        return loss
    
if __name__ == "__main__":
    lrs = [1, 1e1, 1e2, 1e3]
    num_steps = 10
    seed = 42
    results: dict[str, dict] = {
        "config": {
            "learning_rates": lrs,
            "num_steps": num_steps,
            "seed": seed,
        },
        "runs": {},
    }

    for lr in lrs:
        torch.manual_seed(seed)
        weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
        opt = SGD([weights], lr=lr)
        losses: list[float] = []

        print(f"=== lr={lr} ===")
        for t in range(num_steps):
            opt.zero_grad()  # 重置所有可学习参数的梯度。
            loss = (weights**2).mean()  # 计算标量损失值。
            loss_val = loss.cpu().item()
            losses.append(loss_val)
            print(f"  step {t}: loss={loss_val:.6f}")
            loss.backward()  # 运行反向传播，计算梯度。
            opt.step()  # 运行优化器单步更新。

        results["runs"][str(lr)] = {
            "lr": lr,
            "losses": losses,
            "initial_loss": losses[0],
            "final_loss": losses[-1],
        }

    save_path = Path(__file__).resolve().parent / "results" / "sgd_example_lr_tuning.json"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved results to: {save_path}")