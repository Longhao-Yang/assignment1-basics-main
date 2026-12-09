import torch


class RMSNorm(torch.nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        tmp = torch.ones(d_model)
        self.weight = torch.nn.Parameter(tmp)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pre_type= x.dtype
        x = x.to(torch.float32)
        return (x * torch.rsqrt(torch.mean(x ** 2, dim = -1, keepdim = True) + self.eps) * self.weight).to(pre_type)
        