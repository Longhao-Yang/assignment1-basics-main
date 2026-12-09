import torch.nn as nn
import torch
import math
from einops import einsum

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        sigma = math.sqrt(2 / (in_features + out_features))
        tmp = torch.empty(out_features, in_features, dtype = dtype, device = device)
    
        torch.nn.init.trunc_normal_(tmp, 0, sigma, -3 * sigma, 3 * sigma) 
        self.weight = torch.nn.Parameter(tmp)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")
       
    