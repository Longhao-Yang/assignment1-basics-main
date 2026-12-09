import torch
import math
from einops import einsum
from cs336_basics.linear_layer import Linear


class SwiGLU(torch.nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1_weight = Linear(d_model, d_ff)
        self.w2_weight = Linear(d_ff, d_model)
        self.w3_weight = Linear(d_model, d_ff)

    def forward(self, x):
        tmp1 = self.w1_weight(x)
        swish = tmp1 * torch.sigmoid(tmp1)
        tmp2 = self.w3_weight(x)
        return self.w2_weight(swish * tmp2)
        
        
    