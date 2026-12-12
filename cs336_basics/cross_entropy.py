import torch
from einops import einsum
from einops import rearrange

def cross_entropy(x, index):
    x = x - torch.max(x, -1, keepdim = True).values
    index = rearrange(index, "(batch p) -> batch p", p = 1)
  
    all = torch.log(torch.sum(torch.exp(x), dim = -1, keepdim = True)) - torch.gather(x, dim = -1, index = index)
    all = rearrange(all, "batch 1 -> batch")
    ret = torch.mean(all)
    return ret
        



