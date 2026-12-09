from einops import einsum
import torch
import torch.nn as nn  

class Embedding_Layer(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        tmp = torch.empty(num_embeddings, embedding_dim)
        torch.nn.init.trunc_normal_(tmp, 0, 1, -3, 3)
        self.weight = torch.nn.Parameter(tmp)
        
    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]