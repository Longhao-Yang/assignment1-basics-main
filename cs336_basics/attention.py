import torch
from einops import einsum
from einops import rearrange
import math
from cs336_basics.softmax import softmax
from cs336_basics.linear_layer import Linear
from cs336_basics.rope import RotaryPositionalEmbedding

def scaled_dot_product_attention(Q, K, V, mask):
    tmp1 = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys") / math.sqrt(Q.size(-1))
    if mask is not None:
        tmp1.masked_fill_(~mask, float("-inf"))
    return einsum(softmax(tmp1, tmp1.ndim - 1), V, "... queries keys, ... keys d_v -> ... queries d_v")
        
    
class Multihead_Self_Attention(torch.nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.Q_weight = Linear(d_model, d_model)
        self.K_weight = Linear(d_model, d_model)
        self.V_weight = Linear(d_model, d_model)
        self.O_weight = Linear(d_model, d_model)
        self.num_heads = num_heads
        self.d_model = d_model 
        
    def forward(self, x):
        num = x.size(-2)
        Q = self.Q_weight(x)
        K = self.K_weight(x)
        V = self.V_weight(x)
        
        Q = rearrange(Q, "... seq (heads d_sub) -> ... heads seq d_sub", heads = self.num_heads)
        K = rearrange(K, "... seq (heads d_sub) -> ... heads seq d_sub", heads = self.num_heads)
        V = rearrange(V, "... seq (heads d_sub) -> ... heads seq d_sub", heads = self.num_heads)
        
       
        mask = torch.tril(torch.ones(num, num, dtype = torch.bool, device = x.device))
        ret = scaled_dot_product_attention(Q, K, V, mask)
        ret = rearrange(ret, "... heads seq d_sub -> ... seq (heads d_sub)")
        return self.O_weight(ret)
    
class Multihead_Self_Attention_With_RoPE(torch.nn.Module):
    def __init__(self, d_model, num_heads, theta, max_seq_len):
        super().__init__()
        self.Q_weight = Linear(d_model, d_model)
        self.K_weight = Linear(d_model, d_model)
        self.V_weight = Linear(d_model, d_model)
        self.O_weight = Linear(d_model, d_model)
        self.num_heads = num_heads
        self.d_model = d_model 
        self.rope = RotaryPositionalEmbedding(theta, d_model // num_heads, max_seq_len)
     
    def forward(self, x, token_positions):
        num = x.size(-2)
        Q = self.Q_weight(x)
        K = self.K_weight(x)
        V = self.V_weight(x)
        

        
        Q = rearrange(Q, "... seq (heads d_sub) -> ... heads seq d_sub", heads = self.num_heads)
        K = rearrange(K, "... seq (heads d_sub) -> ... heads seq d_sub", heads = self.num_heads)
        V = rearrange(V, "... seq (heads d_sub) -> ... heads seq d_sub", heads = self.num_heads)
        
        Q = self.rope(Q, token_positions)
        K = self.rope(K, token_positions)        
       
        mask = torch.tril(torch.ones(num, num, dtype = torch.bool, device = x.device))
        ret = scaled_dot_product_attention(Q, K, V, mask)
        ret = rearrange(ret, "... heads seq d_sub -> ... seq (heads d_sub)")
        return self.O_weight(ret)


