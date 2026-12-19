from cs336_basics.linear_layer import Linear
import torch
from cs336_basics.RMSNorm import RMSNorm
from cs336_basics.swiglu import SwiGLU
from cs336_basics.attention import Multihead_Self_Attention_With_RoPE
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.embedding_layer import Embedding_Layer
from cs336_basics.softmax import softmax

class Transformer_Block(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len, theta):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.theta = theta
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.mha = Multihead_Self_Attention_With_RoPE(d_model, num_heads, theta, max_seq_len)
        
    def forward(self, x):
        # batch sequence
        token_positions = torch.arange(x.size(1), dtype = torch.long, device = x.device).repeat(x.size(0), 1)
        token_positions.unsqueeze_(-2)
        x = x + self.mha(self.norm1(x), token_positions)
        x = x + self.ffn(self.norm2(x))
        return x
        


class Transformer(torch.nn.Module):
    def __init__(self, d_model, num_heads, d_ff, context_length, rope_theta, vocab_size, num_layers):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = context_length
        self.theta = rope_theta
        self.vocab_size = vocab_size
        self.num_layers = num_layers
        self.emb_layer = Embedding_Layer(vocab_size, d_model)
        self.last_norm = RMSNorm(d_model)
        self.blocks = torch.nn.ModuleList([Transformer_Block(self.d_model, self.num_heads, self.d_ff, self.max_seq_len, self.theta) for _ in range(num_layers)])
        self.output_head = Linear(d_model, vocab_size)
        
    def forward(self, x):
        x = self.emb_layer(x)
        for _ in range(self.num_layers):
            x = self.blocks[_](x)
        x = self.last_norm(x)
        return self.output_head(x)




