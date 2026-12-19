import torch


class RotaryPositionalEmbedding(torch.nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        positions = torch.arange(max_seq_len, device = device)
        inv_freq = 1 / (theta ** (torch.arange(0, d_k, 2, device = device) / d_k))
        angles = torch.outer(positions, inv_freq)
        self.register_buffer(name = "sin_cached", tensor = angles.sin(), persistent=False)
        self.register_buffer(name = "cos_cached", tensor = angles.cos(), persistent=False)
        
        
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x:              (... sequence d_k)
        # token_positions (... sequence)
        # sin_cached      (max_sequence d_k / 2)
        sin_val = self.sin_cached[token_positions]
        #                 (... sequence d_k / 2)
        cos_val = self.cos_cached[token_positions]

            
        x_even = x[..., ::2]
        x_odd = x[..., 1::2]
        out_even = cos_val * x_even - sin_val * x_odd
        out_odd = sin_val * x_even + cos_val * x_odd
        return torch.stack((out_even, out_odd), dim = -1).flatten(-2)
          
