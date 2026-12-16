import numpy as np 
import torch

def get_batch(
    dataset, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.randint(0, dataset.size - context_length, (batch_size, 1))
    b = torch.arange(context_length)
    x = a + b
    y = x + 1
    return (x, y)


