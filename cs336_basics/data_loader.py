import numpy as np 
import torch

def get_batch(
    dataset, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    a = np.random.randint(0, dataset.size - context_length, (batch_size, 1))
    b = np.arange(context_length)
    idx = a + b
    x = torch.as_tensor(dataset[idx], dtype = torch.long, device = device)
    y = torch.as_tensor(dataset[idx + 1], dtype = torch.long, device = device)
    
    return (x, y)


