import os
import torch
from typing import IO, Any, BinaryIO

def load_checkpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    dict = torch.load(src)
    model.load_state_dict(dict["model"])
    optimizer.load_state_dict(dict["optimizer"])
    return dict["iteration"]
