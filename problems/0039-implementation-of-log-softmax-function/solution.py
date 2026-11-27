import torch
from typing import List

def log_softmax(scores: List[float]) -> torch.Tensor:
    """
    Compute the log-softmax of a 1D list of scores using PyTorch.
    Args:
        scores: list of floats
    Returns:
        torch.Tensor of log-softmax values
    """
    # Your code here
    x = torch.tensor(scores, dtype=torch.float32)
    x = x - torch.max(x)
    exp_x = torch.exp(x)
    return x-torch.log(torch.sum(exp_x))
