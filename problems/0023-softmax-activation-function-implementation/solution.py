import torch
import torch.nn.functional as F

def softmax(scores: list[float]) -> list[float]:
    """
    Compute the softmax activation function using PyTorch's built-in API.
    Input:
      - scores: list of floats (logits)
    Returns:
      - list of floats representing the softmax probabilities.
    """
    # Your implementation here
    x = torch.tensor(scores, dtype=torch.float32)
    x = x - torch.max(x)
    exp_x = torch.exp(x)
    return (exp_x/torch.sum(exp_x)).tolist()
