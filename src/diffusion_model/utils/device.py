"""Get the device to use for trainin / inference"""

import torch

def get_device():
    if torch.cuda.is_available():
        # For GPU
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        # For Apple silicon
        return torch.device("mps")
    return torch.device("cpu")
