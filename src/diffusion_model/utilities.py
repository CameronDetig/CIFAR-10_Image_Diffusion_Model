"""General utilities"""

import torch
from torchinfo import summary


def get_device():
    if torch.cuda.is_available():
        # For GPU
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        # For Apple silicon
        return torch.device("mps")
    return torch.device("cpu")


def print_model_summary(model):
    """Print out information about the neural network architecture"""

    device = get_device()

    # Create sample inputs: x (images), t (timesteps), and class_labels
    sample_x = torch.randn(1, 3, 32, 32).to(device)
    sample_t = torch.tensor([500]).to(device)  # Example timestep
    sample_labels = torch.tensor([0]).to(device)  # Example class label
    
    print(summary(model, 
                  input_data=[sample_x, sample_t, sample_labels]))


def seconds_to_HMS(seconds):
    """Convert seconds into hours, minutes, seconds"""
    hours, remainder = divmod(seconds, 60*60)
    minutes, seconds_rem = divmod(remainder, 60)

    return hours, minutes, seconds_rem