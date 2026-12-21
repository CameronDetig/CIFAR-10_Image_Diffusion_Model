"""Display model architecture"""

import torch
from torchinfo import summary

from diffusion_model.utils.device import get_device

def print_model_summary(model):
    """Print out information about the neural network architecture"""

    device = get_device()

    # Create sample inputs: x (images), t (timesteps), and class_labels
    sample_x = torch.randn(1, 3, 32, 32).to(device)
    sample_t = torch.tensor([500]).to(device)  # Example timestep
    sample_labels = torch.tensor([0]).to(device)  # Example class label
    
    print(summary(model, 
                  input_data=[sample_x, sample_t, sample_labels]))
