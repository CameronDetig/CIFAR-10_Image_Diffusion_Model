"""Utils for loading model weights for inference"""

import torch

from diffusion_model.model import ClassConditionedUnet
from diffusion_model.utils.device import get_device


def save_checkpoint_for_inference(filepath, model):
    """ Saves only the model's parameters for later inference. 
    
    Example Usage:
        save_checkpoint_for_inference("model_path", model)
    """

    # Save just the model state_dict
    torch.save(model.state_dict(), filepath)
    print(f"Checkpoint saved to {filepath}")

    

def load_checkpoint_for_inference(filepath, model_class=ClassConditionedUnet):
    """
    Initializes the model architecture and loads only the trained weights for inference.

    Args:
        filepath (str): The path to the saved checkpoint file.
        model_class: The neural network model.

    Returns:
        model

    Example Usage:
        loaded_model = load_checkpoint_for_inference("model_path", ClassConditionedUnet)
    """

    device = get_device()

    # Load the checkpoint file
    checkpoint = torch.load(filepath, map_location=device)

    # Instantiate the model with the correct architecture/arguments
    model = model_class()

    # Load the state dictionary into the model instance
    model.load_state_dict(checkpoint)

    # Move the model to the desired device (GPU/MPS/CPU)
    model.to(device)

    # Set the model to evaluation mode for inference
    model.eval()

    print(f"Checkpoint loaded from {filepath}")

    return model