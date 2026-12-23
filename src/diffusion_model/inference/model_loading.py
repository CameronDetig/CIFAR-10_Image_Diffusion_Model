"""Utils for loading model weights for inference"""

import torch

from diffusers import DDPMScheduler
from diffusion_model.model import ClassConditionedUnet
from diffusion_model.utils.device import get_device


def save_checkpoint_for_inference(filepath, model, current_epoch, losses, noise_scheduler):
    """ Saves the model's weights and metadata for later inference. 
    
    Example Usage:
        save_checkpoint_for_inference("model_path", model, current_epoch, losses, noise_scheduler)
    """

    # build the checkpoint information
    checkpoint = {
        'last_epoch': current_epoch,
        'model_state_dict': model.state_dict(),
        # leaving out optimizer_state_dict to keep the inference file smaller
        'losses': losses,
        'noise_scheduler': dict(noise_scheduler.config)
    }

    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to: {filepath}")

    

def load_checkpoint_for_inference(filepath, model_class=ClassConditionedUnet):
    """
    Initializes the model architecture and loads only the trained weights for inference.

    Args:
        filepath (str): The path to the saved checkpoint file.
        model_class: The neural network model.

    Returns:
        model, noise_scheduler

    Example Usage:
        loaded_model, noise_scheduler = load_checkpoint_for_inference("<model_path>", ClassConditionedUnet)
    """

    device = get_device()

    # Load the checkpoint file
    checkpoint = torch.load(filepath, map_location=device)

    # Instantiate the model with the correct architecture/arguments
    model = model_class()

    # Load the state dictionary into the model instance
    model.load_state_dict(checkpoint['model_state_dict'])

    # Move the model to the desired device (GPU/MPS/CPU)
    model.to(device)

    # Set the model to evaluation mode for inference
    model.eval()

    # build a noise scheduler based on the config loaded from the file
    noise_scheduler = DDPMScheduler.from_config(checkpoint['noise_scheduler'])

    print(f"Checkpoint loaded from {filepath}")

    return model, noise_scheduler