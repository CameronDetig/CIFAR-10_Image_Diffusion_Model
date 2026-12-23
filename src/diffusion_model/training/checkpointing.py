"""Utils for loading model weights for training"""

import torch

from diffusers import DDPMScheduler
from diffusion_model.utils.device import get_device


def save_checkpoint_for_training(filepath, model, optimizer, current_epoch, losses, noise_scheduler):
    """
    Saves the training state to a file.

    Args:
        filepath (str): The path to save the checkpoint file (e.g., 'checkpoint.pth')
        model (nn.Module): The PyTorch model instance
        optimizer (torch.optim.Optimizer): The optimizer instance
        current_epoch (int): The current epoch number
        losses (list[float]): The training losses
        noise_scheduler: the noise scheduler configuration used

    Example Usage:
        save_checkpoint_for_training('model_path', net, optimizer, current_epoch, losses, noise_scheduler)
    """

    # build the checkpoint information
    checkpoint = {
        'last_epoch': current_epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': losses,
        'noise_scheduler': dict(noise_scheduler.config)
    }

    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to: {filepath}")


def load_checkpoint_for_training(filepath, model, optimizer):
    """
    Loads a saved checkpoint and resumes training state. 
    Caller must pass in an existing model and optimizer.

    Args:
        filepath (str): The path to the saved checkpoint file
        model: The neural network model
        optimizer (torch.optim.Optimizer): The same optimizer structure/class used for saving

    Returns:
        model, optimizer, epoch, losses, noise_scheduler

    Example Usage:
        net, optimizer, start_epoch, losses, noise_scheduler = load_checkpoint_for_training('model_path', model, optimizer)
    """

    device = get_device()

    checkpoint = torch.load(filepath, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Set the model to training mode
    model.train()

    epoch = checkpoint['last_epoch']
    losses = checkpoint['losses']

    # build a noise scheduler based on the config loaded from the file
    noise_scheduler = DDPMScheduler.from_config(checkpoint['noise_scheduler'])

    print(f"Checkpoint loaded from {filepath}. Last Epoch: {epoch}")
    return model, optimizer, epoch, losses, noise_scheduler
