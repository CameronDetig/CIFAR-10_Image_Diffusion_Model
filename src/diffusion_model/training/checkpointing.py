"""Utils for loading model weights for training"""

import torch

from diffusers import DDPMScheduler

from diffusion_model.utils.device import get_device
from diffusion_model import config


def save_checkpoint_for_training(filepath, model, optimizer, current_epoch, losses, loss_fn_name, noise_scheduler):
    """
    Saves the training state to a file.

    Args:
        filepath (str): The path to save the checkpoint file (e.g., 'checkpoint.pth')
        model (nn.Module): The PyTorch model instance
        optimizer (torch.optim.Optimizer): The optimizer instance
        current_epoch (int): The current epoch number
        losses (list[float]): The training losses
        loss_fn_name: name of the loss function used ("mse", "l1", etc)
        noise_scheduler: the noise scheduler configuration used

    Example Usage:
        save_checkpoint_for_training('model_path', net, optimizer, current_epoch, losses, loss_fn_name, noise_scheduler)
    """

    # build the checkpoint information
    checkpoint = {
        'last_epoch': current_epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_name': type(optimizer).__name__,
        'optimizer_state_dict': optimizer.state_dict(),
        'losses': losses,
        'loss_function_name': loss_fn_name,
        'noise_scheduler': dict(noise_scheduler.config)
    }

    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to: {filepath}")


def load_checkpoint_for_training(filepath, model):
    """
    Loads a saved checkpoint and resumes training state. 

    Args:
        filepath (str): The path to the saved checkpoint file
        model: The neural network model

    Returns:
        model, optimizer, epoch, losses, loss_fn_name, noise_scheduler

    Example Usage:
        net, optimizer, start_epoch, losses, loss_fn_name, noise_scheduler = load_checkpoint_for_training('model_path', model)
    """

    device = get_device()

    checkpoint = torch.load(filepath, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    # Use the optimizer_name loaded from the checkpoint to build the optimizer. 
    # The learning rate for it gets set by the load_state_dict
    optimizer = config.build_optimizer(model, optim_name=checkpoint["optimizer_name"])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    # Set the model to training mode
    model.train()

    last_epoch = checkpoint['last_epoch']
    losses = checkpoint['losses']
    loss_fn_name = checkpoint['loss_function_name']

    # build a noise scheduler based on the config loaded from the file
    noise_scheduler = DDPMScheduler.from_config(checkpoint['noise_scheduler'])

    print(f"Checkpoint loaded from {filepath}. Last Epoch: {last_epoch}")
    return model, optimizer, last_epoch, losses, loss_fn_name, noise_scheduler
