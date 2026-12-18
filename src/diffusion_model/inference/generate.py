"""Functions to generate images."""

import torch

from diffusers import DDPMScheduler
from diffusion_model.utils.device import get_device
from diffusion_model.config import get_classes_list
from matplotlib import pyplot as plt
from tqdm.auto import tqdm # For console status bars

device = get_device()
classes_list = get_classes_list()

# Create a noise scheduler. probably need to have this be defined in the config yml?
noise_scheduler = DDPMScheduler(num_train_timesteps=1000, beta_schedule='squaredcos_cap_v2')

def generate_all_classes(model):
    """Generate one of each of the 10 image classes"""

    # Prepare random x to start from, plus some desired labels y
    x = torch.randn(10, 3, 32, 32).to(device)
    y = torch.tensor([i for i in range(10)]).to(device)

    # Sampling loop
    for i, t in tqdm(enumerate(noise_scheduler.timesteps)):

        # Get model prediction
        with torch.no_grad():
            residual = model(x, t, y)

        # Update sample with step
        x = noise_scheduler.step(residual, t, x).prev_sample

    # Show results in a grid with individual titles
    fig, axes = plt.subplots(1, 10, figsize=(20, 3))
    images = x.detach().cpu().clip(-1, 1) * 0.5 + 0.5

    for idx, (img, label) in enumerate(zip(images, y.cpu().numpy())):
        axes[idx].imshow(img.permute(1, 2, 0))
        axes[idx].set_title(f'{classes_list[label]}')
        axes[idx].axis('off')
    plt.tight_layout()
    plt.show()


def generate_image(model, label):
    """Generate a single image based on an input label."""

    # Prepare random x to start from, plus a tensor for the desired label y
    # num images, num channels, img width, img height
    x = torch.randn(1, 3, 32, 32).to(device)
    y = torch.tensor([label]).flatten().to(device)

    # Sampling loop
    for i, t in tqdm(enumerate(noise_scheduler.timesteps)):

        # Get model prediction
        with torch.no_grad():
            residual = model(x, t, y)

        # Update sample with step
        x = noise_scheduler.step(residual, t, x).prev_sample

    plt.figure(figsize=(4, 4))
    plt.imshow((x[0].detach().cpu().clip(-1, 1) * 0.5 + 0.5).permute(1, 2, 0))
    plt.axis('off')
    plt.show()

    return x