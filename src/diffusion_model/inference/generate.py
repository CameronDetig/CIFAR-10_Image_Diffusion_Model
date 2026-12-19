"""Functions to generate images."""

import torch

from datetime import datetime

from diffusion_model.utils.device import get_device
from diffusion_model.config import get_path, get_classes_list
from matplotlib import pyplot as plt
from tqdm.auto import tqdm # For console status bars
from torchvision.utils import save_image

device = get_device()
classes_list = get_classes_list()


def sampling_loop(model, noise_scheduler, x, y):
    """Iteratively denoise the image(s) based on the noise schedule

    Args:
        model
        noise_scheduler
        x: the noisy images
        y: the labels
    
    Returns:
        The generated image(s)
    """

    # Sampling loop
    for i, t in tqdm(enumerate(noise_scheduler.timesteps)):

        # Get model prediction
        with torch.no_grad():
            residual = model(x, t, y)

        # Update sample with step
        x = noise_scheduler.step(residual, t, x).prev_sample

    return x


def generate_all_classes(model, noise_scheduler):
    """Generate one of each of the 10 image classes.
    Outputs a compilation of the images using matplotlib"""

    output_dir = get_path("output_dir")

    # Prepare random x to start from, plus some desired labels y
    x = torch.randn(10, 3, 32, 32).to(device)
    y = torch.tensor([i for i in range(10)]).to(device)

    x = sampling_loop(model, noise_scheduler, x, y)

    # Show results in a grid with individual titles
    fig, axes = plt.subplots(1, 10, figsize=(20, 3))
    images = x.detach().cpu().clip(-1, 1) * 0.5 + 0.5

    for idx, (img, label) in enumerate(zip(images, y.cpu().numpy())):
        axes[idx].imshow(img.permute(1, 2, 0)) # matplotlib expects (H, W, C)
        axes[idx].set_title(f'{classes_list[label]}')
        axes[idx].axis('off')

    plt.tight_layout()
    cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    fig.savefig(output_dir / f"generated_all_classes_{cur_time}.png", dpi=150)
    plt.close(fig)


def generate_image(model, noise_scheduler, label):
    """Generate a single image based on an input label.
    Outputs the image using torchvision.save_image"""

    output_dir = get_path("output_dir")

    # Prepare random x to start from, plus a tensor for the desired label y
    # num images, num channels, img width, img height
    x = torch.randn(1, 3, 32, 32).to(device)
    y = torch.tensor([label]).flatten().to(device)

    x = sampling_loop(model, noise_scheduler, x, y)

    cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    image = x[0].detach().cpu().clip(-1, 1)
    save_image(image, 
               output_dir / f"generated_{classes_list[int(label)]}_{cur_time}.png", 
               normalize=True, 
               value_range=(-1,1))
