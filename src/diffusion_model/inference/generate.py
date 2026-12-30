"""Functions to generate images."""

import logging
import torch
import time

from pathlib import Path
from datetime import datetime

from diffusion_model import utilities
from diffusion_model import config
from matplotlib import pyplot as plt
from tqdm.auto import tqdm # For console status bars
from torchvision.utils import save_image

device = utilities.get_device()
classes_list = config.get_classes_list()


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

def generate_batch(model, noise_scheduler, output_dir, num_images=60, batch_size=20):
    """Batch generate many images."""

    start_time = time.perf_counter()

    # Set a minimum of one image per class
    if num_images < 10:
        num_images = 10

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # use an equal number of images per class. May be less than num_images passed in
    labels = torch.arange(10).repeat(num_images // 10)

    # Build list of the paths for each image file
    image_paths = []
    for i, label in enumerate(labels.tolist()):
        image_paths.append(output_dir / f"{i:05d}_{classes_list[label]}.png")

    # In case the batch generation was interrupted and restarted
    # Build list of image paths that haven't been generated yet
    missing = []
    for i, path in enumerate(image_paths):
        if not path.exists():
            missing.append(i)

    logger = logging.getLogger(__name__)
    logger.info(f"Number images requested: {len(labels)}, still left to generate: {len(missing)}")

    # If all the images already exist, just return
    if not missing:
        return

    # Loop through the missing images and generate them in batches
    for idx in torch.tensor(missing).split(batch_size):
        y = labels[idx].to(device)

        # Prepare random x to start from, plus some desired labels y
        x = torch.randn(len(idx), 3, 32, 32).to(device)

        # Generate the images
        x = sampling_loop(model, noise_scheduler, x, y)

        images = x.detach().cpu().clip(-1, 1)

        # Save out the images
        for i, image in zip(idx.tolist(), images):
            save_image(image, 
                        image_paths[i], 
                        normalize=True, 
                        value_range=(-1,1))

    total_time = time.perf_counter() - start_time
    hours, minutes, seconds = utilities.seconds_to_HMS(total_time)
    logger.info(f"Batch generation complete in {total_time:.2f} seconds. (hr: {hours:.0f}, min: {minutes:.0f}, sec: {seconds:.2f})")


def generate_all_classes(model, noise_scheduler, output_path):
    """Generate one of each of the 10 image classes.
    Outputs a compilation of the images using matplotlib"""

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
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def generate_image(model, noise_scheduler, label, output_path):
    """Generate a single image based on an input label.
    Outputs the image using torchvision.save_image"""

    # Prepare random x to start from, plus a tensor for the desired label y
    # num images, num channels, img width, img height
    x = torch.randn(1, 3, 32, 32).to(device)
    y = torch.tensor([label]).flatten().to(device)

    x = sampling_loop(model, noise_scheduler, x, y)

    image = x[0].detach().cpu().clip(-1, 1)
    save_image(image, 
               output_path, 
               normalize=True, 
               value_range=(-1,1))
