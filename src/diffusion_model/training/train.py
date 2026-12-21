"""Code for running the model training"""

import torch
from tqdm.auto import tqdm

from diffusion_model.utils.device import get_device
from diffusion_model.inference import generate, model_loading
from diffusion_model.training import checkpointing


def train_unet(model, n_epochs, train_dataloader, noise_scheduler, optimizer, loss_fn, losses=[], start_epoch=1, model_name="CIFAR10_unet"):
    """Training loop for the unet model"""

    device = get_device()

    for epoch in range(start_epoch, n_epochs+1, 1):
        for x, y in tqdm(train_dataloader):

            # Get some data and prepare the corrupted version
            x = x.to(device) * 2 - 1 # Data on the GPU (mapped to (-1, 1))
            y = y.to(device)
            noise = torch.randn_like(x)
            timesteps = torch.randint(0, 999, (x.shape[0],)).long().to(device)
            noisy_x = noise_scheduler.add_noise(x, noise, timesteps)

            # Get the model prediction
            pred = model(noisy_x, timesteps, y) # Note that we pass in the labels y

            # Calculate the loss
            loss = loss_fn(pred, noise) # How close is the output to the noise

            # Backprop and update the params:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Store the loss for later
            losses.append(loss.item())

        # Print out the average of the last 100 loss values to get an idea of progress:
        avg_loss = sum(losses[-100:]) / 100
        print(f'Finished epoch {epoch}. Average of the last 100 loss values: {avg_loss:05f}')

        # every 10 epochs, save the model and generate a set of images to view progress
        if epoch % 10 == 0 or epoch == 1:
            checkpointing.save_checkpoint_for_training(model_name, model, optimizer, epoch, losses)
            model_loading.save_checkpoint_for_inference(model_name, model)
            generate.generate_all_classes(model)
