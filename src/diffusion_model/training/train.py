"""Code for running the model training"""

import csv
import logging
import time
import torch
from tqdm.auto import tqdm

from diffusion_model import config
from diffusion_model.utils.device import get_device
from diffusion_model.inference import generate, model_loading
from diffusion_model.training import checkpointing


def train_unet(model, train_folder, train_dataloader, noise_scheduler, optimizer, loss_fn_name, losses, num_epochs, start_epoch=1):
    """Training loop for the unet model"""

    loss_fn = config.get_loss_function(loss_fn_name)

    device = get_device()
    logger = logging.getLogger(__name__)
    csv_path = train_folder/"logs"/f"losses_starting_at_epoch_{start_epoch}.csv"

    # make a losses csv file to save the training losses in
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", "loss"])

    cur_step = len(losses)
    end_epoch = start_epoch + num_epochs

    training_start_time = time.perf_counter()

    for epoch in range(start_epoch, end_epoch, 1):
        for x, y in tqdm(train_dataloader, ncols=100):

            # Get some data and prepare the corrupted version
            x = x.to(device) * 2 - 1 # Data on the GPU (mapped to (-1, 1))
            y = y.to(device)
            noise = torch.randn_like(x)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (x.shape[0],), device=device)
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

        # Print out the average of the last 100 loss values to get an idea of progress
        if len(losses) >= 100:
            avg_loss = sum(losses[-100:]) / 100
        else:
            avg_loss = sum(losses) / len(losses)
        logger.info(f'Finished epoch {epoch}. Average of the last 100 loss values: {avg_loss:05f}')

        # every 10 epochs and the first / last epoch, save the model and generate a set of images to view progress
        if epoch % 10 == 0 or epoch == start_epoch or epoch == end_epoch-1:
            checkpointing.save_checkpoint_for_training(filepath=train_folder/"checkpoints"/f"cifar_model_epoch_{epoch}.pth", 
                                                       model=model, 
                                                       optimizer=optimizer, 
                                                       current_epoch=epoch, 
                                                       losses=losses, 
                                                       loss_fn_name=loss_fn_name,
                                                       noise_scheduler=noise_scheduler)

            generate.generate_all_classes(model=model, noise_scheduler=noise_scheduler, output_path=train_folder/"generations"/f"generated_all_classes_epoch_{epoch}.png")

        # Write out all the losses from the last epoch
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            for i in range(cur_step, len(losses)):
                writer.writerow([i, epoch, round(losses[i], 6)]) # round to 6 decimal places
            cur_step = len(losses)

    # At the end of training, save out the inference version of the model that just doesn't include the optimizer info to keep the file small
    model_loading.save_checkpoint_for_inference(filepath=train_folder/"checkpoints"/f"cifar_model_inference_epoch_{epoch}.pth", 
                                                model=model, 
                                                current_epoch=epoch, 
                                                losses=losses, 
                                                noise_scheduler=noise_scheduler)

    training_time = time.perf_counter() - training_start_time
    logger.info(f"Total training time: {training_time}")
    logger.info(f"Average time per epoch: {training_time / num_epochs}")
