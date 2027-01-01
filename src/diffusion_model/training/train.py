"""Code for running the model training"""

import csv
import logging
import time
import torch
import mlflow
from tqdm.auto import tqdm
from matplotlib import pyplot as plt

from diffusion_model import config, utilities
from diffusion_model.inference import generate, model_loading
from diffusion_model.training import checkpointing


def train_unet(model, train_folder, train_dataloader, noise_scheduler, optimizer, loss_fn_name, losses, num_epochs, start_epoch=1):
    """Training loop for the unet model"""

    loss_fn = config.get_loss_function(loss_fn_name)

    device = utilities.get_device()
    logger = logging.getLogger(__name__)
    csv_path = train_folder/"logs"/f"losses_starting_at_epoch_{start_epoch}.csv"

    # MLflow Setup
    mlflow_dir = train_folder.parent/"mlflow"
    mlflow_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(mlflow_dir / 'mlflow.db').resolve()}")

    experiment_name = "cifar10-diffusion"
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(
            experiment_name,
            artifact_location = (mlflow_dir / "artifacts").resolve().as_uri()
        )
    mlflow.set_experiment(experiment_name)

    # make a losses csv file to save the training losses in
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "epoch", "loss"])

    cur_step = len(losses)
    end_epoch = start_epoch + num_epochs

    training_start_time = time.perf_counter()
    epoch_times = []
    epoch_losses = []

    with mlflow.start_run():
        for epoch in range(start_epoch, end_epoch, 1):
            epoch_start_time = time.perf_counter()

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
                mlflow.log_metric("loss/batch", losses[-1], len(losses)-1, synchronous=False) # Save the loss to mlflow


            epoch_time = time.perf_counter() - epoch_start_time
            epoch_times.append(epoch_time)
            hours, minutes, seconds = utilities.seconds_to_HMS(epoch_time)
            logger.info(f"Epoch time: {epoch_time:.2f} seconds. (hr: {hours:.0f}, min: {minutes:.0f}, sec: {seconds:.2f})")

            # Generate a chart of the loss values
            epoch_loss = sum(losses[-len(train_dataloader):]) / len(train_dataloader)
            epoch_losses.append(epoch_loss)
            # Write to mlflow
            mlflow.log_metric("avg_loss/epoch", epoch_loss, epoch)

            fig, ax = plt.subplots()
            ax.plot(range(start_epoch, epoch+1), epoch_losses, marker="o")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Average Loss")
            ax.set_yscale("log")
            fig.savefig(train_folder/"logs"/f"loss_chart_starting_at_epoch_{start_epoch}.png")
            plt.close(fig)

            # Print out the average of the last 100 loss values to get a visual to guage progress
            if len(losses) >= 100:
                avg_loss = sum(losses[-100:]) / 100
            else:
                avg_loss = sum(losses) / len(losses)

            logger.info(f'Average of the last 100 loss values: {avg_loss:05f}')

            # every 10 epochs and the last epoch, save the model and generate a set of images to view progress
            if epoch % 10 == 0 or epoch == end_epoch-1:
                checkpointing.save_checkpoint_for_training(filepath=train_folder/"checkpoints"/f"cifar_model_epoch_{epoch}.pth", 
                                                        model=model, 
                                                        optimizer=optimizer, 
                                                        current_epoch=epoch, 
                                                        losses=losses, 
                                                        loss_fn_name=loss_fn_name,
                                                        noise_scheduler=noise_scheduler)

                generate.generate_all_classes(model=model, 
                                            noise_scheduler=noise_scheduler, 
                                            output_path=train_folder/"generations"/f"generated_all_classes_epoch_{epoch}.png")

            # Write out all the losses from the last epoch to the csv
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

    training_time_seconds = time.perf_counter() - training_start_time
    hours, minutes, seconds = utilities.seconds_to_HMS(training_time_seconds)
    logger.info(f"Total training time: {training_time_seconds:.2f} seconds. (hr: {hours:.0f}, min: {minutes:.0f}, sec: {seconds:.2f})")
    logger.info(f"Average time per epoch: {(sum(epoch_times) / len(epoch_times)):.2f} seconds")
