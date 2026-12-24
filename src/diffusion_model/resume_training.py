"""Script for resuming a training run from an existing checkpoint .pth file"""

import argparse
import logging
import torch
import shutil
from datetime import datetime
from pathlib import Path

from diffusion_model.training import checkpointing
from diffusion_model.training.train import train_unet
from diffusion_model.model import ClassConditionedUnet
from diffusion_model.utils.device import get_device
from diffusion_model import config

# Parser for the "--environment" argument that sets whether this is running locally or on colab
# defaults to local, set to "colab" if running on colab
parser = argparse.ArgumentParser(description="Argument for training environment")
parser.add_argument("--environment", type=str, default="local")
environment = parser.parse_args().environment

resume_checkpoint_path = config.get_resume_checkpoint_path()
resume_training_folder = resume_checkpoint_path.parent.parent
resume_num_epochs = config.get_num_epochs_to_add()

# Check that the subfolders exist
subfolders_list = ["checkpoints", "config", "generations", "logs"]
subfolders_dict = {} # A dict to hold 'dir name': 'dir path' pairs
for fol in subfolders_list:
    fol_dir = resume_training_folder / fol

    # Make sure the folder exists
    if fol_dir.is_dir():
        subfolders_dict[fol] = fol_dir
    else:
        raise NotADirectoryError(f"Directory doesn't exist: {fol_dir}")

# make a logger to save the logs to a file
cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
logging.basicConfig(level=logging.INFO, 
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(subfolders_dict["logs"]/f"{cur_time}_resume.log")])
logger = logging.getLogger(__name__)
logger.info("Resuming training run")
logger.info(f"Checkpoint to resume from: {resume_checkpoint_path}")
logger.info(f"Number of epochs to add: {resume_num_epochs}")


device = get_device()

# make the model
model = ClassConditionedUnet().to(device)
if config.get_model_compiled():
    # Compile the model for faster processing (linux only)
    model.compile()


model, optimizer, last_epoch, losses, loss_fn_name, noise_scheduler = checkpointing.load_checkpoint_for_training(filepath=resume_checkpoint_path, 
                                                                                                                        model=model, 
                                                                                                                        optimizer=config.build_optimizer(model))

# Save the resume.yml config file to the training run dir
ROOT = Path(__file__).resolve().parents[2]
shutil.copy(ROOT / "configs" / "resume.yml", subfolders_dict["config"]/f"resume_from_epoch_{last_epoch+1}.yml")


# enable faster matrix multiplication
torch.set_float32_matmul_precision('high')

# train the model
train_unet(model=model, 
           train_folder = resume_training_folder,
           train_dataloader = config.build_data_loader(environment=environment), 
           noise_scheduler = noise_scheduler, 
           optimizer = optimizer, 
           loss_fn_name = loss_fn_name, 
           losses = losses,
           num_epochs = config.get_num_epochs_to_add(),
           start_epoch = last_epoch + 1
)
