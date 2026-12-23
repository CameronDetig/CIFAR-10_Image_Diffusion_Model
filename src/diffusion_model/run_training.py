"""Script for starting a training run"""

import logging
import torch
import shutil
from datetime import datetime
from pathlib import Path

from diffusion_model.training.train import train_unet
from diffusion_model.model import ClassConditionedUnet
from diffusion_model.utils.device import get_device
from diffusion_model import config

# Make a folder for the training run's files
cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
training_dir = config.get_path("training_dir") / f"training_run_{cur_time}"
training_dir.mkdir(parents=True, exist_ok=False)

# Create the subfolders
subfolders_list = ["checkpoints", "config", "generations", "logs"]
subfolders_dict = {} # A dict to hold 'dir name': 'dir path' pairs
for fol in subfolders_list:
    fol_dir = training_dir / fol
    fol_dir.mkdir(parents=True, exist_ok=True)
    subfolders_dict[fol] = fol_dir

# make a logger to save the logs to a file
logging.basicConfig(level=logging.INFO, 
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(subfolders_dict["logs"]/"train.log")])
logger = logging.getLogger(__name__)
logger.info("Starting training run")

# Save the train.yml config file to the training run dir
ROOT = Path(__file__).resolve().parents[2]
shutil.copy(ROOT / "configs" / "train.yml", subfolders_dict["config"])


device = get_device()

if config.get_model_compiled():
    # Make compiled model for faster processing (linux only)
    model = torch.compile(ClassConditionedUnet().to(device))
else:
    # Make standard version of model
    model = ClassConditionedUnet().to(device)

# enable faster matrix multiplication
torch.set_float32_matmul_precision('high')

# list to keep track of loss values during training
losses = []

# train the model
train_unet(model, 
           num_epochs = config.get_num_epochs(),
           train_dataloader = config.build_data_loader(), 
           noise_scheduler = config.build_noise_scheduler(), 
           optimizer = config.build_optimizer(model), 
           loss_fn = config.get_loss_function(), 
           train_folder = training_dir,
           losses = losses
)
