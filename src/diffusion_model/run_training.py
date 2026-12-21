"""Script for starting a training run"""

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
subfolders = ["checkpoints", "config", "generations", "logs"]
for fol in subfolders:
    fol_dir = training_dir / fol
    fol_dir.mkdir(parents=True, exist_ok=True)


ROOT = Path(__file__).resolve().parents[2]
shutil.copy(ROOT / "configs" / "train.yml", training_dir / "config")


device = get_device()

# Make compiled model for faster processing
model = torch.compile(ClassConditionedUnet().to(device))

# enable faster matrix multiplication
torch.set_float32_matmul_precision('high')

# list to keep track of loss values during training
losses = []



# train the model
# train_unet(model, 
#            n_epochs = config.get_num_epochs(),
#            train_dataloader = config.build_data_loader(), 
#            noise_scheduler = config.build_noise_scheduler(), 
#            optimizer = config.get_optimizer(model), 
#            loss_fn = config.get_loss_function(), 
#            losses = losses)
