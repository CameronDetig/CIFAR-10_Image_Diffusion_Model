"""Central point for loading information from configs/ files."""

import yaml

from diffusers import DDPMScheduler
from pathlib import Path

# Load the config file
ROOT = Path(__file__).resolve().parents[2]
config = yaml.safe_load((ROOT / "configs" / "train.yml").read_text())


def get_path(key: str) -> Path:
    """Return the config defined path for the requested key."""

    directory = Path(config[key]).expanduser()
    directory.mkdir(parents=True, exist_ok=True)

    return directory

def get_noise_scheduler():
    """Build a noise scheduler to be used for training"""
    return DDPMScheduler(num_train_timesteps=config["noise_scheduler.num_train_timesteps"], 
                         beta_schedule=config["noise_scheduler.beta_schedule"])



def get_classes_list():

    return config["classes_list"]
