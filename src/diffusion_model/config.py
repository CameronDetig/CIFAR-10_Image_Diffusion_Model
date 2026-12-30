"""Central point for loading information from configs/ files."""

import torchvision
import yaml
from diffusers import DDPMScheduler
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset


# Load the config file
ROOT = Path(__file__).resolve().parents[2]
config_train = yaml.safe_load((ROOT / "configs" / "train.yml").read_text())
config_resume = yaml.safe_load((ROOT / "configs" / "resume.yml").read_text())

# -------------- train.yml config settings -----------
def get_path(key: str, environment = "local") -> Path:
    """Return the config defined path for the requested key."""

    try:
        prefix = config_train["environment"][environment]
    except:
        raise ValueError(f"environment '{environment}' not found in the config file.")

    if key not in config_train["subfolders"]:
        raise ValueError(f"subfolder '{key}' not found in the config file.")

    # Build the full directory path
    directory = Path(prefix + "/" + config_train["project_directory"] + "/" + key).expanduser()
    directory.mkdir(parents=True, exist_ok=True)

    return directory


def build_noise_scheduler():
    """Build a noise scheduler to be used for training"""
    return DDPMScheduler(num_train_timesteps=config_train["noise_scheduler"]["num_train_timesteps"], 
                         beta_schedule=config_train["noise_scheduler"]["beta_schedule"])


def get_classes_list():
    return config_train["classes_list"]


def get_model_compiled():
    return config_train["model_compiled"]


def load_data(environment = "local", img_transform=torchvision.transforms.ToTensor()):
    """Load the train and test CIFAR-10 dataset splits

    Available here: https://cave.cs.toronto.edu/kriz/cifar.html
    Save it to "~/Projects/CIFAR-10_Image_Diffusion_Model/datasets/cifar_10"

    img_transform defines how the images are loaded in.
        ToTensor maps pixel values to 0-1
        PILToTensor maps pixel values to 0-255
    
    returns:
        dataset of images and labels"""

    cifar_10_dir = get_path("datasets", environment=environment) / "cifar_10"

    # If the dataset already exists in that dir it will just load it
    cifar_train = torchvision.datasets.CIFAR10(root=cifar_10_dir, 
                                               train=True, download=True, transform=img_transform)
    cifar_test = torchvision.datasets.CIFAR10(root=cifar_10_dir, 
                                              train=False, download=True, transform=img_transform)

    # combine the training and test sets
    return ConcatDataset([cifar_train, cifar_test])


def build_data_loader(environment = "local"):
    """Load the dataset and return a DataLoader object using the settings from the config."""
    dataset = load_data(environment)

    # If True, only use a small number of training samples instead of the full dataset
    if config_train["dataloader"]["small_testing_set"]:
        dataset = Subset(dataset, range(512))

    return DataLoader(dataset, batch_size=config_train["dataloader"]["batch_size"], shuffle=config_train["dataloader"]["shuffle"])


def get_loss_function_name():
    """Return just the plain text name of the loss function."""
    return config_train["loss_function"]


def get_loss_function(loss_function_name = config_train["loss_function"]):
    """Build the loss function

    Default to the loss function defined in the train.yml, 
    but can also be passed a loss function name instead."""

    loss_functions = {
        "mse": nn.MSELoss(),
        "l1": nn.L1Loss()
    }
    return loss_functions[loss_function_name]


def build_optimizer(model, optim_name=config_train["optimizer"]["name"]):
    optimizers = {
        "Adam": torch.optim.Adam,
        "SGD": torch.optim.SGD
    }

    optim_class = optimizers[optim_name]

    return optim_class(model.parameters(), lr=config_train["optimizer"]["learning_rate"])

def get_num_epochs():
    return int(config_train["num_epochs"])


# -------------- resume.yml config settings -----------
def get_resume_checkpoint_path() -> Path:
    """Return the config defined path for the checkpoint to resume from"""

    checkpoint_path = Path(config_resume["checkpoint_to_resume_from"]).expanduser()

    # If file doesn't exist, throw error
    if checkpoint_path.is_file() == False:
        raise FileNotFoundError(f"File doesn't exist: {checkpoint_path}")

    return checkpoint_path

def get_num_epochs_to_add():
    return int(config_resume["num_epochs_to_add"])
