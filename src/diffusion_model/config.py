"""Central point for loading information from configs/ files."""

import torchvision
import yaml
from diffusers import DDPMScheduler
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader


# Load the config file
ROOT = Path(__file__).resolve().parents[2]
config = yaml.safe_load((ROOT / "configs" / "train.yml").read_text())


def get_path(key: str) -> Path:
    """Return the config defined path for the requested key."""

    directory = Path(config[key]).expanduser()
    directory.mkdir(parents=True, exist_ok=True)

    return directory


def build_noise_scheduler():
    """Build a noise scheduler to be used for training"""
    return DDPMScheduler(num_train_timesteps=config["noise_scheduler"]["num_train_timesteps"], 
                         beta_schedule=config["noise_scheduler"]["beta_schedule"])


def get_classes_list():
    return config["classes_list"]


def get_model_compiled():
    return config["model_compiled"]


def load_data():
    """Load the train and test CIFAR-10 dataset splits

    Available here: https://cave.cs.toronto.edu/kriz/cifar.html
    Save it to "~/Projects/CIFAR-10_Image_Diffusion_Model/datasets/cifar_10"
    
    returns:
        dataset of images and labels"""

    cifar_10_dir = get_path("dataset_dir") / "cifar_10"

    # If the dataset already exists in that dir it will just load it
    cifar_train = torchvision.datasets.CIFAR10(root=cifar_10_dir, 
                                            train=True, download=True, transform=torchvision.transforms.ToTensor())
    cifar_test = torchvision.datasets.CIFAR10(root=cifar_10_dir, 
                                            train=False, download=True, transform=torchvision.transforms.ToTensor())

    # combine the training and test sets
    return ConcatDataset([cifar_train, cifar_test])


def build_data_loader():
    """Load the dataset and return a DataLoader object using the settings from the config."""
    dataset = load_data()

    return DataLoader(dataset, batch_size=config["dataloader"]["batch_size"], shuffle=config["dataloader"]["shuffle"])


def get_loss_function():
    loss_functions = {
        "mse": nn.MSELoss(),
        "l1": nn.L1Loss()
    }
    return loss_functions[config["loss_function"]]


def build_optimizer(model):
    optimizers = {
        "adam": torch.optim.Adam,
        "sgd": torch.optim.SGD
    }

    optim_class = optimizers[config["optimizer"]["name"]]

    return optim_class(model.parameters(), lr=config["optimizer"]["learning_rate"])

def get_num_epochs():
    return config["num_epochs"]


