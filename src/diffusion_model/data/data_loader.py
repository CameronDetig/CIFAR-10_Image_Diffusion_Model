"""Script for loading in the dataset"""

import torchvision

from torch.utils.data import ConcatDataset
from diffusion_model.config import get_path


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
