"""Script for loading in the dataset"""

import torchvision
from torch.utils.data import ConcatDataset


def load_data():
    """Load the train and test CIFAR-10 dataset splits
    
    returns:
        dataset of images and labels"""

    # Download it here: https://cave.cs.toronto.edu/kriz/cifar.html
    # Save it to "~/Projects/CIFAR-10_Image_Diffusion_Model/datasets/cifar_10"
    # If the dataset already exists in that dir it will just load it
    cifar_train = torchvision.datasets.CIFAR10(root="~/Projects/CIFAR-10_Image_Diffusion_Model/datasets/cifar_10", 
                                            train=True, download=True, transform=torchvision.transforms.ToTensor())
    cifar_test = torchvision.datasets.CIFAR10(root="~/Projects/CIFAR-10_Image_Diffusion_Model/datasets/cifar_10", 
                                            train=False, download=True, transform=torchvision.transforms.ToTensor())

    # combine the training and test sets
    return ConcatDataset([cifar_train, cifar_test])
