"""Use FID (Frechet Inception Distance) to evaluate how well generated 
images match the distribution from the training data."""

import logging
import torchvision
from pathlib import Path
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torch_fidelity.utils import create_feature_extractor

from diffusion_model import config, utilities


class GeneratedDataset(Dataset):
    def __init__(self, folder):
        self.paths = sorted(Path(folder).glob("*.png"))
        self.class_list = config.get_classes_list()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        # Open the image and take just the "RGB" channels
        image = Image.open(self.paths[i]).convert("RGB")

        class_name = self.paths[i].stem.split("_")[1]
        class_num = self.class_list.index(class_name)

        # Convert to tensor and return as a tuple with the class digit
        return (torchvision.transforms.PILToTensor()(image), class_num)


def extract_features(dataset, inception_model, device, batch_size=50):

    dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=False)

    features = []
    with torch.no_grad():
        for x, _ in dataloader:
            x = x.to(device)
            batch_features = inception_model(x)[0]
            features.append(batch_features.cpu())

    # join the list of features together along dimension 0
    return torch.cat(features)


def compute_statistics(features):

    # extra precision helps for later processing
    features = features.double()

    # calculate the average values of each embedding digit
    mu = torch.mean(features, dim=0)

    # calculate the covariance
    sigma = torch.cov(features.T)

    # avg, covariance
    return mu, sigma


def frechet_distance(real_mu, real_sigma, generated_mu, generated_sigma):

    mean_term = ((real_mu - generated_mu) ** 2).sum()

    real_trace = torch.trace(real_sigma)
    generated_trace = torch.trace(generated_sigma)

    # eigenvalues of the product of the two covariances
    eigenvalues = torch.linalg.eigvals(real_sigma @ generated_sigma)

    # measures how much the two shapes agree
    # drop the imaginary rounding noise, clip tiny negatives, then sum the roots
    sqrt_term = eigenvalues.real.clamp(min=0).sqrt().sum()

    fid = mean_term + real_trace + generated_trace - 2 * sqrt_term
    return fid.item()


def calculate_FID(num_samples, generated_images_dir):

    logger = logging.getLogger(__name__)

    logger.info(f"Folder of images to be used: {generated_images_dir}")

    real_dataset = Subset(config.load_data(img_transform=torchvision.transforms.PILToTensor()), range(num_samples))
    generated_dataset = GeneratedDataset(generated_images_dir)

    logger.info(f"Real dataset length: {len(real_dataset)}, generated dataset length: {len(generated_dataset)}")

    # Each data sample is stored in a tuple of (image, class)
    real_image = real_dataset[0][0]
    generated_image = generated_dataset[0][0]
    logger.info(f"Real dataset image shape: {real_image.shape}, generated dataset image shape: {generated_image.shape}")

    device = utilities.get_device()
    # Load the inception model from torch_fidelity
    extractor = create_feature_extractor("inception-v3-compat", ["2048"]).to(device)

    real_features = extract_features(real_dataset, inception_model=extractor, device=device)
    generated_features = extract_features(generated_dataset, inception_model=extractor, device=device)

    logger.info(f"Real features shape: {real_features.shape}")
    logger.info(f"Generated features shape: {generated_features.shape}")

    real_mu, real_sigma = compute_statistics(real_features)
    generated_mu, generated_sigma = compute_statistics(generated_features)

    logger.info(f"Real mu shape: {real_mu.shape}, sigma shape: {real_sigma.shape}")
    logger.info(f"Generated mu shape: {generated_mu.shape}, sigma shape: {generated_sigma.shape}")

    fid = frechet_distance(real_mu, real_sigma, generated_mu, generated_sigma)

    logger.info(f"FID score real vs generated on {num_samples} samples: {fid:06f}")
