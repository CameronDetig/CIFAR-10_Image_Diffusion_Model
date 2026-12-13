"""View some samples from the dataset"""

import torchvision
import os
import yaml

from torch.utils.data import DataLoader
from matplotlib import pyplot as plt
from diffusion_model.data import data_loader
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
config = yaml.safe_load((ROOT / "configs" / "train.yml").read_text())

# build the path to the output directory
output_dir = ROOT / Path(os.getenv("OUTPUT_DIR", config["output_dir"])).expanduser()
output_dir.mkdir(parents=True, exist_ok=True)

dataset = data_loader.load_data()

classes_list = ['plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']

# Feed it into a dataloader
example_dataloader = DataLoader(dataset, batch_size=8, shuffle=True)

# View some random examples
x, y = next(iter(example_dataloader))
print('Input shape:', x.shape)
print('Labels:', y)
for label in y:
    print(classes_list[int(label)], end=", ")

# Plot images with their labels
fig, axes = plt.subplots(1, 8, figsize=(8, 1))
for ax, image, label in zip(axes.flat, x, y):
    ax.imshow(image.permute(1, 2, 0))
    ax.set_title(classes_list[int(label)])
    ax.axis("off")

fig.tight_layout()
# Save the images to the output directory
save_path = output_dir / "dataset_samples.png"
fig.savefig(save_path, dpi=150)
print("\nImage saved to: ", str(save_path))

# Number of images in the dataset
print("\nNumber of samples:", len(dataset))

# Get a single sample to check its shape
sample_image, sample_label = dataset[0]
print("Shape of a single image:", sample_image.shape, "\n")
