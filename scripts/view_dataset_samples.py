"""View some samples from the dataset"""

from datetime import datetime
from torch.utils.data import DataLoader
from matplotlib import pyplot as plt

from diffusion_model import config

dataset = config.load_data()
classes_list = config.get_classes_list()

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

cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# Save the images to the output directory
output_dir = config.get_path("outputs")
output_dir.mkdir(parents=True, exist_ok=True)
save_path = output_dir / f"dataset_samples_{cur_time}.png"
fig.savefig(save_path, dpi=150)
print("\nImage saved to: ", str(save_path))

# Number of images in the dataset
print("\nNumber of samples:", len(dataset))

# Get a single sample to check its shape
sample_image, sample_label = dataset[0]
print("Shape of a single image:", sample_image.shape, "\n")
