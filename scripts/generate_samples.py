"""Generate some image examples using an existing model file"""

from pathlib import Path
from diffusion_model.inference.model_loading import load_checkpoint_for_inference
from diffusion_model.inference.generate import generate_all_classes, generate_image
from diffusion_model.config import get_path

training_dir = get_path("training_dir")
model_path = Path(training_dir) / "CIFAR10_unet_200_epochs_inference_v2.pth"
model, noise_scheduler = load_checkpoint_for_inference(filepath=model_path)

label = 1 # car
generate_image(model, noise_scheduler, label)

generate_all_classes(model, noise_scheduler)
