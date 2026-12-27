"""Generate a larger batch of images using an existing model file"""

import logging
from datetime import datetime
from pathlib import Path

from diffusion_model.inference.model_loading import load_checkpoint_for_inference
from diffusion_model.inference import generate
from diffusion_model import config

output_dir = config.get_path("outputs")
training_dir = config.get_path("training")
class_list = config.get_classes_list()

# make a logger
logging.basicConfig(level=logging.INFO, 
                    format="%(asctime)s | %(levelname)s | %(message)s")

training_run_folder = Path(training_dir) / "training_run_2025-12"
model_path = training_run_folder / "checkpoints" / "CIFAR10_unet_200_epochs_inference_v2.pth"

cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
batch_output_dir = training_run_folder / "generations" / f"batch_{model_path.stem}_{cur_time}"

model, noise_scheduler = load_checkpoint_for_inference(filepath=model_path)

generate.generate_batch(model, 
                        noise_scheduler, 
                        output_dir=batch_output_dir,
                        num_images=200,
                        batch_size=100)
