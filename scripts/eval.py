"""Script for evaluating outputs from the model"""

from datetime import datetime
import logging
from pathlib import Path

from diffusion_model.eval import FID

images_dir = "C:/Users/Cameron/Projects/CIFAR-10_Image_Diffusion_Model/training/training_run_2025-12/generations/batch_CIFAR10_unet_200_epochs_inference_v2_2026-12-27_13-55-56"

log_output_dir = Path("C:/Users/Cameron/Projects/CIFAR-10_Image_Diffusion_Model/training/training_run_2025-12/logs")

cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# make a logger to save the logs to a file
logging.basicConfig(level=logging.INFO, 
                    format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(log_output_dir / f"evaluation_{cur_time}.log")])
logger = logging.getLogger(__name__)

FID.calculate_FID(num_samples=200, generated_images_dir=images_dir)
