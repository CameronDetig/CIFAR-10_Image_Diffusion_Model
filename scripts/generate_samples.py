"""Generate some image examples using an existing model file"""

from datetime import datetime
from pathlib import Path
from diffusion_model.inference.model_loading import load_checkpoint_for_inference
from diffusion_model.inference.generate import generate_all_classes, generate_image
from diffusion_model.config import get_path, get_classes_list

output_dir = get_path("output_dir")
training_dir = get_path("training_dir")
class_list = get_classes_list()

model_path = Path(training_dir) / "training_run_2025-12" / "checkpoints" / "CIFAR10_unet_200_epochs_inference_v2.pth"
model, noise_scheduler = load_checkpoint_for_inference(filepath=model_path)

# build the file paths
cur_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

label = 1 # car
generate_image(model, noise_scheduler, label, 
               output_path=output_dir/f"generated_image_{class_list[label-1]}_{cur_time}.png")

generate_all_classes(model, noise_scheduler, 
                     output_path=output_dir/f"generated_all_classes_{cur_time}.png")
