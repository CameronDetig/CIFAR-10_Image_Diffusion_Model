# CIFAR-10 Image Diffusion Model

Scripts for training a small image diffusion model using the CIFAR-10 dataset, and a gradio UI for testing.

Project for ITCS 6156 Machine Learning course at UNC Charlotte (Fall 2025). Model trained Dec 2025.

Hugging Face Model Card: https://huggingface.co/cameron-d/CIFAR-10_Diffusion_Model
Try it out here! You may need to restart the space if it is asleep: https://huggingface.co/spaces/cameron-d/CIFAR-10_Diffusion_Model_Space

Based on Hugging Face's Diffusion Course: https://huggingface.co/learn/diffusion-course/en/unit2/3

Training dataset: CIFAR-10 https://www.cs.toronto.edu/~kriz/cifar.html


## Output Image Examples

Native image size (32x32)
| Car | Deer |
| :---: | :---: |
| <img src="model/images/car.webp" alt="Generated car"> | <img src="model/images/deer.webp" alt="Generated deer"> |
| <img src="model/images/horse.webp" alt="Generated horse"><br>Horse | <img src="model/images/truck.webp" alt="Generated truck"><br>Truck |

Enlarged image size (200x200)
| Car | Deer |
| :---: | :---: |
| <img src="model/images/car.webp" alt="Generated car" width="200"> | <img src="model/images/deer.webp" alt="Generated deer" width="200"> |
| <img src="model/images/horse.webp" alt="Generated horse" width="200"><br>Horse | <img src="model/images/truck.webp" alt="Generated truck" width="200"><br>Truck |


## HF Space

[Try it on the space here](https://huggingface.co/spaces/cameron-d/CIFAR-10_Diffusion_Model_Space)


![space ui](model/images/huggingface_space_UI.jpg)


## Project layout

- `CIFAR_10_diffusion_model_training.ipynb`: training notebook
- `space/`: the Hugging Face Space (Gradio app, model weights, Space config). On every push to `main` that changes this folder, a GitHub Action deploys it to the Space.
- `model/`: everything for the model page on Hugging Face https://huggingface.co/cameron-d/CIFAR-10_Diffusion_Model

To run the app locally:

```bash
pip install -r requirements.txt
python space/app.py
```

If using Windows with an NVIDIA GPU, the command above installs the CPU-only PyTorch. Run the following command to allow for GPU use.

```bash
pip install --force-reinstall --no-deps torch torchvision --index-url https://download.pytorch.org/whl/cu132
```


Utilizes a UNet architecture with four down and up blocks. Images are 32x32 pixels.

The model was trained for 200 epochs. The generated images are of mixed quality, but are generally recognizable as CIFAR-10 images. The "car" and "truck" classes perform the best, most likely due to the more rigid and predictable structure of these objects.

Future plans:
- Continue experimenting with larger, higher resolution datasets to try and achieve better results.
- Use CLIP to train a text-to-image model.