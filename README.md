# CIFAR-10 Image Diffusion Model

Scripts for training a small image diffusion model using the CIFAR-10 dataset, and a gradio UI for testing.

Originally a project for ITCS 6156 Machine Learning course at UNC Charlotte (Fall 2025) and later expanded upon.

Hugging Face Model Card: https://huggingface.co/cameron-d/CIFAR-10_Diffusion_Model
Try it out here! You may need to restart the space if it is asleep: https://huggingface.co/spaces/cameron-d/CIFAR-10_Diffusion_Model_Space

Takes reference from Hugging Face's Diffusion Course: https://huggingface.co/learn/diffusion-course/en/unit2/3

Training dataset: CIFAR-10 https://www.cs.toronto.edu/~kriz/cifar.html


## Output Image Examples

Native image size (32x32)
| Car | Deer |
| :---: | :---: |
| <img src="hf_model/images/car.webp" alt="Generated car"> | <img src="hf_model/images/deer.webp" alt="Generated deer"> |
| <img src="hf_model/images/horse.webp" alt="Generated horse"><br>Horse | <img src="hf_model/images/truck.webp" alt="Generated truck"><br>Truck |

Enlarged image size (200x200)
| Car | Deer |
| :---: | :---: |
| <img src="hf_model/images/car.webp" alt="Generated car" width="200"> | <img src="hf_model/images/deer.webp" alt="Generated deer" width="200"> |
| <img src="hf_model/images/horse.webp" alt="Generated horse" width="200"><br>Horse | <img src="hf_model/images/truck.webp" alt="Generated truck" width="200"><br>Truck |


## HF Space

[Try it on the space here](https://huggingface.co/spaces/cameron-d/CIFAR-10_Diffusion_Model_Space)


![space ui](hf_model/images/huggingface_space_UI.jpg)


## Project layout

- `hf_space/`: the Hugging Face Space (Gradio app, model weights, Space config). On every push to `main` that changes this folder, a GitHub Action deploys it to the Space.
- `hf_model/`: everything for the model page on Hugging Face https://huggingface.co/cameron-d/CIFAR-10_Diffusion_Model


Utilizes a UNet architecture with four down and up blocks. Images are 32x32 pixels.

The generated images are of mixed quality, but are generally recognizable as CIFAR-10 images. The "car" and "truck" classes perform the best, most likely due to the more rigid and predictable structure of these objects.
