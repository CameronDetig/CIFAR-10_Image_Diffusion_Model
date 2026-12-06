---
datasets:
  - uoft-cs/cifar10
tags:
  - diffusion
  - class-conditioned
  - image-generation
---


# CIFAR-10 Class-Conditioned Diffusion Model

This model generates 32×32 images conditioned on one of the ten CIFAR-10
classes. The checkpoint contains the PyTorch weights for a class-conditioned
U-Net trained for 200 epochs.

GitHub Repo: https://github.com/CameronDetig/CIFAR-10_Image_Diffusion_Model

Project for ITCS 6156 Machine Learning course at UNC Charlotte (Fall 2025). Model trained Dec 2025.

## Usage

Download `CIFAR10_unet_200_epochs_inference.pth` and load it as a state
dictionary into `ClassConditionedUnet`. The model definition and sampling
code are in `space/app.py` in the source repository.


## Output Image Examples

Native image size (32x32)
| Car | Deer |
| :---: | :---: |
| <img src="images/car.webp" alt="Generated car"> | <img src="images/deer.webp" alt="Generated deer"> |
| <img src="images/horse.webp" alt="Generated horse"><br>Horse | <img src="images/truck.webp" alt="Generated truck"><br>Truck |

Enlarged image size (200x200)
| Car | Deer |
| :---: | :---: |
| <img src="images/car.webp" alt="Generated car" width="200"> | <img src="images/deer.webp" alt="Generated deer" width="200"> |
| <img src="images/horse.webp" alt="Generated horse" width="200"><br>Horse | <img src="images/truck.webp" alt="Generated truck" width="200"><br>Truck |



## HF Space

[Try it on the space here](https://huggingface.co/spaces/cameron-d/CIFAR-10_Diffusion_Model_Space)


![space ui](images/huggingface_space_UI.jpg)
