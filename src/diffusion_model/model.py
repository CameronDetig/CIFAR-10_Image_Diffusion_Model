"""Model definition"""

import torch
import torchvision
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.data import ConcatDataset
from diffusers import DDPMScheduler, UNet2DModel
from matplotlib import pyplot as plt
from tqdm.auto import tqdm

device = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Using device: {device}')



class ClassConditionedUnet(nn.Module):
  def __init__(self, num_classes=10, class_emb_size=4):
    super().__init__()

    # The embedding layer will map the class label to a vector of size class_emb_size
    self.class_emb = nn.Embedding(num_classes, class_emb_size)

    # Unconditional UNet with extra input channels to accept the class embedding conditioning
    self.model = UNet2DModel(
        sample_size=32,           # the target image resolution
        in_channels=3 + class_emb_size, # (R, G, B) Plus additional input channels for class conditioning
        out_channels=3,           # the number of output channels
        layers_per_block=2,       # how many ResNet layers to use per UNet block
        block_out_channels=(128, 256, 256, 512), 
        down_block_types=(
            "DownBlock2D",        # a regular ResNet downsampling block
            "AttnDownBlock2D",    # a ResNet downsampling block with spatial self-attention
            "AttnDownBlock2D",
            "AttnDownBlock2D",
            ),
        up_block_types=(
            "AttnUpBlock2D",
            "AttnUpBlock2D",
            "AttnUpBlock2D",      # a ResNet upsampling block with spatial self-attention
            "UpBlock2D",          # a regular ResNet upsampling block
            ),
    )

  def forward(self, x, t, class_labels):
    """
    The models' forward pass function. Predict one denoising step.

    Args: 
      x = batch of training samples. Shape (bs, 3, 32, 32)
      t = denoising timestep
      class_labels = labels for the images in the batch

    Returns:
      predicted images for the timestep
    """

    # batch size, channels, height, width
    bs, ch, h, w = x.shape

    # Map the class labels to their embeddings
    class_cond = self.class_emb(class_labels) 

    # Add the spatial dimensions. Is now (bs, 4, 1, 1)
    class_cond = class_cond.view(bs, class_cond.shape[1], 1, 1)

    # Broadcast over all pixels. Is now (bs, 4, 32, 32)
    class_cond = class_cond.expand(bs, class_cond.shape[1], h, w)
    
    # Concatenate the image and class tensors. Is now (bs, 7, 32, 32)
    net_input = torch.cat((x, class_cond), 1)

    # Feed this to the UNet alongside the timestep and return the prediction
    return self.model(sample=net_input, timestep=t).sample # (bs, 3, 32, 32)
  