# Training on Colab

The scripts/train_on_colab.sh script allows for running a training job on a google colab virtual machine with a GPU. If you have a Google AI subscription you get access to compute credits to use their GPUs. The subscription will also give you more storage space on Google Drive which is helpful for storing training runs and checkpoints.

The colab CLI is needed for this:
https://github.com/googlecolab/google-colab-cli

It is set up to mount your google drive so output files get saved there instead of in the ephemeral virtual machine.
