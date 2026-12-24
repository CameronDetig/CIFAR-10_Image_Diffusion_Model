#!/usr/bin/env bash
# Need to push changes to github first before running this 
# as it will clone the repo onto the virtual machine.

# Can pass in the name of the GPU type you want to use (defaults to T4)
# Usage:
# ./scripts/train_on_colab.sh T4

# Make the script stop on errors instead of continuing
set -euo pipefail

# Don't convert paths to windows style, keep unix style
export MSYS_NO_PATHCONV=1

SESSION="cifar-train"
GPU="${1:-T4}"
REPO_URL="https://github.com/CameronDetig/CIFAR-10_Image_Diffusion_Model.git"
REPO_DIR="/content/repo"
PROJECT_DIR="/content/drive/MyDrive/CIFAR-10_Image_Diffusion_Model"

cleanup() {
    echo "Stopping Colab session ($SESSION)..."
    colab stop -s $SESSION || true
    
    # Check to make sure nothing is still running
    colab sessions || true
}
# Whenever the script exits, run the cleanup function
trap cleanup EXIT

echo "Starting Colab Session. GPU: $GPU"
colab new -s "$SESSION" --gpu "$GPU"

echo "Mouning Google Drive (follow interactive prompt)..."
colab drivemount -s "$SESSION" /content/drive
colab ssh -s "$SESSION" -- "mountpoint -q /content/drive" || { echo "Drive is not mounted, aborting."; exit 1; }

echo "Setting up uv"
# colab ssh -s "$SESSION" -- "
#     set -e
#     if ! command -v uv >/dev/null 2>&1; then
#         curl -LsSf https://astral.sh/uv/install.sh | sh
#     fi
# "
colab ssh -s "$SESSION" -- "
    set -eo pipefail
    curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
    command -v uv
    uv --version
"

echo "Cloning repo"
colab ssh -s "$SESSION" -- "
    mkdir -p '$PROJECT_DIR'
    git clone --branch refactor '$REPO_URL' '$REPO_DIR'
"
# remove the "--branch refactor" above once that branch is merged into main

echo "Installing dependencies"
colab ssh -s "$SESSION" -- "
    cd '$REPO_DIR'
    uv sync
"

echo "Running training..."
colab ssh -s "$SESSION" -- "
    cd '$REPO_DIR'
    uv run python src/diffusion_model/run_training.py --environment colab
"

echo "Training complete. Outputs saved to Google Drive under: $PROJECT_DIR"
