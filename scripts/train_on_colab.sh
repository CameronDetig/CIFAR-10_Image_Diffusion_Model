#!/usr/bin/env bash
set -euo pipefail

SESSION="cifar-train"
GPU="T4"
REPO_URL="https://github.com/CameronDetig/CIFAR-10_Image_Diffusion_Model.git"
REPO_DIR="/content/repo"
PROJECT_DIR="/content/drive/MyDrive/CIFAR-10_Image_Diffusion_Model"

cleanup() {
    echo "Stopping Colab session ($SESSION)..."
    colab stop -s $SESSION || true
}
trap cleanup EXIT

echo "Starting Colab Session. GPU: $GPU"
colab new -s "$SESSION" --gpu "$GPU"

echo "Mouning Google Drive (follow interactive prompt)..."
colab drivemount -s "$SESSION" /content/drive

echo "Setting up uv"
colab ssh -s "$SESSION" -- "
    set -e
    if ! command -v uv >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    fi
    export PATH=\"\$HOME/.local/bin:\$PATH\"
"

echo "Cloning repo"
colab ssh -s "$SESSION" -- "
    mkdir -p '$PROJECT_DIR'
    git clone '$REPO_URL' '$REPO_DIR'
    git switch refactor
"
# remove the git switch refactor line above once that branch is merged into main

echo "Installing dependencies"
colab ssh -s "$SESSION" -- "
    cd '$REPO_DIR'
    uv sync
"

echo "Running training..."
colab ssh -s "$SESSION" -- "
    export PATH=\"\$HOME/.local/bin:\$PATH\"
    cd '$REPO_DIR'
    uv run python src/diffusion_model/run_training.py
"

echo "Training complete. Outputs saved to Google Drive under: $DRIVE_DIR"
