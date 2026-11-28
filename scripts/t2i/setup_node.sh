#!/bin/bash
# Prepare a machine for text-to-image training: the Python environment and the frozen encoders.
# Reruns skip what is already there. The data is downloaded per stage by scripts/t2i/download_data.sh.
#
#   bash scripts/t2i/setup_node.sh      (a few minutes)
#
# env: SSD (where the environment and the caches live, /mnt/localssd by default)
set -eu
SSD=${SSD:-/mnt/localssd}
export PATH=$HOME/.local/bin:$PATH
ENV=$SSD/envs/t2i
export UV_CACHE_DIR=$SSD/.cache/uv HF_HOME=${HF_HOME:-$SSD/.cache/huggingface} XDG_CACHE_HOME=${XDG_CACHE_HOME:-$SSD/.cache}
mkdir -p $SSD/envs $SSD/data $XDG_CACHE_HOME/torch/hub ~/.cache
[ -e ~/.cache/torch ] || ln -s $XDG_CACHE_HOME/torch ~/.cache/torch
[ -e ~/.cache/torch/hub ] || ln -s $XDG_CACHE_HOME/torch/hub ~/.cache/torch/hub

env_setup() {
    [ -x $ENV/bin/python ] && $ENV/bin/python -c "import torch, transformers, fla" 2>/dev/null && return
    uv venv --python 3.10 $ENV
    uv pip install --python $ENV/bin/python torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
    uv pip install --python $ENV/bin/python numpy==2.2.6 scipy==1.15.3 einops==0.8.1 timm==0.9.12 safetensors==0.8.0 \
        webdataset==0.2.111 braceexpand==0.1.7 wandb==0.25.0 tensorboard==2.11.2 pillow==12.2.0 opencv-python-headless==4.11.0.86 \
        accelerate py-spy setuptools pyarrow "transformers>=5.0,<6" flash-linear-attention \
        "torch-fidelity @ git+https://github.com/LTH14/torch-fidelity.git@bfe72b995473e4fee9351705d7b005f17442a4ca"
}

models_setup() {
    uvx --from huggingface_hub hf download Qwen/Qwen3.5-4B > /dev/null
    uvx --from huggingface_hub hf download Qwen/Qwen3-0.6B > /dev/null
    [ -d ~/.cache/torch/hub/facebookresearch_dinov2_main ] || \
        $ENV/bin/python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')" > /dev/null
    echo "models ready"
}

env_setup
models_setup
echo "node ready -- now: bash scripts/t2i/download_data.sh 1"
