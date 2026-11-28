#!/bin/bash
# Stage 1 — 256 px, synthetic only: 50k iterations on the 2M FLUX.2-dev images with their generation prompts.
# Global batch 1024. This is the stage that trains from scratch; the next three continue from it.
#
#   data:  bash scripts/t2i/download_data.sh 1
#   run:   setsid bash scripts/t2i/stage1_256.sh > logs/t2i-stage1.log 2>&1 < /dev/null &
#
# env: RUN, GPU (h200 | h100), MB (per-GPU micro-batch), MAX_ITERS, DATA_ROOT, EXP_ROOT, EXTRA
set -u
cd "$(dirname "$0")/../.."
STEPS=${STEPS:-50}
. scripts/t2i/recipe.sh

launch "${RUN:-t2i-stage1-256}" \
    --data_mix flux2m:1.0 --p_dense "${P_DENSE:-0.6}" \
    --img_size 256 --noise_scale 1.0 \
    --max_iters "${MAX_ITERS:-50000}" \
    --save_every 2500 --keep_every 25000 --preview_every 2500 --eval_every 25000
