#!/bin/bash
# Stage 2 — 256 px, the full corpus: 50k -> 130k iterations on the real + synthetic mix, global batch 1024.
# About 70% synthetic and 30% real; a dense caption is used with probability P_DENSE.
#
#   data:  bash scripts/t2i/download_data.sh 2
#   run:   SRC=<stage 1 checkpoint> setsid bash scripts/t2i/stage2_mix_256.sh > logs/t2i-stage2.log 2>&1 &
#
# env: SRC (the stage 1 checkpoint, required the first time), RUN, MIX, P_DENSE, MAX_ITERS, GPU, MB
# The mix and caption ratio are the ones the published 130k checkpoint was trained with.
set -u
cd "$(dirname "$0")/../.."
STEPS=${STEPS:-50}
. scripts/t2i/recipe.sh

MIX=${MIX:-flux2m:0.3,journeydb:0.1,finet2i_syn_enhanced:0.1,finet2i_syn_original:0.1,megalith:0.27,sa1b:0.12,finet2i:0.01}

launch "${RUN:-t2i-stage2-mix}" \
    --data_mix "$MIX" --p_dense "${P_DENSE:-0.7}" --holdout exclude \
    --img_size 256 --noise_scale 1.0 \
    --max_iters "${MAX_ITERS:-130000}" --warmup_iters "${WARMUP_ITERS:-1000}" \
    --save_every 2500 --keep_every 25000 --preview_every 2500 --eval_every 25000
