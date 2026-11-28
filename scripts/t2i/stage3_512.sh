#!/bin/bash
# Stage 3 — about 512 px, 130k -> 180k iterations, global batch 1024. The checkpoint this stage ends at is the
# one the paper reports at 512 (GenEval 0.90, DPG-Bench 87.8).
#
# The mix moves towards real photographs (38% real, 31% dense synthetic, 25% short synthetic, 6% rendered text);
# short GenEval-style prompts carry position and counting, the photographs carry texture and composition.
#
# Resolution: --aspect_buckets resizes each image whole to the closest of 17 shapes of about 512^2 px, so nothing
# the caption describes is cropped away (one shape per micro-batch); --code_res -1 runs DINOv2 at H/32*14, one
# code token per 32 px as at 256; --t_shift 2 and --pos_ref 256 carry the 256 schedule and positions over.
#
#   data:  bash scripts/t2i/download_data.sh 3
#   run:   SRC=<stage 2 checkpoint> setsid bash scripts/t2i/stage3_512.sh > logs/t2i-stage3.log 2>&1 &
#
# Checkpoint and preview cadence is gentler here than in the original runs, which wrote a checkpoint every
# 100 steps because their machines were preemptible; it changes nothing about the training itself.
# env: SRC (the stage 2 checkpoint), RUN, MIX, P_DENSE, MAX_ITERS, GPU, MB (4 by default here)
set -u
cd "$(dirname "$0")/../.."
MB=${MB:-4}
. scripts/t2i/recipe.sh

MIX=${MIX:-commoncatalog:0.28,megalith:0.06,finet2i:0.04,finet2i_syn_enhanced:0.12,mjv6:0.06,fluxreason:0.05,fluxreason_comp:0.08,flux2m_512:0.20,finet2i_syn_original:0.05,textground_hq:0.05,textground_web:0.01}

launch "${RUN:-t2i-stage3-512}" \
    --data_mix "$MIX" --p_dense "${P_DENSE:-0.8}" --holdout exclude \
    --img_size 512 --noise_scale 1.0 --t_shift 2.0 --pos_ref 256 --code_res -1 \
    --aspect_buckets --max_aspect 2.1 --text_max_len 384 \
    --max_iters "${MAX_ITERS:-180000}" --warmup_start "${WARMUP_START:-130000}" --warmup_iters 500 \
    --save_every 1000 --keep_every 5000 --preview_every 500 \
    --eval_every 10000 --eval_cfgs "${EVAL_CFGS:-5.0,12n}" --eval_bsz 32 --num_sampling_steps 30
