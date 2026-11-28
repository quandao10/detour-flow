#!/bin/bash
# Stage 4 — about 1024 px, from 180k, global batch 256. The mix, the resolution split and the EMA decays are the
# ones the published checkpoint was trained with; it is the checkpoint at iteration 200,000 that the paper reports
# at 1024 (GenEval 0.88, DPG-Bench 87.4), taken from a run configured to 220k, which is what sets the LR decay.
#
# Mixed resolution: --res_mix draws most micro-batches at 1024 and the rest at 512, and the 512 sources are
# replayed (--replay_512) so the 512 behaviour does not drift. --p_mean_res 1024:0.0 raises P_mean for the 1024
# batches only: --t_shift 4 compresses the drawn t towards noise, which would otherwise leave the 1024 samples
# almost absent from the band where they need the work.
#
#   data:  bash scripts/t2i/download_data.sh 4
#   run:   SRC=<stage 3 checkpoint> setsid bash scripts/t2i/stage4_1024.sh > logs/t2i-stage4.log 2>&1 &
#
# Checkpoint and preview cadence is gentler here than in the original runs, which wrote a checkpoint every
# 100 steps because their machines were preemptible; it changes nothing about the training itself.
# env: SRC (the stage 3 checkpoint), RUN, MIX, RES_MIX, MAX_ITERS, GPU, MB (4 by default here)
set -u
cd "$(dirname "$0")/../.."
MB=${MB:-4}
BATCH=${BATCH:-256}          # a quarter of the earlier stages: 1024-px batches are four times the pixels
. scripts/t2i/recipe.sh

# 85% caption-selected 1024 subsets, 15% replay of the 512 sources
SUBSETS=c_geneval_finet2i:0.102,c_geneval_fluxcomp:0.1105,c_dpg_finet2i:0.153,c_dpg_flux:0.0595,c_text_textground:0.1275,c_text_finet2i:0.085,c_style_anime:0.01275,c_style_cartoon:0.01275,c_style_named:0.0255,c_style_mjv6:0.0085,c_real_finet2i:0.0425,c_real_commoncatalog:0.0255,c_real_landmark:0.017,c_faces:0.0595,c_groups:0.0085
REPLAY=commoncatalog:0.042,megalith:0.009,finet2i:0.006,finet2i_syn_enhanced:0.018,mjv6:0.009,fluxreason:0.0075,fluxreason_comp:0.012,flux2m_512:0.03,finet2i_syn_original:0.0075,textground_hq:0.0075,textground_web:0.0015
MIX=${MIX:-$SUBSETS,$REPLAY}

launch "${RUN:-t2i-stage4-1024}" \
    --data_mix "$MIX" --p_dense "${P_DENSE:-0.8}" --holdout exclude \
    --img_size 1024 --noise_scale 1.0 --t_shift 4.0 --pos_ref 256 --code_res -1 \
    --aspect_buckets --max_aspect 2.1 --text_max_len 384 \
    --res_mix "${RES_MIX:-1024:0.75,512:0.25}" \
    --replay_512 commoncatalog,megalith,finet2i,finet2i_syn_enhanced,mjv6,fluxreason,fluxreason_comp,flux2m_512,finet2i_syn_original,textground_hq,textground_web \
    --p_mean_res 1024:0.0 \
    --max_iters "${MAX_ITERS:-220000}" --warmup_start "${WARMUP_START:-180000}" --warmup_iters 500 \
    --ema_decay1 "${EMA1:-0.9999}" --ema_decay2 "${EMA2:-0.9995}" \
    --lr_decay linear --lr_min 0.0 --grad_ckpt \
    --save_every 500 --keep_every 5000 --preview_every 500 \
    --eval_every 10000 --eval_cfgs "${EVAL_CFGS:-6.0}" --eval_bsz 8 --eval_res_extra 512
