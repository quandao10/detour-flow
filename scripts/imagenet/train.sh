#!/bin/bash
# ImageNet training, class-conditional, global batch 1024.
#
#   DATA_WDS=/path/to/imagenet-256-wds scripts/imagenet/train.sh [run_name]        (pre-cropped shards)
#   DATA_PATH=/path/to/imagenet/train scripts/imagenet/train.sh [run_name]          (the ImageFolder)
#
# Rerun the same command to resume: it continues from exps/<run>/checkpoint-last.pth.
#
# env: MODEL   JiT-B/16 (default) | JiT-XL/16 | JiT-XL/32
#      RES     256 (default) | 512          EPOCHS  80 (default); the paper trains XL/16 for 200, XL/32 for 160
#      RECIPE  best (default) | trig        GPUS    0,1,2,3,4,5,6,7
#      BS      per-GPU batch, 128 (64 for XL on 80 GB cards); accumulation keeps the global batch at 1024
#      KEEP    epochs kept as weights-epNN.pth, "20 40 60" by default
#      COMPILE torch.compile the model; 1 by default, COMPILE= disables it (quicker to start)
#      EXTRA   more flags for detour/main_jit.py
#      MAX_RESTARTS  restart after a crash, resuming from the last checkpoint (0 = off)
set -u
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
RUN=${1:-detour-b16}
COMPILE=${COMPILE-1}
# the shards carry their own labels, so DATA_PATH is only needed when training from the ImageFolder
if [ -z "${DATA_WDS:-}" ]; then
    : "${DATA_PATH:?set DATA_PATH to the ImageNet-1k train directory, or DATA_WDS to pre-cropped shards}"
fi
. scripts/imagenet/recipe.sh

GPUS=${GPUS:-0,1,2,3,4,5,6,7}; NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
BS=${BS:-128}; ACCUM=$(( 1024 / (BS * NGPU) )); [ "$ACCUM" -lt 1 ] && ACCUM=1
OUT=${OUTPUT_ROOT:-$ROOT/exps}/$RUN
DATA=${DATA_PATH:+--data_path $DATA_PATH}; [ -n "${DATA_WDS:-}" ] && DATA="$DATA --data_wds $DATA_WDS"

export CUDA_VISIBLE_DEVICES=$GPUS OMP_NUM_THREADS=4
export WANDB_API_KEY=${WANDB_API_KEY:-$(cat ${WANDB_KEY_FILE:-$HOME/.wandb_api_key} 2>/dev/null)}
mkdir -p "$OUT" logs
echo "[$(date)] $RUN: ${MODEL:-JiT-B/16} at ${RES:-256}, recipe ${RECIPE:-best}, $NGPU GPUs, batch $BS x $ACCUM x $NGPU"
cd detour

for attempt in $(seq 0 ${MAX_RESTARTS:-0}); do
    ${TORCHRUN:-torchrun} --nproc_per_node=$NGPU --master_port=${PORT:-29521} main_jit.py \
        --model "${MODEL:-JiT-B/16}" --img_size "${RES:-256}" --noise_scale "$NOISE_SCALE" \
        $DETOUR $SCHED $TRAIN_T \
        --epochs "${EPOCHS:-80}" --batch_size "$BS" --accum_iter "$ACCUM" --blr 5e-5 \
        --num_workers "${NUM_WORKERS:-8}" ${COMPILE:+--compile} \
        --save_last_freq 1 --keep_epochs "$(echo ${KEEP-20 40 60} | tr ' ' ',')" \
        --sample_every "${SAMPLE_EVERY:-1}" --eval_ema2 \
        --output_dir "$OUT" --resume "$OUT" $DATA \
        --wandb ${WANDB_ENTITY:+--wandb_entity $WANDB_ENTITY} \
        --wandb_project "${WANDB_PROJECT:-detour}" --wandb_name "$RUN" \
        ${EXTRA:-} "${@:2}" && exit 0
    echo "[$(date)] $RUN: stopped; resuming from checkpoint-last in 60 s"
    sleep 60
done
exit 1
