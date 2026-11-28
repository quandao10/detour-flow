#!/bin/bash
# FID-50k and IS of a trained checkpoint, against the reference statistics in detour/fid_stats.
#
#   unguided:   scripts/imagenet/eval.sh exps/<run>/weights-ep200.pth
#   the paper's guided number, one flag (CFG of this resolution + AutoGuidance 2.0 from weights-ep20.pth):
#               MODEL=JiT-XL/16 GUIDED=1 scripts/imagenet/eval.sh exps/<run>/weights-ep200.pth
#   the paper's guided numbers (CFG + AutoGuidance against the same run at epoch 20):
#     256:      MODEL=JiT-XL/16 scripts/imagenet/eval.sh exps/<run>/weights-ep200.pth \
#                   --cfg 1.75 --autoguide_ckpt exps/<run>/weights-ep20.pth --autoguide_mix 2.0
#     512:      MODEL=JiT-XL/32 RES=512 scripts/imagenet/eval.sh exps/<run>/weights-ep160.pth \
#                   --cfg 2.0 --autoguide_ckpt exps/<run>/weights-ep20.pth --autoguide_mix 2.0
#
# Scoring needs no training data -- FID and IS are computed against the reference statistics in
# detour/fid_stats -- so DATA_PATH is not required here.
# Pass the same MODEL, RES and RECIPE the run was trained with: the sampler needs the schedule.
# env: N (images, 50000), GPUS, MODEL, RES, RECIPE, GEN_BSZ
set -u
CKPT=${1:?usage: eval.sh <checkpoint.pth> [more flags for detour/main_jit.py]}; shift
cd "$(dirname "$0")/../.."
ROOT=$(pwd)
. scripts/imagenet/recipe.sh

GPUS=${GPUS:-0,1,2,3,4,5,6,7}; NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
case "$CKPT" in /*) ;; *) CKPT=$ROOT/$CKPT ;; esac
[ -f "$CKPT" ] || { echo "no such checkpoint: $CKPT"; exit 1; }

# the evaluator loads <dir>/checkpoint-last.pth, so point a scratch directory at this file
D=${EVAL_ROOT:-$ROOT/exps}/eval-$(basename "${CKPT%.pth}")-$$
mkdir -p "$D" && ln -sf "$CKPT" "$D/checkpoint-last.pth"
# JIT_KEEP_SAMPLES=1 keeps the generated PNGs (detour/engine_jit.py), so the scratch directory that holds them
# must survive too -- otherwise the flag silently has no effect here.
trap '[ "${JIT_KEEP_SAMPLES:-0}" = 1 ] || rm -rf "$D"' EXIT

# GUIDED=1 reproduces the paper's number: the CFG scale of this resolution plus AutoGuidance 2.0 against the
# same run's epoch-20 weights, which it expects beside the checkpoint.
GUIDE=""
if [ "${GUIDED:-0}" = 1 ]; then
    WEAK=${WEAK:-$(dirname "$CKPT")/weights-ep20.pth}
    [ -f "$WEAK" ] || { echo "GUIDED=1 needs the epoch-20 weights: $WEAK (set WEAK=...)"; exit 1; }
    CFG=${CFG:-$CFG_GUIDED}
    GUIDE="--autoguide_ckpt $WEAK --autoguide_mix ${AG:-2.0}"
    echo "guided: CFG $CFG + AutoGuidance ${AG:-2.0} from $(basename "$WEAK") on [$GUIDE_MIN, $GUIDE_MAX]"
fi

export CUDA_VISIBLE_DEVICES=$GPUS OMP_NUM_THREADS=4
cd detour
${TORCHRUN:-torchrun} --nproc_per_node=$NGPU --master_port=${PORT:-29531} main_jit.py \
    --evaluate_gen --output_dir "$D" --resume "$D" \
    --model "${MODEL:-JiT-B/16}" --img_size "${RES:-256}" --noise_scale "$NOISE_SCALE" \
    $DETOUR $SCHED $SAMPLER --eval_ema2 \
    --num_images "${N:-50000}" --gen_bsz "${GEN_BSZ:-125}" \
    --cfg "${CFG:-1.0}" --interval_min "$GUIDE_MIN" --interval_max "$GUIDE_MAX" \
    $GUIDE ${DATA_PATH:+--data_path "$DATA_PATH"} "$@"

if [ "${JIT_KEEP_SAMPLES:-0}" = 1 ]; then
    S=$(ls -d "$D"/*/ 2>/dev/null | head -1)
    if [ -n "$S" ] && [ -n "$(ls "$S"*.png 2>/dev/null | head -1)" ]; then
        echo "samples kept in: $S"
        echo "score them with: python tools/prc_adm.py $S <ADM reference .npz> prc.json"
    else
        echo "JIT_KEEP_SAMPLES=1 but no PNGs were written -- the run did not finish; $D kept for inspection"
    fi
fi
