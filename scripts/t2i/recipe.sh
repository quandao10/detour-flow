# The text-to-image model and its recipe, shared by the four stage scripts. Sourced, not run.
#
# The stages differ only in data, resolution and length; everything below is the same in all four.
# `launch <run> <stage flags...>` starts the run and resumes from <run>/checkpoint-last.pth if it exists.
#
# env: GPU (h200 default | h100), MB (per-GPU micro-batch), EXP_ROOT, DATA_ROOT, FLUX_DIR, COMPILE (1 by
#      default; COMPILE= starts without torch.compile, which is quicker for a short run),
#      BATCH (global batch: 1024 at 256 and 512, 256 at 1024), STEPS (sampler steps for the previews
#      and evaluations: 50 at 256, 30 at 512 and 1024), EXTRA (more flags)

ROOT=$(pwd)
COMPILE=${COMPILE-1}
GPUS=${GPUS:-0,1,2,3,4,5,6,7}; NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
DATA_ROOT=${DATA_ROOT:-/mnt/localssd/data}
FLUX_DIR=${FLUX_DIR:-$DATA_ROOT/t2i-mix/flux2m}      # the preview prompts come from its last shard

# 3.3B JiT-DDT: an encoder on 32-pixel patches lays out the image, a decoder on 16-pixel patches
# predicts the pixels and the code; the text encoder is frozen Qwen3.5-4B.
ARCH="--t2i_arch jitddt --text_encoder Qwen/Qwen3.5-4B --text_layers 7,15,27 \
      --ddt_bottleneck 768 --ddt_enc_bottleneck 3072"

# the detour path and the released recipe, as on ImageNet
DETOUR="--detour --detour_phi pixelshuffle --detour_code_std 0.5 --rae_encoder dinov2b-k4 \
        --detour_init $ROOT/assets/detour_init/detour_init_dinov2b-k4_C768.pt"
SCHED="--detour_t1 0 --detour_t2 1 --detour_schedule trigbump --detour_bump 0.25 \
       --P_mean -0.63 --P_std 0.85 --t_mix_frac 0.1 --t_mix_max 0.1"
SAMPLER="--sampling_method heun --num_sampling_steps ${STEPS:-30} --time_grid power --grid_power 2.0 --eval_ema2 --cfg 3.0"

# memory: an 80 GB card needs sharded optimizer state, checkpointing and a single EMA
case ${GPU:-h200} in
    h200) MEM="--fused_adam --ema_decay1 0.9998 --ema_decay2 0.9996" ;;
    h100) MEM="--zero --grad_ckpt --single_ema" ;;
    *) echo "GPU must be h200 or h100"; exit 2 ;;
esac

launch() {
    local RUN=$1; shift
    local EXP=${EXP_ROOT:-/mnt/localssd/detour_t2i/exps}/$RUN
    local MB=${MB:-16} BATCH=${BATCH:-1024}
    mkdir -p "$EXP" "$ROOT/logs"

    # continue from an earlier stage: seed checkpoint-last.pth, which --resume then picks up
    if [ -n "${SRC:-}" ] && [ ! -e "$EXP/checkpoint-last.pth" ]; then
        [ -e "$SRC" ] || { echo "SRC not found: $SRC"; exit 1; }
        ln "$SRC" "$EXP/checkpoint-last.pth" 2>/dev/null || cp "$SRC" "$EXP/checkpoint-last.pth"
        echo "seeded $EXP/checkpoint-last.pth from $SRC"
    fi

    export CUDA_VISIBLE_DEVICES=$GPUS OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
    export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
    export WANDB_API_KEY=${WANDB_API_KEY:-$(cat ${WANDB_KEY_FILE:-$HOME/.wandb_api_key} 2>/dev/null)}
    echo "[$(date)] $RUN: $NGPU GPUs, micro-batch $MB, global batch $BATCH"
    cd "$ROOT/detour"
    exec ${TORCHRUN:-torchrun} --nproc_per_node=$NGPU --master_port=${PORT:-29901} main_jit_t2i.py \
        $ARCH $DETOUR $SCHED $SAMPLER $MEM \
        --batch_size "$MB" --accum_iter $(( BATCH / (NGPU * MB) )) --blr 5e-5 --num_workers "${NUM_WORKERS:-8}" \
        --flux_dir "$FLUX_DIR" --data_root "$DATA_ROOT" ${COMPILE:+--compile} \
        --output_dir "$EXP" --resume "$EXP" \
        --wandb ${WANDB_ENTITY:+--wandb_entity $WANDB_ENTITY} \
        --wandb_project "${WANDB_PROJECT:-detour}" --wandb_name "$RUN" \
        "$@" ${EXTRA:-}
}
