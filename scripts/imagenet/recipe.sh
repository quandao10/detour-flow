# The detour path and the released recipe, shared by train.sh and eval.sh. Sourced, not run.
#
#   NOISE_SCALE the noise scale of the resolution (1 at 256, 2 at 512)
#   DETOUR      the path itself: frozen encoder, code basis, wide read-out head
#   SCHED       the hand-over schedule (training and sampling both need it)
#   TRAIN_T     how the training time t is drawn (training only)
#   SAMPLER     the evaluation sampler
#   GUIDE_MIN, GUIDE_MAX  the guidance window
#
# env: RECIPE (best | trig), ENCODER and INIT (another frozen encoder and its code basis)

# the 512 model is trained and sampled at noise scale 2 (the 256 one at 1): the state carries four times
# the pixels, so the same scale would leave it far less noisy at the same t
NOISE_SCALE=${NOISE_SCALE:-$([ "${RES:-256}" = 512 ] && echo 2.0 || echo 1.0)}

ENCODER=${ENCODER:-dinov2b-k4}
INIT=${INIT:-$ROOT/assets/detour_init/detour_init_dinov2b-k4_C768.pt}

DETOUR="--detour --detour_phi pixelshuffle --detour_code_std 0.5 \
        --rae_encoder $ENCODER --detour_init $INIT \
        --bottleneck_dim 768 --ddt_head_dim 2048"

case ${RECIPE:-best} in
    best)                                            # the released recipe
        SCHED="--detour_t1 0.0 --detour_t2 1.0 --detour_schedule trigbump --detour_bump 0.25"
        TRAIN_T="--warmup_epochs 1 --P_mean -0.63 --P_std 0.85 --t_mix_frac 0.1 --t_mix_max 0.1" ;;
    trig)                                            # the plain trigonometric schedule
        SCHED="--detour_t1 0.0 --detour_t2 1.0 --detour_schedule trig"
        TRAIN_T="--warmup_epochs 0 --P_mean -0.8 --P_std 0.8" ;;
    *)  echo "RECIPE must be best or trig"; exit 1 ;;
esac

# The sampler of the published FID numbers: Euler, 100 steps, on the time grid t = u^4, which puts most of
# them near t = 0 where the code and the layout are decided. (The B/16 recipe table used Heun 50 on u^2:
# SAMPLER="--sampling_method heun --num_sampling_steps 50 --time_grid power --grid_power 2.0".)
SAMPLER=${SAMPLER-"--sampling_method euler --num_sampling_steps 100 --time_grid power --grid_power 4.0"}

# Guidance acts on a window, not the whole path. It starts at 0.05 at both resolutions (0.03 and 0.1 are both
# worse) and ends at 0.9 at 256, 0.75 at 512.
GUIDE_MIN=${GUIDE_MIN:-0.05}
GUIDE_MAX=${GUIDE_MAX:-$([ "${RES:-256}" = 512 ] && echo 0.75 || echo 0.9)}

# The CFG scale the sweep chose for each resolution, used by eval.sh with GUIDED=1
CFG_GUIDED=${CFG_GUIDED:-$([ "${RES:-256}" = 512 ] && echo 2.0 || echo 1.75)}
