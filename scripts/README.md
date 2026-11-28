# Scripts

Everything needed to reproduce the paper's main results, and nothing else. Each script is self-contained: it sets
its flags and ends in one `torchrun`. Run them from the repository root.

| | |
|---|---|
| [`imagenet/train.sh`](imagenet/train.sh) | ImageNet training (the FID results) |
| [`imagenet/eval.sh`](imagenet/eval.sh) | FID-50k and IS of a checkpoint, unguided or guided |
| [`imagenet/recipe.sh`](imagenet/recipe.sh) | the path, the schedule and the sampler, shared by those two (sourced) |
| [`t2i/setup_node.sh`](t2i/setup_node.sh) | the text-to-image environment and the frozen encoders |
| [`t2i/download_data.sh`](t2i/download_data.sh) | the data of one text-to-image stage |
| [`t2i/stage1_256.sh`](t2i/stage1_256.sh) … [`stage4_1024.sh`](t2i/stage4_1024.sh) | the four training stages |
| [`t2i/recipe.sh`](t2i/recipe.sh) | the model and the recipe shared by the four stages (sourced) |

## ImageNet

```bash
export DATA_PATH=/path/to/imagenet/train            # an ImageFolder of class directories
export DATA_WDS=/path/to/imagenet-256-wds           # optional but much faster, see tools/README.md

# the 296M model, 80 epochs
scripts/imagenet/train.sh detour-b16

# the paper's 256 model: 849M, 200 epochs (BS=64 fits an 80 GB card; the global batch stays 1024)
MODEL=JiT-XL/16 EPOCHS=200 BS=64 KEEP="20 100 150" scripts/imagenet/train.sh detour-xl16-in256

# the paper's 512 model: 160 epochs
MODEL=JiT-XL/32 RES=512 EPOCHS=160 BS=64 scripts/imagenet/train.sh detour-xl32-in512
```

`DATA_WDS` alone is enough (the shards carry their labels); `DATA_PATH` is only needed to train from the
ImageFolder. The shard count must be divisible by the number of GPUs — 1024 shards fit 1, 2, 4 or 8.

Rerun the same command to resume — it continues from `exps/<run>/checkpoint-last.pth`. `KEEP` names the epochs
whose weights are kept as `weights-epNN.pth`; epoch 20 is also the weak model AutoGuidance guides with.

Then score a checkpoint, with the same `MODEL`, `RES` and `RECIPE`:

```bash
scripts/imagenet/eval.sh exps/detour-xl16-in256/weights-ep200.pth                      # unguided
MODEL=JiT-XL/16 scripts/imagenet/eval.sh exps/detour-xl16-in256/weights-ep200.pth \
    --cfg 1.75 --autoguide_ckpt exps/detour-xl16-in256/weights-ep20.pth --autoguide_mix 2.0
```

The second command is the paper's number: CFG plus AutoGuidance against the same run at epoch 20, over the whole
interval. At 512 the only change is the CFG scale, 1.75 → 2.0.

## Text-to-image

Four stages, each continuing from the one before. Only the data, the resolution and the length differ; the model
and the recipe live in `t2i/recipe.sh`.

| Stage | Resolution | Iterations |
|---|---|---|
| `stage1_256.sh` | 256 | 0 → 50k |
| `stage2_mix_256.sh` | 256 | 50k → 130k |
| `stage3_512.sh` | ~512, 17 aspect buckets | 130k → 180k |
| `stage4_1024.sh` | ~1024 (with 512 replay) | 180k → 200k |

```bash
bash scripts/t2i/setup_node.sh                       # once per machine
bash scripts/t2i/download_data.sh 1                  # the data for stage 1
setsid bash scripts/t2i/stage1_256.sh > logs/t2i-stage1.log 2>&1 < /dev/null &

bash scripts/t2i/download_data.sh 2
SRC=/path/to/stage1/checkpoint-it050000.pth setsid bash scripts/t2i/stage2_mix_256.sh > logs/t2i-stage2.log 2>&1 &
```

Every source needs at least `GPUs x NUM_WORKERS` shards, since a shard is read whole by one worker: with 8 GPUs
and the default 8 workers that is 64 per source, which the published corpus satisfies — but a partial download
will fail the loader's check. Lower `NUM_WORKERS` if you are testing on a subset.

`SRC` is the checkpoint the stage continues from — it is hard-linked into the new
run directory as `checkpoint-last.pth`, so the usual resume path picks it up at the iteration it was saved at.
Stage 3 ends at the checkpoint the paper reports at 512, stage 4 at the one it reports at 1024; both are
published, so you can start from either instead of training the earlier stages (see the main README).

Stage 1 and 2 run at global batch 1024, stage 3 at 1024 and stage 4 at 256; `MB` sets the per-GPU micro-batch and
the accumulation follows. `GPU=h100` switches to sharded optimizer state, activation checkpointing and a single
EMA, for 80 GB cards.

`DETOUR_COMPILE=0` keeps the compiled inner blocks eager. The 512 and 1024 stages need it on torch builds whose
Inductor cannot handle their aspect-ratio bucket shapes (torch 2.10 is one; the released runs used 2.7.1).

Score a text-to-image checkpoint with `tools/t2i_eval_ckpt.py` (GenEval and DPG-Bench); it needs the external
evaluation harness named in the main README.
