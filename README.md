# Semantic Detour Flow

Official implementation of *Semantic Detour Flow: Pixel Diffusion that Decides Semantics First*.

[**Paper**](https://arxiv.org/abs/2611.38522) ·
[**Project page**](https://quandao10.github.io/blog/2026/semantic-detour-flow/) ·
[**Weights**](https://huggingface.co/quandao10/detour-flow) ·
[**Try the text-to-image model**](https://huggingface.co/spaces/quandao10/detour-flow-demo)

Pixel-space diffusion whose noisy state passes through a frozen DINOv2 representation before it reaches pixels.
The model is an ordinary pixel generator — a JiT transformer with a wide read-out head — and samples straight to RGB;
DINOv2 is used only to build the training targets, never at sampling time. On ImageNet and on text-to-image it trains
far faster than plain pixel diffusion of the same size.

<p align="center"><img src="assets/teaser.jpg" width="920" alt="ImageNet samples at 256 and 512 from Detour-XL"></p>

## The path

With `t = 0` noise and `t = 1` the clean image, an image `x`, its DINOv2-B code `c(x)` placed in pixel layout by a
fixed PixelShuffle `Φ`, and a hand-over schedule `(α_t, β_t)`:

```
m_t = α_t · x + β_t · Φc(x)                 the signal
z_t = t · m_t + (1 − t) · ε                 the noisy state
```

At high noise the state carries the semantic code; it then hands over to pixels. The network predicts both endpoints
(image and code) and is trained on the velocity of this path. The released recipe uses the **trigonometric schedule
with a mid-path bump**, `(α_t, β_t) = (1 + κ sin 2θ)(sin θ, cos θ)` with `θ = πt/2` and `κ = 0.25`: it hands over at a
nearly constant rate, keeps the norm of the signal constant along the path, and raises it in the middle, where the
target is an equal mix of code and image.

<p align="center"><img src="assets/method.png" width="920" alt="Left: the signal and the noisy state along the path. Right: the network and the loss"></p>

The figure shows the two halves. On the left, the signal `m_t` and the state `z_t` along the path: at `t = 0` the
signal is the code alone, drawn as a coarse prototype of the image, and by `t = 1` it is the image. On the right, the
network: a patchified state goes through the JiT trunk and a wide head that reads out both the pixels and the code,
and the loss is the velocity of the path.

## Main results

### ImageNet, class-conditional

FID-50k against the ImageNet train statistics. Guidance is CFG plus AutoGuidance over a **window**, not the whole
path -- `[0.05, 0.9]` at 256 and `[0.05, 0.75]` at 512 -- and the AutoGuidance reference is the same run's
epoch-20 checkpoint. `scripts/imagenet/recipe.sh` sets every one of these; the full list is under
[Settings that reproduce the numbers](#settings-that-reproduce-the-numbers).

| Model | Resolution | Epochs | Unguided | CFG only | CFG + AutoGuidance |
|---|---|---|---|---|---|
| Detour-XL/16 (849M) | 256×256 | 200 | 3.69 | 2.27 (cfg 2.25) | **1.43** (cfg 1.75 + AG 2.0) |
| Detour-XL/32 (849M) | 512×512 | 160 | 4.19 | 2.54 | **1.59** (cfg 2.0 + AG 2.0) |

Both runs were continued past the epochs above, and both reach **FID-50k 1.35**. These checkpoints are published
too, so the rows below reproduce from released weights:

| Model | Resolution | Epochs | CFG + AutoGuidance | Guidance window | Weights |
|---|---|---|---|---|---|
| Detour-XL/16 | 256×256 | 320 | **1.3525** (IS 267.2), cfg 1.625 + AG 2.0 | `[0.05, 0.9]` | [`detour-flow`](https://huggingface.co/quandao10/detour-flow) `imagenet-256/weights-ep320.pth` |
| Detour-XL/32 | 512×512 | 280 | **1.3541** (IS 297.4), cfg 2.0 + AG 2.0 | `[0.05, 0.9]` | [`detour-flow`](https://huggingface.co/quandao10/detour-flow) `imagenet-512/weights-ep280.pth` |

The weak model is `weights-ep20.pth` from the same folder of that repository, as before. Everything else is the published
sampler: Euler 100 on `t = u⁴`, EMA2, `--noise_scale 2.0` at 512.

At 512 the gain is the **window**, not the scale or the extra epochs alone: the same setting on `[0.05, 0.75]`
measures 1.4571 and 1.4572 on two separate runs, and widening to `[0.05, 0.9]` -- the value 256 already used --
takes it to 1.3541. Epoch 320 at 512 is *worse* than 280 (unguided FID-10k 6.5579 against 6.1962), so 280 is the
checkpoint to use there. At 256 the scale matters at the third decimal: cfg 1.625 gives 1.3525, cfg 1.75 gives
1.3541, cfg 1.6875 gives 1.3545.

At 512 and epoch 280 the four guidance modes separate cleanly (window `[0.05, 0.9]`, Euler 100 on `t = u⁴`, EMA2):

| Guidance | FID-50k | IS | Network passes per step |
|---|---|---|---|
| **cfg 2.0 + AutoGuidance(ep20) a 2.0** | **1.354** | 297 | 3 |
| AutoGuidance alone, w 2.0 | 1.535 | 238 | 2 |
| cfg 4.0 alone | 2.324 | 334 | 2 |
| unguided | 3.727 | 201 | 1 |

The combination is worth its third pass: AutoGuidance alone is 0.18 FID behind it for two thirds of the cost, and
CFG alone is a full point behind while scoring the *highest* IS of the four -- the usual sign that a large scale
is trading diversity for class-typicality rather than fidelity. Unguided at epoch 280 is 3.727, against 4.19 at
epoch 160, so the longer run helps before any guidance is applied.

At 256 and epoch 320 the same comparison is only partly measured at 50k so far:

| Guidance | FID-50k | IS |
|---|---|---|
| **cfg 1.625 + AutoGuidance(ep20) a 2.0** | **1.3525** | 267.2 |
| AutoGuidance alone, w 2.0 | 1.5913 | 219.5 |
| cfg 2.5 alone | 2.1271 | 300.3 |
| unguided | 3.2385 | 191.7 |

The two resolutions behave the same way. The combination beats AutoGuidance alone by about 0.24 FID at both;
CFG alone is roughly a point behind while posting the **highest IS of the four** (300.3 here, 334 at 512), which
is the usual signature of a large scale buying class-typicality at the cost of diversity. Unguided at epoch 320
is 3.2385 against 3.69 at epoch 200, so the longer run helps before any guidance is applied.

#### Precision and recall

FID collapses fidelity and coverage into one number, so the same table measured with the ADM precision/recall
evaluator (Inception-v3 pool features, k = 3 nearest-neighbour manifolds, 50k samples against the official
reference batch) says which of the two the guided numbers above come from:

| Model | Checkpoint | Guidance | Window | Precision | Recall | FID-50k |
|---|---|---|---|---|---|---|
| Detour-XL/16, 256 | ep 200 | cfg 1.75 + AG 2.0 | `[0.05, 0.9]` | 0.765 | 0.653 | 1.4270 |
| Detour-XL/16, 256 | **ep 320** | cfg 1.625 + AG 2.0 | `[0.05, 0.9]` | 0.761 | **0.670** | **1.3525** |
| Detour-XL/32, 512 | ep 160 | cfg 2.0 + AG 2.0 | `[0.05, 0.75]` | 0.794 | 0.649 | 1.5865 |
| Detour-XL/32, 512 | **ep 280** | cfg 2.0 + AG 2.0 | `[0.05, 0.9]` | 0.788 | **0.680** | **1.3546** |

Each row's FID-50k is measured on the *same* 50k samples that were scored for precision and recall, so the pairs
are internally consistent. At 512 that gives **1.3546** here against the **1.3541** quoted above: two independent
50k draws of the same setting, which is the run-to-run spread of a 50k FID at this level, not a discrepancy.

Both resolutions behave the same way: **precision is flat and recall rises.** Precision moves −0.004 at 256 and
−0.006 at 512, within run-to-run variation, while recall gains 1.7 points at 256 and 3.1 at 512. The FID gains
are therefore **coverage, not fidelity** -- the settings widen the distribution rather than sharpening samples at
the cost of diversity, which is the failure mode a FID-only comparison would have hidden.

At 512 the recall gain arrives together with the widened guidance window, against the usual expectation that more
guidance costs diversity. It is confounded with the checkpoint (ep 160 against ep 280) and so does not isolate the
window on its own; separating them needs precision/recall for `[0.05, 0.75]` at ep 280, which was not measured.

`tools/prc_adm.py` prints two further numbers. `fid_vs_ref` is FID against the images packed in the reference
batch (5.23 at 256, 45.70 at 512) -- **ignore it**: the official `VIRTUAL_imagenet512.npz` holds only 1000 images
against 10,000 in the 256 file, so a 2048x2048 covariance estimated from it is rank-deficient and the ~45 is
small-sample bias, not a property of the model. `fid_adm` is the real ADM-evaluator FID, taken against the `mu`
and `sigma` the same file carries over the full reference set: **1.4633** and **1.4133** at 256 ep 200 / ep 320,
**1.5933** and **1.4103** at 512 ep 160 / ep 280. The improvement holds under either protocol, but the ADM
evaluator reads about 0.06 higher than the FID-50k column, which is measured against `detour/fid_stats/*.npz`.

On the same 296M network (JiT-B/16) and the same optimisation, the detour path reaches unguided FID-50k **15.8** at 80
epochs against **48.3** for plain pixel flow.

### Text-to-image, 3.3B

A two-stage JiT-DDT pixel transformer (encoder on 32-pixel patches, decoder on 16-pixel patches) with a frozen
Qwen3.5-4B text encoder, trained on about 31M public image–text pairs (18M real, 13M synthetic) in four resolution
stages.

| Resolution | GenEval overall | DPG-Bench overall |
|---|---|---|
| 512×512 | **0.90** | **87.8** |
| 1024×1024 | 0.88 | 87.4 |

<p align="center"><img src="assets/t2i_gallery.jpg" width="920" alt="Text-to-image samples at 1024 and in the aspect-ratio buckets"></p>

With the same 562M network and identical data and optimisation, the detour path reaches a given GenEval score in a
median of **1.53× fewer iterations** than plain pixel flow (0.5 at 10.3k against 15.6k iterations), with the largest
gains in composition: at 10k iterations, 39% against 16% on counting and 21% against 4.5% on attribute binding.

## Checkpoints

Every published weight lives in one public repository,
[**`quandao10/detour-flow`**](https://huggingface.co/quandao10/detour-flow) — the checkpoints behind the
main results, and nothing else. Always sample the **EMA2** weights (`--eval_ema2`, decay 0.9996); raw
weights swing by several FID between checkpoints.

| Model | Resolution | Training | Main file | Weak model for AutoGuidance |
|---|---|---|---|---|
| Detour-XL/16 (849M) | 256 | 200 epochs | `imagenet-256/weights-ep200.pth` | `imagenet-256/weights-ep20.pth` |
| Detour-XL/16 (849M) | 256 | 320 epochs | `imagenet-256/weights-ep320.pth` | `imagenet-256/weights-ep20.pth` |
| Detour-XL/32 (849M) | 512 | 160 epochs | `imagenet-512/weights-ep160.pth` | `imagenet-512/weights-ep20.pth` |
| Detour-XL/32 (849M) | 512 | 280 epochs | `imagenet-512/weights-ep280.pth` | `imagenet-512/weights-ep20.pth` |
| Detour-T2I (3.3B) | 512 and ~1024 | 200k iterations | `t2i/checkpoint-it200000.pth` | — |

The last column is the **weak model AutoGuidance guides with** (`--autoguide_ckpt`): the same run at epoch
20, before it has learned the detail the final model has.
[`CHECKPOINTS.md`](CHECKPOINTS.md) maps each file to the number it produces.

Download a resolution as a folder; the weak model then sits beside the checkpoint, which is what
`scripts/imagenet/eval.sh` assumes:

```bash
hf download quandao10/detour-flow --include "imagenet-256/*" --local-dir exps   # 10 GB, both 256 models + weak
MODEL=JiT-XL/16 GUIDED=1 scripts/imagenet/eval.sh exps/imagenet-256/weights-ep200.pth
```

One file at a time works too, as long as the weak model goes to the same directory:

```bash
hf download quandao10/detour-flow imagenet-256/weights-ep200.pth --local-dir exps   # the model
hf download quandao10/detour-flow imagenet-256/weights-ep20.pth  --local-dir exps   # its weak model
```

Each file holds the EMA2 weights alone -- the weights that produce the published numbers -- not the
optimizer state or the other weight copies: 3.4 GB for XL/16 and XL/32, 13.3 GB for the 3.3B
text-to-image model, 33.6 GB in all. `model`, `model_ema1` and `model_ema2` all resolve to those same
weights, so every command here works unchanged.

The text-to-image training corpus is a separate dataset repository,
[`quandao10/t2i-pretrain-mix`](https://huggingface.co/datasets/quandao10/t2i-pretrain-mix).

## Setup

Python 3.12, one CUDA PyTorch install, then the requirements:

```bash
git clone <this repository> && cd rae_pixel        # the repository root, not the detour/ package inside it
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128   # match your CUDA
pip install -r requirements.txt
```

Run everything from that root; the launchers `cd` where they need to. They take `torchrun` from `PATH`, so keep
the environment activated, or point them at it explicitly with `TORCHRUN=/path/to/.venv/bin/torchrun` (and
`PYBIN=/path/to/.venv/bin` for the text-to-image launchers).

That is the version the released runs used. The text-to-image stages also want `causal-conv1d`, the fused kernel
Qwen3.5's convolution uses — optional and speed-only, since transformers falls back to a reference implementation
that agrees with it to about 2e-7. A newer torch is fine for everything except the 512 and 1024
text-to-image stages: their aspect-ratio buckets hand the compiler a different shape every micro-batch, and on
torch 2.10 Inductor fails on one of them. `DETOUR_COMPILE=0` keeps the compiled blocks eager and those stages
then run anywhere, a little slower.

The frozen encoder is loaded from the local torch-hub cache, so run this once per machine:

```bash
python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')"
```

| Asset | Where | How |
|---|---|---|
| Detour code basis (centre and scale of the DINOv2 code) | `assets/detour_init/detour_init_dinov2b-k4_C768.pt` | included |
| FID reference statistics | `detour/fid_stats/jit_in256_stats.npz`, `jit_in512_stats.npz` | included (from the JiT release) |
| DINOv2-B encoder (with registers) | `~/.cache/torch/hub/` | the command above |

Training logs to Weights & Biases: either `export WANDB_API_KEY=...` (or keep the key in `~/.wandb_api_key`, which the
launchers read), or `export WANDB_MODE=disabled`. `WANDB_ENTITY` and `WANDB_PROJECT` are optional.

## Data

### ImageNet

ImageNet-1k train as an ImageFolder (one directory per class). `DATA_PATH` must point at it — the class list is
read from there even when training reads shards.

Decoding full-size ImageNet JPEGs is CPU-heavy and becomes the bottleneck below about 16 free cores per 4 GPUs,
so build 256×256 centre-crop shards once (about 10 minutes with 32 processes, 51 GB) and pass `DATA_WDS`:

```bash
python tools/make_imagenet256_wds.py --src $DATA_PATH --dst /path/to/imagenet-256-wds --num-shards 1024 --procs 32
```

On a fresh machine it is faster to build them straight from the Hub (`ILSVRC/imagenet-1k` is gated; accept its
terms once): `tools/make_imagenet256_wds_hf.py` does that, and checks that every label matches its class's sorted
index. Both are described in [`tools/README.md`](tools/README.md).

The 512 model trains on 512-px shards, which the same tools build with `--size 512`:

```bash
python tools/make_imagenet256_wds.py --src $DATA_PATH --dst /path/to/imagenet-512-wds --size 512 --num-shards 1024
```

### Text-to-image

The corpus is published, ready to train on, as
[`quandao10/t2i-pretrain-mix`](https://huggingface.co/datasets/quandao10/t2i-pretrain-mix): about 31M image–text
pairs (18M real photographs, 13M synthetic) as WebDataset shards of `jpg` + `json`, each with a short and a dense
caption. Every stage downloads only the sources it needs:

```bash
bash scripts/t2i/setup_node.sh            # environment, Qwen and DINOv2 caches -- once per machine
DATA_ROOT=/mnt/localssd/data bash scripts/t2i/download_data.sh 1     # and 2, 3, 4 before those stages
```

`detour/t2i/data.py` holds the source table that maps each name to its shards, and `detour/t2i/captions.py` the
caption sampling (a dense caption with probability `--p_dense`, else a short one). Mixes are given as weights on
the command line, for example `--data_mix flux2m:0.25,megalith:0.2,…`.

## Training

Both commands below are the paper's runs. Everything the launchers do is in
[`scripts/README.md`](scripts/README.md); each script is a few lines of flags and one `torchrun`.

### ImageNet

```bash
export DATA_PATH=/path/to/imagenet/train          # ImageFolder, required
export DATA_WDS=/path/to/imagenet-256-wds         # recommended

# 256, 849M, 200 epochs -- the model behind FID-50k 1.43
MODEL=JiT-XL/16 EPOCHS=200 BS=64 KEEP="20 100 150" scripts/imagenet/train.sh detour-xl16-in256

# 512, 160 epochs -- FID-50k 1.59
MODEL=JiT-XL/32 RES=512 EPOCHS=160 BS=64 scripts/imagenet/train.sh detour-xl32-in512
```

Global batch 1024 (per-GPU `BS` times accumulation), constant learning rate 2e-4, AdamW, EMAs 0.9995 and 0.9996.
`RECIPE=best` (the default) is the released recipe: the trigonometric schedule with the 0.25 bump, a one-epoch
warmup, `t ~ logit-normal(−0.63, 0.85)` and interval sampling. `RECIPE=trig` is the plain trigonometric schedule.
Rerun the same command to resume; `KEEP` names the epochs kept as `weights-epNN.pth`, and epoch 20 is the weak
model AutoGuidance needs. The 296M model is the default: `scripts/imagenet/train.sh detour-b16`.

Useful flags for `EXTRA`:

| Flag | Values | Notes |
|---|---|---|
| `--detour_schedule` | `trigbump` (with `--detour_bump`), `trig`, `smoothstep`, `linear`, `vpsmooth`, `trigpow`, `log`, `plateau`, `warp` | hand-over schedule |
| `--detour_code_std` | default 0.5 | amplitude of the code in the signal |
| `--rae_encoder` | `dinov2b-k4` (released), `dinov2b-k1`, `dinov2l-k4`, `maeb-k4`, `clipb-k4`, … | frozen encoder; each needs its own `--detour_init` basis, all shipped in `assets/detour_init/` ([`tools/README.md`](tools/README.md)) |
| `--P_mean`, `--P_std` | default (−0.8, 0.8) | `t ~ logit-normal`; the recipe uses (−0.63, 0.85) |
| `--t_mix_frac`, `--t_mix_max` | default 0, 0.1 | draw a fraction of training `t` from `U[0, t_mix_max]` |
| `--no_detour` | | plain pixel JiT with the same architecture — the fair baseline |

### Text-to-image

Four stages, each continuing from the one before, with one script each:

| Stage | Resolution | Iterations | Script |
|---|---|---|---|
| synthetic only | 256 | 0 → 50k | `scripts/t2i/stage1_256.sh` |
| the full mix | 256 | 50k → 130k | `scripts/t2i/stage2_mix_256.sh` |
| aspect buckets | ~512 | 130k → 180k | `scripts/t2i/stage3_512.sh` |
| mixed 1024 / 512 | ~1024 | 180k → 200k | `scripts/t2i/stage4_1024.sh` |

```bash
bash scripts/t2i/download_data.sh 1
setsid bash scripts/t2i/stage1_256.sh > logs/t2i-stage1.log 2>&1 < /dev/null &
# then, with SRC pointing at the checkpoint the previous stage ended at:
bash scripts/t2i/download_data.sh 2
SRC=/path/to/checkpoint-it050000.pth setsid bash scripts/t2i/stage2_mix_256.sh > logs/t2i-stage2.log 2>&1 &
```

Stage 3 ends at the checkpoint reported at 512 and stage 4 at the one reported at 1024; both are published, so a
later stage can start from a downloaded checkpoint instead of training the earlier ones. The model and the recipe
are in `scripts/t2i/recipe.sh`; only data, resolution and length differ between the stages.

## Sampling and evaluation

Pass the same `MODEL`, `RES` and `RECIPE` the run was trained with — the sampler needs the schedule — and score
the EMA2 weights (the default here).

```bash
# unguided FID-50k: 3.69 at 256, 4.19 at 512
MODEL=JiT-XL/16 scripts/imagenet/eval.sh exps/detour-xl16-in256/weights-ep200.pth

# the paper's guided numbers. GUIDED=1 applies the scale this resolution's sweep chose and guides with the
# run's own weights-ep20.pth beside the checkpoint: 1.43 at 256, 1.59 at 512
MODEL=JiT-XL/16 GUIDED=1 scripts/imagenet/eval.sh exps/detour-xl16-in256/weights-ep200.pth
MODEL=JiT-XL/32 RES=512 GUIDED=1 scripts/imagenet/eval.sh exps/detour-xl32-in512/weights-ep160.pth
```

The published numbers are sampled with **Euler, 100 steps, on the time grid `t = u⁴`**, which puts most steps near
the noise end where the code and the layout are decided; the B/16 recipe table instead used Heun 50 on `u²`, which
`SAMPLER=` still selects.

Guidance acts on a **window**, not the whole path: `[0.05, 0.9]` at 256 and `[0.05, 0.75]` at 512. The start matters —
0.03 and 0.1 are both clearly worse — and `scripts/imagenet/recipe.sh` sets it for you. Between the resolutions only
the CFG scale moves, 1.75 → 2.0, while the weak model (the run's own epoch 20) and the AutoGuidance scale 2.0 carry
over unchanged.

### Settings that reproduce the numbers

Every published figure comes from these settings. `scripts/imagenet/recipe.sh` and `tools/t2i_eval_ckpt.py` apply
them by default, so the commands above are enough -- this table is what to set if you sample by hand, and the
defaults of `tools/sample_npz.py` (`--interval_min 0.0 --interval_max 1.0`, `--noise_scale 1.0`) are **not** them.

| | ImageNet 256 | ImageNet 512 | T2I 512 | T2I 1024 |
|---|---|---|---|---|
| checkpoint | XL/16 ep200 | XL/32 ep160 | stage C 200k | stage C 200k |
| weights | EMA2, decay 0.9996 | EMA2, decay 0.9996 | EMA2, decay 0.9995 | EMA2, decay 0.9995 |
| sampler | Euler, 100 steps | Euler, 100 steps | Heun, 30 steps | Heun, 30 steps |
| time grid | power, `t = u⁴` | power, `t = u⁴` | power, `t = u²` | power, `t = u²` |
| guidance | CFG 1.75 + AG 2.0 | CFG 2.0 + AG 2.0 | plain CFG 14 | plain CFG 6 |
| guidance window | `[0.05, 0.9]` | `[0.05, 0.75]` | whole path | whole path |
| weak model (AG) | same run, ep20 | same run, ep20 | — | — |
| `--noise_scale` | 1.0 | **2.0** | 1.0 | 1.0 |
| `--t_shift` | — | — | 2.0 | 4.0 |
| `--pos_ref` | — | — | 256 | 256 |
| result | FID-50k **1.43** | FID-50k **1.59** | GenEval **0.90** / DPG **87.8** | GenEval **0.88** / DPG **87.4** |

The longer runs use the same sampler and weak model, and differ only in the checkpoint, the CFG scale and -- at
512 -- the window:

| | ImageNet 256, ep320 | ImageNet 512, ep280 |
|---|---|---|
| weights | `weights-ep320.pth` | `weights-ep280.pth` |
| guidance | CFG **1.625** + AG 2.0 | CFG 2.0 + AG 2.0 |
| guidance window | `[0.05, 0.9]` | `[0.05, 0.9]` (not 0.75) |
| everything else | unchanged | unchanged |
| result | FID-50k **1.3525** (IS 267.2) | FID-50k **1.3541** (IS 297.4) |

Unguided (`--cfg 1.0`, no weak model, same sampler and weights): **3.69** at 256, **4.19** at 512.

Re-verified end to end from this tree: 1.4179 (IS 265.5), 1.5874 (IS 288.3), 0.8956 / 87.76 at
512 and 0.8840 / 87.22 at 1024.

The two ways to use the weak model: `--autoguide_mix 0` makes it take the unconditional branch, which is
**AutoGuidance alone** at scale `--cfg`; a positive `--autoguide_mix a` keeps CFG at `--cfg` and adds an
AutoGuidance term of scale `a`, which is the combination the table above reports (three network calls per step).
`--cfg 1.0` skips guidance altogether, so it cannot be combined with a weak model — the scripts refuse it rather
than quietly returning unguided samples.

A quick look at a checkpoint, without scoring it (safe beside training):

```bash
cd detour && python ../tools/sample_grid_ckpt.py exps/my-run/checkpoint-last.pth --cfg 1.0
```

Precision and recall use the ADM evaluator. `tools/prc_adm.py` scores a **directory of PNGs** against an ADM
reference batch, so generate the samples with `JIT_KEEP_SAMPLES=1`, which stops the evaluator deleting them:

```bash
# 1. generate 50k samples and keep them (this also prints FID-50k and IS)
JIT_KEEP_SAMPLES=1 MODEL=JiT-XL/16 EVAL_ROOT=/scratch scripts/imagenet/eval.sh exps/<run>/weights-ep320.pth \
    --cfg 1.625 --autoguide_ckpt exps/<run>/weights-ep20.pth --autoguide_mix 2.0
# the last line of that run prints the directory the PNGs are in

# 2. the ADM reference batch for this resolution
curl -LO https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/VIRTUAL_imagenet256_labeled.npz
#   512: .../ref_batches/imagenet/512/VIRTUAL_imagenet512.npz

# 3. precision / recall
python tools/prc_adm.py <sample directory> VIRTUAL_imagenet256_labeled.npz prc.json
```

Point `EVAL_ROOT` at something with room: 50k PNGs are about 6 GB at 256 and 24 GB at 512.
`tools/sample_npz.py` is a different path — it packs class-balanced samples into guided-diffusion's own `.npz`
format for `evaluations/evaluator.py`, and `prc_adm.py` does not read it.

For text-to-image, GenEval and DPG-Bench come from an external harness — install the two evaluator packages of
[nanogen-evals](https://github.com/nanovisionx/nanogen-evals) and point `T2I_EVAL_SRC` at a directory holding
`eval/geneval.py` and `eval/dpgbench.py`, thin wrappers that expose them as `GenEvalEvaluator` and `DPGEvaluator`:

```bash
git clone https://github.com/nanovisionx/nanogen-evals
# --no-deps is required: both packages declare torch>=2.10 and a plain install replaces the torch 2.7.1 pinned
# above, leaving torchvision behind it ("operator torchvision::nms does not exist"). pandas is the one runtime
# dependency they need that nothing else pulls in.
pip install --no-deps -e nanogen-evals/geneval -e nanogen-evals/dpgbench
pip install pandas
export T2I_EVAL_SRC=/path/to/wrappers      # the directory holding eval/geneval.py and eval/dpgbench.py
```

Then score a checkpoint (the settings come from the checkpoint itself; `--limit N` scores only the first N prompts,
for a quick check):

Both published rows come from **one** checkpoint and one set of weights — stage 4 at iteration 200k, the EMA with
decay 0.9995 (`--eval_ema2`) — sampled with Heun on 30 steps of the power-2 grid, with the stage's resolution shift
applied to the sampling times too. Only the guidance differs, chosen per resolution by a sweep:

Both are the defaults, so neither command needs a guidance flag — the scale follows the resolution being scored:

```bash
# 1024, as the checkpoint was trained: CFG 6, standard guidance  -> GenEval 0.88, DPG 87.4
torchrun --nproc_per_node=8 tools/t2i_eval_ckpt.py --ckpt <stage 4 checkpoint> --out <dir>

# the same checkpoint at 512: CFG 14, standard guidance                         -> GenEval 0.90, DPG 87.8
torchrun --nproc_per_node=8 tools/t2i_eval_ckpt.py --ckpt <stage 4 checkpoint> --out <dir> \
    --set "--img_size 512 --t_shift 2.0"
```

A scale suffix selects the code-guidance mode: `n` rescales the guided code to the norm of the unguided one
(`norm`), `c` clamps it to `max(norm, sqrt(C))` (`normc`), and no suffix is plain CFG on image and code. The longer
EMA (0.9999) scores higher at 512 (0.911 / 88.0) but clearly lower at 1024 (0.850), so the paper reports the single
released average at both resolutions.

## Layout

| Path | Contents |
|---|---|
| `detour/` | the model and training: `denoiser.py` (the detour path, every schedule, the samplers), `model_jit.py`, `main_jit.py` (flags), `engine_jit.py`, `encoder.py` (frozen encoder), `prepare_ref.py`, `util/` |
| `detour/t2i/` | text-to-image: `jitddt.py` and `model.py` (architecture), `text.py` (frozen Qwen), `data.py` and `captions.py` (mixes and captions), `train.py`, `engine.py`, `eval_t2i.py`, `evaluators.py` |
| `scripts/` | the launchers, one per job — [`scripts/README.md`](scripts/README.md) |
| `tools/` | data packing, sampling and scoring — [`tools/README.md`](tools/README.md) |
| `assets/detour_init/` | the code bases, one per encoder and code width |

## Notes

- The code basis in `--detour_init` is tied to its encoder: `detour_init_dinov2b-k4_C768.pt` goes with
  `--rae_encoder dinov2b-k4`, `detour_init_dinov2b_C768.pt` with `dinov2b-k1`.
- Multi-node or cross-socket PCIe GPUs: `export NCCL_P2P_LEVEL=SYS`.
- The first distributed start may compile NCCL kernels and look like a hang; set
  `CUDA_CACHE_MAXSIZE=4294967296` so the result is cached for later starts.
- The text-to-image stages keep their run directories on a local disk (`EXP_ROOT`): a write to a full shared drive
  kills the training process at its next print.
- This is the release tree: the paper's main results and what reproduces them. The ablations, the convergence study
  and the data-building pipeline are not included.

## Acknowledgements

The backbone, the pixel-space baseline and the FID protocol follow **JiT** — *Back to Basics: Let Denoising
Generative Models Denoise*, Tianhong Li and Kaiming He ([arXiv:2511.13720](https://arxiv.org/abs/2511.13720),
[github.com/LTH14/JiT](https://github.com/LTH14/JiT)). The code in `detour/` derives from that repository and keeps
its MIT licence in `detour/LICENSE`; FID and IS are computed with its fork of `torch-fidelity`.

The frozen encoder is DINOv2 and the text encoder is Qwen3.5.
