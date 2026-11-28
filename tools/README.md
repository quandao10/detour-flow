# Tools

Helpers around the training code: preparing ImageNet, building a code basis for another encoder, sampling from a checkpoint, and scoring one.
Each runs on its own and prints its usage. Nothing here is imported by `detour/`.

The text-to-image data is not built here — it is downloaded ready to use, one stage at a time, by
`scripts/t2i/download_data.sh`.

## Preparing ImageNet

| File | What it does |
|---|---|
| `make_imagenet256_wds.py` | Packs ImageNet train (an ImageFolder of class directories) into WebDataset shards of 256×256 ADM centre crops — one JPEG and its class index per sample, globally shuffled so every shard mixes classes. About 10 minutes with 32 processes, 51 GB. |
| `make_imagenet256_wds_hf.py` | The same shards straight from the `ILSVRC/imagenet-1k` parquet files on the Hub, without extracting 1.28M files first. It rebuilds the ImageFolder listing and checks that every label matches its class's sorted index. |

```bash
python tools/make_imagenet256_wds.py --src $DATA_PATH --dst /path/to/imagenet-256-wds --num-shards 1024 --procs 32
```

Pass the result to the launchers as `DATA_WDS`. Decoding full-size JPEGs is CPU-heavy and becomes the bottleneck
below about 16 free cores per 4 GPUs, which is the whole reason these exist.

The shards are split across ranks whole, so `--num-shards` must be divisible by the number of training GPUs: the
default 1024 fits 1, 2, 4 or 8 GPUs. Measured here: 1,281,167 images packed in 4.3 minutes with 96 processes.

`--size` sets the crop: 256 for the 256 model, `--size 512` for the 512 one, which trains on its own shard set.

## Other encoders and code widths

The detour path is not tied to DINOv2-B. `--rae_encoder` selects any encoder in `detour/encoder.py`, and the code
width follows it: `Phi = pixel_shuffle(code, 16)` gives the state `k = C/256` channels, so a 768-d code is exactly
the RGB patch (k = 3) and a 1024-d code needs one extra channel, zero in the clean image. Each encoder needs its
own basis file, passed as `--detour_init`. These ship, and are the ones the paper's runs used:

| `--detour_init assets/detour_init/…` | `--rae_encoder` | C | state channels |
|---|---|---|---|
| `detour_init_dinov2b-k4_C768.pt` | `dinov2b-k4` (released recipe) | 768 | 3 |
| `detour_init_dinov2b_C768.pt` | `dinov2b-k1` | 768 | 3 |
| `detour_init_dinov2l-k4_C1024.pt` | `dinov2l-k4`, the whole code | 1024 | 4 |
| `detour_init_dinov2l-k4-pca_C768.pt` | `dinov2l-k4` projected onto its top 768 directions | 768 | 3 |
| `detour_init_dinov2l-k4-trunc_C768.pt` | `dinov2l-k4` with the first 768 channels kept | 768 | 3 |
| `detour_init_maeb-k4_C768.pt` | `maeb-k4` | 768 | 3 |
| `detour_init_clipb-k4_C768.pt` | `clipb-k4` | 768 | 3 |

| File | What it does |
|---|---|
| `make_code_basis.py` | Builds the basis (`mu`, `U`, `scale`, `C`) for any encoder: `--mode full` keeps the whole code, `--mode pca` projects onto the top `--C` directions, `--mode trunc` keeps the first `--C` channels. One GPU, reads the ImageNet shards. |

```bash
python tools/make_code_basis.py --encoder dinov2l-k4 --mode full --wds /path/to/imagenet-256-wds
```

## Sampling

| File | What it does |
|---|---|
| `sample_grid_ckpt.py` | A fixed-noise 8×8 class grid from a checkpoint, EMA2 weights, Heun 50 — the quickest look at a model. Safe to run beside training. |
| `sample_npz.py` | Class-balanced samples as the ADM evaluator's `.npz`, one process per GPU and then `pack`. This is the input to `prc_adm.py`. |

```bash
cd detour && python ../tools/sample_grid_ckpt.py exps/my-run/checkpoint-last.pth --cfg 1.0
```

## Scoring

| File | What it does |
|---|---|
| `prc_adm.py` | Precision and recall as in the ADM evaluator (Inception-v3 pool features, k = 3 nearest-neighbour manifolds) against the reference batch, with FID as a cross-check. Takes the `.npz` from `sample_npz.py`. |
| `t2i_eval_ckpt.py` | GenEval and DPG-Bench of a text-to-image checkpoint at a chosen resolution, on 8 GPUs. Needs the external evaluation harness (`T2I_EVAL_SRC`, see the main README). |

FID and IS do not need a tool: `scripts/imagenet/eval.sh` scores a checkpoint directly.
