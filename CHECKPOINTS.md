# Published checkpoints

Every number in [`README.md`](README.md) comes from a file in one public repository,
[**`quandao10/detour-flow`**](https://huggingface.co/quandao10/detour-flow). It holds the checkpoints
behind the main results and nothing else: 7 files, 33.6 GB.

Each file holds the **EMA2** weights only -- the ones that reproduce the published numbers. The optimiser
state, the online weights and EMA1 are not published. `model`, `model_ema1` and `model_ema2` all point at
the same tensors, so the commands in this repository work unchanged and `--eval_ema2` stays correct.
Training cannot be resumed from these files.

## Layout

| Path in the repository | Model | Size |
|---|---|---|
| `imagenet-256/weights-ep200.pth` | Detour-XL/16, 256×256, 200 epochs | 3.36 GB |
| `imagenet-256/weights-ep320.pth` | Detour-XL/16, 256×256, 320 epochs | 3.36 GB |
| `imagenet-256/weights-ep20.pth` | the 256 run at epoch 20, the AutoGuidance weak model | 3.36 GB |
| `imagenet-512/weights-ep160.pth` | Detour-XL/32, 512×512, 160 epochs | 3.41 GB |
| `imagenet-512/weights-ep280.pth` | Detour-XL/32, 512×512, 280 epochs | 3.41 GB |
| `imagenet-512/weights-ep20.pth` | the 512 run at epoch 20, the AutoGuidance weak model | 3.41 GB |
| `t2i/checkpoint-it200000.pth` | Detour-T2I 3.3B, stage C, 200k iterations | 13.27 GB |

```bash
hf download quandao10/detour-flow --include "imagenet-256/*" --local-dir exps
```

Downloading a folder keeps the weak model beside its checkpoint, which is what
`scripts/imagenet/eval.sh` assumes when it derives `--autoguide_ckpt`.

## Which file produces which number

### ImageNet

| Result | Weights | Weak model (AutoGuidance) |
|---|---|---|
| FID-50k **3.69** unguided, 256 | `imagenet-256/weights-ep200.pth` | — |
| FID-50k **1.43**, 256 | `imagenet-256/weights-ep200.pth` | `imagenet-256/weights-ep20.pth` |
| FID-50k **1.3525**, 256 | `imagenet-256/weights-ep320.pth` | `imagenet-256/weights-ep20.pth` |
| FID-50k **4.19** unguided, 512 | `imagenet-512/weights-ep160.pth` | — |
| FID-50k **1.59**, 512 | `imagenet-512/weights-ep160.pth` | `imagenet-512/weights-ep20.pth` |
| FID-50k **1.3541**, 512 | `imagenet-512/weights-ep280.pth` | `imagenet-512/weights-ep20.pth` |

The AutoGuidance reference is always **epoch 20 of the same run**. Epoch 320 at 512 is *worse* than 280
(unguided FID-10k 6.5579 against 6.1962), so 280 is the checkpoint to use there.

### Text-to-image

`t2i/checkpoint-it200000.pth` produces both published rows: GenEval 0.90 / DPG-Bench 87.8 at 512 (CFG 14)
and 0.88 / 87.4 at 1024 (CFG 6).

## Notes

- Sampler settings for every number are in
  [Settings that reproduce the numbers](README.md#settings-that-reproduce-the-numbers).
- Only the checkpoints behind the published numbers are released; intermediate epochs and the earlier
  text-to-image stages are not.
- The text-to-image training corpus is a separate dataset repository,
  [`quandao10/t2i-pretrain-mix`](https://huggingface.co/datasets/quandao10/t2i-pretrain-mix).
