"""Image-fidelity metrics for the T2I convergence study (pixel vs RAE latent vs Detour), against held-out Flux2M images:
the prompts and images of the last 3 shards of the flux2m release (never trained on: `flux2m_train` drops them).

  fid            FID (Inception, torch-fidelity) of N generated vs the N real images of the same prompts, 256 px
  patch_fid      FID of native-resolution 64 px crops (4 per image, fixed positions), upsampled only by Inception:
                 judges texture and fine detail rather than layout
  hf_gap         mean |log10 P_gen(f) - log10 P_real(f)| over the top half of spatial frequencies (radially averaged
                 power spectrum of the luminance, averaged over the set): missing or excess fine detail
  sharpness      mean Laplacian variance of generated / of real luminance (1 = as sharp as real; < 1 smoother)
plus the two spectra (for plots). `image_metrics(gen, real)` is used for model samples and for the RAE reconstruction
ceiling alike.
"""
import glob
import io
import json
import os
import tarfile
import time

import numpy as np
import torch

import util.misc as misc

CROP, CROPS = 64, ((0, 0), (0, 192), (192, 0), (96, 96))   # (y, x) of the 4 patches per 256 px image


def heldout_flux(data_root, n, img_size=256):
    """first n (prompt, uint8 HWC image) of the 3 held-out flux2m shards, in shard / key order."""
    from PIL import Image
    from util.crop import center_crop_arr
    shards = sorted(glob.glob(os.path.join(data_root, 't2i-mix', 'flux2m', '*.tar')))[-3:]
    caps, imgs = [], []
    for s in shards:
        with tarfile.open(s) as tf:
            members = {m.name: m for m in tf.getmembers()}
            for k in sorted(k[:-5] for k in members if k.endswith('.json') and k[:-5] + '.jpg' in members):
                j = json.loads(tf.extractfile(members[k + '.json']).read())
                shorts = [c for c in (j.get('caption_short') or []) if c.strip()]
                if not shorts:
                    continue
                im = Image.open(io.BytesIO(tf.extractfile(members[k + '.jpg']).read())).convert('RGB')
                caps.append(' '.join(shorts[0].split()))
                imgs.append(np.array(center_crop_arr(im, img_size)))
                if len(caps) == n:
                    return caps, np.stack(imgs)
    return caps, np.stack(imgs)


class _Arr(torch.utils.data.Dataset):
    def __init__(self, a):
        self.a = a

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        return torch.from_numpy(np.ascontiguousarray(self.a[i])).permute(2, 0, 1)   # uint8 CHW, as torch-fidelity


def _fid(a, b):
    from torch_fidelity import calculate_metrics
    return float(calculate_metrics(input1=_Arr(a), input2=_Arr(b), fid=True, batch_size=100, cuda=True,
                                   verbose=False)['frechet_inception_distance'])


def _patches(x):
    return np.concatenate([x[:, y:y + CROP, c:c + CROP] for y, c in CROPS])


def _lum(x):
    return torch.from_numpy(x).float().cuda() @ torch.tensor([0.299, 0.587, 0.114], device='cuda')


def _spectrum(x, bs=500):
    """radially averaged power spectrum of the luminance, averaged over images: [S // 2] (log10)."""
    S = x.shape[1]
    yy, xx = torch.meshgrid(torch.arange(S, device='cuda') - S // 2, torch.arange(S, device='cuda') - S // 2, indexing='ij')
    r = torch.sqrt(yy.float() ** 2 + xx.float() ** 2).round().long().clamp(max=S // 2 - 1).flatten()
    tot = torch.zeros(S // 2, device='cuda', dtype=torch.float64)
    cnt = torch.bincount(r, minlength=S // 2).double()
    for i in range(0, len(x), bs):
        l = _lum(x[i:i + bs])
        l = l - l.mean(dim=(1, 2), keepdim=True)
        p = torch.fft.fftshift(torch.fft.fft2(l), dim=(-2, -1)).abs().pow(2).flatten(1).double().sum(0)
        tot += torch.zeros_like(tot).index_add_(0, r, p)
    return (tot / cnt / len(x)).log10().cpu().numpy()


def _sharpness(x, bs=500):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], device='cuda').view(1, 1, 3, 3)
    v = []
    for i in range(0, len(x), bs):
        l = _lum(x[i:i + bs]).unsqueeze(1)
        v.append(torch.nn.functional.conv2d(l, k).flatten(1).var(dim=1))
    return float(torch.cat(v).mean())


def image_metrics(gen, real):
    """gen, real: uint8 [N, S, S, 3] numpy (same prompts, same order) -> metrics dict (one GPU)."""
    sg, sr = _spectrum(gen), _spectrum(real)
    hi = slice(len(sg) // 2, None)
    return {'fid': _fid(gen, real), 'patch_fid': _fid(_patches(gen), _patches(real)),
            'hf_gap': float(np.abs(sg[hi] - sr[hi]).mean()), 'hf_bias': float((sg[hi] - sr[hi]).mean()),
            'sharpness': _sharpness(gen) / _sharpness(real), 'n': len(gen),
            'spectrum_gen': sg.tolist(), 'spectrum_real': sr.tolist()}


def run_detail(model_without_ddp, text_encoder, args, it):
    """Collective. EMA weights (as run_eval), N held-out Flux prompts split over the ranks, CFG --eval_detail_cfg;
    rank 0 writes output_dir/eval/detail_iter_NNNNNN.json and a sample strip of the first 16 images."""
    from t2i.eval_t2i import _generate
    rank, world = misc.get_rank(), misc.get_world_size()
    t0 = time.time()
    model = model_without_ddp
    model.eval()
    params = list(model.parameters())
    ema = model.ema_params2 if getattr(args, 'eval_ema2', False) else model.ema_params1
    backup = [p.detach().to('cpu', copy=True) for p in params]
    for p, e in zip(params, ema):
        p.data.copy_(e)
    torch.cuda.empty_cache()
    caps, real = heldout_flux(args.data_root, args.eval_detail, args.img_size)
    mine = list(range(rank, len(caps), world))
    imgs = _generate(model, text_encoder, [caps[i] for i in mine], 7000 + 1000 * rank, args.eval_bsz, args.eval_detail_cfg)
    out_dir = os.path.join(args.output_dir, 'eval')
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, 'detail_rank{}.npy'.format(rank)), imgs)
    torch.distributed.barrier()
    for p, b in zip(params, backup):
        p.data.copy_(b.to(p.device))
    if rank == 0:
        gen = np.zeros_like(real)
        for r in range(world):
            gen[r::world] = np.load(os.path.join(out_dir, 'detail_rank{}.npy'.format(r)))
        res = dict(image_metrics(gen, real), iter=it, cfg=args.eval_detail_cfg, seconds=round(time.time() - t0))
        with open(os.path.join(out_dir, 'detail_iter_{:06d}.json'.format(it)), 'w') as f:
            json.dump(res, f)
        from PIL import Image
        Image.fromarray(np.concatenate(list(gen[:16]), axis=1)).save(os.path.join(out_dir, 'detail_iter_{:06d}.jpg'.format(it)),
                                                                     quality=92)
        np.save(os.path.join(out_dir, 'detail_iter_{:06d}_first64.npy'.format(it)), gen[:64])
        for r in range(world):
            os.remove(os.path.join(out_dir, 'detail_rank{}.npy'.format(r)))
        print('detail eval it {}: fid {:.2f} patch_fid {:.2f} hf_gap {:.3f} sharpness {:.3f} ({:.0f} s)'.format(
            it, res['fid'], res['patch_fid'], res['hf_gap'], res['sharpness'], res['seconds']), flush=True)
    torch.distributed.barrier()


def run_samples(model_without_ddp, text_encoder, args, it):
    """Collective. EMA weights; every prompt of --eval_samples_file (JSON list) with --eval_samples_seeds noise seeds
    (the same seeds for every run), CFG --eval_detail_cfg. Rank 0 saves output_dir/eval/samples_iter_NNNNNN.npy,
    uint8 [seeds, prompts, H, W, 3], for picking qualitative examples."""
    from t2i.eval_t2i import _generate
    rank, world = misc.get_rank(), misc.get_world_size()
    model = model_without_ddp
    model.eval()
    params = list(model.parameters())
    ema = model.ema_params2 if getattr(args, 'eval_ema2', False) else model.ema_params1
    backup = [p.detach().to('cpu', copy=True) for p in params]
    for p, e in zip(params, ema):
        p.data.copy_(e)
    torch.cuda.empty_cache()
    prompts = json.load(open(args.eval_samples_file))
    out_dir = os.path.join(args.output_dir, 'eval')
    os.makedirs(out_dir, exist_ok=True)
    mine = list(range(rank, len(prompts), world))
    for s in range(args.eval_samples_seeds):
        imgs = _generate(model, text_encoder, [prompts[i] for i in mine], 900000 + 100000 * s + 1000 * rank, args.eval_bsz,
                         args.eval_detail_cfg)
        np.save(os.path.join(out_dir, 'samples_s{}_rank{}.npy'.format(s, rank)), imgs)
    torch.distributed.barrier()
    for p, b in zip(params, backup):
        p.data.copy_(b.to(p.device))
    if rank == 0:
        S = args.img_size
        allimg = np.zeros((args.eval_samples_seeds, len(prompts), S, S, 3), np.uint8)
        for s in range(args.eval_samples_seeds):
            for r in range(world):
                f = os.path.join(out_dir, 'samples_s{}_rank{}.npy'.format(s, r))
                allimg[s, r::world] = np.load(f)
                os.remove(f)
        np.save(os.path.join(out_dir, 'samples_iter_{:06d}.npy'.format(it)), allimg)
        print('samples it {}: {} prompts x {} seeds'.format(it, len(prompts), args.eval_samples_seeds), flush=True)
    torch.distributed.barrier()
