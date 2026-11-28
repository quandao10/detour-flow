"""Class-balanced samples from a JiT / Detour checkpoint as the ADM evaluator's .npz (arr_0: N x 256 x 256 x 3 uint8),
for precision / recall / FID / sFID / IS with guided-diffusion's evaluations/evaluator.py.

One process per GPU, then pack (run from detour/):
  for r in 0..7: CUDA_VISIBLE_DEVICES=$r python ../tools/sample_npz.py gen <weights.pth> <prefix> $r 8 [--per_class 50] &
  python ../tools/sample_npz.py pack <prefix> 8 <out.npz>
Defaults: EMA2 weights, unguided (cfg 1.0), Heun 50 -- the settings of every FID in the README. Sample i has class
i // per_class; each batch of 100 is seeded by its first index, so the set does not depend on the number of GPUs.
pack shuffles the samples by default (fixed seed; the class of each sample is stored in `labels`), because the ADM
evaluator's Inception Score is wrong on class-ordered samples.
"""
import argparse
import os
import sys

import numpy as np


def gen(a):
    import torch
    sys.path.insert(0, os.getcwd())
    from denoiser import Denoiser
    ck = torch.load(a.weights, map_location='cpu', weights_only=False)
    args = ck['args']
    args.cfg, args.sampling_method, args.num_sampling_steps = a.cfg, 'heun', a.steps
    m = Denoiser(args).cuda().eval()
    m.load_state_dict(ck[a.key])
    m.steps, m.method, m.time_grid, m.cfg_scale = a.steps, 'heun', a.time_grid, a.cfg
    m.grid_power = a.grid_power
    m.cfg_interval = (a.interval_min, a.interval_max)
    epoch = ck['epoch'] + 1
    del ck
    n = 1000 * a.per_class
    labels = np.repeat(np.arange(1000), a.per_class)
    idx = np.arange(a.rank, n, a.world)
    out = np.zeros((len(idx), 256, 256, 3), np.uint8)
    print(f'epoch {epoch} weights {a.key} cfg {a.cfg} ({a.interval_min}, {a.interval_max}) heun {a.steps} '
          f'grid {a.time_grid} p={a.grid_power}: rank {a.rank} makes {len(idx)} of {n}', flush=True)
    bs = 100
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        torch.manual_seed(int(b[0]))
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            x = m.generate(torch.tensor(labels[b], device='cuda'))
        out[i:i + len(b)] = ((x.float() + 1) * 127.5).clamp(0, 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
        if (i // bs) % 10 == 0:
            print(f'rank {a.rank}: {i + len(b)} / {len(idx)}', flush=True)
    tmp = f'{a.prefix}_r{a.rank}.tmp.npy'
    np.save(tmp, out)
    os.replace(tmp, f'{a.prefix}_r{a.rank}.npy')
    print(f'rank {a.rank} done', flush=True)


def pack(a):
    parts = [np.load(f'{a.prefix}_r{r}.npy', mmap_mode='r') for r in range(a.world)]
    arr = np.zeros((sum(len(p) for p in parts), 256, 256, 3), np.uint8)
    for r, p in enumerate(parts):
        arr[r::a.world] = p   # rank r made indices r, r + world, ...
    labels = np.arange(len(arr)) // (len(arr) // 1000)
    if a.shuffle_seed >= 0:
        # the ADM evaluator splits samples into 10 consecutive chunks for the Inception Score without shuffling: in
        # class order each chunk holds only 100 classes and IS comes out about 2x too low. FID / sFID / P / R ignore order.
        perm = np.random.RandomState(a.shuffle_seed).permutation(len(arr))
        arr, labels = arr[perm], labels[perm]
    np.savez(a.out + '.tmp.npz', arr_0=arr, labels=labels)
    os.replace(a.out + '.tmp.npz', a.out)
    print('packed', arr.shape, 'shuffled' if a.shuffle_seed >= 0 else 'class order', '->', a.out, flush=True)
    for r in range(a.world):
        os.remove(f'{a.prefix}_r{r}.npy')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='mode', required=True)
    g = sub.add_parser('gen')
    g.add_argument('weights'); g.add_argument('prefix'); g.add_argument('rank', type=int); g.add_argument('world', type=int)
    g.add_argument('--per_class', type=int, default=50)
    g.add_argument('--key', default='model_ema2', choices=['model', 'model_ema1', 'model_ema2'])
    g.add_argument('--cfg', type=float, default=1.0)
    g.add_argument('--interval_min', type=float, default=0.0)
    g.add_argument('--interval_max', type=float, default=1.0)
    g.add_argument('--steps', type=int, default=50)
    g.add_argument('--time_grid', default='uniform', choices=['uniform', 'power'])
    g.add_argument('--grid_power', type=float, default=1.0, help="time_grid power: t = u^p, p < 1 = more steps near data")
    k = sub.add_parser('pack')
    k.add_argument('prefix'); k.add_argument('world', type=int); k.add_argument('out')
    k.add_argument('--shuffle_seed', type=int, default=0,
                   help='shuffle the samples (needed for a correct ADM Inception Score); -1 keeps class order '
                        '(index // per_class = class, as analysis/semantic_x0/prc_per_class.py expects)')
    a = p.parse_args()
    gen(a) if a.mode == 'gen' else pack(a)
