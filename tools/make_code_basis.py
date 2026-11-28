"""Build the detour code basis (mu, U, scale, C) for an encoder, i.e. the --detour_init file.

With --detour_phi pixelshuffle, Phi = pixel_shuffle(code, 16) puts one token's code into k x 16 x 16 state slots,
k = C / 256. A 768-d code (DINOv2-B) is exactly the RGB patch (k = 3); a 1024-d code (DINOv2-L, MAE-L) needs k = 4,
i.e. one extra state channel that is zero in the clean image. The three ways to run a 1024-d encoder:

  --mode full   C = D, U = I          the whole code, k = C / 256 state channels (lossless, no projection)
  --mode pca    C = 768, U = V_C R    top-C principal directions + a fixed random rotation (so the variance is spread
                                      evenly over the code channels, i.e. over the colour planes)
  --mode trunc  C = 768, U = I[:, :C] keep the first C encoder channels, drop the rest (no PCA)

code = (h - mu) @ U / s, s = sqrt(mean code variance), exactly as the other detour_init scripts. Statistics are
streamed (sums of outer products). Phi (unused by pixelshuffle) is the QR of the ridge map code -> patch, written only
when C = 768, where it can be orthonormal. Images: the first 40 per class of 100 classes (every 10th) of the shards.

Run from the repository root (one GPU), with --wds pointing at the 256-px ImageNet shards:
  python tools/make_code_basis.py --encoder dinov2l-k4 --mode full --wds /path/to/imagenet-256-wds
"""
import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'detour'))
from encoder import RAEEncoder  # noqa: E402

CLASSES = set(range(0, 1000, 10))
PER = 40


@torch.no_grad()
def main(a):
    import webdataset as wds
    from torchvision import transforms
    dev = 'cuda'
    enc = RAEEncoder(os.environ.get('RAE_DIR', ''), name=a.encoder).cuda().eval()
    urls = sorted(str(p) for p in Path(a.wds).glob('train-*.tar'))
    assert urls, 'no train-*.tar in {}'.format(a.wds)
    ds = (wds.WebDataset(urls, shardshuffle=False, empty_check=False).decode('pil')
          .map(lambda s: (transforms.functional.to_tensor(s['jpg']), int(s['cls']))).batched(256, partial=True))
    count = {c: 0 for c in CLASSES}
    n = 0
    St = Stt = Sp = Stp = Spp = None
    for x, y in wds.WebLoader(ds, batch_size=None, num_workers=16):
        keep = [i for i, c in enumerate(y.tolist()) if c in count and count[c] < PER]
        for i in keep:
            count[int(y[i])] += 1
        if keep:
            xb = x[keep].cuda() * 2 - 1                                          # [-1, 1], as in JiT training
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = enc.encode(xb).float()                                       # [b, D, 16, 16]
            D = z.shape[1]
            tok = z.flatten(2).transpose(1, 2).reshape(-1, D).double()
            pat = xb.reshape(len(xb), 3, 16, 16, 16, 16).permute(0, 2, 4, 3, 5, 1).reshape(-1, 768).double()
            if St is None:
                St = torch.zeros(D, device=dev, dtype=torch.float64)
                Stt = torch.zeros(D, D, device=dev, dtype=torch.float64)
                Sp = torch.zeros(768, device=dev, dtype=torch.float64)
                Spp = torch.zeros(768, 768, device=dev, dtype=torch.float64)
                Stp = torch.zeros(D, 768, device=dev, dtype=torch.float64)
            n += len(tok)
            St += tok.sum(0); Stt += tok.T @ tok
            Sp += pat.sum(0); Spp += pat.T @ pat; Stp += tok.T @ pat
        if min(count.values()) >= PER:
            break
    mu, mp = St / n, Sp / n
    Ctt = Stt / n - torch.outer(mu, mu)
    Ctp = Stp / n - torch.outer(mu, mp)
    Cpp = Spp / n - torch.outer(mp, mp)
    D = len(mu)
    ev, V = torch.linalg.eigh(Ctt)
    ev, V = ev.flip(0), V.flip(1)

    C = D if a.mode == 'full' else a.C
    assert C <= D, 'C {} > encoder dim {}'.format(C, D)
    if a.mode == 'full':
        U = torch.eye(C, device=dev, dtype=torch.float64)
    elif a.mode == 'pca':
        g = torch.Generator().manual_seed(0)
        R, _ = torch.linalg.qr(torch.randn(C, C, generator=g, dtype=torch.float64))
        U = V[:, :C] @ R.to(dev)                                                 # [D, C], orthonormal columns
    elif a.mode == 'trunc':
        U = torch.eye(D, device=dev, dtype=torch.float64)[:, :C]                 # keep the first C encoder channels
    else:
        raise SystemExit('unknown mode ' + a.mode)

    Ccc = U.T @ Ctt @ U
    s = Ccc.diagonal().mean().sqrt()
    var = Ccc.diagonal() / s ** 2                                                # per code-channel variance (mean 1)
    kept = (U @ U.T @ Ctt).diagonal().sum() / Ctt.diagonal().sum()               # share of token variance in the code
    planes = [round(var[k * 256:(k + 1) * 256].mean().item(), 3) for k in range(C // 256)]
    out = {'mu': mu.float().cpu(), 'U': U.float().cpu(), 'scale': s.float().cpu(), 'C': C, 'eig': ev.float().cpu()}
    r2 = float('nan')
    if C == 768:   # Phi can be orthonormal only for a code that fits one patch; pixelshuffle never reads it
        Acc, Acp = Ccc / s ** 2, U.T @ Ctp / s
        W = torch.linalg.solve(Acc + 1e-2 * torch.eye(C, device=dev, dtype=torch.float64), Acp)
        r2 = (1 - (torch.trace(Cpp) - 2 * torch.trace(W.T @ Acp) + torch.trace(W.T @ Acc @ W)) / torch.trace(Cpp)).item()
        Q, Rq = torch.linalg.qr(W.T)
        out['phi'] = (Q * torch.sign(torch.diagonal(Rq))).float().cpu()
    print('{} mode {}: tokens {}, D {} -> C {} ({} state channels) | token variance kept {:.4f} | code channel var '
          'min/max {:.2f}/{:.2f} | per state channel {} | ridge R2 patch from code {:.3f}'.format(
              a.encoder, a.mode, n, D, C, C // 256, kept.item(), var.min().item(), var.max().item(), planes, r2),
          flush=True)
    tag = '' if a.mode == 'full' else '-' + a.mode
    path = os.path.join(a.out, 'detour_init_{}{}_C{}.pt'.format(a.encoder, tag, C))
    torch.save(out, path)
    print('saved', path, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--encoder', default='dinov2l-k4')
    p.add_argument('--mode', default='full', choices=['full', 'pca', 'trunc'])
    p.add_argument('--C', type=int, default=768, help='code dim for pca / trunc')
    p.add_argument('--wds', default=os.environ.get('DATA_WDS', '/mnt/localssd/imagenet-256-wds'))
    p.add_argument('--out', default=os.path.join(ROOT, 'assets', 'detour_init'))
    main(p.parse_args())
