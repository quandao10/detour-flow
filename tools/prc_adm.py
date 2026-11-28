"""Precision / recall as in the ADM evaluator (guided-diffusion/evaluations/evaluator.py): Inception-v3 pool features
(torch-fidelity's port of the same TF graph), k = 3 nearest-neighbour manifolds, reference = the ADM VIRTUAL batch.
Precision = share of samples inside the reference manifold; recall = share of reference images inside the sample manifold.
Also prints FID against the same reference batch (ADM-style FID) as a sanity check.
  python tools/prc_adm.py <sample_png_dir> <ref.npz> <out.json> [--n 50000]"""
import argparse, glob, json, os
import numpy as np, torch
from PIL import Image
from torch_fidelity.feature_extractor_inceptionv3 import FeatureExtractorInceptionV3

p = argparse.ArgumentParser(); p.add_argument('samples'); p.add_argument('ref'); p.add_argument('out'); p.add_argument('--n', type=int, default=50000)
a = p.parse_args()
dev = 'cuda'
fe = FeatureExtractorInceptionV3('inception-v3-compat', ['2048']).to(dev).eval()

@torch.no_grad()
def feats(batches):
    out = []
    for b in batches:                                  # uint8 [B, 3, H, W]
        out.append(fe(b.to(dev))[0].double().cpu())
    return torch.cat(out)

def ref_batches(arr, bs=250):
    for i in range(0, len(arr), bs): yield torch.from_numpy(arr[i:i + bs]).permute(0, 3, 1, 2).contiguous()

def png_batches(files, bs=250):
    for i in range(0, len(files), bs):
        yield torch.from_numpy(np.stack([np.asarray(Image.open(f).convert('RGB')) for f in files[i:i + bs]])).permute(0, 3, 1, 2).contiguous()

ref = np.load(a.ref)['arr_0']
fr = feats(ref_batches(ref)); print('ref features', tuple(fr.shape), flush=True)
files = sorted(glob.glob(os.path.join(a.samples, '*.png')))[:a.n]
fs = feats(png_batches(files)); print('sample features', tuple(fs.shape), flush=True)

def sqdist(x, y):                                      # squared euclidean, float64 on GPU in blocks
    x, y = x.to(dev), y.to(dev)
    return (x * x).sum(1, keepdim=True) - 2 * x @ y.T + (y * y).sum(1)[None]

def radii(f, k=3, bs=5000):
    r = []
    for i in range(0, len(f), bs):
        d = torch.cat([sqdist(f[i:i + bs], f[j:j + bs]) for j in range(0, len(f), bs)], 1)
        r.append(d.kthvalue(k + 1, dim=1).values.cpu())   # k-th neighbour, self (distance 0) excluded
    return torch.cat(r)

def inside(q, f, rad, bs=5000):                        # share of q inside the union of balls (f, rad)
    hit = []
    for i in range(0, len(q), bs):
        ok = torch.zeros(min(bs, len(q) - i), dtype=torch.bool, device=dev)
        for j in range(0, len(f), bs):
            ok |= (sqdist(q[i:i + bs], f[j:j + bs]) <= rad[j:j + bs].to(dev)[None]).any(1)
        hit.append(ok.cpu())
    return torch.cat(hit).double().mean().item()

rr, rs = radii(fr), radii(fs)
prec, rec = inside(fs, fr, rr), inside(fr, fs, rs)

def fid(x, y):
    from scipy import linalg
    mx, my = x.mean(0).numpy(), y.mean(0).numpy(); cx, cy = np.cov(x.numpy(), rowvar=False), np.cov(y.numpy(), rowvar=False)
    cs, _ = linalg.sqrtm(cx.dot(cy), disp=False)
    return float(((mx - my) ** 2).sum() + np.trace(cx + cy - 2 * cs.real))

def fid_stats(x, mu2, s2):                           # FID against the reference batch's full-dataset statistics (ADM FID)
    from scipy import linalg
    mu1, s1 = x.mean(0).numpy(), np.cov(x.numpy(), rowvar=False)
    cs, _ = linalg.sqrtm(s1.dot(s2), disp=False)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cs.real))
z = np.load(a.ref)
res = dict(samples=a.samples, n=len(files), ref=a.ref, n_ref=len(ref), precision=prec, recall=rec, fid_vs_ref=fid(fs, fr),
           fid_adm=fid_stats(fs, z['mu'], z['sigma']) if 'mu' in z.files else None)
print(json.dumps(res, indent=1)); json.dump(res, open(a.out, 'w'), indent=1)
