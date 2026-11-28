"""T2I preview: 16 fixed prompts with ground truth, each with a fixed and a new noise,
logged every --preview_every iterations (t2i/train.py)."""
import glob
import os
import random
import tarfile

import numpy as np
import torch

import util.misc as misc
from engine_jit import wandb_active, wandb

def flux_prompts(flux_dir, n=16, seed=0):
    """n (caption, image) pairs drawn with a fixed seed from the last Flux shard: the same prompts in every run and
    every epoch. Images are uint8 [3, H, W] tensors (the ground truth of each prompt)."""
    import io
    from PIL import Image
    import json
    # raw Flux2M (shards/*.tar: jpg + txt) or its t2i-pretrain-mix release (*.tar: jpg + json, caption_short[0] = prompt)
    shards = sorted(glob.glob(os.path.join(flux_dir, 'shards', '*.tar')) or glob.glob(os.path.join(flux_dir, '*.tar')))
    if not shards:
        raise FileNotFoundError('no shards in --flux_dir {}: the previews take their prompts from its last shard'
                                .format(flux_dir))
    shard = shards[-1]
    with tarfile.open(shard) as tf:
        members = {m.name: m for m in tf.getmembers()}
        ext = '.txt' if any(k.endswith('.txt') for k in members) else '.json'
        keys = sorted(k[:-len(ext)] for k in members if k.endswith(ext) and k[:-len(ext)] + '.jpg' in members)
        pick = random.Random(seed).sample(keys, n)
        raw = [tf.extractfile(members[k + ext]).read().decode('utf-8') for k in pick]
        caps = [' '.join((r if ext == '.txt' else json.loads(r)['caption_short'][0]).split()) for r in raw]
        imgs = [torch.from_numpy(np.array(Image.open(io.BytesIO(tf.extractfile(members[k + '.jpg']).read())).convert('RGB')))
                .permute(2, 0, 1) for k in pick]
    return caps, imgs


# preview prompts with their ground-truth images: (source under --data_root/t2i-mix, count); the last shard of each
# source, drawn once with a fixed seed, so every preview of every run shows the same prompts
PREVIEW_MIX = (('flux2m', 6), ('journeydb', 2), ('megalith', 4), ('sa1b', 2), ('finet2i_syn_original', 2))


def mix_prompts(data_root, img_size=256, seed=0):
    """(captions, uint8 [3, S, S] ground-truth images) from the cleaned t2i-mix release: the first short caption (the
    generation prompt for the synthetic sources), images center-cropped to img_size as in training."""
    import io
    import json
    from PIL import Image
    from util.crop import center_crop_arr
    caps, imgs = [], []
    for name, n in PREVIEW_MIX:
        shard = sorted(glob.glob(os.path.join(data_root, 't2i-mix', name, '*.tar')))[-1]
        with tarfile.open(shard) as tf:
            members = {m.name: m for m in tf.getmembers()}
            keys = sorted(k[:-5] for k in members if k.endswith('.json') and k[:-5] + '.jpg' in members)
            got = 0
            for k in random.Random(seed).sample(keys, min(len(keys), 8 * n)):
                j = json.loads(tf.extractfile(members[k + '.json']).read())
                shorts = [c for c in (j.get('caption_short') or []) if c.strip()]
                cap = ' '.join((shorts[0] if shorts else j.get('caption_dense', '')).split())
                if not cap:
                    continue
                im = Image.open(io.BytesIO(tf.extractfile(members[k + '.jpg']).read())).convert('RGB')
                caps.append(cap)
                imgs.append(torch.from_numpy(np.array(center_crop_arr(im, img_size))).permute(2, 0, 1))
                got += 1
                if got == n:
                    break
    return caps, imgs


def _label(img, text):
    """white strip with a label above an HWC uint8 image."""
    from PIL import Image, ImageDraw, ImageFont
    strip = Image.new('RGB', (img.shape[1], 44), (255, 255, 255))
    try:
        font = ImageFont.load_default(size=30)
    except TypeError:
        font = ImageFont.load_default()
    ImageDraw.Draw(strip).text((8, 6), text, fill=(0, 0, 0), font=font)
    return np.concatenate([np.array(strip), img], axis=0)


def _probe_sheet(imgs, probe, cols=6):
    """--preview_probe: square tiles in a grid of `cols`, the non-square ones in a row below, each under its label."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    def tile(im, text):                                            # im: [3, H, W] uint8 -> labelled HWC
        a = im.permute(1, 2, 0).numpy()
        strip = Image.new('RGB', (a.shape[1], 32), (255, 255, 255))
        ImageDraw.Draw(strip).text((6, 4), text, fill=(0, 0, 0), font=font)
        return np.concatenate([np.array(strip), a], axis=0)
    def row(tiles, pad=6):
        h = max(t.shape[0] for t in tiles)
        out = []
        for t in tiles:
            out += [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0)), constant_values=255), np.full((h, pad, 3), 255, np.uint8)]
        return np.concatenate(out[:-1], axis=1)
    sq = [tile(im, lab) for im, (lab, _, hw) in zip(imgs, probe) if hw is None]
    ns = [tile(im, lab) for im, (lab, _, hw) in zip(imgs, probe) if hw is not None]
    rows = [row(sq[i:i + cols]) for i in range(0, len(sq), cols)] + ([row(ns)] if ns else [])
    w = max(r.shape[1] for r in rows)
    out = []
    for r in rows:
        out += [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=255), np.full((10, w, 3), 255, np.uint8)]
    return np.concatenate(out[:-1], axis=0)


@torch.no_grad()
def sample_grid_t2i(model_without_ddp, text_encoder, args, it, seed=0, weights=None):
    """Preview (every rank takes part) with the weights the evaluation uses (EMA2 with --eval_ema2) and the model's sampler,
    at every CFG of --preview_cfgs (default: the model's cfg), each with a fixed noise (seed + prompt index: the same at
    every preview, so iterations compare directly; the same noise at every CFG) and a new noise (drawn from the iteration).
      data grid: 16 prompts with ground truth (PREVIEW_MIX from --data_root, else Flux); one row per CFG,
                 fixed seed | new seed, ground truth on the right of the first row -> samples/iter_NNNNNN.jpg, wandb samples/grid
      probe (--preview_probe): the fixed prompts of t2i/probe_prompts.py (faces, counting, text, styles, non-square);
                 per CFG one sheet, fixed seed | new seed -> samples/probe_cfgC_NNNNNN.jpg, wandb samples/probe_cfgC
    Samples are split over the ranks (one image per call, so an image does not depend on the split).
    weights: None = as above; 'raw' = the online model (--preview_online), same prompts and seeds, saved as
    samples/iter_online_NNNNNN.jpg and probe_online_cfgC_NNNNNN.jpg, wandb samples/grid_online, samples/probe_online_cfgC."""
    import torchvision
    from PIL import Image
    dist = torch.distributed.is_initialized()
    rank, world = (torch.distributed.get_rank(), torch.distributed.get_world_size()) if dist else (0, 1)
    if getattr(args, 'preview_no_grid', False):                     # probe sheets only
        prompts, gt = [], []
    elif getattr(args, 'data_mix', '') and all(glob.glob(os.path.join(args.data_root, 't2i-mix', name, '*.tar'))
                                             for name, _ in PREVIEW_MIX):   # else (e.g. a Flux-only node): Flux prompts
        prompts, gt = mix_prompts(args.data_root, args.img_size)
    else:
        prompts, gt = flux_prompts(args.flux_dir)
    m = model_without_ddp
    cfg_names = [k for k in ('cfg_scale', 'cfg_pix_scale', 'cfg_code_scale') if hasattr(m, k)]
    cfg_old = {k: getattr(m, k) for k in cfg_names}
    pc = getattr(args, 'preview_cfgs', '')
    cfgs = [float(x) for x in pc.split(',')] if pc else [m.cfg_scale]
    n, S = len(prompts), args.img_size
    jobs = [(c, k, i) for c in range(len(cfgs)) for k in range(2) for i in range(n)]      # k = 0: fixed noise, 1: new
    mine = jobs[rank::world]
    local = torch.zeros(max(-(-len(jobs) // world), 1), 3, S, S, dtype=torch.uint8, device='cuda')
    from t2i.probe_prompts import probe_for
    probe = probe_for(S, getattr(args, 'preview_probe_ext', False)) if getattr(args, 'preview_probe', False) else []
    nk = 1 if getattr(args, 'preview_fixed_only', False) else 2                 # 1: fixed seed only
    pjobs = [(c, k, i) for c in range(len(cfgs)) for k in range(nk) for i in range(len(probe))]
    pmine = pjobs[rank::world]
    PM = max([S] + [max(hw) for _, _, hw in probe if hw is not None])
    plocal = torch.full((max(-(-len(pjobs) // world), 1), 3, PM, PM), 255, dtype=torch.uint8, device='cuda')

    def sample(text, c, k, i, off, hw=None):
        for name in cfg_names:
            setattr(m, name, cfgs[c])
        m.gen_hw = hw                                                   # None: the square training size
        try:
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(seed + off + i if k == 0 else 1_000_003 * (it + 1) + off + i)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    img = m.generate(text_encoder([text]))
        finally:
            m.gen_hw = None
        return ((img[0].float() + 1) / 2).clamp(0, 1).mul(255).round().to(torch.uint8)

    m.eval()
    ema2 = getattr(args, 'eval_ema2', False)
    raw = weights == 'raw' or (weights is None and getattr(args, 'eval_raw', False))
    tagw = 'online_' if weights == 'raw' else ''
    params = list(m.parameters())
    backup = None
    if not raw:                         # EMA weights in place; raw weights wait on the CPU
        backup = [p.detach().to('cpu', copy=True) for p in params]
        for p, e in zip(params, m.ema_params2 if ema2 else m.ema_params1):
            p.data.copy_(e)
    try:
        for j, (c, k, i) in enumerate(mine):
            local[j] = sample(prompts[i], c, k, i, 0)
        for j, (c, k, i) in enumerate(pmine):
            img = sample(probe[i][1], c, k, i, 10_000, probe[i][2])
            plocal[j, :, :img.shape[-2], :img.shape[-1]] = img
    finally:
        for name, v in cfg_old.items():
            setattr(m, name, v)
        if backup is not None:
            for p, b in zip(params, backup):
                p.data.copy_(b)
            del backup
        m.train()
    weights = 'raw' if raw else ('EMA2' if ema2 else 'EMA1')
    out = os.path.join(args.output_dir, 'samples')
    gathered = [torch.zeros_like(local) for _ in range(world)] if dist else [local]
    if dist:
        torch.distributed.all_gather(gathered, local)
    if rank == 0 and n:
        ims = [gathered[jj % world][jj // world].cpu() for jj in range(len(jobs))]
        nrow = int(n ** 0.5)
        def grid_of(xs):
            g = torchvision.utils.make_grid(torch.stack(xs).float() / 255, nrow=nrow, padding=2, pad_value=1.0)
            return (g.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
        truth = _label(grid_of([g if g.shape[-1] == S else torch.nn.functional.interpolate(g[None].float(), size=(S, S), mode='bilinear')[0].round().to(torch.uint8) for g in gt]), 'ground truth')
        gap = np.full((truth.shape[0], 24, 3), 255, dtype=np.uint8)
        rows = []
        for c in range(len(cfgs)):
            base = c * 2 * n
            fixed = _label(grid_of(ims[base:base + n]), 'iter {}  ·  {}  ·  cfg {:g}  ·  fixed seed'.format(it, 'online' if raw else weights, cfgs[c]))
            fresh = _label(grid_of(ims[base + n:base + 2 * n]), 'cfg {:g}  ·  new seed'.format(cfgs[c]))
            third = truth if c == 0 else np.full_like(truth, 255)
            rows.append(np.concatenate([fixed, gap, fresh, gap, third], axis=1))
        grid = np.concatenate([r for row in rows for r in (row, np.full((16, row.shape[1], 3), 255, np.uint8))][:-1], axis=0)
        cap = 'iteration {} | rows: cfg {} | left: fixed seed, middle: new seed, right: ground truth | {} weights, {} {} steps'.format(
            it, ', '.join('{:g}'.format(c) for c in cfgs), weights, m.method, m.steps)
        os.makedirs(out, exist_ok=True)
        Image.fromarray(grid).save(os.path.join(out, 'iter_{}{:06d}.jpg'.format(tagw, it)), quality=92)
        listing = '\n'.join('{:2d}. {}'.format(i + 1, p) for i, p in enumerate(prompts))
        with open(os.path.join(out, 'prompts.txt'), 'w') as f:
            f.write('each grid in reading order ({} per row)\n'.format(nrow) + listing + '\n')
        if wandb_active():
            wandb.log({'samples/grid' + ('_online' if tagw else ''): wandb.Image(grid, caption=cap + '\n' + listing), 'global_step': it})
    if probe:
        pg = [torch.zeros_like(plocal) for _ in range(world)] if dist else [plocal]
        if dist:
            torch.distributed.all_gather(pg, plocal)
        if rank == 0:
            def crop(jj):
                hw = probe[pjobs[jj][2]][2]
                h, w = hw if hw is not None else (S, S)
                return pg[jj % world][jj // world][:, :h, :w].cpu()
            os.makedirs(out, exist_ok=True)
            plist = '\n'.join('{} [{}]: {}'.format(lab, '{}x{} (WxH)'.format(hw[1], hw[0]) if hw else S, p) for lab, p, hw in probe)
            with open(os.path.join(out, 'probe_prompts.txt'), 'w') as f:
                f.write(plist + '\n')
            logs = {}
            P = len(probe)
            for c in range(len(cfgs)):
                base = c * nk * P
                fixed = _label(_probe_sheet([crop(base + i) for i in range(P)], probe), 'iter {}  ·  {}  ·  cfg {:g}  ·  fixed seed'.format(it, 'online' if raw else weights, cfgs[c]))
                if nk == 2:
                    fresh = _label(_probe_sheet([crop(base + P + i) for i in range(P)], probe), 'cfg {:g}  ·  new seed'.format(cfgs[c]))
                    sheet = np.concatenate([fixed, np.full((fixed.shape[0], 40, 3), 255, np.uint8), fresh], axis=1)
                else:
                    sheet = fixed
                tag = tagw + 'cfg{:g}'.format(cfgs[c])
                Image.fromarray(sheet).save(os.path.join(out, 'probe_{}_{:06d}.jpg'.format(tag, it)), quality=90)
                if wandb_active():
                    logs['samples/probe_' + tag] = wandb.Image(sheet, caption='iteration {} | cfg {:g} | left: fixed seed, right: new seed | {} weights\n'.format(
                        it, cfgs[c], weights) + plist)
            if logs:
                logs['global_step'] = it
                wandb.log(logs)
    if dist:
        torch.distributed.barrier()
