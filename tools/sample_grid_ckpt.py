"""Fixed-noise sample grid from a JiT / Detour checkpoint: 8 classes x 8 samples, EMA2 weights by default, Heun 50.

Safe to run beside training (reads the checkpoint once; saves are atomic renames). Run from detour/:
  python ../tools/sample_grid_ckpt.py exps/<run>/checkpoint-last.pth [--cfg 1.0] [--weights model_ema2] [--out PNG]
Default output: exps/<run>/samples/ep<NNN>_<weights>_cfg<cfg>.png (epoch = completed epochs in the checkpoint).
"""
import argparse
import os
import sys

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.utils import make_grid

sys.path.insert(0, os.getcwd())
from denoiser import Denoiser  # noqa: E402

# golden retriever, otter, lesser panda, geyser, macaw, valley, balloon, Arctic fox (as in the repo's other grids)
CLASSES = [(207, 'golden retriever'), (360, 'otter'), (387, 'lesser panda'), (974, 'geyser'), (88, 'macaw'),
           (979, 'valley'), (417, 'balloon'), (279, 'Arctic fox')]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('ckpt')
    p.add_argument('--weights', default='model_ema2', choices=['model', 'model_ema1', 'model_ema2'])
    p.add_argument('--cfg', type=float, default=1.0)
    p.add_argument('--steps', type=int, default=50)
    p.add_argument('--per_class', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out', default='')
    p.add_argument('--classes', default='', help="other rows, e.g. '982:groom,981:ballplayer' (default: the 8 classes above)")
    p.add_argument('--grid_power', type=float, default=1.0, help='2.0 = the power-2 time grid of the FID runs; 1.0 = uniform')
    p.add_argument('--interval_min', type=float, default=None, help='CFG interval start (0.0 = guide from t = 0)')
    p.add_argument('--autoguide_ckpt', default='', help='weak model to guide with (the same run at an early epoch)')
    p.add_argument('--autoguide_mix', type=float, default=2.0,
                   help='0 = AutoGuidance alone at scale --cfg (the weak model takes the unconditional branch); '
                        '> 0 = CFG at --cfg plus an AutoGuidance term of this scale')
    p.add_argument('--autoguide_weights', default='model_ema2', choices=['model', 'model_ema1', 'model_ema2'])
    a = p.parse_args()
    classes = [(int(c.split(':')[0]), c.split(':', 1)[1]) for c in a.classes.split(',')] if a.classes else CLASSES

    torch.set_grad_enabled(False)
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    epoch = ck['epoch'] + 1
    args = ck['args']
    args.cfg, args.num_sampling_steps, args.sampling_method = a.cfg, a.steps, 'heun'
    if a.grid_power != 1.0:
        args.time_grid, args.grid_power = 'power', a.grid_power
    if a.interval_min is not None:
        args.interval_min = a.interval_min
    if a.autoguide_ckpt:
        args.autoguide_mix, args.autoguide_min, args.autoguide_max = a.autoguide_mix, None, None
    m = Denoiser(args).cuda().eval()
    m.load_state_dict(ck[a.weights])
    del ck
    m.cfg_scale, m.steps, m.method = a.cfg, a.steps, 'heun'
    if a.autoguide_ckpt:
        assert a.cfg != 1.0, ('--cfg 1.0 skips guidance entirely: use --cfg <scale> --autoguide_mix 0 for '
                              'AutoGuidance alone, or --cfg <s> --autoguide_mix <a> for CFG plus AutoGuidance')
        # the weak model is kept outside the module tree, as in training
        import copy
        g = torch.load(a.autoguide_ckpt, map_location='cpu', weights_only=False)
        guide = copy.deepcopy(m.net)
        miss, unexp = guide.load_state_dict({k[4:]: v for k, v in g[a.autoguide_weights].items() if k.startswith('net.')},
                                            strict=False)
        del g
        print('AutoGuidance {} x{} (missing {}, unexpected {})'.format(a.autoguide_ckpt, a.autoguide_mix, len(miss), len(unexp)))
        m.__dict__['guide_net'] = guide.cuda().eval().requires_grad_(False)
        m.autoguide_mix, m.autoguide_interval = a.autoguide_mix, (None, None)

    labels = torch.tensor([c for c, _ in classes], device='cuda').repeat_interleave(a.per_class)
    torch.manual_seed(a.seed)
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        imgs = m.generate(labels)
    imgs = ((imgs.float() + 1) / 2).clamp(0, 1).cpu()
    grid = make_grid(imgs, nrow=a.per_class, padding=2, pad_value=1.0)
    grid = Image.fromarray((grid.permute(1, 2, 0).numpy() * 255).round().astype('uint8'))

    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 26)
    except OSError:
        font = ImageFont.load_default()
    left, top = 260, 56
    canvas = Image.new('RGB', (grid.width + left, grid.height + top), (255, 255, 255))
    canvas.paste(grid, (left, top))
    d = ImageDraw.Draw(canvas)
    run = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    d.text((left, 14), f'{run} | epoch {epoch} | {a.weights} | cfg {a.cfg} | heun {a.steps}' + (f' p{a.grid_power:g}' if a.grid_power != 1.0 else '') + f' | seed {a.seed}',
           fill=(0, 0, 0), font=font)
    cell = (grid.height - 2) / len(classes)
    for r, (_, name) in enumerate(classes):
        d.text((12, top + r * cell + cell / 2 - 13), name, fill=(0, 0, 0), font=font)

    out = a.out or os.path.join(os.path.dirname(a.ckpt), 'samples', f'ep{epoch:03d}_{a.weights}_cfg{a.cfg:g}.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    canvas.save(out)
    print('saved', out, flush=True)


if __name__ == '__main__':
    main()
