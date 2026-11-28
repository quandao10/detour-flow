"""Standalone GenEval + DPG of a T2I checkpoint at a chosen resolution setting, light enough to run next to a training
job on the same GPUs (the 512 run trains at 512 only; this measures its weights at 256 with the 256 settings).

Only the EMA2 weights are loaded (into the model itself, so the eval's EMA swap is a CPU backup, no extra GPU copy); no
optimizer, no second EMA: ~13 GB weights + ~8 GB text encoder + scorers per GPU. Scoring is t2i/eval_t2i.run_eval,
unchanged, so the numbers compare directly with the in-training evals.

  torchrun --nproc_per_node=8 --master_port=29961 tools/t2i_eval_ckpt.py --ckpt <path> --out <dir> \
      --argv <file with the run's main_jit_t2i.py command line> [--set "--img_size 512 --t_shift 2.0 ..."] \
      [--cfgs 3.0,5.0] [--expect_iter 140000] [--limit 0]
--argv: the command line the model was trained with (its architecture flags); --set: overrides (resolution settings).
With no --set the A2 command line gives the 256 settings (positions 0..15, no time shift)."""
import argparse
import os
import copy
import shlex
import sys
from datetime import timedelta

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'detour')
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import torch
import torch.distributed as dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--argv', default='', help='file with the run\'s main_jit_t2i.py command line; '
                    'by default the settings saved in the checkpoint are used')
    ap.add_argument('--set', default='')
    ap.add_argument('--cfgs', default='', help="guidance scales, e.g. '9,6'; a trailing 'n' rescales the "
                    "guided code to the norm of the unguided one and 'c' clamps it. Default: the paper's choice for "
                    'the resolution being scored, plain 14 at 512 and plain 6 at 1024')
    ap.add_argument('--expect_iter', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--res', type=int, default=0,
                    help='score at this size through Denoiser.at_res, i.e. the model stays at its own resolution and only '
                         'the positions, the time shift and the output size change -- the path the published off-resolution '
                         'numbers were measured with. Prefer this over rebuilding the model with --set "--img_size N".')
    ap.add_argument('--bsz', type=int, default=0,
                    help="images per batch; default: the checkpoint's own --eval_bsz, so the grouping of "
                         'prompts across ranks matches the run that produced the published score')
    ap.add_argument('--benches', default='geneval,dpg', help='geneval, dpg or both')
    o = ap.parse_args()

    if 'WORLD_SIZE' in os.environ:
        # A two-hour timeout, not NCCL's default ten minutes: the only collectives here come after a whole
        # generate-and-score pass, so ranks arrive as much as tens of minutes apart and the default aborts
        # the job (SIGABRT from the watchdog) with the pass already finished.
        dist.init_process_group('nccl', timeout=timedelta(hours=2))
        rank = dist.get_rank()
        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', 0)))
    else:
        rank = 0
    from main_jit_t2i import get_args_parser, add_t2i_args
    from t2i.denoiser import DenoiserT2I
    from t2i.text import TextEncoder
    from t2i.eval_t2i import run_eval

    ck_head = torch.load(o.ckpt, map_location='cpu', weights_only=False, mmap=True)
    if o.argv:
        argv = shlex.split(open(o.argv).read())
        argv = argv[argv.index('main_jit_t2i.py') + 1:] if 'main_jit_t2i.py' in argv else argv
        argv = [x for x in argv if x not in ('--compile', '--wandb', '--fused_adam')] + shlex.split(o.set)
        args = add_t2i_args(get_args_parser()).parse_args(argv)
    else:
        # the checkpoint carries the settings it was trained with
        args = ck_head.get('args')
        if args is None:
            raise SystemExit('this checkpoint has no saved args: pass --argv')
        args = copy.deepcopy(args)
        if o.set:
            over = add_t2i_args(get_args_parser()).parse_args(
                shlex.split(o.set), namespace=copy.deepcopy(args))
            args = over
    # the paper scores both rows from this one checkpoint and EMA, with the guidance its sweep chose per
    # resolution: plain CFG 14 at 512 and plain CFG 6 at 1024. A guidance sweep at 512 settles the scale. DPG
    # climbs with it and plateaus -- 6: 86.98, 7: 87.01, 8: 87.13, 9: 87.37, 10: 87.42, 11: 87.63, 12: 87.72,
    # 14: 87.76 -- while GenEval is flat to 9 and falls slowly after: 9: 0.9078, 10: 0.9028, 12: 0.9005,
    # 14: 0.8956. At the precision the paper prints, only 14 reproduces both figures: 0.8956 -> 0.90 and
    # 87.76 -> 87.8, where 12 gives 0.90 but 87.7. The gap between 12 and 14 on DPG (0.04) is well inside its
    # ~0.33 run-to-run spread, so this is a tie broken by rounding, not a measurable difference.
    res = int(getattr(args, 'img_size', 512))
    cfgs = o.cfgs or ('6' if res >= 1024 else '14')
    bsz = o.bsz or int(getattr(args, 'eval_bsz', 0) or 8)   # the batch the run itself evaluated with
    args.compile, args.eval_ema2, args.eval_cfgs, args.eval_bsz = False, True, cfgs, bsz
    args.eval_benches = o.benches
    args.output_dir = o.out
    os.makedirs(o.out, exist_ok=True)

    ck = ck_head
    it = ck.get('iter', 0)
    if o.expect_iter and it != o.expect_iter:
        raise SystemExit(f'{o.ckpt} holds iteration {it}, expected {o.expect_iter}')
    if rank == 0:
        print(f'checkpoint {o.ckpt} iteration {it}; img_size {args.img_size}, noise_scale {args.noise_scale}, '
              f't_shift {getattr(args, "t_shift", 1.0)}, pos_ref {getattr(args, "pos_ref", 0)}, cfgs {cfgs}', flush=True)
    text_encoder = TextEncoder(args.text_encoder, max_length=args.text_max_len, device='cuda',
                               layers=[int(i) for i in args.text_layers.split(',') if i.strip()] or None)
    model = DenoiserT2I(args, text_encoder.dim)
    model.load_state_dict(ck['model'])                     # strict: the architecture must match
    with torch.no_grad():
        for n, p in model.named_parameters():
            p.copy_(ck['model_ema2'][n])
    del ck
    model = model.cuda()
    model.ema_params2 = list(model.parameters())           # EMA2 is in place: run_eval's swap is a no-op copy
    run_eval(model, text_encoder, args, it, limit=o.limit, res=(o.res or None))
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
