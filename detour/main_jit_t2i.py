"""Text-to-image JiT on Flux2M-256 (frozen Qwen3 text encoder), with or without the Detour path.

All main_jit.py recipe flags apply (same as the ImageNet runs); the class label is replaced by the caption.
Training is counted in iterations (optimizer steps; t2i/train.py): --max_iters (100k in the released runs),
--warmup_iters, --save_every, --keep_every, --preview_every. Checkpoints store the iteration; a checkpoint of the earlier
epoch-based version (1,251 iterations per epoch at batch 1024) resumes at (epoch + 1) x its epoch length.
"""
import copy
import datetime
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter

import util.misc as misc
from main_jit import get_args_parser
from t2i.data import FluxWDSLoader, MixedWDSLoader, TextCondLoader, IMAGENET_TRAIN
from t2i.denoiser import DenoiserT2I
from t2i.engine import sample_grid_t2i
from t2i.train import train_iters
from t2i.eval_t2i import run_eval
from t2i.text import TextEncoder


def add_t2i_args(parser):
    parser.add_argument('--flux_dir', default='/mnt/localssd/data/flux2-dev-synthetic-2M-256', type=str,
                        help='Flux2M root (contains shards/*.tar)')
    parser.add_argument('--data_mix', default='', type=str,
                        help="mixed sources instead of --flux_dir, e.g. 'flux2m:0.25,megalith:0.2,...' (t2i/data.py MIX_SOURCES)")
    parser.add_argument('--data_root', default='/mnt/localssd/data', type=str, help='root of the --data_mix sources')
    parser.add_argument('--p_dense', default=0.6, type=float, help='--data_mix: probability of the dense caption (else a short one)')
    parser.add_argument('--holdout', default='off', choices=['off', 'exclude', 'only'],
                        help='--data_mix: Fine-T2I sources: every 10th shard is reserved for stage C (exclude: A2 / B, only: C)')
    parser.add_argument('--len_group', default=16, type=int,
                        help='--data_mix: sort pools of N micro-batches by caption length (less text padding; 0 = off)')
    parser.add_argument('--max_aspect', default=0.0, type=float,
                        help='--data_mix: skip images whose long / short side exceeds this, in every source (0 = only the '
                             'per-source limits of t2i/data.MIX_SOURCES): the square center crop would cut out what the caption says')
    parser.add_argument('--aspect_buckets', action='store_true',
                        help='--data_mix: resize each image whole to the closest of 17 aspect buckets of ~img_size^2 pixels '
                             '(t2i/data.aspect_buckets; one shape per micro-batch) instead of a square center crop')
    parser.add_argument('--text_encoder', default='Qwen/Qwen3-0.6B', type=str)
    parser.add_argument('--text_max_len', default=256, type=int)
    parser.add_argument('--text_layers', default='', type=str,
                        help='comma-separated 0-based text-encoder layers whose outputs are concatenated (Linum: 7,15,27); empty = last')
    parser.add_argument('--enc_lambda', default=1.0, type=float, help='jitddt: weight of the encoder (1/8 resolution x0) loss')
    parser.add_argument('--t2i_arch', default='incontext', choices=['incontext', 'mmdit', 'jitddt'],
                        help='incontext: text tokens join the image tokens in JiT blocks (from 1/3 depth); mmdit: SD3-style '
                             'double-stream blocks (separate text / image weights, joint attention) from block 0; jitddt: '
                             'Linum JiT-DDT (structure encoder + detail decoder, single-stream with refiners, t2i/jitddt.py)')
    parser.add_argument('--max_iters', default=100000, type=int, help='optimizer steps (iterations) to train')
    parser.add_argument('--warmup_iters', default=1000, type=int, help='linear LR warmup from 0, in iterations')
    parser.add_argument('--warmup_start', default=0, type=int,
                        help='iteration the warmup starts at (e.g. the stage switch, to warm up again from a resumed checkpoint)')
    parser.add_argument('--save_every', default=2500, type=int,
                        help='write checkpoint-last.pth every N iterations; the previous one is kept as checkpoint-prev.pth')
    parser.add_argument('--keep_every', default=25000, type=int, help='keep checkpoint-itNNNNNN.pth every N iterations')
    parser.add_argument('--eval_res_extra', default='', type=str,
                        help='also evaluate at these sizes with their settings (e.g. 256 for a 512 run), comma-separated')
    parser.add_argument('--preview_cfgs', default='', type=str,
                        help='CFG scales of the previews, comma-separated (default: --cfg); each with a fixed and a new seed')
    parser.add_argument('--preview_probe', action='store_true',
                        help='previews also sample the fixed probe prompts (t2i/probe_prompts.py: faces, counting, text, styles, non-square)')
    parser.add_argument('--preview_every', default=2500, type=int, help='preview grid every N iterations (0 = off)')
    parser.add_argument('--preview_probe_ext', action='store_true',
                        help='probe sheets also sample t2i/probe_prompts.PROBE_EXT (hands, comic, UI, non-Latin text, landmarks, ...)')
    parser.add_argument('--preview_no_grid', action='store_true',
                        help='previews: probe sheets only, no data grid (needs --preview_probe)')
    parser.add_argument('--preview_fixed_only', action='store_true',
                        help='probe sheets: fixed seed only (no new-seed half)')
    parser.add_argument('--preview_online', action='store_true',
                        help='each preview also samples the online (raw) weights: same prompts / seeds, files *_online_*')
    parser.add_argument('--eval_every', default=25000, type=int, help='GenEval + DPG-Bench every N iterations (0 = off)')
    parser.add_argument('--static_shapes', action='store_true',
                        help='torch.compile: a static graph per padded text length (no dynamic-shape graphs)')
    parser.add_argument('--eval_at', default='', type=str,
                        help='comma-separated iterations to evaluate (and keep a checkpoint) at, in place of --eval_every')
    parser.add_argument('--eval_cfgs', default='3.0,6.0', type=str, help='CFG scales evaluated (comma-separated)')
    parser.add_argument('--eval_benches', default='geneval,dpg', type=str, help='benchmarks evaluated (comma-separated)')
    parser.add_argument('--eval_bsz', default=64, type=int, help='images per GPU per generation batch in evaluation')
    parser.add_argument('--eval_limit', default=0, type=int, help='with --eval_at_start: only the first N prompts per benchmark')
    parser.add_argument('--eval_at_start', action='store_true', help='debug: run the evaluation once before training')
    parser.add_argument('--eval_res_only', action='store_true',
                        help='with --eval_at_start: skip the --img_size pass, run only --eval_res_extra')
    parser.add_argument('--eval_detail', default=0, type=int,
                        help='with --eval_at_start: also FID / patch-FID / spectrum on N held-out Flux prompts (t2i/eval_detail.py)')
    parser.add_argument('--eval_detail_cfg', default=3.0, type=float, help='CFG scale of the --eval_detail images')
    parser.add_argument('--eval_detail_only', action='store_true', help='with --eval_detail: skip GenEval / DPG')
    parser.add_argument('--eval_samples_file', default='', type=str,
                        help='with --eval_at_start: generate these prompts (JSON list) for qualitative figures (t2i/eval_detail.py)')
    parser.add_argument('--eval_samples_seeds', default=2, type=int, help='noise seeds per --eval_samples_file prompt')
    parser.add_argument('--epoch_steps', default=0, type=int,
                        help='micro-batches per rank per data pass before a reshuffle (0 = save_every x accum). T2I counts '
                             'iterations: --epochs / --warmup_epochs / --save_last_freq / --sample_every are not used')
    parser.add_argument('--fused_adam', action='store_true', help='fused CUDA AdamW step (same update, faster)')
    parser.add_argument('--grad_ckpt', action='store_true', help='jitddt: activation checkpointing of every block')
    parser.add_argument('--zero', action='store_true', help='shard the AdamW state across ranks (ZeroRedundancyOptimizer)')
    parser.add_argument('--single_ema', action='store_true',
                        help='keep only EMA2 (ema_decay2, the one sampling uses with --eval_ema2); saved as both EMAs')
    parser.add_argument('--ddt_bottleneck', default=0, type=int,
                        help='jitddt: decoder patch bottleneck width (0 = 256, Linum); 768 = the full 16 px patch')
    parser.add_argument('--ddt_enc_bottleneck', default=0, type=int,
                        help='jitddt: encoder patch bottleneck width (0 = as the decoder); 3072 = the full 32 px patch. A checkpoint '
                             'with narrower bottlenecks is widened on load without changing its output (t2i/jitddt.widen_bottleneck)')
    parser.add_argument('--pos_ref', default=0, type=int,
                        help='jitddt: image size the positions were trained at (0 = --img_size); e.g. 256 when fine-tuning the '
                             '256 model at 512: sin-cos positions and RoPE are interpolated onto the 256 grid (no new weights)')
    parser.add_argument('--replay_512', default='', type=str,
                        help='stage C: comma-separated --data_mix sources pinned to the 512 class regardless of '
                             '--res_mix. These are the stage B replay sources, present to keep 512 from drifting '
                             "(256 collapsed in B when it got no batches), so they never take a 1024 slot.")
    parser.add_argument('--lr_decay', default='', choices=['', 'linear', 'cosine'],
                        help='decay the LR after warmup over the remaining iterations to --lr_min x lr '
                             '(stage C: a fixed-length fine-tune; stage B ran constant and plateaued)')
    parser.add_argument('--lr_min', default=0.0, type=float, help='--lr_decay floor as a fraction of --lr')
    parser.add_argument('--res_mix', default='', type=str,
                        help="stage C: train several resolution classes in one run, 'SIZE:weight,...' e.g. "
                             "'1024:0.7,512:0.3'. Each class gets its own aspect buckets; one micro-batch is one "
                             "shape, so each batch is a single resolution, and t2i/train.py switches pos_scale and "
                             "t_shift per batch via DenoiserT2I.at_res. Needs --aspect_buckets.")
    parser.add_argument('--p_mean_res', default='', type=str,
                        help="stage C: override --P_mean per resolution class, 'SIZE:value,...' e.g. '1024:0.0'. "
                             "sample_t applies t_shift after drawing t, so one P_mean is a different model-space t "
                             "distribution at each size: at 1024 (shift 4) the default -0.63 puts only ~20%% of samples "
                             "in t = [0.2, 0.5] against ~47%% at 512 (shift 2), and that band is where the 160k "
                             "checkpoint's 1024 loss is actually worse than its 512 loss. Classes not listed keep --P_mean.")
    parser.add_argument('--code_res', default=224, type=int,
                        help='Detour code: DINOv2 input size (224 -> 16 x 16 code). 448 at 512 px gives the 32 x 32 code of the '
                             '16 px decoder grid at the same image scale as 256 / 224 (DINOv2 position embedding resampled)')
    parser.add_argument('--init_ckpt', default='', type=str,
                        help='start from these weights (model + both EMAs; no optimizer), e.g. the 256 model for 512 fine-tuning')
    return parser


def _widen(model, ck, names, optimizer):
    """jitddt: a checkpoint with narrower patch bottlenecks (e.g. 256) loaded into a wider model (--ddt_bottleneck /
    --ddt_enc_bottleneck): pad weights, EMAs and AdamW moments so that the loaded model computes the same function."""
    if not hasattr(model.net, 'enc_patchify'):
        return
    from t2i.jitddt import widen_bottleneck
    states = [ck['model']] + [ck[k] for k in ('model_ema1', 'model_ema2') if k in ck and ck[k] is not ck['model']]
    opt = ck.get('optimizer') if optimizer is not None and not ck.get('optimizer_shards') else None
    if opt is not None:   # the optimizer's parameter order (the state is keyed by position)
        pos = {id(p): n for n, p in model.named_parameters()}
        order = [pos[id(p)] for g in optimizer.param_groups for p in g['params']]
    before = {n: tuple(v.shape) for n, v in states[0].items() if 'patchify.proj' in n}
    w = widen_bottleneck(model, states, opt, order if opt is not None else None)
    if w:
        assert opt is not None or optimizer is None, 'widening a ZeRO-sharded optimizer state is not supported'
        print('Widened patch bottleneck(s) on load (output unchanged): ' + ', '.join(
            '{} {} -> {}'.format(n, before[n], tuple(states[0][n].shape)) for n in w))


def _shard(path, rank):
    return '{}.optim-rank{}'.format(path, rank)


def save_checkpoint(args, model_without_ddp, optimizer, it, path, prev=None):
    """Collective. Same contents as misc.save_model (model, both EMAs, optimizer, iteration, args), but only rank 0 builds
    the model part, on the CPU (misc.checkpoint_dict deep-copies the model twice on every GPU). Everything is first
    written to .tmp files; then, if `prev` is given, the existing checkpoint at `path` becomes `prev` (the second-last
    checkpoint is kept), and the new files take its place. A ZeRO-sharded optimizer is not gathered (that took ~20 min
    for 3.3B): every rank writes its own shard next to the checkpoint (resume needs the same number of GPUs)."""
    rank = misc.get_rank()
    sharded = hasattr(optimizer, 'consolidate_state_dict')
    if sharded:
        torch.save({'iter': it, 'state': optimizer.optim.state_dict()}, _shard(path, rank) + '.tmp')
    if misc.is_main_process():
        names = [n for n, _ in model_without_ddp.named_parameters()]
        model = {k: v.detach().cpu() for k, v in model_without_ddp.state_dict().items()}
        ema2 = dict(model, **{n: p.detach().cpu() for n, p in zip(names, model_without_ddp.ema_params2)})
        ema1 = ema2 if model_without_ddp.ema_params1 is model_without_ddp.ema_params2 else \
            dict(model, **{n: p.detach().cpu() for n, p in zip(names, model_without_ddp.ema_params1)})
        ck = {'model': model, 'model_ema1': ema1, 'model_ema2': ema2, 'iter': it, 'args': args,
              'optimizer_shards': misc.get_world_size() if sharded else 0}
        if not sharded:
            ck['optimizer'] = optimizer.state_dict()
        torch.save(ck, path + '.tmp')
    if torch.distributed.is_initialized():
        torch.distributed.barrier()                      # all new files written before anything is renamed
    if prev is not None:                                 # the current checkpoint becomes the second-last
        if sharded and os.path.exists(_shard(path, rank)):
            os.replace(_shard(path, rank), _shard(prev, rank))
        if misc.is_main_process() and os.path.exists(path):
            os.replace(path, prev)
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
    if sharded:
        os.replace(_shard(path, rank) + '.tmp', _shard(path, rank))
    if misc.is_main_process():
        os.replace(path + '.tmp', path)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def load_optimizer(optimizer, ck, path):
    """the optimizer state of a checkpoint written by save_checkpoint (whole, or this rank's ZeRO shard). The shard is the
    one stamped with the checkpoint's iteration, next to it or next to the other rolling checkpoint (a crash between the
    ranks' renames can leave it there)."""
    if ck.get('optimizer_shards'):
        assert ck['optimizer_shards'] == misc.get_world_size(), 'sharded optimizer state needs the same number of GPUs'
        d = os.path.dirname(path)
        for cand in (path, os.path.join(d, 'checkpoint-last.pth'), os.path.join(d, 'checkpoint-prev.pth')):
            f = _shard(cand, misc.get_rank())
            if os.path.exists(f):
                sh = torch.load(f, map_location='cpu', weights_only=False)
                if not isinstance(sh, dict) or 'iter' not in sh:          # shard of the first version: no stamp
                    if cand == path:
                        optimizer.optim.load_state_dict(sh)
                        return
                elif sh['iter'] == ck.get('iter'):
                    optimizer.optim.load_state_dict(sh['state'])
                    return
        raise FileNotFoundError('no optimizer shard of iteration {} for rank {}'.format(ck.get('iter'), misc.get_rank()))
    elif 'optimizer' in ck:
        optimizer.load_state_dict(ck['optimizer'])


def main(args):
    misc.init_distributed_mode(args)
    print("Arguments:\n{}".format(args).replace(', ', ',\n'))
    device = torch.device(args.device)
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True
    num_tasks, global_rank = misc.get_world_size(), misc.get_rank()

    log_writer = None
    if global_rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.output_dir)
    if global_rank == 0 and args.wandb:
        import wandb
        id_file = os.path.join(args.output_dir, 'wandb_run_id.txt')
        if os.path.exists(id_file):
            run_id = open(id_file).read().strip()
        else:
            run_id = uuid.uuid4().hex[:12]
            with open(id_file, 'w') as f:
                f.write(run_id)
        wandb.init(project=args.wandb_project, entity=args.wandb_entity, id=run_id, resume='allow',
                   name=args.wandb_name or os.path.basename(os.path.normpath(args.output_dir)),
                   config=vars(args), dir=args.output_dir)
        wandb.define_metric('global_step')
        wandb.define_metric('*', step_metric='global_step')

    # text encoder (frozen, on every rank); rank 0 first so only one process downloads
    if global_rank != 0:
        torch.distributed.barrier()
    text_encoder = TextEncoder(args.text_encoder, max_length=args.text_max_len, device=device,
                               layers=[int(i) for i in args.text_layers.split(',') if i.strip()] or None)
    if global_rank == 0 and torch.distributed.is_initialized():
        torch.distributed.barrier()
    print('text encoder {}: dim {}'.format(args.text_encoder, text_encoder.dim))

    # mixed loader: one continuous pass (rebuilt only on resume), so every worker reads its shards to the end
    steps = args.epoch_steps or (10 ** 9 if args.data_mix else args.save_every * args.accum_iter)
    if args.data_mix:
        data = MixedWDSLoader(args.data_root, args.data_mix, img_size=args.img_size, batch_size=args.batch_size,
                              num_workers=args.num_workers, world_size=num_tasks, epoch_steps=steps, seed=args.seed,
                              p_dense=args.p_dense, len_group=args.len_group, holdout=args.holdout,
                              max_aspect=args.max_aspect, buckets=args.aspect_buckets, res_mix=args.res_mix,
                              replay_512=args.replay_512)
        print('Mixed loader: {}; {} micro-batches per rank per pass'.format(data.describe(), len(data)))
    else:
        data = FluxWDSLoader(args.flux_dir, img_size=args.img_size, batch_size=args.batch_size, num_workers=args.num_workers,
                             world_size=num_tasks, epoch_steps=steps, seed=args.seed)
        print('Flux loader: {} shards, {} micro-batches per rank per pass'.format(len(data.urls), len(data)))
    data_loader_train = TextCondLoader(data, text_encoder)

    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.optimize_ddp = False
    if args.static_shapes:
        # one static graph per padded text length (multiples of 32: at most 8) instead of a dynamic-length graph:
        # with in-context text and varying lengths, torch 2.7's dynamic graph failed a stride assertion in the backward
        # ((128, 256 + s0, 2730) built for 32 text tokens, run with 64), at the first step of the convergence runs
        torch._dynamo.config.automatic_dynamic_shapes = False

    model = DenoiserT2I(args, text_encoder.dim)
    print("Model =", model)
    print("Number of trainable parameters: {:.6f}M".format(sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6))
    model.to(device)
    if args.compile and args.t2i_arch != 'jitddt':     # JiT-DDT compiles its blocks one by one (t2i/jitddt.py)
        model.net.compile()

    eff_batch_size = args.batch_size * num_tasks * args.accum_iter
    if args.lr is None:
        args.lr = args.blr * eff_batch_size / 256
    print("Actual lr: {:.2e} | effective batch size {}".format(args.lr, eff_batch_size))

    # gradients live in DDP's buckets (no second full-size gradient copy)
    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], gradient_as_bucket_view=True)
    model_without_ddp = model.module


    sem_encoder = None
    if args.detour:
        from encoder import RAEEncoder
        sem_encoder = RAEEncoder(args.raev2_dir, name=args.rae_encoder, compile=args.compile, res=args.code_res).to(device)
        print('Detour code encoder:', args.rae_encoder, 'at', args.code_res)

    param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
    if args.optimizer == 'gmuon':
        from util.muon_adamw import build_muon_adamw
        optimizer = build_muon_adamw(model_without_ddp, lr=args.lr, momentum=args.muon_momentum, weight_decay=args.weight_decay)
    elif args.zero:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        optimizer = ZeroRedundancyOptimizer([p for p in model_without_ddp.parameters() if p.requires_grad],
                                            optimizer_class=torch.optim.AdamW, lr=args.lr, betas=(0.9, 0.95),
                                            weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), fused=args.fused_adam)
    model_without_ddp.single_ema = args.single_ema

    names = [n for n, _ in model_without_ddp.named_parameters()]
    start_iter = 0
    ck, checkpoint_path = None, None
    for name in (('checkpoint-last.pth', 'checkpoint-prev.pth') if args.resume else ()):   # last, else the second-last
        path = os.path.join(args.resume, name)
        if os.path.exists(path):
            try:
                ck, checkpoint_path = torch.load(path, map_location='cpu', weights_only=False), path
                break
            except Exception as e:                       # e.g. a file cut short by a crash during a save
                print('cannot load {}: {}'.format(path, e))
    if ck is not None:
        _widen(model_without_ddp, ck, names, optimizer)
        model_without_ddp.load_state_dict(ck['model'])
        model_without_ddp.ema_params2 = [ck['model_ema2'][n].cuda() for n in names]
        model_without_ddp.ema_params1 = (model_without_ddp.ema_params2 if args.single_ema else
                                         [ck['model_ema1'][n].cuda() for n in names])
        load_optimizer(optimizer, ck, checkpoint_path)
        if 'iter' in ck:
            start_iter = ck['iter']
        else:   # epoch-based checkpoint (earlier version): epochs of one ImageNet epoch at that run's global batch
            a = ck['args']
            start_iter = (ck['epoch'] + 1) * (IMAGENET_TRAIN // (a.batch_size * num_tasks) // a.accum_iter)
        print("Resumed from", checkpoint_path, "at iteration", start_iter)
        del ck
    else:
        if args.init_ckpt:   # weights only (model + EMAs), fresh optimizer: fine-tuning from another run
            ck = torch.load(args.init_ckpt, map_location='cpu', weights_only=False)
            _widen(model_without_ddp, ck, names, None)
            model_without_ddp.load_state_dict(ck['model'])
            model_without_ddp.ema_params2 = [ck['model_ema2'][n].clone().cuda() for n in names]
            model_without_ddp.ema_params1 = (model_without_ddp.ema_params2 if args.single_ema else
                                             [ck['model_ema1'][n].clone().cuda() for n in names])
            print("Initialised from", args.init_ckpt)
            del ck
        else:
            model_without_ddp.ema_params2 = copy.deepcopy(list(model_without_ddp.parameters()))
            model_without_ddp.ema_params1 = (model_without_ddp.ema_params2 if args.single_ema else
                                             copy.deepcopy(list(model_without_ddp.parameters())))
            print("Training from scratch")

    eval_at = {int(i) for i in args.eval_at.split(',') if i.strip()}

    def on_step(it):
        """after optimizer step `it` (every rank): checkpoint, kept copy, preview. Returns True if it did anything."""
        did = False
        last = os.path.join(args.output_dir, 'checkpoint-last.pth')
        at = eval_at and it in eval_at
        if it % args.save_every == 0 or it == args.max_iters or at:
            save_checkpoint(args, model_without_ddp, optimizer, it, last,
                            prev=os.path.join(args.output_dir, 'checkpoint-prev.pth'))
            if (it % args.keep_every == 0 or at) and misc.is_main_process():   # weights + optimizer (ZeRO shards stay with -last)
                keep = os.path.join(args.output_dir, 'checkpoint-it{:06d}.pth'.format(it))
                if os.path.exists(keep + '.tmp'):
                    os.remove(keep + '.tmp')
                os.link(last, keep + '.tmp')
                os.replace(keep + '.tmp', keep)
            did = True
        if args.preview_every and (it % args.preview_every == 0 or it == args.max_iters):
            sample_grid_t2i(model_without_ddp, text_encoder, args, it)
            if getattr(args, 'preview_online', False):
                sample_grid_t2i(model_without_ddp, text_encoder, args, it, weights='raw')
            torch.cuda.empty_cache()
            did = True
        if (it in eval_at) if eval_at else (args.eval_every and (it % args.eval_every == 0 or it == args.max_iters)):
            run_eval(model_without_ddp, text_encoder, args, it, log_writer=log_writer)
            for r in [int(x) for x in str(getattr(args, 'eval_res_extra', '')).split(',') if x.strip()]:
                run_eval(model_without_ddp, text_encoder, args, it, log_writer=log_writer, res=r)
            did = True
        if did and misc.is_main_process() and log_writer is not None:
            log_writer.flush()
        return did

    if start_iter and misc.is_main_process():      # resumed: re-log the preview of this iteration (a restart right after it
        import engine_jit                            # can kill the process before wandb uploaded it)
        f = os.path.join(args.output_dir, 'samples', 'iter_{:06d}.png'.format(start_iter))
        if os.path.exists(f) and engine_jit.wandb_active():
            engine_jit.wandb.log({'samples/grid': engine_jit.wandb.Image(f, caption='iteration {} (re-logged on resume)'.format(start_iter)),
                                  'global_step': start_iter})
    if args.preview_every:                         # a preview at the start (also on resume): checks the sampling path
        sample_grid_t2i(model_without_ddp, text_encoder, args, start_iter)   # before any training step
        if args.preview_online:
            sample_grid_t2i(model_without_ddp, text_encoder, args, start_iter, weights='raw')

    if args.eval_at_start and args.eval_samples_file:
        from t2i.eval_detail import run_samples
        run_samples(model_without_ddp, text_encoder, args, start_iter)
    if args.eval_at_start and args.eval_detail:
        from t2i.eval_detail import run_detail
        run_detail(model_without_ddp, text_encoder, args, start_iter)
    if args.eval_at_start and not args.eval_detail_only:
        # --eval_res_only: skip the --img_size pass and run only the --eval_res_extra ones. Without it, measuring
        # the 512 block costs a full 1024 pass first (77 min at cfg 6), which is pure waste once the 1024 numbers
        # for that cfg are already banked (12 Nov: "we done DPG 1024").
        if not getattr(args, 'eval_res_only', False):
            run_eval(model_without_ddp, text_encoder, args, start_iter, log_writer=log_writer, limit=args.eval_limit)
        # --eval_res_extra, as the training path above does it (12 Nov: the 200000 eval needed its 512 block after a
        # preemption killed the mid-eval pod, and eval_at_start only evaluated at --img_size). Going through
        # run_eval(res=r) means Denoiser.at_res derives set_pos_scale and t_shift itself; launching a second job at
        # --img_size 512 would mean hand-reproducing those two, with no way to check the result.
        for r in [int(x) for x in str(getattr(args, 'eval_res_extra', '')).split(',') if x.strip()]:
            run_eval(model_without_ddp, text_encoder, args, start_iter, log_writer=log_writer,
                     limit=args.eval_limit, res=r)

    print(f"Start training at iteration {start_iter} of {args.max_iters}")
    start_time = time.time()
    train_iters(model, model_without_ddp, data_loader_train, optimizer, device, args, sem_encoder, start_iter, on_step,
                log_writer=log_writer)

    print('Training time:', str(datetime.timedelta(seconds=int(time.time() - start_time))))


if __name__ == '__main__':
    args = add_t2i_args(get_args_parser()).parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
