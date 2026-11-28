"""Iteration-based T2I training loop (one iteration = one optimizer step of the global batch).

Same step as engine_jit.train_one_epoch for the Detour / plain paths (images to [-1, 1], frozen-encoder code, bf16
autocast, gradient accumulation with DDP no_sync, optional clipping, optimizer step, EMA), but everything is counted
in iterations: linear LR warmup over --warmup_iters then constant, logging every --log_freq, the resume checkpoint every
--save_every, a kept copy every --keep_every, preview grids every --preview_every, stop at --max_iters.
The data stream has no epochs: when a pass of the loader ends, a new one starts, reshuffled with a new seed.
"""
import contextlib
import math
import sys
import time

import torch

import util.misc as misc
from t2i.data import parse_res_mix, res_of


@contextlib.contextmanager
def at_p_mean(mw, value):
    """P_mean for one micro-batch (--p_mean_res). sample_t draws t = sigmoid(N(P_mean, P_std)) and then applies
    t_shift, so at 1024 (shift 4) the same P_mean lands far noisier in model-space t than at 512 (shift 2): the
    1024 loss is worse than 512's only for t in [0.2, 0.5], yet the shift leaves that band about 20% of the 1024
    samples against 47% at 512. Raising P_mean for the 1024 batches puts the work back where it is needed."""
    old = mw.P_mean
    mw.P_mean = value
    try:
        yield
    finally:
        mw.P_mean = old

def lr_at(it, args):
    # --warmup_start: warm up again from that iteration (stage B: new resolution, noise scale and data at once)
    k = it - getattr(args, 'warmup_start', 0)
    lr = args.lr * min(1.0, (k + 1) / args.warmup_iters) if args.warmup_iters > 0 and k >= 0 else args.lr
    # --lr_decay: a fixed-length fine-tune (the 1024 stage) decays the LR to --lr_min x lr over the steps after
    # the warmup instead of holding it constant. 'linear' or 'cosine'.
    mode = getattr(args, 'lr_decay', '')
    if mode:
        w = max(getattr(args, 'warmup_start', 0) + args.warmup_iters, 0)
        span = max(args.max_iters - w, 1)
        f = min(max((it - w) / span, 0.0), 1.0)
        floor = getattr(args, 'lr_min', 0.0)
        shape = (1 - f) if mode == 'linear' else 0.5 * (1 + math.cos(math.pi * f))
        lr = lr * (floor + (1 - floor) * shape)
    return lr


def _stream(loader, it):
    # A new seed for every pass (start iteration + pass index): with set_epoch(it) alone every pass of a run re-read
    # the same shards in the same order (A1/A2 up to 102.5k saw ~25% of the mix, ~5x each).
    k = 0
    while True:
        loader.set_epoch(it + k)
        k += 1
        yield from loader


def train_iters(model, mw, loader, optimizer, device, args, sem_encoder, start_iter, on_step, log_writer=None):
    """model: the DDP module, mw: model_without_ddp. on_step(it) runs (on every rank) after optimizer step `it`."""
    import engine_jit
    wandb = engine_jit.wandb if engine_jit.wandb_active() else None
    model.train()
    accum, it, micro = args.accum_iter, start_iter, 0
    acc = torch.zeros(4, device=device)                  # loss sum, encoder-loss sum, micro-batches, images
    nonfinite = torch.zeros((), dtype=torch.bool, device=device)
    t_last, data_wait = time.time(), 0.0
    optimizer.zero_grad(set_to_none=True)
    res_sizes = [sz for sz, _ in parse_res_mix(args.res_mix)] if getattr(args, 'res_mix', '') else []
    if res_sizes:
        print('resolution mix:', args.res_mix, '-> sizes', res_sizes, flush=True)
    p_mean_res = {}
    for part in filter(None, (q.strip() for q in (getattr(args, 'p_mean_res', '') or '').split(','))):
        sz, v = part.split(':')
        p_mean_res[int(sz)] = float(v)
    if p_mean_res:
        print('per-resolution P_mean:', p_mean_res, '(default', args.P_mean, ')', flush=True)
    batches = _stream(loader, start_iter)
    while it < args.max_iters:
        t_fetch = time.time()
        x, cond = next(batches)
        data_wait += time.time() - t_fetch
        x = x.to(device, non_blocking=True).float().div_(255).mul_(2).sub_(1)
        # --res_mix: one micro-batch is one resolution class, so the settings that depend on the size are
        # switched per batch. DenoiserT2I.at_res sets pos_scale = pos_ref / size and scales t_shift by
        # size / img_size, so with --img_size 1024 --t_shift 4 a 512 batch runs at pos_scale 0.5 / shift 2 (the
        # 512 stage's own settings) and a 1024 batch at 0.25 / 4. The code follows x, so nothing else changes.
        res_ctx = pm_ctx = contextlib.nullcontext()
        if res_sizes:
            size = res_of(x.shape[-2:], res_sizes)
            if size != mw.img_size:
                res_ctx = mw.at_res(size)
            if size in p_mean_res:
                pm_ctx = at_p_mean(mw, p_mean_res[size])
        last = (micro + 1) % accum == 0
        with res_ctx, pm_ctx, (contextlib.nullcontext() if last else model.no_sync()):
            if sem_encoder is not None:
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    code = mw.encode_code(sem_encoder.encode(x))
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(x, cond, code=code)
            else:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(x, cond)
            nonfinite |= ~torch.isfinite(loss.detach())    # checked once per step (no GPU sync per micro-batch)
            (loss / accum).backward()
        enc = getattr(mw, 'last_enc', None)
        acc += torch.stack([loss.detach().float(), enc.float() if enc is not None else torch.zeros((), device=device),
                            torch.ones((), device=device), torch.tensor(float(x.shape[0]), device=device)])
        micro += 1
        if not last:
            continue

        lr = lr_at(it, args)
        for g in optimizer.param_groups:
            g['lr'] = lr * g.get('lr_scale', 1.0)
        log_now = (it + 1) % args.log_freq == 0
        gnorm = None
        if args.clip_grad and args.clip_grad > 0:
            gnorm = torch.nn.utils.clip_grad_norm_(mw.parameters(), args.clip_grad)
        elif log_now:
            gnorm = torch.stack([p.grad.detach().float().norm() for p in mw.parameters() if p.grad is not None]).norm()
        if nonfinite.item():                              # before any update: a non-finite loss stops the run
            print('Non-finite loss at iteration {}, stopping training'.format(it))
            sys.exit(1)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        mw.update_ema()
        it += 1

        if log_now:
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(acc)
            dt = time.time() - t_last
            logs = {'train/loss_total': (acc[0] / acc[2]).item(), 'train/lr': lr,
                    'perf/s_per_iter': dt / args.log_freq, 'perf/images_per_s': acc[3].item() / dt,
                    'perf/data_wait_frac': data_wait / dt}
            if enc is not None:
                logs['train/loss_enc'] = (acc[1] / acc[2]).item()
            if gnorm is not None:
                logs['train/param_grad_norm'] = float(gnorm)
            if misc.is_main_process():
                print('[iter {:>6d}/{}] loss {:.4f}{} lr {:.2e} | {:.2f} s/it, {:.0f} img/s, data wait {:.0%}'.format(
                    it, args.max_iters, logs['train/loss_total'],
                    ' enc {:.4f}'.format(logs['train/loss_enc']) if 'train/loss_enc' in logs else '', lr,
                    logs['perf/s_per_iter'], logs['perf/images_per_s'], logs['perf/data_wait_frac']), flush=True)
                if log_writer is not None:
                    for k, v in logs.items():
                        log_writer.add_scalar(k, v, it)
                if wandb is not None:
                    wandb.log({**logs, 'global_step': it})
            acc.zero_()
            t_last, data_wait = time.time(), 0.0
        if on_step(it):                                   # checkpoint / preview took time: do not count it as training
            t_last, data_wait = time.time(), 0.0
            model.train()
