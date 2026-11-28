"""GenEval and DPG-Bench during T2I training (every --eval_every iterations, on all ranks, right after that checkpoint).

Protocol: every benchmark prompt 4 times (GenEval 553 x 4 = 2,212 images, DPG-Bench 1,065 x 4 = 4,260),
scored by the external GenEval / DPG wrappers (t2i/evaluators.py). Images come from the EMA weights (EMA2 with
--eval_ema2, as the previews) with the model's sampler (e.g. Heun 50 on the power-2 grid), once per CFG scale in
--eval_cfgs, guidance on t in [interval_min, interval_max]. Batches have fixed seeds, so evaluations at different
iterations see the same noise (same world size and --eval_bsz).

Reported (wandb eval/*, and output_dir/eval/iter_NNNNNN.json):
  geneval_cfgX       mean over images, as the in-loop number
  geneval_task_cfgX  mean over the 6 GenEval tasks (the official GenEval overall); geneval_<task>_cfgX per task
  dpg_cfgX           mean over images (= over prompts, 4 images each), as the official DPG-Bench script
  dpg_<cat>_cfgX     DPG-Bench level-1 category (entity / attribute / relation / global / other): mean raw answer over
                     its questions, as dpg_evaluator.aggregate_results
A few generated images per benchmark are saved to output_dir/eval/iter_NNNNNN/ for inspection.
"""
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist

import util.misc as misc

SAMPLES_PER_PROMPT = 4
DPG_CATS = ('entity', 'attribute', 'relation', 'global', 'other')   # DPG-Bench level-1 categories


def _geneval_tags():
    from geneval_evaluator import fetch_metadata
    return {p: m.get('tag', 'unknown') for p, m in fetch_metadata().items()}


@torch.no_grad()
def _generate(model, text_encoder, prompts, seed, bsz, cfg, code_mode=None):
    """prompts of this rank -> uint8 images [N, H, W, 3] (numpy). Batch b is drawn with seed (seed + b): with the same
    world size and eval_bsz, every evaluation uses the same noise for the same prompt."""
    # Detour guidance (denoiser._guide) reads its own pixel / code scales, set from --cfg at build time: set all three
    # (with only cfg_scale changed, every evaluated "CFG" ran at --cfg; caught at the mix2 62.5k evaluation)
    names = [n for n in ('cfg_scale', 'cfg_pix_scale', 'cfg_code_scale') if hasattr(model, n)]
    old = {n: getattr(model, n) for n in names}
    assert all(v == old['cfg_scale'] for v in old.values()), f'separate pixel / code CFG scales not supported here: {old}'
    for n in names:
        setattr(model, n, cfg)
    old_mode = getattr(model, 'cfg_code_mode', None)
    if code_mode:                                      # e.g. 'norm' for an eval CFG given as '12n'
        model.cfg_code_mode = code_mode
    out = []
    try:
        for b, i in enumerate(range(0, len(prompts), bsz)):
            cond = text_encoder(prompts[i:i + bsz])
            with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                torch.manual_seed(seed + b)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    imgs = model.generate(cond)
            imgs = ((imgs.float() + 1) / 2).clamp(0, 1).mul(255).round().to(torch.uint8)
            out.append(imgs.permute(0, 2, 3, 1).cpu().numpy())
    finally:
        for n, v in old.items():
            setattr(model, n, v)
        if code_mode:
            model.cfg_code_mode = old_mode
    return np.concatenate(out) if out else np.zeros((0, model.img_size, model.img_size, 3), np.uint8)


def run_eval(model_without_ddp, text_encoder, args, it, log_writer=None, limit=0, res=None):
    """Collective (all ranks). Swaps in the EMA weights, generates and scores both benchmarks for every CFG in
    args.eval_cfgs, restores the weights, logs and returns {metric: value} (rank 0). res: also evaluate at res x res with
    that size's settings (Denoiser.at_res; metrics, json and images get the suffix _r<res>)."""
    import contextlib
    sfx = '_r{}'.format(res) if res else ''
    res_ctx = model_without_ddp.at_res(res) if res else contextlib.nullcontext()
    from t2i import evaluators as E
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

    want = [b.strip() for b in str(getattr(args, 'eval_benches', 'geneval,dpg')).split(',') if b.strip()]
    benches = {k: f() for k, f in (('geneval', E.geneval_prompts), ('dpg', E.dpg_prompts)) if k in want}
    if limit:                                          # debug check: first `limit` prompts only, logged under eval_check/
        benches = {k: v[:limit] for k, v in benches.items()}
    tags = _geneval_tags()
    # '--eval_cfgs 5,12n': plain CFG 5 and CFG 12 with code guidance 'norm' (the best setting of the sampler
    # search); results are tagged cfg5 / cfg12n
    # suffixes: 'n' = norm (clamp the guided code to ||c_c||), 'c' = normc (clamp to max(||c_c||, sqrt(C)), see
    # denoiser._guide), nothing = plain CFG. So '12n' is norm at scale 12 and '12c' is normc at 12.
    cfgs = [(float(c.strip().rstrip('nc')), 'normc' if c.strip().endswith('c') else ('norm' if c.strip().endswith('n') else None))
            for c in str(args.eval_cfgs).split(',') if c.strip()]
    out_dir = os.path.join(args.output_dir, 'eval', 'iter_{:06d}{}{}'.format(it, sfx, '_check' if limit else ''))
    res_ctx.__enter__()
    results = {}

    def _dump(r, final=False):
        """Write what is scored so far, after every pass. A preemption during the
        last pass used to lose every pass: the 160k eval had both GenEval scores in memory and wrote nothing."""
        if rank != 0:
            return
        d = os.path.join(args.output_dir, 'eval')
        os.makedirs(d, exist_ok=True)
        f = os.path.join(d, 'iter_{:06d}{}{}.json'.format(it, sfx, '_check' if limit else ''))
        with open(f + '.tmp', 'w') as fh:
            json.dump({'iter': it, 'complete': final,
                       'sampler': {'method': model.method, 'steps': model.steps, 'time_grid': model.time_grid,
                                   'cfg_interval': list(model.cfg_interval),
                                   'weights': 'EMA2' if getattr(args, 'eval_ema2', False) else 'EMA1'},
                       'limit': limit, **r}, fh, indent=1)
        os.replace(f + '.tmp', f)                      # atomic: a partial file is never read as complete
    for name, prompts in benches.items():
        rows = [(p, k) for k in range(SAMPLES_PER_PROMPT) for p in prompts]          # interleaved
        mine = list(range(rank, len(rows), world))
        my_prompts = [rows[i][0] for i in mine]
        scorer = None
        for cfg, code_mode in cfgs:
            # the suffix names the mode, not merely that one is set: 'n' for norm, 'c' for normc. One letter
            # for both would make a normc run overwrite the key of a norm run at the same scale.
            tag = 'cfg{:g}{}'.format(cfg, {'norm': 'n', 'normc': 'c'}.get(code_mode, ''))
            t_gen = time.time()
            imgs = _generate(model, text_encoder, my_prompts, 1000 * rank + (0 if name == 'geneval' else 500), args.eval_bsz,
                             cfg, code_mode)
            torch.cuda.synchronize()
            t_score = time.time()
            if scorer is None:
                scorer = E.build(name, device='cuda')
            scores = []
            cat = torch.zeros(len(DPG_CATS), 2, dtype=torch.float64)       # DPG: per-category question sum, count
            for i in range(0, len(imgs), 32):
                scores.append(scorer.compute_batch_scores(imgs[i:i + 32], my_prompts[i:i + 32]).float().cpu())
                for d in (getattr(scorer, 'last_details', None) or []) if name == 'dpg' else []:
                    for qid, tup in d.get('qid2tuple', {}).items():   # as dpg_evaluator.aggregate_results (raw answers)
                        c = tup.split('(')[0].strip().split('-')[0].strip()
                        k = DPG_CATS.index(c) if c in DPG_CATS else DPG_CATS.index('other')
                        cat[k, 0] += d['raw_scores'][qid]; cat[k, 1] += 1
            scores = torch.cat(scores) if scores else torch.zeros(0)
            t_done = time.time()
            # per-rank minutes; the slowest rank sets the pace (the others wait in the all_reduce below). Reduce
            # MIN and MEAN as well as MAX: the spread is the only way to see a straggler, and a rank that falls far
            # enough behind here is what trips the watchdog on the collectives that follow.
            tm = torch.tensor([t_score - t_gen, t_done - t_score], dtype=torch.float64, device='cuda') / 60
            mx, mn, av = tm.clone(), tm.clone(), tm.clone()
            if dist.is_initialized():
                dist.all_reduce(mx, op=dist.ReduceOp.MAX)
                dist.all_reduce(mn, op=dist.ReduceOp.MIN)
                dist.all_reduce(av)
                av /= world
            results['minutes_gen_{}_{}'.format(name, tag)] = mx[0].item()
            results['minutes_score_{}_{}'.format(name, tag)] = mx[1].item()
            results['minutes_gen_spread_{}_{}'.format(name, tag)] = (mx[0] - mn[0]).item()
            if rank == 0:
                print('[eval iter {}] {} {}: generate {:.1f} min, score {:.1f} min (max over ranks; generate '
                      'fastest {:.1f}, mean {:.1f})'.format(it, name, tag, mx[0].item(), mx[1].item(),
                                                            mn[0].item(), av[0].item()), flush=True)
                if mx[0].item() > 2 * max(mn[0].item(), 1e-9):
                    print('[eval iter {}] warning: rank generation times differ by {:.1f}x ({:.1f} vs {:.1f} min). '
                          'The reductions below wait for the slowest rank.'.format(
                              it, mx[0].item() / max(mn[0].item(), 1e-9), mx[0].item(), mn[0].item()), flush=True)
            # sums per group: 'all' and (GenEval) per task
            groups = defaultdict(lambda: [0.0, 0])
            for p, s in zip(my_prompts, scores.tolist()):
                groups['all'][0] += s; groups['all'][1] += 1
                if name == 'geneval':
                    groups[tags.get(p, 'unknown')][0] += s; groups[tags.get(p, 'unknown')][1] += 1
            keys = sorted(set(['all'] + (sorted(set(tags.values())) if name == 'geneval' else [])))
            t = torch.tensor([[groups[k][0], groups[k][1]] for k in keys], dtype=torch.float64, device='cuda')
            if dist.is_initialized():
                dist.all_reduce(t)
            vals = {k: (t[i, 0] / t[i, 1]).item() for i, k in enumerate(keys) if t[i, 1] > 0}
            results['{}_{}'.format(name, tag)] = vals['all']
            if name == 'dpg':
                cat = cat.to('cuda')
                if dist.is_initialized():
                    dist.all_reduce(cat)
                for k, c in enumerate(DPG_CATS):
                    if cat[k, 1] > 0:
                        results['dpg_{}_{}'.format(c, tag)] = (cat[k, 0] / cat[k, 1]).item()
            if name == 'geneval':
                tasks = {k: v for k, v in vals.items() if k not in ('all', 'unknown')}
                results['geneval_task_{}'.format(tag)] = sum(tasks.values()) / max(1, len(tasks))
                for k, v in tasks.items():
                    results['geneval_{}_{}'.format(k, tag)] = v
            if rank == 0:                                                   # a few images to look at
                from PIL import Image
                d = os.path.join(out_dir, '{}_{}'.format(name, tag))
                os.makedirs(d, exist_ok=True)
                for j in range(min(16, len(imgs))):
                    Image.fromarray(imgs[j]).save(os.path.join(d, '{:02d}.jpg'.format(j)), quality=92)
                with open(os.path.join(d, 'prompts.txt'), 'w') as f:
                    f.write('\n'.join('{:02d}. {}'.format(j, my_prompts[j]) for j in range(min(16, len(imgs)))) + '\n')
            if rank == 0:                                                # the score of this pass, in the log at once
                print('[eval iter {}] {} {} = {:.4f}'.format(it, name, tag, results['{}_{}'.format(name, tag)]), flush=True)
            _dump({k + sfx: v for k, v in results.items()} if sfx else results)
            del imgs
        del scorer
        torch.cuda.empty_cache()

    res_ctx.__exit__(None, None, None)
    for p, b in zip(params, backup):
        p.data.copy_(b)
    del backup
    torch.cuda.empty_cache()
    model.train()
    results['eval_minutes'] = (time.time() - t0) / 60
    if sfx:
        results = {k + sfx: v for k, v in results.items()}
    _dump(results, final=True)
    if rank == 0:
        print('[eval iter {}] '.format(it) + ' | '.join('{} {:.4f}'.format(k, v) for k, v in sorted(results.items())
                                                       if k.startswith(('geneval_cfg', 'geneval_task', 'dpg', 'eval_minutes'))), flush=True)
        if sfx:
            print('[eval iter {}] (the line above: {} x {} with that size\'s settings)'.format(it, res, res), flush=True)
        prefix = 'eval_check/' if limit else 'eval/'
        if log_writer is not None:
            for k, v in results.items():
                log_writer.add_scalar(prefix + k, v, it)
        import engine_jit
        if engine_jit.wandb_active():
            engine_jit.wandb.log({**{prefix + k: v for k, v in results.items()}, 'global_step': it})
    if dist.is_initialized():
        dist.barrier()
    return results
