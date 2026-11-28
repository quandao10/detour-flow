import contextlib
import math
import sys
import os
import shutil

import torch
import torch.nn.functional as F
import numpy as np
import cv2

import util.misc as misc
import util.lr_sched as lr_sched
import torch_fidelity
import copy

try:
    import wandb
except ImportError:
    wandb = None



def wandb_active():
    return wandb is not None and wandb.run is not None


def train_one_epoch(model, model_without_ddp, data_loader, optimizer, device, epoch, log_writer=None, args=None,
                    sem_encoder=None):
    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', misc.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 20

    optimizer.zero_grad()

    if log_writer is not None:
        print('log_dir: {}'.format(log_writer.log_dir))

    accum_iter = getattr(args, 'accum_iter', 1)
    steps_per_epoch = len(data_loader) // accum_iter
    detour_acc = torch.zeros(6, device=device)  # [sum, n] x (code-only, morph, pixel) since the last log
    t_hist = torch.zeros(50, device=device)      # training-t histogram (50 bins on [0, 1]) since the last log

    for data_iter_step, (x, labels) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        # per iteration (instead of per epoch) lr scheduler
        lr_sched.adjust_learning_rate(optimizer, data_iter_step / len(data_loader) + epoch, args)

        # normalize image to [-1, 1]
        x = x.to(device, non_blocking=True).to(torch.float32).div_(255)
        x = x * 2.0 - 1.0
        labels = labels.to(device, non_blocking=True)

        # gradient accumulation: optimizer/EMA update every accum_iter micro-batches
        do_update = (data_iter_step + 1) % accum_iter == 0
        sync_ctx = contextlib.nullcontext() if do_update or not hasattr(model, 'no_sync') else model.no_sync()
        global_step = epoch * steps_per_epoch + (data_iter_step + 1) // accum_iter
        log_now = do_update and global_step % args.log_freq == 0

        with sync_ctx:
            if getattr(args, 'joint', False):
                # joint pixel + code generation: per-token code of the (augmented) clean image from the frozen encoder
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    code = model_without_ddp.encode_code(sem_encoder.encode(x))
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(x, labels, code=code)
                total_loss = loss
                lx, lc = model_without_ddp.last_joint
                metric_logger.update(loss_x=lx.item(), loss_code=lc.item())
            elif getattr(args, 'detour', False):
                # Semantic Detour Flow: per-token code of the (augmented) clean image from the frozen encoder
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    code = model_without_ddp.encode_code(sem_encoder.encode(x))
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(x, labels, code=code)
                total_loss = loss
                ps, tt = model_without_ddp.last_detour          # per-phase loss sums: code-only / morph / pixel
                if model_without_ddp.last_x0_aux is not None:
                    metric_logger.update(loss_x0_aux=model_without_ddp.last_x0_aux.item())
                if getattr(model_without_ddp, 'last_df', None) is not None:
                    metric_logger.update(df_cos=model_without_ddp.last_df.item())
                phases = [tt <= args.detour_t1, (tt > args.detour_t1) & (tt < args.detour_t2), tt >= args.detour_t2]
                detour_acc += torch.stack([v for m in phases for v in ((ps * m).sum(), m.sum().float())])
                t_hist += torch.histc(tt.float(), bins=50, min=0.0, max=1.0)
            elif getattr(args, 'dino_forcing', False):
                # Dino Forcing: per-token code of the (augmented) clean image from the frozen encoder is the alignment target
                with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    code = model_without_ddp.encode_code(sem_encoder.encode(x))
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(x, labels, code=code)
                total_loss = loss
                lfm, cs, cs1, csfb, tt = model_without_ddp.last_df
                metric_logger.update(loss_fm=lfm.item(), df_cos=cs.item(), df_cos_pass1=cs1.item(), df_cos_fed=csfb.item())
            else:
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    loss = model(x, labels)
                total_loss = loss

            loss_value = loss.item()
            if not math.isfinite(loss_value):
                print("Loss is {}, stopping training".format(loss_value))
                sys.exit(1)

            (total_loss / accum_iter).backward()

        metric_logger.update(loss=loss_value)
        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(lr=lr)

        if not do_update:
            continue

        param_grad_norm = None
        if log_now:  # total parameter-gradient norm (pixel + semantic), after DDP all-reduce
            grads = [p.grad.detach().float().norm() for p in model_without_ddp.parameters() if p.grad is not None]
            param_grad_norm = torch.stack(grads).norm().item()

        clip = getattr(args, 'clip_grad', 0.0)
        if clip and clip > 0:
            torch.nn.utils.clip_grad_norm_(model_without_ddp.parameters(), clip)
        optimizer.step()
        optimizer.zero_grad()

        torch.cuda.synchronize()

        model_without_ddp.update_ema()

        loss_value_reduce = misc.all_reduce_mean(loss_value)

        if log_now:
            logs = {'train/loss_pix': loss_value_reduce, 'train/lr': lr, 'train/param_grad_norm': param_grad_norm,
                    'train/loss_total': loss_value_reduce}
            if getattr(args, 'detour', False):
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(detour_acc)  # collective on all ranks (log_now is rank-uniform)
                for i, name in enumerate(['code', 'morph', 'pixel']):
                    logs[f'detour/loss_{name}'] = (detour_acc[2 * i] / detour_acc[2 * i + 1].clamp_min(1)).item()
                    logs[f'detour/frac_{name}'] = (detour_acc[2 * i + 1] / detour_acc[1::2].sum().clamp_min(1)).item()
                detour_acc.zero_()
                if torch.distributed.is_initialized():
                    torch.distributed.all_reduce(t_hist)
                if misc.is_main_process() and wandb_active():  # sampled-t distribution, all ranks, since the last log
                    logs['detour/t_hist'] = wandb.Histogram(np_histogram=(t_hist.cpu().numpy(), np.linspace(0, 1, 51)))
                t_hist.zero_()
                if model_without_ddp.last_x0_aux is not None:
                    logs['detour/loss_x0_aux'] = misc.all_reduce_mean(model_without_ddp.last_x0_aux.item())
                overlap, drift = model_without_ddp.phi_drift()
                logs['detour/phi_subspace_overlap'] = overlap
                logs['detour/phi_drift'] = drift
            if getattr(args, 'dino_forcing', False):   # last micro-batch, averaged over ranks (collective; log_now is rank-uniform)
                lfm, cs, cs1, csfb, _ = model_without_ddp.last_df
                logs['df/loss_fm'] = misc.all_reduce_mean(lfm.item())
                logs['df/cos'] = misc.all_reduce_mean(cs.item())
                logs['df/cos_pass1'] = misc.all_reduce_mean(cs1.item())
                logs['df/cos_fed'] = misc.all_reduce_mean(csfb.item())
                logs['train/loss_total'] = logs['df/loss_fm'] - args.df_lambda * logs['df/cos']
            if log_writer is not None:
                # Use epoch_1000x as the x-axis in TensorBoard to calibrate curves.
                epoch_1000x = int((data_iter_step / len(data_loader) + epoch) * 1000)
                log_writer.add_scalar('train_loss', loss_value_reduce, epoch_1000x)
                log_writer.add_scalar('lr', lr, epoch_1000x)
                for k, v in logs.items():
                    if isinstance(v, (int, float)):
                        log_writer.add_scalar(k, v, epoch_1000x)
            if misc.is_main_process() and wandb_active():
                wandb.log({**logs, 'epoch': epoch + (data_iter_step + 1) / len(data_loader),
                           'global_step': global_step})


def _maybe_decode(model_without_ddp, imgs, args):
    """Kept for call-site compatibility: generated images are already in [-1, 1]."""
    return imgs


_CLASS_NAMES = {207: 'golden retriever', 360: 'otter', 387: 'lesser panda', 974: 'geyser', 88: 'macaw', 979: 'valley',
                417: 'balloon', 279: 'Arctic fox'}


@torch.no_grad()
def sample_grid(model_without_ddp, args, epoch, global_step=None, classes=(207, 360, 387, 974, 88, 979, 417, 279), per_class=8,
                seed=0):
    """Fixed-noise sample grid (rows = classes, columns = per_class samples), same noise every epoch; rank 0 generates,
    logs to wandb (samples/grid) and saves output_dir/samples/epoch_XXX.png. Uses the weights FID uses (raw if
    --eval_raw, EMA2 if --eval_ema2, else EMA1) and the model's own sampler / cfg."""
    if misc.is_main_process():
        import torchvision
        model_without_ddp.eval()
        backup = None
        ema2 = getattr(args, 'eval_ema2', False)
        if not getattr(args, 'eval_raw', False):
            backup = copy.deepcopy(model_without_ddp.state_dict())
            ema = copy.deepcopy(backup)
            ema_params = model_without_ddp.ema_params2 if ema2 else model_without_ddp.ema_params1
            for i, (name, _v) in enumerate(model_without_ddp.named_parameters()):
                ema[name] = ema_params[i]
            model_without_ddp.load_state_dict(ema)
        labels = torch.tensor(classes, device='cuda').repeat_interleave(per_class)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                imgs = model_without_ddp.generate(labels)
                imgs = _maybe_decode(model_without_ddp, imgs, args)
        if backup is not None:
            model_without_ddp.load_state_dict(backup)
        imgs = ((imgs.float() + 1) / 2).clamp(0, 1).cpu()
        grid = torchvision.utils.make_grid(imgs, nrow=per_class, padding=2, pad_value=1.0)
        grid = (grid.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)   # uint8: wandb does not rescale floats
        cap = 'epoch {} | {} fixed-noise samples per class | {} weights, cfg {}, {} {} steps'.format(
            epoch + 1, per_class, 'raw' if getattr(args, 'eval_raw', False) else ('EMA2' if ema2 else 'EMA1'), model_without_ddp.cfg_scale,
            model_without_ddp.method, model_without_ddp.steps)
        from PIL import Image, ImageDraw, ImageFont
        try:
            font = ImageFont.truetype('DejaVuSans.ttf', 28)
        except OSError:
            font = ImageFont.load_default()
        left, top = 340, 60
        canvas = Image.new('RGB', (grid.shape[1] + left, grid.shape[0] + top), (255, 255, 255))
        canvas.paste(Image.fromarray(grid), (left, top))
        draw = ImageDraw.Draw(canvas)
        draw.text((left, 14), cap, fill=(0, 0, 0), font=font)
        cell = (grid.shape[0] - 2) / len(classes)
        for r, c in enumerate(classes):
            draw.text((10, top + int(cell * (r + 0.5)) - 16), '{} ({})'.format(_CLASS_NAMES.get(c, 'class'), c),
                      fill=(0, 0, 0), font=font)
        os.makedirs(os.path.join(args.output_dir, 'samples'), exist_ok=True)
        canvas.save(os.path.join(args.output_dir, 'samples', 'epoch_{:03d}.png'.format(epoch + 1)))
        if wandb_active():
            wandb.log({'samples/grid': wandb.Image(np.asarray(canvas), caption=cap), 'epoch': epoch + 1,
                       'global_step': global_step})
        model_without_ddp.train()
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def evaluate(model_without_ddp, args, epoch, batch_size=64, log_writer=None, global_step=None):

    model_without_ddp.eval()
    world_size = misc.get_world_size()
    local_rank = misc.get_rank()
    num_steps = args.num_images // (batch_size * world_size) + 1

    # Construct the folder name for saving generated images.
    save_folder = os.path.join(
        args.output_dir,
        "{}-steps{}-cfg{}-interval{}-{}-image{}-res{}".format(
            model_without_ddp.method, model_without_ddp.steps, model_without_ddp.cfg_scale,
            model_without_ddp.cfg_interval[0], model_without_ddp.cfg_interval[1], args.num_images, args.img_size
        )
    )
    print("Save to:", save_folder)
    if misc.get_rank() == 0 and not os.path.exists(save_folder):
        os.makedirs(save_folder)

    # switch to ema params, hard-coded to be the first one
    model_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    ema_state_dict = copy.deepcopy(model_without_ddp.state_dict())
    for i, (name, _value) in enumerate(model_without_ddp.named_parameters()):
        assert name in ema_state_dict
        ema_state_dict[name] = (model_without_ddp.ema_params2 if getattr(args, 'eval_ema2', False) else model_without_ddp.ema_params1)[i]
    if getattr(args, 'eval_raw', False):
        print("Evaluating raw (non-EMA) weights")
    else:
        print("Switch to ema", "(EMA2)" if getattr(args, 'eval_ema2', False) else "(EMA1)")
        model_without_ddp.load_state_dict(ema_state_dict)

    # ensure that the number of images per class is equal.
    class_num = args.class_num
    assert args.num_images % class_num == 0, "Number of images per class must be the same"
    class_label_gen_world = np.arange(0, class_num).repeat(args.num_images // class_num)
    class_label_gen_world = np.hstack([class_label_gen_world, np.zeros(50000)])

    for i in range(num_steps):
        print("Generation step {}/{}".format(i, num_steps))

        start_idx = world_size * batch_size * i + local_rank * batch_size
        end_idx = start_idx + batch_size
        labels_gen = class_label_gen_world[start_idx:end_idx]
        labels_gen = torch.Tensor(labels_gen).long().cuda()

        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            sampled_images = model_without_ddp.generate(labels_gen)
            sampled_images = _maybe_decode(model_without_ddp, sampled_images, args)

        torch.distributed.barrier()

        # denormalize images
        sampled_images = (sampled_images + 1) / 2
        sampled_images = sampled_images.detach().cpu()

        # distributed save images
        for b_id in range(sampled_images.size(0)):
            img_id = i * sampled_images.size(0) * world_size + local_rank * sampled_images.size(0) + b_id
            if img_id >= args.num_images:
                break
            gen_img = np.round(np.clip(sampled_images[b_id].numpy().transpose([1, 2, 0]) * 255, 0, 255))
            gen_img = gen_img.astype(np.uint8)[:, :, ::-1]
            cv2.imwrite(os.path.join(save_folder, '{}.png'.format(str(img_id).zfill(5))), gen_img)

    torch.distributed.barrier()

    # back to no ema
    print("Switch back from ema")
    model_without_ddp.load_state_dict(model_state_dict)

    # compute FID and IS
    if log_writer is not None:
        if args.img_size == 256:
            fid_statistics_file = 'fid_stats/jit_in256_stats.npz'
        elif args.img_size == 512:
            fid_statistics_file = 'fid_stats/jit_in512_stats.npz'
        else:
            raise NotImplementedError
        metrics_dict = torch_fidelity.calculate_metrics(
            input1=save_folder,
            input2=None,
            fid_statistics_file=fid_statistics_file,
            cuda=True,
            isc=True,
            fid=True,
            kid=False,
            prc=False,
            verbose=False,
        )
        fid = metrics_dict['frechet_inception_distance']
        inception_score = metrics_dict['inception_score_mean']
        postfix = "_cfg{}_res{}".format(model_without_ddp.cfg_scale, args.img_size)
        log_writer.add_scalar('fid{}'.format(postfix), fid, epoch)
        log_writer.add_scalar('is{}'.format(postfix), inception_score, epoch)
        if wandb_active():
            wandb.log({'eval/fid{}'.format(postfix): fid, 'eval/is{}'.format(postfix): inception_score,
                       'epoch': epoch + 1, 'global_step': global_step})
        print("FID: {:.4f}, Inception Score: {:.4f}".format(fid, inception_score))
        if os.environ.get('JIT_KEEP_SAMPLES') != '1':   # JIT_KEEP_SAMPLES=1 keeps the PNGs (e.g. for precision / recall)
            shutil.rmtree(save_folder)

    torch.distributed.barrier()
