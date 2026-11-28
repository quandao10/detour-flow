import argparse
import datetime
import numpy as np
import os
import time
import uuid
from pathlib import Path

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets

from util.crop import center_crop_arr
import util.misc as misc

import copy
from engine_jit import train_one_epoch, evaluate, sample_grid

from denoiser import Denoiser


def get_args_parser():
    parser = argparse.ArgumentParser('detour', add_help=False)

    # architecture
    parser.add_argument('--model', default='JiT-B/16', type=str, metavar='MODEL',
                        help='Name of the model to train')
    parser.add_argument('--img_size', default=256, type=int, help='Image size')
    parser.add_argument('--attn_dropout', type=float, default=0.0, help='Attention dropout rate')
    parser.add_argument('--proj_dropout', type=float, default=0.0, help='Projection dropout rate')

    # training
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                        help='Epochs to warm up LR')
    parser.add_argument('--batch_size', default=128, type=int,
                        help='Batch size per GPU (effective batch size = batch_size * # GPUs)')
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Gradient accumulation steps (effective batch size = batch_size * # GPUs * accum_iter)')
    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='Learning rate (absolute)')
    parser.add_argument('--blr', type=float, default=5e-5, metavar='LR',
                        help='Base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='Minimum LR for cyclic schedulers that hit 0')
    parser.add_argument('--optimizer', default='adamw', choices=['adamw', 'gmuon'], help='gmuon: Muon on 2D weights + AdamW on the rest (RAEv2)')
    parser.add_argument('--muon_momentum', default=0.95, type=float)
    parser.add_argument('--lr_decay_start', default=-1.0, type=float, help="constdecay: constant lr until this epoch, then linear to --min_lr at --epochs")
    parser.add_argument('--lr_schedule', type=str, default='constant',
                        help='Learning rate schedule')
    parser.add_argument('--clip_grad', type=float, default=0.0, help='max total gradient norm (0 = no clipping)')
    parser.add_argument('--weight_decay', type=float, default=0.0,
                        help='Weight decay (default: 0.0)')
    parser.add_argument('--ema_decay1', type=float, default=0.9995,
                        help='The first ema to track (0.9995 = RAE / RAE v2 rate at batch 1024; JiT used 0.9999). '
                             'Use the first ema for sampling by default.')
    parser.add_argument('--ema_decay2', type=float, default=0.9996,
                        help='The second ema to track (0.9996; the one every reported FID uses, via --eval_ema2)')
    parser.add_argument('--P_mean', default=-0.8, type=float)
    parser.add_argument('--P_std', default=0.8, type=float)
    parser.add_argument('--t_mix_frac', default=0.0, type=float,
                        help='fraction of training t drawn from U[0, --t_mix_max] instead of the logit-normal (0 = off)')
    parser.add_argument('--t_mix_max', default=0.1, type=float)
    parser.add_argument('--noise_scale', default=1.0, type=float)
    parser.add_argument('--t_eps', default=5e-2, type=float)
    parser.add_argument('--label_drop_prob', default=0.1, type=float)

    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='Starting epoch')
    parser.add_argument('--num_workers', default=12, type=int)
    parser.add_argument('--data_wds', default='', type=str, help='train from pre-cropped ImageNet WebDataset shards in this dir instead of --data_path')
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for faster GPU transfers')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # sampling
    parser.add_argument('--sampling_method', default='heun', type=str,
                        help='ODE samping method')
    parser.add_argument('--time_grid', default='uniform', choices=['uniform', 'jump', 'power', 'shift'],
                        help="sampling grid: uniform, or 'jump' = one step from noise to --grid_jump_t, then uniform")
    parser.add_argument('--grid_jump_t', default=0.4, type=float)
    parser.add_argument('--grid_power', default=1.0, type=float, help='time_grid power: t = u^p')
    parser.add_argument('--t_shift', default=1.0, type=float,
                        help='shift every training and sampling time t -> t / (s - (s - 1) t) (resolution shift at noise scale 1)')
    parser.add_argument('--grid_shift', default=1.0, type=float, help='time_grid shift (RAE noise shift alpha): t = u / (a - (a - 1) u)')
    parser.add_argument('--remix_eta', default=0.0, type=float, help='sampling_method remix: fraction of fresh noise per step')
    parser.add_argument('--ddim_eta', default=0.0, type=float, help='sampling_method ddim: 0 deterministic DDIM, 1 DDPM ancestral (per-step noise scaled by the step)')
    parser.add_argument('--sde_lambda', default=0.0, type=float, help='heun/euler: Langevin corrector before each step in [sde_tmin, sde_tmax], step size lambda (1-t)^2')
    parser.add_argument('--sde_diffusion', default='sigma', choices=['sigma', 'const', 'sbdm'], help='sampling_method sde: g^2 = lambda * (1-t) | 1 | 2(1-t)/t')
    parser.add_argument('--sde_tmin', default=0.0, type=float)
    parser.add_argument('--sde_tmax', default=0.9, type=float)
    parser.add_argument('--sde_reenc_t', default=1.0, type=float, help='sde: from this t on the score uses the code re-encoded from x_hat (DINO), not the code head; 1 = off')
    parser.add_argument('--sde_snoise', default=1.0, type=float, help='sde: scale of the injected noise (1 = marginal-preserving; < 1 lower temperature)')
    parser.add_argument('--detour_eps_loss', default=0.0, type=float, help='detour training: weight of the score-matching loss on eps_hat (makes the heads score-consistent)')
    parser.add_argument('--detour_eps_cap', default=0.0, type=float, help='cap of the eps-loss weight t^2/(1-t)^2 (0 = none)')
    parser.add_argument('--churn_gamma', default=0.0, type=float, help='sampling_method churn (EDM stochastic): sigma -> sigma (1 + gamma) before each step')
    parser.add_argument('--churn_tmin', default=0.0, type=float)
    parser.add_argument('--churn_tmax', default=0.95, type=float)
    parser.add_argument('--churn_snoise', default=1.0, type=float, help='churn: EDM S_noise')
    parser.add_argument('--churn_heun', action='store_true', help='churn: Heun step after the noise (default Euler)')
    parser.add_argument('--sde_reenc_t1', default=None, type=float, help='sde: blend head / re-encoded code with weight ramping linearly 0 -> 1 over [sde_reenc_t, sde_reenc_t1]')
    parser.add_argument('--num_sampling_steps', default=50, type=int,
                        help='Sampling steps')
    parser.add_argument('--cfg', default=1.0, type=float,
                        help='Classifier-free guidance factor')
    parser.add_argument('--ig_depth', default=0, type=int, help='internal guidance (RAEv2): base read-out after this block (0 = off)')
    parser.add_argument('--ig_detach', action='store_true', help='base head reads detached trunk features (fine-tuning keeps the main model fixed)')
    parser.add_argument('--ig_coeff', default=1.0, type=float, help='weight of the base read-out loss')
    parser.add_argument('--ig_scale', default=1.0, type=float, help='sampling: base + s (full - base)')
    parser.add_argument('--ig_scale_pix', default=None, type=float, help='sampling: IG scale on the pixel prediction (default --ig_scale)')
    parser.add_argument('--ig_scale_code', default=None, type=float, help='sampling: IG scale on the code prediction (default --ig_scale)')
    parser.add_argument('--ig_min', default=0.0, type=float)
    parser.add_argument('--ig_max', default=1.0, type=float)
    parser.add_argument('--cfg_code', default=None, type=float, help='detour: guidance scale on the code prediction (default --cfg)')
    parser.add_argument('--cfg_pix', default=None, type=float, help='detour: guidance scale on the pixel prediction (default --cfg)')
    parser.add_argument('--cfg_pix_min', default=None, type=float, help='detour: pixel guidance interval (default interval_min/max)')
    parser.add_argument('--cfg_pix_max', default=None, type=float)
    parser.add_argument('--cfg_code_mode', default='std', choices=['std', 'apg', 'norm', 'normc'], help='detour code guidance: std CFG | APG (drop the norm-inflating parallel part) | per-token norm rescale')
    parser.add_argument('--cfg_pix_mode', default='std', choices=['std', 'apg'], help='detour pixel guidance: std | APG (per-image projection)')
    parser.add_argument('--cfg_norm_ref_gain', default=1.0, type=float,
                        help="cfg_code_mode normc: multiplier on the sqrt(C) floor for the clamp target")
    parser.add_argument('--cfg_apg_eta', default=0.0, type=float, help='cfg_code_mode apg: weight of the parallel component')
    parser.add_argument('--interval_min', default=0.0, type=float,
                        help='CFG interval min')
    parser.add_argument('--interval_max', default=1.0, type=float,
                        help='CFG interval max')
    parser.add_argument('--num_images', default=50000, type=int,
                        help='Number of images to generate')
    parser.add_argument('--eval_freq', type=int, default=40,
                        help='Frequency (in epochs) for evaluation')
    parser.add_argument('--online_eval', action='store_true')
    parser.add_argument('--evaluate_gen', action='store_true')
    parser.add_argument('--eval_raw', action='store_true', help='evaluate raw (non-EMA) weights')
    parser.add_argument('--autoguide_ckpt', default='', type=str,
                        help='AutoGuidance (Karras et al. 2024): checkpoint of a weaker model of the same architecture; with --cfg w '
                             'the sample velocity is v_guide + w (v_main - v_guide), both class-conditional')
    parser.add_argument('--autoguide_weights', default='model_ema2', choices=['model_ema2', 'model_ema1', 'model'])
    parser.add_argument('--autoguide_min', default=None, type=float, help='with --autoguide_mix: window of the AutoGuidance term (default: the cfg interval)')
    parser.add_argument('--autoguide_max', default=None, type=float)
    parser.add_argument('--autoguide_mix', default=0.0, type=float, help='with --autoguide_ckpt: keep CFG (--cfg, null label) and add an AutoGuidance term of this scale a: v_u + s (v_c - v_u) + (a - 1)(v_c - v_g), on the cfg interval; 0 = plain AutoGuidance')
    parser.add_argument('--swap_ckpt', default='', type=str,
                        help='analysis (unguided sampling only): use this checkpoint of the same architecture and forward path for '
                             'the velocity when t is in [--swap_tmin, --swap_tmax), the evaluated model elsewhere')
    parser.add_argument('--swap_weights', default='model_ema2', choices=['model_ema2', 'model_ema1', 'model'])
    parser.add_argument('--swap_tmin', default=0.0, type=float)
    parser.add_argument('--swap_tmax', default=0.0, type=float)
    parser.add_argument('--eval_ema2', action='store_true', help='evaluate the second EMA (ema_decay2) instead of EMA1')
    parser.add_argument('--bottleneck_dim', default=0, type=int,
                        help='patch-embedding bottleneck width (0 = the model default, 128 for JiT-B/16)')
    parser.add_argument('--ddt_head_dim', default=0, type=int, help='RAE DiT^DH-style wide head width (0 = off; RAE uses 2048)')
    parser.add_argument('--code_head', default='shared', choices=['shared', 'split', 'trunk'],
                        help='Detour code read-out with the wide head: shared = one final layer for pixels and code; split = '
                             'a separate final layer on the wide head; trunk = a final layer on the backbone output')
    parser.add_argument('--ddt_head_depth', default=2, type=int)
    parser.add_argument('--ddt_head_heads', default=16, type=int)
    parser.add_argument('--sample_every', default=0, type=int,
                        help='log a fixed-noise 8 classes x 8 sample grid every N epochs (0 = off)')
    parser.add_argument('--gen_bsz', type=int, default=256,
                        help='Generation batch size')

    # dataset
    parser.add_argument('--data_path', default='./data/imagenet', type=str,
                        help='Path to the dataset')
    parser.add_argument('--class_num', default=1000, type=int)

    # checkpointing
    parser.add_argument('--output_dir', default='./output_dir',
                        help='Directory to save outputs (empty for no saving)')
    parser.add_argument('--resume', default='',
                        help='Folder that contains checkpoint to resume from')
    parser.add_argument('--save_last_freq', type=int, default=5,
                        help='Frequency (in epochs) to save checkpoints')
    parser.add_argument('--log_freq', default=100, type=int)
    parser.add_argument('--device', default='cuda',
                        help='Device to use for training/testing')

    parser.add_argument('--raev2_dir', default='', type=str, help='optional directory with pretrained_models/stage1/imagenet/<encoder>/stats.pt (per-channel encoder statistics) and, for the DINOv3 encoders, pretrained_models/encoders/; empty = no statistics, i.e. identity normalisation, which is what the released recipes use')
    parser.add_argument('--rae_encoder', default='dinov2b-k1', choices=['dinov3l-k7', 'dinov3b-k1', 'dinov3s-k1', 'dinov2b-k1', 'dinov2s-k1', 'dinov2b-cat4', 'dinov2b-k4', 'dinov2l-k4', 'maeb-k4', 'clipb-k4'], help='the frozen encoder that produces the code')
    parser.add_argument('--compile', action='store_true', help='torch.compile the full JiT net and the RAE encoder forward')

    # Semantic Detour Flow (pixel path passes through an isometric pixel embedding of an encoder code)
    parser.add_argument('--detour', action='store_true')
    parser.add_argument('--no_detour', dest='detour', action='store_false', help='turn the detour off again (plain pixel JiT with the same architecture flags)')
    parser.add_argument('--detour_init', default='', type=str, help='file with code basis (mu, U, scale) and Phi init')
    parser.add_argument('--detour_t1', default=0.0, type=float, help='w_t = 0 for t <= t1 (t=1 clean); standard window is (0, 1)')
    parser.add_argument('--detour_t2', default=1.0, type=float, help='w_t = 1 for t >= t2; standard window is (0, 1)')
    parser.add_argument('--detour_schedule', default='smoothstep', choices=['smoothstep', 'log', 'smootherstep', 'warp', 'plateau', 'linear', 'trig', 'vpsmooth', 'trigpow', 'trigbump', 'triglp', 'trigpowbump'],
                        help='hand-over shape on [t1, t2]; log keeps t*w\' constant (needs t1 > 0); smootherstep = 6u^5-15u^4+10u^3; '
                             'warp = smoothstep(u^gamma) with --detour_gamma')
    parser.add_argument('--detour_gamma', default=1.0, type=float, help='exponent of the warp schedule (1 = smoothstep) and of the trigpow and trigbump angle, theta = (pi/2) u^gamma')
    parser.add_argument('--detour_loss_clip', default=5.0, type=float, help='abclip: cap of a_t^2 + b_t^2 in the loss weight')
    parser.add_argument('--detour_lp', default=2.0, type=float, help='triglp: mix scaled by (sin^p + cos^p)^(-1/p); p = 2 is trig, large p keeps both sources near full strength mid-path')
    parser.add_argument('--detour_bump', default=0.0, type=float, help='trigbump schedule: mix norm factor 1 + kappa sin(2 theta)')
    parser.add_argument('--detour_loss_cross', default=0.0, type=float,
                        help='with --detour_loss_split: weight beta of the image-code cross term 2 w_x w_c <x - x_hat, A Phi (c - c_hat)> '
                             '(0 = fully decoupled; beta = 1 with lam = 1 is the plain velocity loss)')
    parser.add_argument('--detour_loss_split', default=0.0, type=float,
                        help='decoupled Detour loss: w_x^2 |x - x_hat|^2 + lam w_c^2 |A Phi (c - c_hat)|^2 (the velocity error without '
                             'its image-code cross term), lam = this value; 0 = the plain velocity loss')
    parser.add_argument('--detour_loss_norm', default='none', choices=['none', 'ab', 'vvar', 'abclip'],
                        help="ab: divide each sample's Detour velocity loss by a_t^2 + b_t^2 (balanced weight over t); "
                             "vvar: divide by the target-velocity variance at t (unit target scale at every t)")
    parser.add_argument('--detour_ramp_in', default=0.05, type=float, help='plateau schedule: width of the rise of t*w\' after t1')
    parser.add_argument('--detour_ramp_out', default=0.2, type=float, help='plateau schedule: width of the fall of t*w\' to 0 at t2')
    parser.add_argument('--detour_x0_aux', default=0.0, type=float,
                        help='weight of an auxiliary x0 head regressed onto the clean image at every t (0 = off)')
    parser.add_argument('--detour_pad_ch', type=int, default=0,
                        help='pixelshuffle state channels k (code padded to k*256); 0 = code_dim/256 (3 for a 768-d code, 4 for 1024)')
    parser.add_argument('--detour_phi', default='learned', choices=['learned', 'pixelshuffle'],
                        help='code -> pixel embedding: learned orthonormal Phi, or fixed pixel_shuffle (768-ch code)')
    parser.add_argument('--detour_code_up', default='bilinear', choices=['bilinear', 'nearest'],
                        help='pixelshuffle at img_size > 256 (e.g. 512 / patch 32): how the 16x16 code is resized to img_size/16 before the shuffle')
    parser.add_argument('--detour_code_fb', default=0.0, type=float,
                        help='code feedback: the net also reads its own previous clean-code estimate (training: a first no-grad pass '
                             'gives it, used with this probability; sampling: the code predicted at the previous step)')
    parser.add_argument('--df_only', action='store_true',
                        help='DINO-Forcing control (needs --detour for the code machinery): plain pixel path, code trained by cosine alignment')
    parser.add_argument('--df_lambda', default=0.03, type=float, help='weight of the cosine alignment loss, for --df_only and --dino_forcing (DF: 0.03 in pixel space)')
    parser.add_argument('--detour_img_fb', action='store_true',
                        help='image feedback (with --detour_code_fb): the net also reads its own previous image estimate, through the '
                             'same two-pass loop (training) and previous-step loop (sampling); one zero-initialised linear layer per patch')
    parser.add_argument('--detour_code_std', default=0.0, type=float,
                        help='per-pixel std of the embedded code (code is unit-variance); 0 keeps 1')
    # Joint pixel + code generation (ReDi/REG-style second stream in pixel space; code basis from --detour_init)
    # Dino Forcing (arXiv 2610.11751) on the plain pixel path; target = the Detour code of --rae_encoder (basis --detour_init)
    parser.add_argument('--dino_forcing', action='store_true')
    parser.add_argument('--df_p_pass1', default=0.1, type=float, help='share of the batch trained with an empty feature estimate')
    parser.add_argument('--df_p_gt', default=0.05, type=float, help='share of the batch that reads the true features')
    parser.add_argument('--df_proj_dim', default=2048, type=int, help='width of the REPA MLP head')
    parser.add_argument('--joint', action='store_true')
    parser.add_argument('--joint_lambda', default=1.0, type=float, help='weight of the code-stream velocity loss')

    # wandb (run id is persisted in output_dir so a resumed run continues the same wandb run)
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb_project', default='detour', type=str)
    parser.add_argument('--wandb_entity', default=None, type=str)
    parser.add_argument('--wandb_name', default=None, type=str)

    # online FID after these numbers of completed epochs (overrides eval_freq when set)
    parser.add_argument('--eval_epochs', default='', type=str, help='comma-separated, e.g. "60,80"')
    parser.add_argument('--keep_epochs', default='', type=str,
                        help='comma-separated completed-epoch counts whose checkpoint is kept as checkpoint-keep-epNNN.pth '
                             '(for evaluation beside training, without stopping it)')

    # distributed training
    parser.add_argument('--world_size', default=1, type=int,
                        help='Number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='URL used to set up distributed training')

    return parser


def main(args):
    misc.init_distributed_mode(args)
    print('Job directory:', os.path.dirname(os.path.realpath(__file__)))
    print("Arguments:\n{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # Set seeds for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    num_tasks = misc.get_world_size()
    global_rank = misc.get_rank()

    # Set up TensorBoard logging (only on main process)
    if global_rank == 0 and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.output_dir)
    else:
        log_writer = None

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
                   config=vars(args), dir=os.environ.get('WANDB_DIR') or args.output_dir)   # WANDB_DIR: keep wandb's files off a network drive
        # log against our own step so re-trained steps after a resume are never dropped
        wandb.define_metric('global_step')
        wandb.define_metric('*', step_metric='global_step')
        print('wandb run id:', run_id)

    # Data augmentation transforms
    transform_train = transforms.Compose([
        transforms.Lambda(lambda img: center_crop_arr(img, args.img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.PILToTensor()
    ])

    if args.evaluate_gen:
        # FID / IS are scored against fixed reference statistics (fid_stats/*.npz): no training data is needed
        data_loader_train = None
    elif args.data_wds:
        # pre-cropped 256x256 WebDataset shards (same ADM center crop as above, JPEG q95): only decode + flip per image,
        # several times cheaper on the CPU than decoding and resizing the full-size ImageNet JPEGs
        from util.imagenet_wds import ImageNetWDSLoader
        data_loader_train = ImageNetWDSLoader(args.data_wds, transform=transforms.Compose([transforms.RandomHorizontalFlip(), transforms.PILToTensor()]),
                                              batch_size=args.batch_size, num_workers=args.num_workers, world_size=num_tasks, seed=args.seed)
        print('WDS train loader:', args.data_wds, '| steps per epoch', len(data_loader_train))
    else:
        dataset_train = datasets.ImageFolder(args.data_path, transform=transform_train)  # data_path is the class-dir ImageFolder itself
        print(dataset_train)

        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train =", sampler_train)

        data_loader_train = torch.utils.data.DataLoader(
            dataset_train, sampler=sampler_train,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=args.pin_mem,
            drop_last=True
        )

    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.optimize_ddp = False

    # Create denoiser
    model = Denoiser(args)

    print("Model =", model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Number of trainable parameters: {:.6f}M".format(n_params / 1e6))

    model.to(device)
    if args.compile:
        model.net.compile()  # in-place: keeps state_dict keys (checkpoints/EMA) unchanged

    eff_batch_size = args.batch_size * misc.get_world_size() * args.accum_iter
    if args.lr is None:  # only base_lr (blr) is specified
        args.lr = args.blr * eff_batch_size / 256

    print("Base lr: {:.2e}".format(args.lr * 256 / eff_batch_size))
    print("Actual lr: {:.2e}".format(args.lr))
    print("Effective batch size: %d" % eff_batch_size)

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
    model_without_ddp = model.module

    # frozen RAE encoder for the auxiliary loss; kept outside the model, EMA and checkpoints
    sem_encoder = None
    if args.detour or args.joint or (args.dino_forcing and not args.evaluate_gen):
        from encoder import RAEEncoder
        sem_encoder = RAEEncoder(args.raev2_dir, name=args.rae_encoder, compile=args.compile).to(device)
        print('frozen encoder: {}'.format(args.rae_encoder))
    if args.detour and getattr(args, 'sde_reenc_t', 1.0) < 1.0:
        model_without_ddp.__dict__['score_enc'] = sem_encoder   # not a submodule: score of the SDE sampler from Enc(x_hat)
    eval_epochs = {int(e) for e in args.eval_epochs.split(',') if e.strip()}
    keep_epochs = {int(e) for e in args.keep_epochs.split(',') if e.strip()}
    steps_per_epoch = len(data_loader_train) // args.accum_iter if data_loader_train is not None else 1

    # Set up optimizer with weight decay adjustment for bias and norm layers
    param_groups = misc.add_weight_decay(model_without_ddp, args.weight_decay)
    if args.optimizer == 'gmuon':
        from util.muon_adamw import build_muon_adamw
        optimizer = build_muon_adamw(model_without_ddp, lr=args.lr, momentum=args.muon_momentum, weight_decay=args.weight_decay)
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    print(optimizer)

    # Resume from checkpoint if provided
    checkpoint_path = os.path.join(args.resume, "checkpoint-last.pth") if args.resume else None
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)  # own checkpoints (store args Namespace)
        missing, unexpected = model_without_ddp.load_state_dict(checkpoint['model'], strict=False)
        new_keys = set(missing)
        assert all('ig_final' in k for k in missing) and not unexpected, (missing, unexpected)
        if new_keys:
            print('resume: new (zero-initialised) parameters not in the checkpoint:', sorted(new_keys))

        ema_state_dict1 = checkpoint['model_ema1']
        ema_state_dict2 = checkpoint['model_ema2']
        model_without_ddp.ema_params1 = [(ema_state_dict1[name] if name in ema_state_dict1 else p.detach().clone()).cuda() for name, p in model_without_ddp.named_parameters()]
        model_without_ddp.ema_params2 = [(ema_state_dict2[name] if name in ema_state_dict2 else p.detach().clone()).cuda() for name, p in model_without_ddp.named_parameters()]
        print("Resumed checkpoint from", args.resume)

        if 'optimizer' in checkpoint and 'epoch' in checkpoint:
            if not new_keys:
                optimizer.load_state_dict(checkpoint['optimizer'])
            else:
                # remap the Adam state by parameter order, skipping the new parameters (they start with an empty state)
                new_ids = {id(p) for n, p in model_without_ddp.named_parameters() if n in new_keys}
                old_sd = checkpoint['optimizer']; k = 0; remapped = 0
                for g in optimizer.param_groups:
                    for p in g['params']:
                        if id(p) in new_ids:
                            continue
                        st = old_sd['state'].get(k)
                        if st is not None:
                            optimizer.state[p] = {kk: (vv.to(p.device) if torch.is_tensor(vv) and vv.dim() > 0 else vv) for kk, vv in st.items()}
                            remapped += 1
                        k += 1
                assert k == sum(len(g['params']) for g in old_sd['param_groups']), 'optimizer remap: parameter count mismatch'
                print('resume: remapped Adam state for', remapped, 'parameters; new parameters start fresh')
            args.start_epoch = checkpoint['epoch'] + 1
            print("Loaded optimizer & scaler state!")
        del checkpoint
    else:
        model_without_ddp.ema_params1 = copy.deepcopy(list(model_without_ddp.parameters()))
        model_without_ddp.ema_params2 = copy.deepcopy(list(model_without_ddp.parameters()))
        print("Training from scratch")

    if args.autoguide_ckpt:  # weaker guiding model, kept out of the module tree (no params in EMA / state_dict)
        # --cfg 1.0 returns the conditional velocity directly (no guidance pass at all), so a guide would be
        # ignored without a word and the run would report an unguided number as a guided one.
        assert args.cfg != 1.0, ('--autoguide_ckpt with --cfg 1.0 does nothing: use --cfg <scale> with '
                                 '--autoguide_mix 0 for AutoGuidance alone, or --cfg <s> --autoguide_mix <a> for both')
        gfull = torch.load(args.autoguide_ckpt, map_location='cpu', weights_only=False)
        gck = gfull[args.autoguide_weights]
        gargs = gfull.get('args')
        if gargs is not None and getattr(gargs, 'model', args.model) != args.model:
            # a guide of another size (e.g. JiT-B/16 guiding JiT-XL/16): build its network from its own settings
            gargs = copy.deepcopy(gargs); gargs.compile = False
            guide = Denoiser(gargs).net   # module-level import (a local import here made Denoiser local to main: UnboundLocalError at line 345)
            print('AutoGuidance: guide model {} (main {})'.format(gargs.model, args.model))
        else:
            guide = copy.deepcopy(model_without_ddp.net)
        del gfull
        missing, unexpected = guide.load_state_dict({k[4:]: v for k, v in gck.items() if k.startswith('net.')}, strict=False)
        print('AutoGuidance from {} ({}); missing {} unexpected {}'.format(args.autoguide_ckpt, args.autoguide_weights,
                                                                        len(missing), len(unexpected)))
        guide = guide.to(next(model_without_ddp.net.parameters()).device)   # a guide built from its own settings starts on the CPU
        guide.eval().requires_grad_(False)
        model_without_ddp.__dict__['guide_net'] = guide
        del gck

    if args.swap_ckpt:  # phase-swap analysis: a second model takes over the velocity on [swap_tmin, swap_tmax)
        sck = torch.load(args.swap_ckpt, map_location='cpu', weights_only=False)[args.swap_weights]
        swap = copy.deepcopy(model_without_ddp.net)
        missing, unexpected = swap.load_state_dict({k[4:]: v for k, v in sck.items() if k.startswith('net.')}, strict=False)
        print('phase swap: {} ({}) on t in [{}, {}); missing {} unexpected {}'.format(
            args.swap_ckpt, args.swap_weights, args.swap_tmin, args.swap_tmax, len(missing), len(unexpected)))
        swap.eval().requires_grad_(False)
        model_without_ddp.__dict__['swap_net'] = swap
        model_without_ddp.swap_window = (args.swap_tmin, args.swap_tmax)
        del sck

    # Evaluate generation
    if args.evaluate_gen:
        print("Evaluating checkpoint at {} epoch".format(args.start_epoch))
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            with torch.no_grad():
                evaluate(model_without_ddp, args, 0, batch_size=args.gen_bsz, log_writer=log_writer)
        return

    # Training loop
    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            (data_loader_train.sampler or data_loader_train).set_epoch(epoch)

        train_one_epoch(model, model_without_ddp, data_loader_train, optimizer, device, epoch, log_writer=log_writer, args=args,
                        sem_encoder=sem_encoder)

        # Save checkpoint periodically
        if (epoch + 1) % args.save_last_freq == 0 or epoch + 1 == args.epochs:  # no save after epoch 0 (~4 min of NFS)
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                epoch=epoch,
                epoch_name="last"
            )

        if (epoch + 1) in keep_epochs and misc.is_main_process():
            # keep this epoch's checkpoint for evaluation beside training: a hard link to checkpoint-last (saves replace
            # checkpoint-last by rename, so the link keeps this version); written via .tmp + rename, so a watcher only
            # ever sees the finished file
            last = os.path.join(args.output_dir, 'checkpoint-last.pth')
            keep = os.path.join(args.output_dir, 'checkpoint-keep-ep{:03d}.pth'.format(epoch + 1))
            if (epoch + 1) % args.save_last_freq == 0 or epoch + 1 == args.epochs:
                if os.path.exists(keep + '.tmp'):
                    os.remove(keep + '.tmp')
                os.link(last, keep + '.tmp')
                os.replace(keep + '.tmp', keep)
            else:
                misc.save_on_master(misc.checkpoint_dict(args, model_without_ddp, optimizer, epoch), keep)

        if (epoch % 100 == 0 and epoch > 0) or (epoch + 1) in eval_epochs:
            misc.save_model(
                args=args,
                model_without_ddp=model_without_ddp,
                optimizer=optimizer,
                epoch=epoch
            )

        if args.sample_every and (epoch + 1) % args.sample_every == 0:
            sample_grid(model_without_ddp, args, epoch, global_step=(epoch + 1) * steps_per_epoch)
            torch.cuda.empty_cache()

        # Perform online evaluation at specified intervals
        if eval_epochs:
            do_eval = (epoch + 1) in eval_epochs
        else:
            do_eval = epoch % args.eval_freq == 0 or epoch + 1 == args.epochs
        if args.online_eval and do_eval:
            torch.cuda.empty_cache()
            with torch.no_grad():
                evaluate(model_without_ddp, args, epoch, batch_size=args.gen_bsz, log_writer=log_writer,
                         global_step=(epoch + 1) * steps_per_epoch)
            torch.cuda.empty_cache()

        if misc.is_main_process() and log_writer is not None:
            log_writer.flush()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time:', total_time_str)


if __name__ == '__main__':
    args = get_args_parser().parse_args()
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
