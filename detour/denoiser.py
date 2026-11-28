import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from model_jit import JiT_models


def _code_basis_path(path):
    """The code basis file, as it is in this repository.

    Checkpoints store the path the run used, which is wherever that machine kept the file. If it is gone, look
    for the same name under assets/detour_init/, so a published checkpoint loads without editing its args.
    """
    if not path or os.path.exists(path):
        return path
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'assets', 'detour_init',
                        os.path.basename(path))
    if os.path.exists(here):
        return here
    raise FileNotFoundError('code basis not found: {} (and not in assets/detour_init/)'.format(path))


class Denoiser(nn.Module):
    def __init__(
        self,
        args
    ):
        super().__init__()
        # Semantic Detour Flow: the pixel path passes through an isometric pixel embedding Phi of a per-token
        # encoder code c(x):  z_t = t * (w_t x + (1 - w_t) Phi c) + (1 - t) e,  w_t: 0 (noisy) -> 1 (clean)
        self.detour = getattr(args, 'detour', False)
        self.joint = getattr(args, 'joint', False)
        assert not (self.detour and self.joint), 'detour and joint are separate experiments'
        # channels of the diffusion state: 3 (the RGB image) unless a wide Detour code needs more pixel-shuffle slots
        self.state_ch = 3
        code_dim = 0
        if self.joint:
            # Joint pixel + code generation: the per-token encoder code c(x) (same PCA basis as the detour) is a second,
            # separately noised stream that the net takes as input and predicts; sampling generates both, keeps pixels.
            init = torch.load(_code_basis_path(args.detour_init), map_location='cpu', weights_only=False)
            code_dim = int(init['C'])
            self.register_buffer('code_mu', init['mu'].float())
            self.register_buffer('code_U', init['U'].float())
            self.register_buffer('code_scale', init['scale'].float().reshape(()))
            self.joint_lambda = args.joint_lambda
            self.last_joint = None
        if self.detour:
            init = torch.load(_code_basis_path(args.detour_init), map_location='cpu', weights_only=False)
            code_dim = int(init['C'])
            self.register_buffer('code_mu', init['mu'].float())          # [1024]
            self.register_buffer('code_U', init['U'].float())            # [1024, C]
            self.register_buffer('code_scale', init['scale'].float().reshape(()))
            # embedding of the code into pixels: 'learned' = orthonormal Phi (QR of phi_raw, ridge init);
            # 'pixelshuffle' = fixed F.pixel_shuffle(code, p) for a code with exactly 3*p*p channels (e.g. DINOv2-B 768)
            self.detour_phi = getattr(args, 'detour_phi', 'learned')
            # per-pixel std of the embedded code (code is unit-variance); 0 keeps it at 1
            self.code_gain = getattr(args, 'detour_code_std', 0.0) or 1.0
            if self.detour_phi == 'pixelshuffle':
                # Phi = pixel_shuffle(code, 16): one token's code fills k x 16 x 16 state slots, k = code_dim / 256.
                # k = 3 is the RGB image itself (C = 768: DINOv2-B / DINOv3-B / MAE-B). A wider code (DINOv2-L or
                # MAE-L 1024 -> k = 4, DINOv3-H+ 1280 -> k = 5) keeps k - 3 extra state channels that are zero in the
                # clean image: the embedding stays an exact isometry and no code channel is dropped. --detour_pad_ch k
                # sets k by hand and zero-pads the code to k * 256 (for a code dim that is not a multiple of 256).
                pad_ch = int(getattr(args, 'detour_pad_ch', 0) or 0)
                self.state_ch = pad_ch or code_dim // (16 * 16)
                assert code_dim % (16 * 16) == 0 or pad_ch, \
                    'pixelshuffle needs a code dim that is a multiple of 256, or --detour_pad_ch k'
                assert 3 <= self.state_ch and code_dim <= self.state_ch * 16 * 16, \
                    'pixelshuffle: code dim {} needs 3 <= k <= {} state channels, got k = {}'.format(
                        code_dim, -(-code_dim // 256), self.state_ch)
                self.code_pad = self.state_ch * 16 * 16 - code_dim     # zeros appended to the code before the shuffle
                # shuffle factor r = 16; the code grid is resized to img_size / r before the shuffle. At 256 / patch 16
                # that is the token grid (no resize); at 512 / patch 32 the 16 x 16 code is upsampled x2 to 32 x 32
                assert args.img_size % 16 == 0
                self.code_up_mode = getattr(args, 'detour_code_up', 'bilinear')
            else:
                self.phi_raw = nn.Parameter(init['phi'].float().clone())     # [p*p*3, C], orthonormalised in phi()
                self.register_buffer('phi_init', init['phi'].float().clone())  # for drift logging only
            self.last_detour = None                                       # (per-sample loss, t) of the last batch
            self.detour_t1, self.detour_t2 = args.detour_t1, args.detour_t2
            self.detour_schedule = getattr(args, 'detour_schedule', 'smoothstep')
            self.detour_gamma = getattr(args, 'detour_gamma', 1.0)
            self.detour_bump = getattr(args, 'detour_bump', 0.0)
            self.detour_lp = getattr(args, 'detour_lp', 2.0)
            self.detour_loss_clip = getattr(args, 'detour_loss_clip', 5.0)
            self.detour_loss_norm = getattr(args, 'detour_loss_norm', 'none')
            # decoupled loss (--detour_loss_split lam > 0): v - v_hat = w_x (x - x_hat) + w_c (y - y_hat) exactly (y = A Phi c), and the
            # loss becomes w_x^2 |x - x_hat|^2 + lam w_c^2 |y - y_hat|^2: no cross term, so image and code errors cannot cancel,
            # and lam sets the weight of the code (semantic) part. Same optimum (each output's posterior mean); 0 = plain loss.
            self.loss_split = getattr(args, 'detour_loss_split', 0.0)
            # beta (--detour_loss_cross, with --detour_loss_split): keep beta times the image-code cross term,
            # loss = w_x^2 |dx|^2 + lam w_c^2 |dy|^2 + 2 beta w_x w_c <dx, dy>; beta = 0 fully decoupled, beta = 1 (lam = 1) plain
            self.loss_cross = getattr(args, 'detour_loss_cross', 0.0)
            self.detour_ramp_in = getattr(args, 'detour_ramp_in', 0.05)
            self.detour_ramp_out = getattr(args, 'detour_ramp_out', 0.2)
            # auxiliary x0 head (training only): one more p x p x 3 patch per token, regressed onto the clean image at
            # every t with JiT's weight 1/(1-t)^2, so the trunk gets pixel supervision also below t1 (where w = 0 and
            # the Detour velocity carries no gradient to x_pred). Sampling ignores it.
            self.x0_aux = getattr(args, 'detour_x0_aux', 0.0)
            self.code_dim = code_dim
            # code feedback: the net also reads its own previous estimate of the clean code (zero-initialised input, so
            # it starts as the plain Detour net); in the middle of the path the code is decided but still noisy in z_t
            self.code_fb = getattr(args, 'detour_code_fb', 0.0)
            self.eps_loss = getattr(args, 'detour_eps_loss', 0.0)
            self.eps_cap = getattr(args, 'detour_eps_cap', 0.0)
            self._fb_prev = None
            # DINO-Forcing control (--df_only): same net, code head and feedback, but the path is plain JiT (alpha = 1, beta = 0:
            # the state never contains the code), and the code is trained by DINO-Forcing's cosine alignment, weight df_lambda
            self.df_only = getattr(args, 'df_only', False)
            self.df_lambda = getattr(args, 'df_lambda', 0.03)
            self.last_df = None
            # image feedback (--detour_img_fb, with code feedback): the previous image estimate x_hat is fed back too, through the
            # same two-pass loop and the same per-sample mask; in the hand-over z_t shows only a blend of image and code, and
            # the fed-back pair tells the model which split it already committed to
            self.img_fb = bool(getattr(args, 'detour_img_fb', False))
            assert not self.img_fb or self.code_fb > 0, '--detour_img_fb needs --detour_code_fb > 0'
            self._fb_prev_img = None
            self.last_x0_aux = None
            if self.x0_aux > 0:
                code_dim = code_dim + 16 * 16 * self.state_ch               # net outputs [code | aux x0 patch] per token
        # Dino Forcing (arXiv 2610.11751): plain pixel path; a REPA MLP head on the last backbone block predicts the per-token
        # DINO code (cosine loss, weight df_lambda), and the net reads a feature estimate fused into its patch tokens. Training:
        # pass 1 (empty estimate, detached) gives the estimate that pass 2 reads; a share df_p_pass1 of the batch keeps the empty
        # estimate (pass-1-only optimisation), df_p_gt reads the true code. Sampling: each call reads the previous call's estimate.
        # The target is the Detour code of the encoder (--rae_encoder, basis --detour_init), e.g. the centred DINOv2-B k4 code.
        self.dino_forcing = getattr(args, 'dino_forcing', False)
        assert not (self.dino_forcing and (self.detour or self.joint)), 'dino forcing is a separate experiment'
        self.rep_dim = 0
        if self.dino_forcing:
            init = torch.load(_code_basis_path(args.detour_init), map_location='cpu', weights_only=False)
            self.rep_dim = int(init['C'])
            self.register_buffer('code_mu', init['mu'].float())
            self.register_buffer('code_U', init['U'].float())
            self.register_buffer('code_scale', init['scale'].float().reshape(()))
            self.df_lambda = args.df_lambda
            self.df_p_pass1 = args.df_p_pass1
            self.df_p_gt = args.df_p_gt
            self.last_df = None
            self._df_prev = {}
        self.net = JiT_models[args.model](
            input_size=args.img_size,
            in_channels=self.state_ch,
            num_classes=args.class_num,
            attn_drop=args.attn_dropout,
            proj_drop=args.proj_dropout,
            code_dim=code_dim,
            code_in_dim=code_dim if self.joint else (self.code_dim if getattr(self, 'code_fb', 0.0) > 0 else 0),
            **({'bottleneck_dim': args.bottleneck_dim} if getattr(args, 'bottleneck_dim', 0) else {}),
            **({'ddt_head_dim': args.ddt_head_dim, 'ddt_head_depth': args.ddt_head_depth, 'ddt_head_heads': args.ddt_head_heads}
               if getattr(args, 'ddt_head_dim', 0) else {}),
            **({'code_head': args.code_head} if getattr(args, 'code_head', 'shared') != 'shared' else {}),
            **({'ig_depth': args.ig_depth, 'ig_detach': getattr(args, 'ig_detach', False)} if getattr(args, 'ig_depth', 0) else {}),
            **({'img_in': True} if getattr(self, 'img_fb', False) else {}),
            **({'rep_dim': self.rep_dim, 'rep_proj_dim': args.df_proj_dim} if self.dino_forcing else {}),
        )
        self.ig_coeff = getattr(args, 'ig_coeff', 1.0)
        self.ig_scale = getattr(args, 'ig_scale', 1.0)
        self.ig_scale_pix = self.ig_scale if getattr(args, 'ig_scale_pix', None) is None else args.ig_scale_pix
        self.ig_scale_code = self.ig_scale if getattr(args, 'ig_scale_code', None) is None else args.ig_scale_code
        self.ig_interval = (getattr(args, 'ig_min', 0.0), getattr(args, 'ig_max', 1.0))
        if self.detour and self.code_fb > 0:
            nn.init.zeros_(self.net.code_embedder.weight); nn.init.zeros_(self.net.code_embedder.bias)
        if self.detour and getattr(self, 'img_fb', False):
            nn.init.zeros_(self.net.img_embedder.weight); nn.init.zeros_(self.net.img_embedder.bias)
        self.img_size = args.img_size
        self.num_classes = args.class_num

        self.label_drop_prob = args.label_drop_prob
        self.P_mean = args.P_mean
        self.P_std = args.P_std
        self.t_mix_frac = getattr(args, 't_mix_frac', 0.0)
        self.t_mix_max = getattr(args, 't_mix_max', 0.1)
        self.t_eps = args.t_eps
        self.noise_scale = args.noise_scale

        # ema
        self.ema_decay1 = args.ema_decay1
        self.ema_decay2 = args.ema_decay2
        self.ema_params1 = None
        self.ema_params2 = None

        # generation hyper params
        self.method = args.sampling_method
        self.steps = args.num_sampling_steps
        self.time_grid = getattr(args, 'time_grid', 'uniform')
        self.grid_jump_t = getattr(args, 'grid_jump_t', 0.4)
        self.grid_power = getattr(args, 'grid_power', 1.0)
        self.grid_shift = getattr(args, 'grid_shift', 1.0)
        # t_shift s: every training and sampling time t -> t / (s - (s - 1) t) (SD3 / FLUX resolution shift). With noise
        # scale 1 it gives the same SNR as noise scale s at t (z_s(t) = (s - (s - 1) t) z_1(t')), but the model's t keeps
        # the noise level it was trained with: stage B at 512 from the 256 model uses t_shift 2 instead of noise_scale 2.
        self.t_shift = getattr(args, 't_shift', 1.0)
        self.remix_eta = getattr(args, 'remix_eta', 0.0)
        self.ddim_eta = getattr(args, 'ddim_eta', 0.0)          # sampling_method ddim: 0 = deterministic DDIM, 1 = DDPM ancestral
        self.sde_lambda = getattr(args, 'sde_lambda', 0.0)      # heun/euler: Langevin step size / (1-t)^2 before each step in the window
        self.sde_window = (getattr(args, 'sde_tmin', 0.0), getattr(args, 'sde_tmax', 0.9))
        self.sde_diffusion = getattr(args, 'sde_diffusion', 'sigma')   # sampling_method sde: g^2 = lambda * {sigma: 1-t, const: 1, sbdm: 2(1-t)/t}
        self.sde_reenc_t = getattr(args, 'sde_reenc_t', 1.0)   # sde score: code from Enc(x_hat) for t >= this
        self.sde_snoise = getattr(args, 'sde_snoise', 1.0)
        self.churn_gamma = getattr(args, 'churn_gamma', 0.0)   # sampling_method churn: per-step sigma increase factor
        self.churn_window = (getattr(args, 'churn_tmin', 0.0), getattr(args, 'churn_tmax', 0.95))
        self.churn_snoise = getattr(args, 'churn_snoise', 1.0)
        self.churn_heun = getattr(args, 'churn_heun', False)
        self.sde_reenc_t1 = getattr(args, 'sde_reenc_t1', None)   # set: blend ramps over [sde_reenc_t, sde_reenc_t1]
        self.cfg_scale = args.cfg
        self.cfg_interval = (args.interval_min, args.interval_max)
        self.cfg_code_scale = getattr(args, 'cfg_code', None) or args.cfg      # code guidance scale (default: --cfg)
        self.cfg_pix_scale = getattr(args, 'cfg_pix', None) or args.cfg        # pixel guidance scale (default: --cfg)
        self.cfg_pix_interval = (getattr(args, 'cfg_pix_min', None) if getattr(args, 'cfg_pix_min', None) is not None else args.interval_min,
                                 getattr(args, 'cfg_pix_max', None) if getattr(args, 'cfg_pix_max', None) is not None else args.interval_max)
        self.cfg_code_mode = getattr(args, 'cfg_code_mode', 'std')
        self.autoguide_mix = getattr(args, 'autoguide_mix', 0.0)   # > 0: CFG plus an AutoGuidance term of this scale
        self.autoguide_interval = (getattr(args, 'autoguide_min', None), getattr(args, 'autoguide_max', None))   # None: the cfg interval
        self.cfg_apg_eta = getattr(args, 'cfg_apg_eta', 0.0)
        self.cfg_pix_mode = getattr(args, 'cfg_pix_mode', 'std')

    def drop_labels(self, labels):
        drop = torch.rand(labels.shape[0], device=labels.device) < self.label_drop_prob
        out = torch.where(drop, torch.full_like(labels, self.num_classes), labels)
        return out

    def sample_t(self, n: int, device=None):
        z = torch.randn(n, device=device) * self.P_std + self.P_mean
        t = torch.sigmoid(z)
        frac = getattr(self, 't_mix_frac', 0.0)
        if frac > 0:  # extra samples in the high-noise decision window: a fraction of t ~ U[0, t_mix_max]
            pick = torch.rand(n, device=device) < frac
            t = torch.where(pick, torch.rand(n, device=device) * self.t_mix_max, t)
        return self._tshift(t)

    def _tshift(self, t):
        s = getattr(self, 't_shift', 1.0)
        return t if s == 1.0 else t / (s - (s - 1) * t)

    # ---------------- Semantic Detour Flow ----------------
    @torch.no_grad()
    def encode_code(self, zlat):
        """normalized encoder latent [B, D, h, w] -> code [B, C, h, w] (centred, one global scale to unit mean variance; U = I in every detour_init file: no PCA).
        h != w for the T2I aspect buckets."""
        b, d, gh, gw = zlat.shape
        with torch.autocast('cuda', enabled=False):
            tok = zlat.float().flatten(2).transpose(1, 2)
            code = (tok - self.code_mu) @ self.code_U / self.code_scale
        return code.transpose(1, 2).reshape(b, -1, gh, gw)

    def phi(self):
        if self.detour_phi == 'pixelshuffle':
            return None
        q, r = torch.linalg.qr(self.phi_raw.float())
        return q * torch.sign(torch.diagonal(r))                      # orthonormal columns [p*p*3, C]

    def embed(self, code, phi, hw=None):
        """code [B, C, g, g] -> image [B, 3, H, W]: per-patch isometric embedding (JiT patch layout). hw: the image size
        (H, W) when it is not img_size x img_size (T2I aspect buckets; there the code already has the H/16 x W/16 grid)."""
        if self.detour_phi == 'pixelshuffle':                         # [B, 3*r*r, g, g] -> [B, 3, H, W], r = 16
            hw = hw if hw is not None else getattr(self, 'gen_hw', None)  # sampling a non-square size (gen_hw)
            gs = (hw[0] // 16, hw[1] // 16) if hw is not None else (self.img_size // 16,) * 2
            if tuple(code.shape[-2:]) != gs:   # e.g. 512 / patch 32: 16 x 16 code -> 32 x 32 (x2), then shuffle to 512 x 512
                code = F.interpolate(code, size=gs, mode=self.code_up_mode,
                                     **({'align_corners': False} if self.code_up_mode == 'bilinear' else {}))
            code = code * self.code_gain
            if getattr(self, 'code_pad', 0):       # code dim not a multiple of 256: the spare slots stay empty
                code = F.pad(code, (0, 0, 0, 0, 0, self.code_pad))
            return F.pixel_shuffle(code, 16)
        p = self.net.patch_size
        h = self.img_size // p
        if code.shape[-1] != h:                                       # encoder grid != model patch grid
            code = F.interpolate(code, size=(h, h), mode='bilinear', align_corners=False)
        code = code * self.code_gain
        y = code.permute(0, 2, 3, 1) @ phi.T                          # [B, h, h, p*p*3]
        y = y.reshape(code.shape[0], h, h, p, p, 3)
        return torch.einsum('nhwpqc->nchpwq', y).reshape(code.shape[0], 3, h * p, h * p)

    def wfun(self, t):
        if getattr(self, 'detour_schedule', 'smoothstep') == 'log':
            # w = ln(t/t1)/ln(t2/t1) on [t1, t2]: keeps t*w' constant (= 1/ln(t2/t1)), the gentlest hand-over for a given window
            L = torch.log(torch.tensor(self.detour_t2 / self.detour_t1, device=t.device, dtype=t.dtype))
            inside = (t > self.detour_t1) & (t < self.detour_t2)
            w = (torch.log(t.clamp_min(self.detour_t1) / self.detour_t1) / L).clamp(0, 1)
            return w, torch.where(inside, 1.0 / (t.clamp_min(1e-8) * L), torch.zeros_like(t))
        sched = getattr(self, 'detour_schedule', 'smoothstep')
        u = ((t - self.detour_t1) / (self.detour_t2 - self.detour_t1)).clamp(0, 1)
        span = self.detour_t2 - self.detour_t1
        if sched == 'linear':         # w = u: the simplest hand-over; t*w' peaks at t = 1 and w'(1) = 1 (final overshoot)
            return u, torch.where((u > 0) & (u < 1), torch.ones_like(u), torch.zeros_like(u)) / span
        if sched == 'smootherstep':   # 6u^5 - 15u^4 + 10u^3: flat to second order at both ends (smaller w early)
            return 6 * u ** 5 - 15 * u ** 4 + 10 * u ** 3, 30 * u ** 2 * (1 - u) ** 2 / span
        if sched == 'plateau':
            # designed from the ablation: t*w'(t) = c*phi(t), phi = smooth plateau that rises on [t1, t1 + ramp_in] and falls to 0
            # on [t2 - ramp_out, t2]; w = int_0^t phi/tau dtau / Z. Gives w = 0 before t1, the smallest peak of t*w' for that
            # support, and w'(t2) = 0 (no final overshoot, unlike the log shape).
            if not hasattr(self, '_plat_tab'):
                ri, ro = getattr(self, 'detour_ramp_in', 0.05), getattr(self, 'detour_ramp_out', 0.2)
                g = torch.linspace(0, 1, 20001, dtype=torch.float64)
                sm = lambda x: (lambda c: 3 * c ** 2 - 2 * c ** 3)(x.clamp(0, 1))
                phi = sm((g - self.detour_t1) / ri) * sm((self.detour_t2 - g) / ro)
                f = phi / g.clamp_min(1e-9)
                cum = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum(0.5 * (f[1:] + f[:-1]) * (g[1:] - g[:-1]), 0)])
                self._plat_tab = (g, (cum / cum[-1]), float(cum[-1]), ri, ro)
            g, W, Z, ri, ro = self._plat_tab
            tt = t.double().clamp(0, 1)
            idx = (tt * 20000).clamp(0, 19999)
            i0 = idx.floor().long(); fr = idx - i0
            w = (W.to(t.device)[i0] * (1 - fr) + W.to(t.device)[i0 + 1] * fr)
            sm = lambda x: (lambda c: 3 * c ** 2 - 2 * c ** 3)(x.clamp(0, 1))
            phi = sm((tt - self.detour_t1) / ri) * sm((self.detour_t2 - tt) / ro)
            dw = phi / (tt.clamp_min(1e-9) * Z)
            return w.to(t.dtype), dw.to(t.dtype)
        if sched == 'warp':           # smoothstep of u^gamma: gamma < 1 brings pixels in earlier, gamma > 1 later; flat at both ends
            g = getattr(self, 'detour_gamma', 1.0)
            v = u.clamp_min(1e-12) ** g
            dv = g * u.clamp_min(1e-12) ** (g - 1)
            return 3 * v ** 2 - 2 * v ** 3, torch.where((u > 0) & (u < 1), 6 * v * (1 - v) * dv / span, torch.zeros_like(u))
        return 3 * u ** 2 - 2 * u ** 3, 6 * u * (1 - u) / span

    def ab(self, t):
        """(alpha, beta, alpha', beta'): m_t = alpha x + beta Phi c. Convex schedules use (w, 1 - w, w', -w'); the 'trig'
        schedule is the norm-preserving trigonometric interpolant alpha = sin(pi t / 2), beta = cos(pi t / 2)."""
        if getattr(self, 'df_only', False):   # plain pixel path: m_t = x, so the velocity and loss are exactly JiT's
            one, zero = torch.ones_like(t), torch.zeros_like(t)
            return one, zero, zero, zero
        if getattr(self, 'detour_schedule', 'smoothstep') == 'trig':
            h = 0.5 * math.pi
            return torch.sin(h * t), torch.cos(h * t), h * torch.cos(h * t), -h * torch.sin(h * t)
        if getattr(self, 'detour_schedule', 'smoothstep') == 'trigpow':
            # norm-preserving angle schedule theta = (pi/2) u^gamma (gamma = 1: trig); gamma > 1 hands over later, < 1 earlier
            g = getattr(self, 'detour_gamma', 1.0); span = self.detour_t2 - self.detour_t1
            u = ((t - self.detour_t1) / span).clamp(0, 1)
            th = 0.5 * math.pi * u ** g
            dth = torch.where((u > 0) & (u < 1), 0.5 * math.pi * g * u.clamp_min(1e-12) ** (g - 1) / span, torch.zeros_like(u))
            return torch.sin(th), torch.cos(th), torch.cos(th) * dth, -torch.sin(th) * dth
        if getattr(self, 'detour_schedule', 'smoothstep') == 'triglp':
            # trig direction, norm scaled by g = (sin^p + cos^p)^(-1/p): p = 2 is trig (g = 1); as p grows, both the image and the
            # code stay near full strength mid-path (g peaks at 2^(1/2 - 1/p) at t = 0.5, up to sqrt 2); g = 1 at both ends
            p = getattr(self, 'detour_lp', 2.0); h = 0.5 * math.pi
            th = h * t; sn, cs = torch.sin(th).clamp_min(0), torch.cos(th).clamp_min(0)
            S = sn ** p + cs ** p; g = S ** (-1.0 / p)
            dS = p * (sn ** (p - 1) * cs - cs ** (p - 1) * sn) * h
            dg = -(1.0 / p) * S ** (-1.0 / p - 1) * dS
            return g * sn, g * cs, dg * sn + g * cs * h, dg * cs - g * sn * h
        if getattr(self, 'detour_schedule', 'smoothstep') == 'trigbump':
            # trig with a mid-path norm bump: (alpha, beta) = g(theta) (sin theta, cos theta), g = 1 + kappa sin(2 theta), theta = pi t / 2.
            # kappa = 0 is trig; kappa > 0 raises the mix norm above the endpoints mid-path (tests whether more mid-path signal helps)
            # --detour_gamma warps the angle, theta = (pi/2) t^gamma: gamma > 1 hands the mix from code to pixels later while the
            # start (beta ~ 1, where the class is decided) stays the same; gamma = 1 is the plain trigbump.
            k = getattr(self, 'detour_bump', 0.0); h = 0.5 * math.pi; gm = getattr(self, 'detour_gamma', 1.0)
            if gm == 1.0:
                th = h * t; dth = h
            else:
                th = h * t.clamp_min(0) ** gm; dth = h * gm * t.clamp_min(1e-12) ** (gm - 1)
            g = 1 + k * torch.sin(2 * th); dg = 2 * k * torch.cos(2 * th) * dth
            return g * torch.sin(th), g * torch.cos(th), dg * torch.sin(th) + g * torch.cos(th) * dth, dg * torch.cos(th) - g * torch.sin(th) * dth
        if getattr(self, 'detour_schedule', 'smoothstep') == 'trigpowbump':
            # trigpow timing (theta = (pi/2) u^gamma) with the trigbump norm g = 1 + kappa sin(2 theta); gamma = 1 is trigbump
            g_ = getattr(self, 'detour_gamma', 1.0); k = getattr(self, 'detour_bump', 0.0); span = self.detour_t2 - self.detour_t1
            u = ((t - self.detour_t1) / span).clamp(0, 1)
            th = 0.5 * math.pi * u ** g_
            dth = torch.where((u > 0) & (u < 1), 0.5 * math.pi * g_ * u.clamp_min(1e-12) ** (g_ - 1) / span, torch.zeros_like(u))
            g = 1 + k * torch.sin(2 * th); dg = 2 * k * torch.cos(2 * th) * dth
            return g * torch.sin(th), g * torch.cos(th), dg * torch.sin(th) + g * torch.cos(th) * dth, dg * torch.cos(th) - g * torch.sin(th) * dth
        if getattr(self, 'detour_schedule', 'smoothstep') == 'vpsmooth':
            # variance-preserving smoothstep: smoothstep timing, mix divided by n = sqrt(w^2 + (1-w)^2) so the signal norm
            # stays constant (x and Phi c are uncorrelated, so the convex mix dips by up to 1/sqrt(2) mid-hand-over)
            u = ((t - self.detour_t1) / (self.detour_t2 - self.detour_t1)).clamp(0, 1)
            w = 3 * u ** 2 - 2 * u ** 3; dw = 6 * u * (1 - u) / (self.detour_t2 - self.detour_t1)
            n = torch.sqrt(w ** 2 + (1 - w) ** 2); dn = (2 * w - 1) * dw / n
            return w / n, (1 - w) / n, (dw * n - w * dn) / n ** 2, (-dw * n - (1 - w) * dn) / n ** 2
        w, dw = self.wfun(t)
        return w, 1 - w, dw, -dw

    def detour_velocity(self, z, t, x_img, phi_code, w, dw, ab=None):
        """velocity of the detour path from (predicted or true) clean image and embedded code."""
        al, be, dal, dbe = ab if ab is not None else (w, 1 - w, dw, -dw)
        m = al * x_img + be * phi_code
        e = (z - t * m) / (1 - t).clamp_min(self.t_eps)
        return m + t * (dal * x_img + dbe * phi_code) - e

    def _split_code(self, code_out):
        """net code output [B, C (+ p*p*3), h, h] -> (code [B, C, h, h], aux x0 image [B, 3, H, W] or None)."""
        if self.x0_aux <= 0:
            return code_out, None
        aux = code_out[:, self.code_dim:].flatten(2).transpose(1, 2)        # [B, h*h, p*p*3], JiT patch layout
        return code_out[:, :self.code_dim], self.net.unpatchify(aux, self.net.patch_size)

    def pad_state(self, x):
        """image [B, 3, H, W] -> state [B, k, H, W]: the extra channels of a wide-code state are zero in the clean image."""
        k = getattr(self, 'state_ch', 3)
        if k == x.shape[1]:
            return x
        return torch.cat([x, x.new_zeros(x.shape[0], k - x.shape[1], *x.shape[2:])], 1)

    def detour_forward(self, x, labels, code):
        x = self.pad_state(x)
        t = self.sample_t(x.size(0), device=x.device).view(-1, 1, 1, 1)
        e = torch.randn_like(x) * self.noise_scale
        with torch.autocast('cuda', enabled=False):
            phi = self.phi()
            pc = self.embed(code.float(), phi, x.shape[-2:])
            ab = self.ab(t); w, dw = ab[0], ab[2]
            z = t * (ab[0] * x + ab[1] * pc) + (1 - t) * e
            v = self.detour_velocity(z, t, x, pc, w, dw, ab=ab)
        if self.code_fb > 0:
            h = self.img_size // self.net.patch_size
            fb = torch.zeros(x.size(0), self.code_dim, h, h, device=x.device, dtype=z.dtype)
            # first pass without feedback gives the code estimate, used for a fraction code_fb. Run with grad enabled and
            # detach: a no_grad call here makes the compiled blocks drop the gradient to the embedders in the second pass
            fb_img = torch.zeros_like(z) if self.img_fb else None
            x0, co0 = self.net(z, t.flatten(), labels, code_in=fb, **({'img_in': fb_img} if self.img_fb else {}))
            c0 = self._split_code(co0)[0].detach().float()
            use = (torch.rand(x.size(0), device=x.device) < self.code_fb).view(-1, 1, 1, 1)
            fb = torch.where(use, c0, fb)
            if self.img_fb:   # the same samples also get their first-pass image estimate
                fb_img = torch.where(use, x0.detach().to(z.dtype), fb_img)
            x_pred, code_out = self.net(z, t.flatten(), labels, code_in=fb, **({'img_in': fb_img} if self.img_fb else {}))
        else:
            x_pred, code_out = self.net(z, t.flatten(), labels)
        code_pred, x0_aux = self._split_code(code_out)
        with torch.autocast('cuda', enabled=False):
            v_pred = self.detour_velocity(z, t, x_pred.float(), self.embed(code_pred.float(), phi, x.shape[-2:]), w, dw, ab=ab)
            per_sample = ((v - v_pred) ** 2).mean(dim=(1, 2, 3))
            if getattr(self, 'loss_split', 0.0) > 0:
                # the weights of the exact split; with the t_eps clamp of detour_velocity, 1/(1-t) becomes (1 + t/om)
                om = (1 - t).clamp_min(self.t_eps)
                w_x = ab[0] * (1 + t / om) + t * ab[2]
                w_c = ab[1] * (1 + t / om) + t * ab[3]
                y_hat = self.embed(code_pred.float(), phi, x.shape[-2:])
                ex, ey = w_x * (x - x_pred.float()), w_c * (pc - y_hat)
                per_sample = (ex ** 2).mean(dim=(1, 2, 3)) + self.loss_split * (ey ** 2).mean(dim=(1, 2, 3))
                if self.loss_cross != 0:   # beta = 1 with lam = 1 is exactly the plain velocity loss
                    per_sample = per_sample + 2 * self.loss_cross * (ex * ey).mean(dim=(1, 2, 3))
            if getattr(self, 'detour_loss_norm', 'none') == 'ab':
                # balanced weighting: v - v_pred = a_t (x - x_hat) + b_t Phi (c - c_hat), so divide by a_t^2 + b_t^2 (detached);
                # removes the 1/(1-t)^2 spike that lets rare low-noise samples dominate the gradient variance
                om = (1 - t).clamp_min(self.t_eps)
                a_t = ab[0] / om + t * ab[2]; b_t = ab[1] / om + t * ab[3]
                per_sample = per_sample / (a_t ** 2 + b_t ** 2).flatten().detach()
            elif getattr(self, 'detour_loss_norm', 'none') == 'abclip':
                # capped balance: divide by max(1, (a_t^2 + b_t^2) / c), so the weight is plain up to a_t^2 + b_t^2 = c and
                # flat beyond it (between 'none' and 'ab'; c = --detour_loss_clip)
                om = (1 - t).clamp_min(self.t_eps)
                a_t = ab[0] / om + t * ab[2]; b_t = ab[1] / om + t * ab[3]
                c = getattr(self, 'detour_loss_clip', 5.0)
                per_sample = per_sample / ((a_t ** 2 + b_t ** 2) / c).clamp_min(1.0).flatten().detach()
            elif getattr(self, 'detour_loss_norm', 'none') == 'vvar':
                # divide by the variance of the target velocity at t, E[v^2] = (alpha + t alpha')^2 sx^2 + (beta + t beta')^2 sc^2
                # + noise^2 (x, Phi c, eps uncorrelated; sx = 0.54 measured pixel std, sc = code std), so every t has unit target scale
                sx, sc = 0.54, getattr(self, 'code_gain', 0.5)
                ev2 = (ab[0] + t * ab[2]) ** 2 * sx ** 2 + (ab[1] + t * ab[3]) ** 2 * sc ** 2 + self.noise_scale ** 2
                per_sample = per_sample / ev2.flatten().detach()
            loss = per_sample.mean()
            if getattr(self.net, 'ig_depth', 0) > 0 and self.net._ig_out is not None:
                # internal guidance: the base read-out gets the same (velocity) loss
                xb, cb = self.net._ig_out
                vb = self.detour_velocity(z, t, xb.float(), self.embed(cb.float(), phi, x.shape[-2:]), w, dw, ab=ab)
                lb = ((v - vb) ** 2).mean(dim=(1, 2, 3)).mean()
                self.last_ig_loss = lb.detach()
                loss = loss + self.ig_coeff * lb
            if getattr(self, 'eps_loss', 0.0) > 0:
                # score consistency: the velocity loss only fixes a_t x_hat + b_t Phi c_hat, leaving the split between the heads free, so
                # eps_hat = (z - t m_hat)/(1-t) (the score used by stochastic samplers) is unconstrained where b_t -> 0 (late t). Denoising
                # score matching on eps_hat, |eps - eps_hat|^2 = t^2/(1-t)^2 |alpha (x - x_hat) + beta Phi (c - c_hat)|^2, fixes the other
                # combination (independent of the velocity's for t > 0: alpha b_t - beta a_t = t (alpha beta' - beta alpha') != 0). Both losses
                # share the posterior-mean minimiser, so the ODE target is unchanged.
                om = (1 - t).clamp_min(self.t_eps)
                m_err = ab[0] * (x - x_pred.float()) + ab[1] * (pc - self.embed(code_pred.float(), phi, x.shape[-2:]))
                wt = (t / om) ** 2
                if getattr(self, 'eps_cap', 0.0) > 0:   # cap the t^2/(1-t)^2 weight: at mu = 1 uncapped, late t pulls capacity off the velocity
                    wt = wt.clamp(max=self.eps_cap)
                eps_l = (wt * m_err ** 2).mean(dim=(1, 2, 3))
                self.last_eps_loss = eps_l.mean().detach()
                loss = loss + self.eps_loss * eps_l.mean()
            if getattr(self, 'df_only', False):
                # DINO-Forcing alignment: negative cosine between predicted and true code per token (code has no path gradient here)
                tgt = code.float()
                if tgt.shape[-1] != code_pred.shape[-1]:
                    tgt = F.interpolate(tgt, size=code_pred.shape[-2:], mode='bilinear', align_corners=False)
                cos = F.cosine_similarity(code_pred.float(), tgt, dim=1).mean(dim=(1, 2))
                self.last_df = cos.mean().detach()
                loss = loss + self.df_lambda * (1 - cos).mean()
            if x0_aux is not None:
                aux = ((x0_aux.float() - x) ** 2).mean(dim=(1, 2, 3)) / (1 - t.flatten()).clamp_min(self.t_eps) ** 2
                self.last_x0_aux = aux.mean().detach()
                loss = loss + self.x0_aux * aux.mean()
        self.last_detour = (per_sample.detach(), t.flatten().detach())
        return loss

    @torch.no_grad()
    def phi_drift(self):
        """subspace overlap ||Phi0^T Phi||_F^2 / C (1 = same subspace) and ||Phi - Phi0||_F / sqrt(C)."""
        if self.detour_phi == 'pixelshuffle':
            return 1.0, 0.0
        phi, phi0 = self.phi(), self.phi_init
        c = phi.shape[1]
        return ((phi0.T @ phi) ** 2).sum().item() / c, (phi - phi0).norm().item() / c ** 0.5

    # ---------------- Dino Forcing ----------------
    def _rep_norm(self, r):
        """feature estimate as fed back: per-token L2 normalised, times sqrt(D) (unit RMS). The cosine loss leaves the scale
        of the prediction free, so the prediction and the true code are both brought to this scale before they are read."""
        return F.normalize(r.float(), dim=-1) * (r.shape[-1] ** 0.5)

    def df_forward(self, x, labels, code):
        t = self.sample_t(x.size(0), device=x.device).view(-1, 1, 1, 1)
        e = torch.randn_like(x) * self.noise_scale
        z = t * x + (1 - t) * e
        v = (x - z) / (1 - t).clamp_min(self.t_eps)
        tgt = code.float().flatten(2).transpose(1, 2)                        # [B, T, D] true per-token code
        b, n, d = tgt.shape
        empty = torch.zeros(b, n, d, device=x.device, dtype=z.dtype)
        # pass 1 with grad enabled and detached (a no_grad call makes the compiled blocks drop the gradient in pass 2);
        # its graph is freed at once since nothing keeps it
        _, r0 = self.net(z, t.flatten(), labels, rep_in=empty)
        r0 = self._rep_norm(r0.detach())
        u = torch.rand(b, device=x.device).view(-1, 1, 1)
        rep_in = torch.where(u < self.df_p_pass1, torch.zeros_like(r0),
                             torch.where(u < self.df_p_pass1 + self.df_p_gt, self._rep_norm(tgt), r0))
        x_pred, r = self.net(z, t.flatten(), labels, rep_in=rep_in.to(z.dtype))
        with torch.autocast('cuda', enabled=False):
            v_pred = (x_pred.float() - z) / (1 - t).clamp_min(self.t_eps)
            loss_fm = ((v - v_pred) ** 2).mean(dim=(1, 2, 3)).mean()
            cos = F.cosine_similarity(r.float(), tgt, dim=-1)                # [B, T]
            loss = loss_fm - self.df_lambda * cos.mean()
            # logging: cosine of the pass-1 estimate (what sampling's first call sees) and of pass 2 on fed-back samples
            fed = (u.flatten() >= self.df_p_pass1 + self.df_p_gt).float()
            cos1 = F.cosine_similarity(r0, tgt, dim=-1).mean(1)
        self.last_df = (loss_fm.detach(), cos.mean().detach(), cos1.mean().detach(),
                        ((cos.mean(1) * fed).sum() / fed.sum().clamp_min(1)).detach(), t.flatten().detach())
        return loss

    def _df_net(self, z, t, labels):
        """sampling call with feedback: reads the estimate of the previous call of the same branch (conditional or unconditional;
        zeros at the first call) and stores its own."""
        key = 'u' if bool((labels == self.num_classes).all()) else 'c'
        prev = self._df_prev.get(key)
        if prev is None or prev.shape[0] != z.shape[0]:
            prev = torch.zeros(z.shape[0], (self.img_size // self.net.patch_size) ** 2, self.rep_dim, device=z.device)
        x_pred, r = self.net(z, t.flatten(), labels, rep_in=prev.to(z.dtype))
        self._df_prev[key] = self._rep_norm(r.detach())
        return x_pred

    def _xnet(self, z, t, labels):
        return self._df_net(z, t, labels) if getattr(self, 'dino_forcing', False) else self.net(z, t.flatten(), labels)

    def forward(self, x, labels, return_aux=False, code=None):
        labels_dropped = self.drop_labels(labels) if self.training else labels
        if getattr(self, 'dino_forcing', False):
            return self.df_forward(x, labels_dropped, code)
        if self.detour:
            return self.detour_forward(x, labels_dropped, code)
        if self.joint:
            return self.joint_forward(x, labels_dropped, code)

        t = self.sample_t(x.size(0), device=x.device).view(-1, *([1] * (x.ndim - 1)))
        e = torch.randn_like(x) * self.noise_scale

        z = t * x + (1 - t) * e
        v = (x - z) / (1 - t).clamp_min(self.t_eps)

        x_pred = self.net(z, t.flatten(), labels_dropped)
        v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)

        # l2 loss
        loss = (v - v_pred) ** 2
        loss = loss.mean(dim=(1, 2, 3)).mean()

        if return_aux:
            # x_pred stays in the graph so an auxiliary output-space loss can be added outside DDP
            return loss, (x, x_pred, t.flatten())
        return loss

    # ---------------- joint pixel + code generation ----------------
    def joint_forward(self, x, labels, code):
        t = self.sample_t(x.size(0), device=x.device).view(-1, 1, 1, 1)
        e = torch.randn_like(x) * self.noise_scale
        ec = torch.randn_like(code)
        z = t * x + (1 - t) * e
        zc = t * code + (1 - t) * ec                                   # same t for both streams
        x_pred, c_pred = self.net(z, t.flatten(), labels, code_in=zc)
        w = 1.0 / (1 - t).clamp_min(self.t_eps)
        # x-prediction -> velocity loss, as JiT: v - v_pred = (x - x_pred) / (1 - t)
        loss_x = ((x - x_pred.float()) * w).pow(2).mean()
        loss_c = ((code - c_pred.float()) * w).pow(2).mean()
        self.last_joint = (loss_x.detach(), loss_c.detach())
        return loss_x + self.joint_lambda * loss_c

    @torch.no_grad()
    def _joint_v(self, z, zc, t, labels):
        def v(lab):
            xp, cp = self.net(z, t.flatten(), lab, code_in=zc)
            d = (1.0 - t).clamp_min(self.t_eps)
            return (xp - z) / d, (cp - zc) / d
        vx, vc = v(labels)
        ux, uc = v(torch.full_like(labels, self.num_classes))
        low, high = self.cfg_interval
        s = torch.where((t < high) & ((low == 0) | (t > low)), self.cfg_scale, 1.0)
        return ux + s * (vx - ux), uc + s * (vc - uc)

    @torch.no_grad()
    def _joint_generate(self, labels):
        bsz = labels.size(0)
        z = self.noise_scale * torch.randn(bsz, 3, self.img_size, self.img_size, device=labels.device)
        h = self.img_size // self.net.patch_size
        zc = torch.randn(bsz, self.net.code_dim, h, h, device=labels.device)
        ts = torch.linspace(0.0, 1.0, self.steps + 1, device=labels.device)
        for i in range(self.steps):
            t, tn = ts[i].view(1, 1, 1, 1), ts[i + 1].view(1, 1, 1, 1)
            vx, vc = self._joint_v(z, zc, t, labels)
            if self.method == 'heun' and i < self.steps - 1:   # last step Euler, as JiT
                vx2, vc2 = self._joint_v(z + (tn - t) * vx, zc + (tn - t) * vc, tn, labels)
                vx, vc = 0.5 * (vx + vx2), 0.5 * (vc + vc2)
            z, zc = z + (tn - t) * vx, zc + (tn - t) * vc
        return z

    @torch.no_grad()
    def generate(self, labels):
        out = self._generate_state(labels)
        return out if out.shape[1] == 3 else out[:, :3]     # a wide-code state carries extra channels; keep the image

    def _generate_state(self, labels):
        if self.joint:
            return self._joint_generate(labels)
        device = labels.device
        bsz = labels.size(0)
        self._fb_prev = {}       # code feedback starts empty (one state per CFG branch)
        self._fb_prev_img = {}   # image feedback too
        self._df_prev = {}       # Dino Forcing: no estimate at the first call
        H, W = getattr(self, 'gen_hw', None) or (self.img_size, self.img_size)   # gen_hw: sample another (H, W)
        z = self.noise_scale * torch.randn(bsz, getattr(self, 'state_ch', 3), H, W, device=device)
        if self.time_grid == 'jump':   # one step from noise to grid_jump_t, then uniform (the code phase is prototype-like)
            grid = torch.cat([torch.zeros(1), torch.linspace(self.grid_jump_t, 1.0, self.steps)])
        elif self.time_grid == 'power':  # t = u^p: p < 1 puts more steps near the data end, p > 1 near the noise end
            grid = torch.linspace(0.0, 1.0, self.steps + 1) ** self.grid_power
        elif self.time_grid == 'shift':  # RAE's shifted grid: noise level a*u'/(1+(a-1)u') on a uniform u'; a > 1 = more steps near noise
            u = torch.linspace(0.0, 1.0, self.steps + 1)
            grid = u / (self.grid_shift - (self.grid_shift - 1) * u)
        else:
            grid = torch.linspace(0.0, 1.0, self.steps + 1)
        grid = self._tshift(grid)
        timesteps = grid.to(device).view(-1, *([1] * z.ndim)).expand(-1, bsz, -1, -1, -1)

        if self.method == 'remix':     # endpoint-remix (DDIM-style) for every step, including the last
            for i in range(self.steps):
                z = self._remix_step(z, timesteps[i], timesteps[i + 1], labels)
            return z
        if self.method == 'sde':
            for i in range(self.steps):
                z = self._sde_step(z, timesteps[i], timesteps[i + 1], labels)
            return z
        if self.method == 'churn':
            for i in range(self.steps):
                z = self._churn_step(z, timesteps[i], timesteps[i + 1], labels, last=(i == self.steps - 1))
            return z
        if self.method == 'ddim':
            for i in range(self.steps):
                z = self._ddim_step(z, timesteps[i], timesteps[i + 1], labels)
            return z
        if self.method == "euler":
            stepper = self._euler_step
        elif self.method == "heun":
            stepper = self._heun_step
        else:
            raise NotImplementedError

        # ode
        for i in range(self.steps - 1):
            t = timesteps[i]
            t_next = timesteps[i + 1]
            if self.method != 'sde' and self.sde_lambda > 0 and self.detour and self.sde_window[0] <= float(t.flatten()[0]) <= self.sde_window[1]:
                z = self._langevin(z, t, labels)   # stochastic Heun/Euler: Langevin corrector, then the ODE step
            z = stepper(z, t, t_next, labels)
        # last step euler
        z = self._euler_step(z, timesteps[-2], timesteps[-1], labels)
        return z

    def _net_fb(self, z, t, labels, net=None):
        """net call for sampling; with code feedback it reads the code predicted at the previous call and stores the new one."""
        if not (self.detour and getattr(self, 'code_fb', 0.0) > 0):
            return (net or self.net)(z, t.flatten(), labels)
        h = self.img_size // self.net.patch_size
        # one feedback state per CFG branch: with a single shared state the unconditional call (run second) overwrote it, so the
        # conditional branch was fed the unconditional code at every guided step
        key = 'u' if bool((labels == self.num_classes).all()) else ('g' if net is not None else 'c')
        if not isinstance(self._fb_prev, dict):
            self._fb_prev = {}
        prev = self._fb_prev.get(key)
        if prev is None or prev.shape[0] != z.shape[0]:
            prev = torch.zeros(z.shape[0], self.code_dim, h, h, device=z.device)
        extra = {}
        if getattr(self, 'img_fb', False):   # image feedback: the image predicted at the previous call of this branch (zeros at the first)
            if not isinstance(self._fb_prev_img, dict):
                self._fb_prev_img = {}
            prev_img = self._fb_prev_img.get(key)
            if prev_img is None or prev_img.shape[0] != z.shape[0]:
                prev_img = torch.zeros_like(z, dtype=torch.float32)
            extra['img_in'] = prev_img.to(z.dtype)
        x_pred, code_out = (net or self.net)(z, t.flatten(), labels, code_in=prev.to(z.dtype), **extra)
        self._fb_prev[key] = self._split_code(code_out)[0].detach().float()
        if getattr(self, 'img_fb', False):
            self._fb_prev_img[key] = x_pred.detach().float()
        return x_pred, code_out

    @torch.no_grad()
    def _detour_v(self, z, t, labels, net=None):
        x_pred, code_out = self._net_fb(z, t, labels, net=net)
        code_pred, _ = self._split_code(code_out)
        if net is None:
            x_pred, code_pred = self._ig_mix(x_pred, code_pred, t)
        with torch.autocast('cuda', enabled=False):
            ab = self.ab(t)
            return self.detour_velocity(z.float(), t, x_pred.float(), self.embed(code_pred.float(), self.phi()), ab[0], ab[2], ab=ab)

    @torch.no_grad()
    def _forward_sample(self, z, t, labels):
        if self.cfg_scale == 1.0:  # unguided: v_uncond + 1 * (v_cond - v_uncond) = v_cond, skip the unconditional pass
            if self.detour:
                swap = self.__dict__.get('swap_net')   # phase-swap analysis (--swap_ckpt): another model on one t-interval
                if swap is not None and self.swap_window[0] <= float(t.flatten()[0]) < self.swap_window[1]:
                    return self._detour_v(z, t, labels, net=swap)
                return self._detour_v(z, t, labels)
            return (self._xnet(z, t, labels) - z) / (1.0 - t).clamp_min(self.t_eps)
        if self.detour and self.__dict__.get('guide_net') is None:
            xg, pg = self._guided_xc(z, t, labels)
            with torch.autocast('cuda', enabled=False):
                ab = self.ab(t)
                return self.detour_velocity(z.float(), t, xg, pg, ab[0], ab[2], ab=ab)
        if self.detour:
            v_cond = self._detour_v(z, t, labels)
            guide = self.__dict__.get('guide_net')
            low, high = self.cfg_interval
            interval_mask = (t < high) & ((low == 0) | (t > low))
            if guide is not None and getattr(self, 'autoguide_mix', 0.0) > 0:
                # CFG (null label) plus AutoGuidance (weaker model, conditional) on the same window:
                # v = v_u + s (v_c - v_u) + (a - 1) (v_c - v_g); three network calls per step
                v_null = self._detour_v(z, t, torch.full_like(labels, self.num_classes))
                v_weak = self._detour_v(z, t, labels, net=guide)
                glo, ghi = self.autoguide_interval
                glo = low if glo is None else glo; ghi = high if ghi is None else ghi
                ag_mask = (t < ghi) & ((glo == 0) | (t > glo))
                return (v_null + torch.where(interval_mask, self.cfg_scale, 1.0) * (v_cond - v_null)
                        + torch.where(ag_mask, self.autoguide_mix - 1.0, 0.0) * (v_cond - v_weak))
            if guide is not None:   # AutoGuidance: the weaker model, conditional, takes the unconditional branch's place
                v_uncond = self._detour_v(z, t, labels, net=guide)
            else:
                v_uncond = self._detour_v(z, t, torch.full_like(labels, self.num_classes))
            return v_uncond + torch.where(interval_mask, self.cfg_scale, 1.0) * (v_cond - v_uncond)

        # conditional
        x_cond = self._xnet(z, t, labels)
        v_cond = (x_cond - z) / (1.0 - t).clamp_min(self.t_eps)

        # unconditional
        x_uncond = self._xnet(z, t, torch.full_like(labels, self.num_classes))
        v_uncond = (x_uncond - z) / (1.0 - t).clamp_min(self.t_eps)

        # cfg interval
        low, high = self.cfg_interval
        interval_mask = (t < high) & ((low == 0) | (t > low))
        cfg_scale_interval = torch.where(interval_mask, self.cfg_scale, 1.0)

        return v_uncond + cfg_scale_interval * (v_cond - v_uncond)

    def _guide(self, xc, cc, xu, cu, t):
        """guided clean predictions (x_g, code_g) from the conditional / unconditional ones (code in the net's [B, C, h, h] space).
        Standard CFG (cfg_code_mode std, equal scales and intervals) equals CFG on v. Measured on k4 ep80 (analysis/tmp/cfg_diag.py):
        at the noise end, where the class is decided, c_c - c_u is 95% parallel to c_c (uncond ~ the mean code, cond ~ the class
        prototype), so standard CFG only inflates the code norm (x2.9 at cfg 3, beyond real codes) and moves the path off-distribution;
        and most of the pixel guidance is spent at t > 0.5 on texture. Options: cfg_code_mode apg (Sadat et al. 2025, per code token:
        c_g = c_c + (s-1)(delta_orth + eta delta_par)), norm (rescale each guided token to |c_c|), and separate pixel scale / interval."""
        tf = float(t.flatten()[0])
        lo, hi = self.cfg_interval
        sc = self.cfg_code_scale if (tf < hi and (lo == 0 or tf > lo)) else 1.0
        plo, phi_ = self.cfg_pix_interval
        sx = self.cfg_pix_scale if (tf < phi_ and (plo == 0 or tf > plo)) else 1.0
        if getattr(self, 'cfg_pix_mode', 'std') == 'apg' and sx != 1.0:
            # APG on the pixel prediction (Sadat et al. 2025, per image): drop the part of the update parallel to x_c (saturation)
            dx = xc - xu
            xn = xc.flatten(1); xn = xn / xn.norm(dim=1, keepdim=True).clamp_min(1e-6)
            par = (dx.flatten(1) * xn).sum(1, keepdim=True) * xn
            xg = xc + (sx - 1) * ((dx.flatten(1) - par) + self.cfg_apg_eta * par).view_as(xc)
        else:
            xg = xu + sx * (xc - xu)
        d = cc - cu
        if self.cfg_code_mode == 'apg' and sc != 1.0:
            cn = cc / cc.norm(dim=1, keepdim=True).clamp_min(1e-6)
            par = (d * cn).sum(1, keepdim=True) * cn
            cg = cc + (sc - 1) * ((d - par) + self.cfg_apg_eta * par)
        else:
            cg = cu + sc * d
            if self.cfg_code_mode == 'norm' and sc != 1.0:
                cg = cg * (cc.norm(dim=1, keepdim=True) / cg.norm(dim=1, keepdim=True).clamp_min(1e-6))
            elif self.cfg_code_mode == 'normc' and sc != 1.0:
                # 'norm' clamps the guided code to ||c_c||, but c_c is a posterior mean: over the noise half of
                # the path its norm measures 0.73-0.83 x sqrt(C), i.e. below any real code, so that clamp does
                # not merely undo the inflation guidance causes -- it shrinks the code below where the data
                # lives, in exactly the steps that decide the content. Past t ~ 0.4 the prediction exceeds
                # sqrt(C) and the clamp is harmless. So target max(||c_c||, sqrt(C)): fix the undershoot at the
                # noise end and leave the clean end as 'norm' had it.
                ref = cg.new_tensor(float(cg.shape[1]) ** 0.5) * getattr(self, 'cfg_norm_ref_gain', 1.0)
                tgt = torch.maximum(cc.norm(dim=1, keepdim=True), ref)
                cg = cg * (tgt / cg.norm(dim=1, keepdim=True).clamp_min(1e-6))
        return xg, cg

    @torch.no_grad()
    def _ig_mix(self, xp, code, t):
        """internal guidance (RAEv2) on the clean predictions of the last net call: base + s (full - base), in [ig_min, ig_max]."""
        tf = float(t.flatten()[0]); lo, hi = self.ig_interval
        sx, sc = self.ig_scale_pix, self.ig_scale_code   # separate pixel / code scales (both default to --ig_scale)
        if (sx == 1.0 and sc == 1.0) or getattr(self.net, 'ig_depth', 0) == 0 or not (lo <= tf <= hi):
            return xp.float(), code.float()
        xb, cb = self.net._ig_out
        return xb.float() + sx * (xp.float() - xb.float()), cb.float() + sc * (code.float() - cb.float())

    def _guided_xc(self, z, t, labels, net_u=None):
        """(x_g, Phi c_g) with both branches evaluated (net_u: AutoGuidance model for the unconditional branch)."""
        xc, oc = self._net_fb(z, t, labels)
        xc, cc = self._ig_mix(xc, self._split_code(oc)[0], t)
        if net_u is not None:
            xu, ou = self._net_fb(z, t, labels, net=net_u)
        else:
            xu, ou = self._net_fb(z, t, torch.full_like(labels, self.num_classes))
        xu, cu = self._ig_mix(xu, self._split_code(ou)[0], t)
        xg, cg = self._guide(xc.float(), cc, xu.float(), cu, t)
        return xg, self.embed(cg, self.phi())

    @torch.no_grad()
    def _pred_xc(self, z, t, labels):
        """clean predictions (x_hat, Phi c_hat) at (z, t), float32, with the cfg mix applied to the predictions."""
        def pred(lab):
            x_pred, code_out = self._net_fb(z, t, lab)
            xp, cp = self._ig_mix(x_pred, self._split_code(code_out)[0], t)
            return xp, self.embed(cp, self.phi())
        if self.cfg_scale != 1.0:
            return self._guided_xc(z, t, labels)
        return pred(labels)

    @torch.no_grad()
    def _ddim_step(self, z, t, t_next, labels):
        """DDIM-eta step on the Detour path. With u = z/t = m + sigma eps, sigma = (1-t)/t:
        u' = m_hat(t') + sqrt(sigma'^2 - s^2) eps_hat + s xi, s = eta sigma' sqrt(1 - sigma'^2/sigma^2); m_hat(t') rebuilt from
        (x_hat, c_hat) with the hand-over weights at t'. eta = 0: deterministic DDIM; eta = 1: DDPM ancestral. The per-step fresh
        noise shrinks with the step size (unlike remix_eta, a fixed fraction per step)."""
        xc, pc = self._pred_xc(z, t, labels)
        with torch.autocast('cuda', enabled=False):
            a0, b0, _, _ = self.ab(t); a1, b1, _, _ = self.ab(t_next)
            eps = (z.float() - t * (a0 * xc + b0 * pc)) / (1 - t).clamp_min(self.t_eps)
            ratio = ((1 - t_next) * t / (t_next * (1 - t)).clamp_min(1e-12)).clamp(0, 1)   # sigma'/sigma
            r = self.ddim_eta * (1 - ratio ** 2).clamp_min(0).sqrt()                      # s / sigma'
            if self.ddim_eta > 0:
                eps = (1 - r ** 2).sqrt() * eps + r * self.noise_scale * torch.randn_like(eps)
            return t_next * (a1 * xc + b1 * pc) + (1 - t_next) * eps

    @torch.no_grad()
    def _sde_step(self, z, t, t_next, labels):
        """Euler-Maruyama step of the marginal-preserving SDE (SiT, Ma et al. 2024) on the Detour path (t = 0 noise, 1 data):
        z_t | (x, c) ~ N(t m_t, (1-t)^2 I), m_t = alpha x + beta Phi c, so score = -eps_hat / (1-t), eps_hat = (z - t m_hat) / (1-t).
        dz = [v - 0.5 g^2 eps_hat / (1-t)] dt + g dW keeps the ODE marginals for any g. g^2 = lambda (1-t) is SiT's w_t = sigma_t;
        then the score term is -0.5 lambda eps_hat and the noise per step sqrt(lambda (1-t) dt). Outside [sde_tmin, sde_tmax] (SiT: the
        last 0.04 deterministic) the step is plain Euler, so lambda = 0 is exactly the Euler sampler. One network call per step."""
        xc, pc = self._pred_xc(z, t, labels)
        with torch.autocast('cuda', enabled=False):
            ab = self.ab(t); om = (1 - t).clamp_min(self.t_eps)
            v = self.detour_velocity(z.float(), t, xc, pc, ab[0], ab[2], ab=ab)
            dt = t_next - t
            tf = float(t.flatten()[0])
            if self.sde_lambda > 0 and self.sde_window[0] <= tf <= self.sde_window[1]:
                pc_s = pc
                enc = self.__dict__.get('score_enc')
                r1 = self.sde_reenc_t1
                wr = 1.0 if r1 is None else min(1.0, max(0.0, (tf - self.sde_reenc_t) / (r1 - self.sde_reenc_t)))
                if enc is not None and tf >= self.sde_reenc_t and wr > 0:
                    # the velocity loss only fixes a_t x_hat + b_t Phi c_hat; late in the path (b_t -> 0, beta > 0) the code head is
                    # unconstrained and eps_hat is worse than 0. The code the clean estimate implies, Phi Enc(x_hat), is accurate there
                    # (analysis/tmp/score_split_diag.py: eps error 0.18 vs 1.37 at t = 0.8), so the score uses it from sde_reenc_t on.
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        cr = self.encode_code(enc.encode(xc.clamp(-1, 1)))
                    # --sde_reenc_t1: linear blend (1-w) head + w Enc(x_hat), w ramping 0 -> 1 over [sde_reenc_t, sde_reenc_t1]; the
                    # error-minimising w on real images is ~ (t - 0.1)/0.85 (score_split_diag.py), halving the mid-path eps error
                    pc_s = (1 - wr) * pc + wr * self.embed(cr.float(), self.phi())
                eps = (z.float() - t * (ab[0] * xc + ab[1] * pc_s)) / om
                if self.sde_diffusion == 'sigma':
                    g2 = self.sde_lambda * om
                elif self.sde_diffusion == 'const':
                    g2 = self.sde_lambda * torch.ones_like(om)
                else:   # sbdm: the DDPM-ancestral diffusion, 2(1-t)/t, diverges at the noise end
                    g2 = self.sde_lambda * 2 * om / t.clamp_min(1e-3)
                # sde_snoise < 1: inject less noise than the score drift removes (temperature < 1, EDM's S_noise) -> sharper samples
                return z.float() + dt * (v - 0.5 * g2 * eps / om) + self.sde_snoise * (g2 * dt).sqrt() * self.noise_scale * torch.randn_like(eps)
            return z.float() + dt * v

    @torch.no_grad()
    def _score_code(self, xc, pc, tf):
        """code used where the noise/score enters: the head below sde_reenc_t, Phi Enc(x_hat) from it on (see _sde_step)."""
        enc = self.__dict__.get('score_enc')
        if enc is None or tf < self.sde_reenc_t:
            return pc
        with torch.autocast('cuda', dtype=torch.bfloat16):
            cr = self.encode_code(enc.encode(xc.clamp(-1, 1)))
        return self.embed(cr.float(), self.phi())

    @torch.no_grad()
    def _churn_step(self, z, t, t_next, labels, last=False):
        """EDM stochastic sampler (Karras et al. 2022, Alg. 2) on the Detour path. In u = z/t = m_t + sigma eps, sigma = (1-t)/t,
        first go back to the noisier sigma_hat = sigma (1 + gamma): u_hat = u + (m_{t_hat} - m_t) + sqrt(sigma_hat^2 - sigma^2) S_noise xi,
        where the mix shift m_{t_hat} - m_t = (alpha_hat - alpha) x_hat + (beta_hat - beta) Phi c uses the predictions at (z, t) (exact
        for fixed-target paths, where the shift is 0), then take the ODE step t_hat -> t_next (Euler, or Heun with --churn_heun).
        The score never enters explicitly (it is implicit in v), unlike the SDE drift -0.5 g^2 eps_hat / (1-t)."""
        tf = float(t.flatten()[0])
        g = self.churn_gamma if (self.churn_gamma > 0 and self.churn_window[0] <= tf <= self.churn_window[1] and tf > 0 and not last) else 0.0
        if g > 0:
            xc, pc = self._pred_xc(z, t, labels)
            with torch.autocast('cuda', enabled=False):
                pc = self._score_code(xc, pc, tf)
                sig = (1 - t) / t; sh = sig * (1 + g); th = 1 / (1 + sh)
                a0, b0, _, _ = self.ab(t); a1, b1, _, _ = self.ab(th)
                u = z.float() / t + (a1 - a0) * xc + (b1 - b0) * pc \
                    + self.churn_snoise * self.noise_scale * (sh ** 2 - sig ** 2).sqrt() * torch.randn_like(xc)
                z, t = th * u, th
        if self.churn_heun and not last:
            return self._heun_step(z, t, t_next, labels)
        return self._euler_step(z, t, t_next, labels)

    @torch.no_grad()
    def _langevin(self, z, t, labels):
        """one Langevin step at fixed t (keeps p_t): z += d * score + sqrt(2 d) xi, score = -eps_hat / (1-t), d = lambda (1-t)^2,
        eps_hat = (z - t m_hat) / (1-t) from the clean predictions (exact score for the posterior-mean predictor)."""
        xc, pc = self._pred_xc(z, t, labels)
        with torch.autocast('cuda', enabled=False):
            a0, b0, _, _ = self.ab(t); om = (1 - t).clamp_min(self.t_eps)
            eps = (z.float() - t * (a0 * xc + b0 * pc)) / om
            lam = self.sde_lambda
            return z.float() - lam * om * eps + (2 * lam) ** 0.5 * om * self.noise_scale * torch.randn_like(eps)

    @torch.no_grad()
    def _remix_step(self, z, t, t_next, labels):
        """Endpoint-remix step: eps_hat from the current state and the predicted target, then the state at t_next is
        rebuilt with the hand-over weight recomputed there, z' = t' m_hat(t') + (1 - t') eps_hat, where
        m_hat(s) = w(s) x_hat + (1 - w(s)) Phi c_hat. Exact for any step size if the predictions are exact (it absorbs
        the t*w'(t)*(x - Phi c) term that Euler/Heun linearize). Plain JiT: w = 1, which equals the Euler/DDIM step."""
        if not self.detour:
            return self._euler_step(z, t, t_next, labels)
        def pred(lab):
            x_pred, code_out = self._net_fb(z, t, lab)
            return x_pred.float(), self.embed(self._split_code(code_out)[0].float(), self.phi())
        xc, pc = pred(labels)
        if self.cfg_scale != 1.0:
            xu, pu = pred(torch.full_like(labels, self.num_classes))
            low, high = self.cfg_interval
            s = torch.where((t < high) & ((low == 0) | (t > low)), self.cfg_scale, 1.0)
            xc, pc = xu + s * (xc - xu), pu + s * (pc - pu)
        with torch.autocast('cuda', enabled=False):
            a0, b0, _, _ = self.ab(t); a1, b1, _, _ = self.ab(t_next)
            eps = (z.float() - t * (a0 * xc + b0 * pc)) / (1 - t).clamp_min(self.t_eps)
            if self.remix_eta > 0:  # stochastic remix: re-inject fresh noise (eta = 0 deterministic, 1 fully fresh)
                eps = (1 - self.remix_eta ** 2) ** 0.5 * eps + self.remix_eta * self.noise_scale * torch.randn_like(eps)
            return t_next * (a1 * xc + b1 * pc) + (1 - t_next) * eps

    @torch.no_grad()
    def _euler_step(self, z, t, t_next, labels):
        v_pred = self._forward_sample(z, t, labels)
        z_next = z + (t_next - t) * v_pred
        return z_next

    @torch.no_grad()
    def _heun_step(self, z, t, t_next, labels):
        v_pred_t = self._forward_sample(z, t, labels)

        z_next_euler = z + (t_next - t) * v_pred_t
        v_pred_t_next = self._forward_sample(z_next_euler, t_next, labels)

        v_pred = 0.5 * (v_pred_t + v_pred_t_next)
        z_next = z + (t_next - t) * v_pred
        return z_next

    @torch.no_grad()
    def update_ema(self):
        source_params = list(self.parameters())
        for targ, src in zip(self.ema_params1, source_params):
            targ.detach().mul_(self.ema_decay1).add_(src, alpha=1 - self.ema_decay1)
        for targ, src in zip(self.ema_params2, source_params):
            targ.detach().mul_(self.ema_decay2).add_(src, alpha=1 - self.ema_decay2)
