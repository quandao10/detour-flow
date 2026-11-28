"""Denoiser for T2I: the unchanged Denoiser (Detour path, losses, samplers, CFG, EMA) on the text JiT of t2i.model.

The packed text condition [B, L, D + 1] goes where Denoiser passes labels. Two things make the class code work as is:
  * class_num = 0, so every `torch.full_like(labels, self.num_classes)` (the unconditional branch of CFG) is the
    all-zero condition, i.e. no valid text token;
  * drop_labels (CFG dropout in training) zeroes whole rows, the same null condition.
"""
import contextlib
import copy

import torch
import torch.nn.functional as F

import model_jit
from denoiser import Denoiser
from t2i.model import t2i_factory


class DenoiserT2I(Denoiser):
    def __init__(self, args, text_dim):
        a = copy.copy(args)
        a.model = 't2i:' + args.model
        ddt_kw = {k: v for k, v in (('bottleneck', getattr(args, 'ddt_bottleneck', 0)),
                                    ('enc_bottleneck', getattr(args, 'ddt_enc_bottleneck', 0)),
                                    ('pos_ref', getattr(args, 'pos_ref', 0))) if v}
        model_jit.JiT_models[a.model] = t2i_factory(args.model, text_dim, args.text_max_len, getattr(args, 't2i_arch', 'incontext'),
                                                    ddt_kw=ddt_kw)
        a.class_num = 0
        super().__init__(a)
        for st in (getattr(self.net, 'encoder', None), getattr(self.net, 'decoder', None)):
            if st is not None:
                st.grad_ckpt = getattr(args, 'grad_ckpt', False)
        self.enc_lambda = getattr(args, 'enc_lambda', 1.0)
        self.last_enc = None

    def detour_forward(self, x, labels, code):
        """Detour loss on the decoder, plus (JiT-DDT) the encoder's loss: the same x-prediction velocity weighting
        against x0 at 1/8 resolution, ||(x_lo_hat - x_lo) / max(1 - t, 0.1)||^2 (Linum, with t = 1 clean)."""
        loss = super().detour_forward(x, labels, code)
        lo = getattr(self.net, 'last_lo', None)
        if lo is None:
            return loss
        t = self.last_detour[1].view(-1, 1, 1, 1)
        with torch.autocast('cuda', enabled=False):
            x_lo = F.avg_pool2d(x.float(), x.shape[-1] // lo.shape[-1])
            enc = (((lo.float() - x_lo) / (1 - t).clamp_min(0.1)) ** 2).mean()
        self.last_enc = enc.detach()                                    # logged by t2i/train.py
        return loss + self.enc_lambda * enc

    @contextlib.contextmanager
    def at_res(self, size):
        """Sample at size x size with that size's settings (eval of a 512 model at 256): positions with token
        spacing pos_ref / size on the pos_ref grid (1.0 at 256: the A2 positions 0 .. 15), time shift scaled by size /
        img_size (2 -> 1 at 256), images of size x size. The Detour code comes from the model itself when sampling."""
        net, ref = self.net, (getattr(self.net, 'pos_ref', None) or self.img_size)
        old = (getattr(net, 'pos_scale', None), getattr(self, 't_shift', 1.0), getattr(self, 'gen_hw', None))
        try:
            if size != self.img_size:
                net.set_pos_scale(ref / size)
                self.t_shift = old[1] * size / self.img_size
                self.gen_hw = (size, size)
            yield self
        finally:
            net.set_pos_scale(old[0])
            self.t_shift, self.gen_hw = old[1], old[2]

    @torch.no_grad()
    def update_ema(self):
        """EMA2 (ema_decay2) always; EMA1 (ema_decay1) unless --single_ema (then ema_params1 is the same list).
        One fused lerp per EMA: e += (1 - d)(p - e)."""
        params = [p.detach() for p in self.parameters()]
        torch._foreach_lerp_([e.detach() for e in self.ema_params2], params, 1 - self.ema_decay2)
        if not getattr(self, 'single_ema', False) and self.ema_params1 is not self.ema_params2:
            torch._foreach_lerp_([e.detach() for e in self.ema_params1], params, 1 - self.ema_decay1)

    @torch.no_grad()
    def generate(self, labels):
        return super().generate(labels)

    def drop_labels(self, cond):
        drop = torch.rand(cond.shape[0], device=cond.device) < self.label_drop_prob
        return torch.where(drop[:, None, None], torch.zeros_like(cond), cond)
