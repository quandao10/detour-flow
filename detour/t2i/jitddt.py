"""JiT-DDT for text-to-image (Linum field notes, https://www.linum.ai/field-notes/jit-ddt), at 256 px, with the Detour
path of the Denoiser on the decoder.

  encoder (structure): noisy image in 32 px patches (8 x 8 = 64 tokens; 3072 -> bottleneck 256 -> width) + text tokens,
      single-stream blocks; predicts x0 at 1/8 resolution (32 x 32, a 4 x 4 x 3 patch per token). Its final hidden
      states are the 64 "rep" tokens.
  decoder (detail): noisy image in 16 px patches (16 x 16 = 256 tokens; 768 -> 256 -> width), sequence
      [256 image | L text | 64 rep], single-stream blocks; predicts x0 (and the Detour code) per 16 px token.
  RoPE: 2D axial on the decoder's 16 x 16 grid; encoder / rep token (i, j) sits at decoder position (2i, 2j);
      text tokens get no rotation.
  refiners: before the shared blocks, each stack runs `n_refine` image-only and `n_refine` text-only blocks.
  blocks: QK-norm attention with a sigmoid gate per head, SwiGLU, AdaLN-Zero from the timestep through one shared
      modulation layer per stack plus a per-block table (zero-initialised: every block starts as the identity).
  text: frozen Qwen hidden states (several layers concatenated) -> RMSNorm + MLP -> width, shared by both stacks.

Same interface as JiT for Denoiser: forward(x, t, cond) -> (x_pred, code) with patch_size 16, unpatchify, code_dim.
The encoder's low-resolution prediction of the last forward is kept in self.last_lo for the encoder loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from model_jit import TimestepEmbedder
from util.model_util import RMSNorm, VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed, get_2d_sincos_pos_embed_from_grid
from util.compile import maybe_compile


def _rot(x):
    x = x.unflatten(-1, (-1, 2))
    return torch.stack((-x[..., 1], x[..., 0]), dim=-1).flatten(-2)


class GatedAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads, hd = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.q_norm, self.k_norm = RMSNorm(hd), RMSNorm(hd)
        self.gate = nn.Linear(dim, heads, bias=True)                  # sigmoid gate per head
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x, cos, sin, mask):
        B, N, C = x.shape
        q, k, v = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = q * cos + _rot(q) * sin, k * cos + _rot(k) * sin
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)          # [B, H, N, hd]
        o = o * torch.sigmoid(self.gate(x)).transpose(1, 2).unsqueeze(-1)
        return self.proj(o.transpose(1, 2).reshape(B, N, C))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden, bias=True)
        self.w3 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class Block(nn.Module):
    def __init__(self, dim, heads, ffn_hidden):
        super().__init__()
        self.norm1, self.norm2 = RMSNorm(dim, eps=1e-6), RMSNorm(dim, eps=1e-6)
        self.attn = GatedAttention(dim, heads)
        self.mlp = SwiGLU(dim, ffn_hidden)
        self.table = nn.Parameter(torch.zeros(6, dim))                 # per-block offset of the shared modulation
        self.ckpt = False                 # activation checkpointing (set by the Stack), done inside the compiled region

    @maybe_compile
    def forward(self, x, mod, cos, sin, mask=None):
        if self.ckpt and self.training and torch.is_grad_enabled():
            return checkpoint(self._impl, x, mod, cos, sin, mask, use_reentrant=False)
        return self._impl(x, mod, cos, sin, mask)

    def _impl(self, x, mod, cos, sin, mask):
        sh1, sc1, g1, sh2, sc2, g2 = (mod + self.table).unbind(1)        # mod [B, 6, dim]
        x = x + g1.unsqueeze(1) * self.attn(self.norm1(x) * (1 + sc1.unsqueeze(1)) + sh1.unsqueeze(1), cos, sin, mask)
        x = x + g2.unsqueeze(1) * self.mlp(self.norm2(x) * (1 + sc2.unsqueeze(1)) + sh2.unsqueeze(1))
        return x


def grid_pos(g, pos_ref_g=None, scale=1.0):
    """1D token positions: 0..g-1, or (pos_ref) the token centres mapped onto the trained grid of pos_ref_g tokens,
    centred: (i - (g - 1) / 2) * scale + (pos_ref_g - 1) / 2. At 512 from 256 (scale 0.5) token i sits at 0.5 i - 0.25,
    the 256-grid coordinate of its pixel centre; a longer side extends symmetrically past the trained range."""
    import numpy as np
    a = np.arange(g, dtype=np.float64)
    if pos_ref_g is None:
        return a
    return (a - (g - 1) / 2) * scale + (pos_ref_g - 1) / 2


class Patchify(nn.Module):
    """p x p x 3 patches -> bottleneck -> width (JiT's BottleneckPatchEmbed), plus a fixed 2D sin-cos position.
    pos_ref: the image size the positions were trained at; other sizes and shapes (aspect buckets) get positions
    interpolated onto that grid (grid_pos), so a token keeps its place in the picture."""

    def __init__(self, img_size, p, bottleneck, dim, pos_ref=None):
        super().__init__()
        self.p, self.dim, self.img_size, self.pos_ref = p, dim, img_size, pos_ref
        self.proj1 = nn.Conv2d(3, bottleneck, kernel_size=p, stride=p, bias=False)
        self.proj2 = nn.Conv2d(bottleneck, dim, kernel_size=1, bias=True)
        g = img_size // p
        if pos_ref is None or pos_ref == img_size:
            pos = torch.from_numpy(get_2d_sincos_pos_embed(dim, g)).float()
        else:
            pos = self._pos(g, g)
        self.register_buffer('pos', pos.unsqueeze(0), persistent=False)
        self._cache = {}
        self.pos_scale = None      # set (JiTDDT.set_pos_scale) to evaluate at another resolution: token spacing on the ref grid

    def _pos(self, gh, gw, scale=None):
        import numpy as np
        if scale is not None:                                          # e.g. 1.0: a 256 image on the 256 grid (A2)
            gr = (self.pos_ref or self.img_size) // self.p
            ah, aw = grid_pos(gh, gr, scale), grid_pos(gw, gr, scale)
        elif self.pos_ref is None or self.pos_ref == self.img_size:
            ah, aw = grid_pos(gh), grid_pos(gw)
        else:
            sc, gr = self.pos_ref / self.img_size, self.pos_ref // self.p
            ah, aw = grid_pos(gh, gr, sc), grid_pos(gw, gr, sc)
        grid = np.stack(np.meshgrid(aw.astype(np.float32), ah.astype(np.float32)), 0).reshape(2, 1, gh, gw)
        return torch.from_numpy(get_2d_sincos_pos_embed_from_grid(self.dim, grid)).float()

    def forward(self, x):
        y = self.proj2(self.proj1(x))                                  # [B, D, gh, gw]
        gh, gw = y.shape[-2:]
        if gh * gw == self.pos.shape[1] and gh == gw and self.pos_scale is None:
            pos = self.pos
        else:                                                          # another shape (aspect bucket) or scale
            key = (gh, gw, y.device, self.pos_scale)
            if key not in self._cache:
                self._cache[key] = self._pos(gh, gw, self.pos_scale).to(y.device).unsqueeze(0)
            pos = self._cache[key]
        return y.flatten(2).transpose(1, 2) + pos.to(y.dtype)


class Stack(nn.Module):
    def __init__(self, dim, heads, ffn_hidden, depth, n_refine):
        super().__init__()
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))     # shared AdaLN head
        self.img_refine = nn.ModuleList([Block(dim, heads, ffn_hidden) for _ in range(n_refine)])
        self.txt_refine = nn.ModuleList([Block(dim, heads, ffn_hidden) for _ in range(n_refine)])
        self.blocks = nn.ModuleList([Block(dim, heads, ffn_hidden) for _ in range(depth)])

    @property
    def grad_ckpt(self):
        return self.blocks[0].ckpt if len(self.blocks) else False

    @grad_ckpt.setter
    def grad_ckpt(self, on):           # recompute each block's activations in the backward pass (memory for compute)
        for blk in list(self.img_refine) + list(self.txt_refine) + list(self.blocks):
            blk.ckpt = bool(on)

    def _run(self, blk, *a):
        return blk(*a)

    def forward(self, img, txt, c, rope_img, rope_extra, txt_mask, extra=None):
        """img [B, N, D] (rope_img), txt [B, L, D] (no rope, key mask txt_mask), extra [B, M, D] (rope_extra) joins
        the shared blocks after the text. Returns the image (and extra) tokens after the last block."""
        B, L = txt.shape[:2]
        mod = self.mod(c).unflatten(1, (6, -1))
        cos_i, sin_i = rope_img
        for blk in self.img_refine:
            img = self._run(blk, img, mod, cos_i, sin_i)
        # a null / empty caption has no valid key: text-only blocks then attend to its (zero) padding instead of NaN
        tm = txt_mask | ~txt_mask.any(1, keepdim=True)
        one, zero = torch.ones_like(cos_i[..., :1, :]), torch.zeros_like(sin_i[..., :1, :])
        cos_t = one.expand(*cos_i.shape[:-2], L, cos_i.shape[-1]).contiguous()     # contiguous: stable strides, no recompiles
        sin_t = zero.expand(*sin_i.shape[:-2], L, sin_i.shape[-1]).contiguous()
        for blk in self.txt_refine:
            txt = self._run(blk, txt, mod, cos_t, sin_t, tm[:, None, None, :])
        parts, cos, sin = [img, txt], [cos_i, cos_t], [sin_i, sin_t]
        keep = [torch.ones(B, img.shape[1], dtype=torch.bool, device=img.device), txt_mask]
        if extra is not None:
            parts.append(extra); cos.append(rope_extra[0]); sin.append(rope_extra[1])
            keep.append(torch.ones(B, extra.shape[1], dtype=torch.bool, device=img.device))
        x, cos, sin = torch.cat(parts, 1), torch.cat(cos, -2), torch.cat(sin, -2)
        mask = torch.cat(keep, 1)[:, None, None, :]
        for blk in self.blocks:
            x = self._run(blk, x, mod, cos, sin, mask)
        n = img.shape[1]
        return x[:, :n], (x[:, n + L:] if extra is not None else None)


class JiTDDT(nn.Module):
    def __init__(self, input_size=256, text_dim=7680, dim=2944, heads=23, ffn_hidden=7936, enc_depth=11, dec_depth=11,
                 n_refine=2, enc_patch=32, dec_patch=16, bottleneck=256, code_dim=0, lo_factor=8, enc_bottleneck=None,
                 pos_ref=None, **unused):
        super().__init__()
        self.input_size, self.patch_size, self.enc_patch = input_size, dec_patch, enc_patch
        self.in_channels = self.out_channels = 3
        self.code_dim, self.code_head, self.code_in_dim = code_dim, 'shared', 0
        self.lo_patch = enc_patch // lo_factor                         # 32 px token -> 4 x 4 at 1/8 resolution
        self.text_dim = text_dim
        self.t_embedder = TimestepEmbedder(dim)
        self.text_embed = nn.Sequential(RMSNorm(text_dim), nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'), nn.Linear(dim, dim))
        # bottleneck: decoder patch embedding width (Linum: 256); enc_bottleneck: the encoder's (default: the same).
        # With Detour the noisy patch also carries the DINO code, and a 256 bottleneck passes it no better than noise
        # (ImageNet JiT-B win10-k4, 20 ep: FID-10k 43.7 at 256 vs 38.8 at 768); widen_bottleneck() grows a trained one.
        # pos_ref (stage B, 512 px from the 256 model): sin-cos positions and RoPE interpolated onto the 256 grid
        self.enc_patchify = Patchify(input_size, enc_patch, enc_bottleneck or bottleneck, dim, pos_ref)
        self.dec_patchify = Patchify(input_size, dec_patch, bottleneck, dim, pos_ref)
        self.encoder = Stack(dim, heads, ffn_hidden, enc_depth, n_refine)
        self.decoder = Stack(dim, heads, ffn_hidden, dec_depth, n_refine)
        self.enc_norm, self.dec_norm = RMSNorm(dim), RMSNorm(dim)
        self.enc_out = nn.Linear(dim, self.lo_patch * self.lo_patch * 3)
        self.dec_out = nn.Linear(dim, dec_patch * dec_patch * 3 + code_dim)
        g = input_size // dec_patch
        self.pos_ref, self.rope_dim = (pos_ref if pos_ref and pos_ref != input_size else None), dim // heads // 2
        self.pos_scale = None        # set_pos_scale: positions for another resolution (eval)
        if self.pos_ref is None:
            rope = VisionRotaryEmbeddingFast(dim=self.rope_dim, pt_seq_len=g)
            cos, sin = rope.freqs_cos.float().cpu().clone(), rope.freqs_sin.float().cpu().clone()
        else:
            cos, sin = self._rope(g, g)
        self.register_buffer('cos_dec', cos, persistent=False)
        self.register_buffer('sin_dec', sin, persistent=False)
        self.register_buffer('enc_idx', self._enc_idx(g, g), persistent=False)
        self._rope_cache = {}
        self.last_lo = None
        self.initialize_weights()

    def _enc_idx(self, gh, gw):
        r = self.enc_patch // self.patch_size                       # encoder / rep token (i, j) at decoder (2i, 2j)
        return torch.arange(gh * gw).view(gh, gw)[::r, ::r].flatten()

    def _rope(self, gh, gw):
        """2D axial RoPE (as VisionRotaryEmbeddingFast, 'lang' frequencies) on a gh x gw decoder grid, positions from
        grid_pos (interpolated onto the pos_ref grid when set). Returns (cos, sin) [gh * gw, 4 * rope_dim / 2]."""
        d = self.rope_dim
        freqs = 1. / (10000 ** (torch.arange(0, d, 2)[:(d // 2)].float() / d))
        if self.pos_scale is not None:                                 # set_pos_scale: another resolution
            gr = (self.pos_ref or self.input_size) // self.patch_size
            th, tw = grid_pos(gh, gr, self.pos_scale), grid_pos(gw, gr, self.pos_scale)
        elif self.pos_ref is None:
            th, tw = grid_pos(gh), grid_pos(gw)
        else:
            sc, gr = self.pos_ref / self.input_size, self.pos_ref // self.patch_size
            th, tw = grid_pos(gh, gr, sc), grid_pos(gw, gr, sc)
        fh = torch.einsum('i,f->if', torch.tensor(th, dtype=torch.float32), freqs).repeat_interleave(2, -1)
        fw = torch.einsum('i,f->if', torch.tensor(tw, dtype=torch.float32), freqs).repeat_interleave(2, -1)
        f = torch.cat([fh[:, None, :].expand(gh, gw, -1), fw[None, :, :].expand(gh, gw, -1)], -1).reshape(gh * gw, -1)
        return f.cos(), f.sin()

    def _rope_for(self, gh, gw, device):
        """(cos, sin, enc_idx) for a gh x gw decoder grid: the buffers for the square training size, else cached."""
        if gh == gw and gh * gw == self.cos_dec.shape[0] and self.pos_scale is None:
            return self.cos_dec, self.sin_dec, self.enc_idx
        key = (gh, gw, device, self.pos_scale)
        if key not in self._rope_cache:
            c, s_ = self._rope(gh, gw)
            self._rope_cache[key] = (c.to(device), s_.to(device), self._enc_idx(gh, gw).to(device))
        return self._rope_cache[key]

    def set_pos_scale(self, scale):
        """Token spacing on the pos_ref grid for sin-cos and RoPE (None: the training rule, pos_ref / input_size). Evaluating a
        512 / pos_ref 256 model at 256 with the A2 positions (0 .. 15): set_pos_scale(1.0)."""
        self.pos_scale = scale
        self.enc_patchify.pos_scale = self.dec_patchify.pos_scale = scale

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        for pe in (self.enc_patchify, self.dec_patchify):
            for w in (pe.proj1.weight, pe.proj2.weight):
                nn.init.xavier_uniform_(w.data.view(w.shape[0], -1))
            nn.init.zeros_(pe.proj2.bias)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for st in (self.encoder, self.decoder):                         # AdaLN-Zero
            nn.init.zeros_(st.mod[-1].weight); nn.init.zeros_(st.mod[-1].bias)
        for lin in (self.enc_out, self.dec_out):
            nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)

    def unpatchify(self, x, p, hw=None):
        """[N, h * w, p * p * c] -> [N, c, h p, w p]; hw = (h, w) for a non-square grid (default: square)."""
        c = self.out_channels
        h, w = hw if hw is not None else (int(x.shape[1] ** 0.5),) * 2
        x = x.reshape(x.shape[0], h, w, p, p, c)
        return torch.einsum('nhwpqc->nchpwq', x).reshape(x.shape[0], c, h * p, w * p)

    def forward(self, x, t, y, code_in=None, img_in=None):
        """x: (N, 3, H, W); t: (N,); y: packed text condition (N, L, text_dim + 1)."""
        tok, txt_mask = y[..., :self.text_dim], y[..., self.text_dim] > 0.5
        txt = self.text_embed(tok)
        c = self.t_embedder(t)
        gh, gw = x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size         # decoder grid (any aspect)
        r = self.enc_patch // self.patch_size
        cos_d, sin_d, enc_idx = self._rope_for(gh, gw, x.device)
        rope_dec = (cos_d.to(x.dtype), sin_d.to(x.dtype))
        rope_enc = (rope_dec[0][enc_idx], rope_dec[1][enc_idx])
        enc, _ = self.encoder(self.enc_patchify(x), txt, c, rope_enc, None, txt_mask)
        self.last_lo = self.unpatchify(self.enc_out(self.enc_norm(enc)), self.lo_patch, (gh // r, gw // r))  # [N, 3, H/8, W/8]
        dec, _ = self.decoder(self.dec_patchify(x), txt, c, rope_dec, rope_enc, txt_mask, extra=enc)
        out = self.dec_out(self.dec_norm(dec))
        n_pix = self.patch_size * self.patch_size * 3
        img = self.unpatchify(out[..., :n_pix], self.patch_size, (gh, gw))
        if self.code_dim > 0:
            return img, out[..., n_pix:].transpose(1, 2).reshape(out.shape[0], self.code_dim, gh, gw)
        return img


@torch.no_grad()
def widen_bottleneck(model, ck_states, opt_state=None, param_names=None):
    """Load a checkpoint with narrower patch bottlenecks into `model` (wider ones) without changing what it computes.
    For each Patchify, proj1 (patch -> b) gains rows and proj2 (b -> width) the matching input columns: old values are
    copied, the new proj1 rows keep the model's fresh (xavier) init, the new proj2 columns are zero, so the output is
    unchanged and the new directions start learning through proj2. ck_states: state dicts (model, EMAs) changed in place;
    opt_state: AdamW state_dict whose moments are zero-padded (param_names: the optimizer's parameter order).
    Returns the names widened."""
    cur = model.state_dict()
    widened = []
    for name, new in cur.items():
        if not (name.endswith('patchify.proj1.weight') or name.endswith('patchify.proj2.weight')):
            continue
        old_shape = ck_states[0][name].shape
        if old_shape == new.shape:
            continue
        widened.append(name)
        for sd in ck_states:
            old = sd[name]
            out = new.detach().to(old.device, old.dtype).clone()
            if name.endswith('proj2.weight'):
                out.zero_()
            out[tuple(slice(0, d) for d in old.shape)] = old
            sd[name] = out
    if opt_state is not None and widened:
        shapes = dict(zip(range(len(param_names)), [cur[n].shape for n in param_names]))
        for idx, st in opt_state['state'].items():
            for k in ('exp_avg', 'exp_avg_sq'):
                v = st.get(k)
                if v is not None and v.shape != shapes[idx]:
                    pad = torch.zeros(shapes[idx], dtype=v.dtype, device=v.device)
                    pad[tuple(slice(0, d) for d in v.shape)] = v
                    st[k] = pad
    return widened
