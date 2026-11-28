"""JiT for text-to-image: the class label is replaced by Qwen text tokens; everything else is JiT (and the Detour wide
head / code read-out) unchanged.

  * in-context: where JiT inserts its 32 copies of the class embedding (block `in_context_start`, 1/3 depth), the
    projected text tokens (RMSNorm + Linear, as in the reference context embedder) are prepended instead; padded text keys are
    masked in every later self-attention. Text tokens get no RoPE (identity rotation, as JiT's in-context tokens);
    Qwen's hidden states already carry their order.
  * adaLN: c = t_emb + y, y = Linear(masked mean of the normalised text tokens), in place of the class embedding.
    The null condition (no valid token) gives y = the Linear's bias: a learned unconditional embedding.

The condition is the packed tensor of t2i.text.TextEncoder, [B, L, D + 1] (hidden states + mask channel); it is passed
where JiT takes the labels, so Denoiser's training and sampling code runs unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_jit import JiT, JiTBlock, Attention, SwiGLUFFN, modulate
from util.model_util import RMSNorm, VisionRotaryEmbeddingFast, rotate_half
from util.compile import maybe_compile


class MaskedAttention(Attention):
    def forward(self, x, rope, mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = rope(self.q_norm(q)), rope(self.k_norm(k))
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.attn_drop.p if self.training else 0.)
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, N, C)))


class MaskedJiTBlock(JiTBlock):
    @maybe_compile
    def forward(self, x, c, feat_rope=None, mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope, mask=mask)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class PrefixRope(nn.Module):
    """RoPE for [n_prefix text tokens | image tokens]: identity on the prefix (any length up to max_prefix)."""

    def __init__(self, dim, grid, max_prefix):
        super().__init__()
        self.rope = VisionRotaryEmbeddingFast(dim=dim, pt_seq_len=grid, num_cls_token=max_prefix)

    def forward(self, t):
        n = t.shape[-2]
        return t * self.rope.freqs_cos[-n:] + rotate_half(t) * self.rope.freqs_sin[-n:]


class JiTT2I(JiT):
    def __init__(self, text_dim=1024, text_max_len=256, **kwargs):
        kwargs['num_classes'] = 1
        super().__init__(**kwargs)
        for blk in self.blocks:                       # same parameters and init, forward with a key mask
            blk.__class__ = MaskedJiTBlock
            blk.attn.__class__ = MaskedAttention
        del self.y_embedder, self.feat_rope_incontext       # built with in_context_len = 0: no class posemb
        hs = self.hidden_size
        self.text_dim = text_dim
        self.text_norm = RMSNorm(text_dim)
        self.text_proj = nn.Linear(text_dim, hs, bias=True)       # in-context text tokens
        self.text_pool = nn.Linear(text_dim, hs, bias=True)       # adaLN text vector
        for lin in (self.text_proj, self.text_pool):
            nn.init.xavier_uniform_(lin.weight)
            nn.init.constant_(lin.bias, 0)
        self.text_rope = PrefixRope(hs // self.num_heads // 2, self.input_size // self.patch_size, text_max_len)

    def embed_text(self, cond):
        tok, mask = cond[..., :self.text_dim], cond[..., self.text_dim] > 0.5
        tn = self.text_norm(tok)
        m = mask.unsqueeze(-1).to(tn.dtype)
        pooled = (tn * m).sum(1) / m.sum(1).clamp_min(1)
        return self.text_proj(tn), self.text_pool(pooled), mask


    def head(self, x, x_in, c):
        """image tokens after the trunk -> (pixels, code): the DDT wide head and code read-out, as JiT.forward."""
        x_trunk = x
        if self.ddt_head_dim > 0:
            s = self.ddt_s_proj(F.silu(c.unsqueeze(1) + x))
            h = self.ddt_x_embedder(x_in).flatten(2).transpose(1, 2)
            for block in self.ddt_blocks:
                h = block(h, s, self.ddt_rope)
            x = self.ddt_final(h, s)
        else:
            x = self.final_layer(x, c)
        if self.code_head != 'shared':
            ct = self.code_final(h, s) if self.code_head == 'split' else self.code_final(x_trunk, c)
            g = int(ct.shape[1] ** 0.5)
            return self.unpatchify(x, self.patch_size), ct.transpose(1, 2).reshape(x.shape[0], self.code_dim, g, g)
        if self.code_dim > 0:
            n_pix = self.patch_size * self.patch_size * self.out_channels
            h = int(x.shape[1] ** 0.5)
            code = x[..., n_pix:].transpose(1, 2).reshape(x.shape[0], self.code_dim, h, h)
            return self.unpatchify(x[..., :n_pix], self.patch_size), code
        return self.unpatchify(x, self.patch_size)

    def forward(self, x, t, y, code_in=None, img_in=None):
        """x: (N, C, H, W); t: (N,); y: packed text condition (N, L, text_dim + 1)."""
        text_tok, y_emb, text_mask = self.embed_text(y)
        c = self.t_embedder(t) + y_emb

        x_in = x
        x = self.x_embedder(x)
        x += self.pos_embed
        if self.code_in_dim > 0:
            x = x + self.code_embedder(code_in.flatten(2).transpose(1, 2))
        if self.img_in and img_in is not None:
            x = x + self.img_embedder(self.patchify(img_in, self.patch_size))

        n_txt = text_tok.shape[1]
        mask = None
        for i, block in enumerate(self.blocks):
            if i == self.in_context_start:
                x = torch.cat([text_tok.to(x.dtype), x], dim=1)
                keep = torch.cat([text_mask, torch.ones(x.shape[0], x.shape[1] - n_txt, dtype=torch.bool, device=x.device)], 1)
                mask = keep[:, None, None, :]                                  # [N, 1, 1, L + T] key mask
            x = block(x, c, self.feat_rope if i < self.in_context_start else self.text_rope, mask=mask)
        x = x[:, n_txt:] if self.in_context_start < len(self.blocks) else x

        return self.head(x, x_in, c)


class MMDiTBlock(nn.Module):
    """SD3-style double-stream block: image and text tokens keep separate weights (adaLN modulation, RMSNorms, qkv with
    q/k RMSNorm, output projection, SwiGLU MLP) and meet in one joint attention over [text | image], padded text keys
    masked. RoPE on the image tokens only. Both streams are modulated by the same c = t + pooled text. The last block is
    `pre_only` for text (it only supplies keys / values; its text outputs would be unused)."""

    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, pre_only=False):
        super().__init__()
        self.num_heads, self.pre_only = num_heads, pre_only
        hd = hidden_size // num_heads

        def stream(full):
            m = nn.Module()
            m.norm1 = RMSNorm(hidden_size, eps=1e-6)
            m.qkv = nn.Linear(hidden_size, 3 * hidden_size, bias=True)
            m.q_norm, m.k_norm = RMSNorm(hd), RMSNorm(hd)
            m.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, (6 if full else 2) * hidden_size, bias=True))
            if full:
                m.proj = nn.Linear(hidden_size, hidden_size, bias=True)
                m.norm2 = RMSNorm(hidden_size, eps=1e-6)
                m.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio))
            return m
        self.x = stream(True)
        self.y = stream(not pre_only)

    def _qkv(self, m, h, rope=None):
        B, N, C = h.shape
        q, k, v = m.qkv(h).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k = m.q_norm(q), m.k_norm(k)
        if rope is not None:
            q, k = rope(q), rope(k)
        return q, k, v

    @maybe_compile
    def forward(self, x, y, c, rope, mask):
        mx = self.x.adaLN_modulation(c).chunk(6, dim=-1)
        my = self.y.adaLN_modulation(c).chunk(2 if self.pre_only else 6, dim=-1)
        qx, kx, vx = self._qkv(self.x, modulate(self.x.norm1(x), mx[0], mx[1]), rope)
        qy, ky, vy = self._qkv(self.y, modulate(self.y.norm1(y), my[0], my[1]))
        o = F.scaled_dot_product_attention(torch.cat([qy, qx], 2), torch.cat([ky, kx], 2), torch.cat([vy, vx], 2), attn_mask=mask)
        B, L, N, C = x.shape[0], y.shape[1], x.shape[1], x.shape[2]
        o = o.transpose(1, 2).reshape(B, L + N, C)
        x = x + mx[2].unsqueeze(1) * self.x.proj(o[:, L:])
        x = x + mx[5].unsqueeze(1) * self.x.mlp(modulate(self.x.norm2(x), mx[3], mx[4]))
        if not self.pre_only:
            y = y + my[2].unsqueeze(1) * self.y.proj(o[:, :L])
            y = y + my[5].unsqueeze(1) * self.y.mlp(modulate(self.y.norm2(y), my[3], my[4]))
        return x, y


class JiTMMDiT(JiTT2I):
    """JiT with an MMDiT trunk for the text condition: `depth` double-stream blocks of JiT width (text stream from block 0,
    no in-context tokens), then JiT's DDT wide head and code read-out on the image stream, unchanged."""

    def __init__(self, depth=12, mlp_ratio=4.0, **kwargs):
        super().__init__(depth=0, mlp_ratio=mlp_ratio, **kwargs)        # embeddings, text projections, DDT head; no blocks
        del self.text_rope
        hs = self.hidden_size
        self.blocks = nn.ModuleList([MMDiTBlock(hs, self.num_heads, mlp_ratio, pre_only=(i == depth - 1)) for i in range(depth)])
        for blk in self.blocks:
            blk.apply(lambda m: (nn.init.xavier_uniform_(m.weight), nn.init.constant_(m.bias, 0)) if isinstance(m, nn.Linear) else None)
            for st in (blk.x, blk.y):                                   # zero adaLN: every block starts as the identity
                nn.init.constant_(st.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(st.adaLN_modulation[-1].bias, 0)

    def forward(self, x, t, y, code_in=None, img_in=None):
        text_tok, y_emb, text_mask = self.embed_text(y)
        c = self.t_embedder(t) + y_emb
        x_in = x
        x = self.x_embedder(x)
        x += self.pos_embed
        if self.code_in_dim > 0:
            x = x + self.code_embedder(code_in.flatten(2).transpose(1, 2))
        if self.img_in and img_in is not None:
            x = x + self.img_embedder(self.patchify(img_in, self.patch_size))
        keep = torch.cat([text_mask, torch.ones(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device)], 1)
        mask = keep[:, None, None, :]                                       # [N, 1, 1, L + T] key mask
        y_tok = text_tok.to(x.dtype)
        for block in self.blocks:
            x, y_tok = block(x, y_tok, c, self.feat_rope, mask)
        return self.head(x, x_in, c)


# JiT sizes (as model_jit.JiT_models); in-context arch: text joins from the same block as JiT's class tokens
_SIZES = {
    'JiT-B/16': dict(depth=12, hidden_size=768, num_heads=12, bottleneck_dim=128, in_context_start=4, patch_size=16),
    'JiT-L/16': dict(depth=24, hidden_size=1024, num_heads=16, bottleneck_dim=128, in_context_start=8, patch_size=16),
    'JiT-XL/16': dict(depth=28, hidden_size=1152, num_heads=16, bottleneck_dim=128, in_context_start=9, patch_size=16),
    'JiT-H/16': dict(depth=32, hidden_size=1280, num_heads=16, bottleneck_dim=256, in_context_start=10, patch_size=16),
    # convergence study (pixel / RAE latent / Detour): 20 x 1024 trunk, text joins at block 0, no patch
    # bottleneck; used with --ddt_head_dim 2048 (2 blocks): 562M (pixel, latent) / 563M (Detour) with Qwen3.5-4B x 3
    'JiT-T2I-20x1024': dict(depth=20, hidden_size=1024, num_heads=16, bottleneck_dim=1024, in_context_start=0, patch_size=16),
}


def t2i_factory(name, text_dim, text_max_len=256, arch='incontext', ddt_kw=None):
    if arch == 'jitddt':
        from t2i.jitddt import JiTDDT

        def build_ddt(**kwargs):
            return JiTDDT(text_dim=text_dim, input_size=kwargs['input_size'], code_dim=kwargs.get('code_dim', 0), **(ddt_kw or {}))
        return build_ddt
    spec = dict(_SIZES[name])
    if arch == 'mmdit':
        spec.pop('in_context_start')

    def build(**kwargs):
        cfg = {**spec, **kwargs}
        cls = JiTMMDiT if arch == 'mmdit' else JiTT2I
        return cls(text_dim=text_dim, text_max_len=text_max_len, in_context_len=0, **cfg)
    return build
