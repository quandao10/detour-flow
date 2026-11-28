# --------------------------------------------------------
# References:
# SiT: https://github.com/willisma/SiT
# Lightning-DiT: https://github.com/hustvl/LightningDiT
# --------------------------------------------------------
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from util.model_util import VisionRotaryEmbeddingFast, get_2d_sincos_pos_embed, RMSNorm
from util.compile import maybe_compile


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class BottleneckPatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, pca_dim=768, embed_dim=768, bias=True):
        super().__init__()
        img_size = (img_size, img_size)
        patch_size = (patch_size, patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj1 = nn.Conv2d(in_chans, pca_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        self.proj2 = nn.Conv2d(pca_dim, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj2(self.proj1(x)).flatten(2).transpose(1, 2)
        return x


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        embeddings = self.embedding_table(labels)
        return embeddings


def scaled_dot_product_attention(query, key, value, dropout_p=0.0) -> torch.Tensor:
    L, S = query.size(-2), key.size(-2)
    scale_factor = 1 / math.sqrt(query.size(-1))
    attn_bias = torch.zeros(query.size(0), 1, L, S, dtype=query.dtype).cuda()

    with torch.cuda.amp.autocast(enabled=False):
        attn_weight = query.float() @ key.float().transpose(-2, -1) * scale_factor
    attn_weight += attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    attn_weight = torch.dropout(attn_weight, dropout_p, train=True)
    return attn_weight @ value


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, qk_norm=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.q_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(head_dim) if qk_norm else nn.Identity()

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, rope):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = rope(q)
        k = rope(k)

        # PyTorch fused SDPA (flash/mem-efficient) instead of the reference fp32 implementation above
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)

        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class SwiGLUFFN(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        drop=0.0,
        bias=True
    ) -> None:
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(self.ffn_dropout(hidden))


class FinalLayer(nn.Module):
    """
    The final layer of JiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    @maybe_compile
    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class JiTBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True,
                              attn_drop=attn_drop, proj_drop=proj_drop)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.mlp = SwiGLUFFN(hidden_size, mlp_hidden_dim, drop=proj_drop)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    @maybe_compile
    def forward(self, x,  c, feat_rope=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=-1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa), rope=feat_rope)
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class DDTHeadBlock(nn.Module):
    """Wide head block as RAE's DiT^DH (DDT decoder block): JiT block components, but adaLN from a per-token condition
    s [N, T, D] (the encoder's features) instead of a global vector."""
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, qk_norm=True)
        self.norm2 = RMSNorm(hidden_size, eps=1e-6)
        self.mlp = SwiGLUFFN(hidden_size, int(hidden_size * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 6 * hidden_size, bias=True))

    @maybe_compile
    def forward(self, x, s, feat_rope=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(s).chunk(6, dim=-1)
        x = x + gate_msa * self.attn(self.norm1(x) * (1 + scale_msa) + shift_msa, rope=feat_rope)
        x = x + gate_mlp * self.mlp(self.norm2(x) * (1 + scale_mlp) + shift_mlp)
        return x


class DDTHeadFinal(nn.Module):
    """Final layer of the wide head: per-token adaLN from s, linear to one p x p x C patch (+ extra_out channels, e.g.
    the Detour code) per token."""
    def __init__(self, hidden_size, patch_size, out_channels, extra_out=0):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels + extra_out, bias=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True))

    def forward(self, x, s):
        shift, scale = self.adaLN_modulation(s).chunk(2, dim=-1)
        return self.linear(self.norm_final(x) * (1 + scale) + shift)


class JiT(nn.Module):
    """
    Just image Transformer.
    """
    def __init__(
        self,
        input_size=256,
        patch_size=16,
        in_channels=3,
        hidden_size=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4.0,
        attn_drop=0.0,
        proj_drop=0.0,
        num_classes=1000,
        bottleneck_dim=128,
        in_context_len=32,
        in_context_start=8,
        code_dim=0,
        code_in_dim=0,
        ddt_head_dim=0,
        ddt_head_depth=2,
        ddt_head_heads=16,
        code_head='shared',
        ig_depth=0,
        ig_detach=False,
        img_in=False,
        rep_dim=0,
        rep_proj_dim=2048
    ):
        super().__init__()
        self.code_dim = code_dim  # >0: also predict a per-token code (Semantic Detour Flow / joint stream)
        # where the code is read out (with the wide head): 'shared' = one final layer for pixels + code; 'split' = the wide head's
        # features through a separate final layer (own norm, adaLN and linear); 'trunk' = a final layer on the backbone output
        self.code_head = code_head if (code_dim > 0 and ddt_head_dim > 0) else 'shared'
        self.code_in_dim = code_in_dim  # >0: a noisy per-token code is an extra input (joint pixel + code generation)
        self.ddt_head_dim = ddt_head_dim  # >0: RAE DiT^DH-style wide head (see the head block below)
        self.in_channels = in_channels
        self.out_channels = in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.in_context_len = in_context_len
        self.in_context_start = in_context_start
        self.num_classes = num_classes

        # time and class embed
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size)

        # linear embed
        self.x_embedder = BottleneckPatchEmbed(input_size, patch_size, in_channels, bottleneck_dim, hidden_size, bias=True)

        # joint generation: linear embedding of the noisy per-token code, added to the pixel-patch tokens
        if code_in_dim > 0:
            self.code_embedder = nn.Linear(code_in_dim, hidden_size, bias=True)
        # image feedback (Detour): the model's own previous image estimate, cut into the same p x p patches as the input and
        # added to the patch tokens by one linear layer (zero-initialised by the Denoiser, so it starts as the plain model)
        self.img_in = img_in
        if img_in:
            self.img_embedder = nn.Linear(patch_size * patch_size * in_channels, hidden_size, bias=True)

        # Dino Forcing (arXiv 2610.11751): rep_dim > 0 adds (a) a REPA MLP head on the last backbone block that predicts the
        # per-token DINO features and (b) feedback of a feature estimate: concatenated to the patch tokens along channels
        # (D + rep_dim) and projected back to D by one linear layer, before the position embedding
        self.rep_dim = rep_dim
        if rep_dim > 0:
            self.rep_fuse = nn.Linear(hidden_size + rep_dim, hidden_size, bias=True)
            self.rep_head = nn.Sequential(
                nn.Linear(hidden_size, rep_proj_dim), nn.SiLU(),
                nn.Linear(rep_proj_dim, rep_proj_dim), nn.SiLU(),
                nn.Linear(rep_proj_dim, rep_dim))

        # use fixed sin-cos embedding
        num_patches = self.x_embedder.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        # in-context cls token
        if self.in_context_len > 0:
            self.in_context_posemb = nn.Parameter(torch.zeros(1, self.in_context_len, hidden_size), requires_grad=True)
            torch.nn.init.normal_(self.in_context_posemb, std=.02)

        # rope
        half_head_dim = hidden_size // num_heads // 2
        hw_seq_len = input_size // patch_size
        self.feat_rope = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            num_cls_token=0
        )
        self.feat_rope_incontext = VisionRotaryEmbeddingFast(
            dim=half_head_dim,
            pt_seq_len=hw_seq_len,
            num_cls_token=self.in_context_len
        )

        # transformer
        self.blocks = nn.ModuleList([
            JiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio,
                     attn_drop=attn_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0,
                     proj_drop=proj_drop if (depth // 4 * 3 > i >= depth // 4) else 0.0)
            for i in range(depth)
        ])

        # RAE DiT^DH-style wide head: the encoder's per-token features s = proj(silu(c + h)) condition (per-token adaLN)
        # ddt_head_depth blocks of width ddt_head_dim that re-read the noisy input through their own full-width large
        # patchify (p x p x C -> ddt_head_dim, no bottleneck); the head's final layer replaces JiT's. Same input/output
        # format as JiT (p x p patches of a C x H x W tensor), so it applies to pixels and to the shuffled latent alike.
        if ddt_head_dim > 0:
            self.ddt_s_proj = nn.Linear(hidden_size, ddt_head_dim, bias=True)
            self.ddt_x_embedder = nn.Conv2d(in_channels, ddt_head_dim, kernel_size=patch_size, stride=patch_size, bias=True)
            self.ddt_rope = VisionRotaryEmbeddingFast(dim=ddt_head_dim // ddt_head_heads // 2, pt_seq_len=hw_seq_len,
                                                      num_cls_token=0)
            self.ddt_blocks = nn.ModuleList([DDTHeadBlock(ddt_head_dim, ddt_head_heads, mlp_ratio)
                                             for _ in range(ddt_head_depth)])
            self.ddt_final = DDTHeadFinal(ddt_head_dim, patch_size, self.out_channels,
                                          extra_out=code_dim if self.code_head == 'shared' else 0)
            if self.code_head == 'split':
                self.code_final = DDTHeadFinal(ddt_head_dim, 1, 0, extra_out=code_dim)
            elif self.code_head == 'trunk':
                self.code_final = FinalLayer(hidden_size, 1, code_dim)

        # linear predict
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels) if ddt_head_dim == 0 else None
        if code_dim > 0 and ddt_head_dim == 0:  # extra output channels per token, appended to the pixel-patch outputs
            self.final_layer.linear = nn.Linear(hidden_size, patch_size * patch_size * self.out_channels + code_dim, bias=True)

        self.initialize_weights()

        # Internal guidance (RAEv2): a weak 'base' read-out of the trunk after block ig_depth (pixels + code), trained with the same
        # loss; sampling uses base + s (full - base). Zero-initialised (adaLN and linear), so a resumed model starts unchanged.
        self.ig_depth = ig_depth
        self.ig_detach = ig_detach
        self._ig_out = None
        if ig_depth > 0:
            self.ig_final = FinalLayer(hidden_size, patch_size, self.out_channels)
            self.ig_final.linear = nn.Linear(hidden_size, patch_size * patch_size * self.out_channels + code_dim, bias=True)
            for m_ in (self.ig_final.adaLN_modulation[-1], self.ig_final.linear):
                nn.init.constant_(m_.weight, 0); nn.init.constant_(m_.bias, 0)

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w1 = self.x_embedder.proj1.weight.data
        nn.init.xavier_uniform_(w1.view([w1.shape[0], -1]))
        w2 = self.x_embedder.proj2.weight.data
        nn.init.xavier_uniform_(w2.view([w2.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj2.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        if self.ddt_head_dim > 0:
            w = self.ddt_x_embedder.weight.data
            nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
            nn.init.constant_(self.ddt_x_embedder.bias, 0)
            for block in self.ddt_blocks:
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        final = self.ddt_final if self.ddt_head_dim > 0 else self.final_layer
        nn.init.constant_(final.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(final.adaLN_modulation[-1].bias, 0)

        nn.init.constant_(final.linear.weight, 0)
        nn.init.constant_(final.linear.bias, 0)
        if self.code_head != 'shared':   # the separate code read-out starts at zero like the main final layer
            for prm in (self.code_final.adaLN_modulation[-1].weight, self.code_final.adaLN_modulation[-1].bias,
                        self.code_final.linear.weight, self.code_final.linear.bias):
                nn.init.constant_(prm, 0)

    def unpatchify(self, x, p):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def patchify(self, imgs, p):
        """imgs (N, C, H, W) -> (N, T, p*p*C), the exact inverse of unpatchify (same token order and patch layout)."""
        n, c, hh, ww = imgs.shape
        h, w = hh // p, ww // p
        x = imgs.reshape(n, c, h, p, w, p)
        x = torch.einsum('nchpwq->nhwpqc', x)
        return x.reshape(n, h * w, p * p * c)

    def forward(self, x, t, y, code_in=None, img_in=None, rep_in=None):
        """
        x: (N, C, H, W)
        t: (N,)
        y: (N,)
        code_in: (N, code_in_dim, h, w) noisy per-token code (joint generation only)
        """
        # class and time embeddings
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y)
        c = t_emb + y_emb

        # forward JiT
        x_in = x
        x = self.x_embedder(x)
        if self.rep_dim > 0:   # Dino Forcing feedback: [patch tokens | feature estimate] -> linear -> D (zeros = no estimate)
            if rep_in is None:
                rep_in = torch.zeros(x.shape[0], x.shape[1], self.rep_dim, device=x.device, dtype=x.dtype)
            x = self.rep_fuse(torch.cat([x, rep_in.to(x.dtype)], dim=-1))
        x += self.pos_embed
        if self.code_in_dim > 0:
            x = x + self.code_embedder(code_in.flatten(2).transpose(1, 2))
        if self.img_in and img_in is not None:
            x = x + self.img_embedder(self.patchify(img_in, self.patch_size))

        for i, block in enumerate(self.blocks):
            # in-context
            if self.in_context_len > 0 and i == self.in_context_start:
                in_context_tokens = y_emb.unsqueeze(1).repeat(1, self.in_context_len, 1)
                in_context_tokens += self.in_context_posemb
                x = torch.cat([in_context_tokens, x], dim=1)
            x = block(x, c, self.feat_rope if i < self.in_context_start else self.feat_rope_incontext)
            ft = getattr(self, 'feat_tap', -1)   # optional feature tap: patch tokens after block i, for an external discriminator
            if (ft == i) if isinstance(ft, int) else (i in ft):
                tok = x[:, self.in_context_len:] if (self.in_context_len > 0 and i >= self.in_context_start) else x
                if isinstance(ft, int):
                    self._feat = tok
                else:   # several taps: a list in tap order
                    self._feat = (self._feat if i != ft[0] else []) + [tok]
            if self.ig_depth > 0 and (i + 1) == self.ig_depth:
                xb_tok = x[:, self.in_context_len:] if (self.in_context_len > 0 and i >= self.in_context_start) else x
                if self.ig_detach:   # base head as a read-out of frozen trunk features: its loss does not move the trunk
                    xb_tok = xb_tok.detach()

        x = x[:, self.in_context_len:]
        if self.ig_depth > 0:   # base (weak) prediction, stored for the denoiser: (pixels [N,3,H,W], code [N,code_dim,h,w])
            # in detach mode the conditioning is detached too: c = t_emb + y_emb is shared with the main model, and the base head's large
            # early loss through c wrecked the class / time embeddings (k4-igdet ep82: y_embedder moved 105% of its norm, IG off 54)
            yb = self.ig_final(xb_tok, c.detach() if self.ig_detach else c)
            n_pix = self.patch_size * self.patch_size * self.out_channels
            gb = int(yb.shape[1] ** 0.5)
            self._ig_out = (self.unpatchify(yb[..., :n_pix], self.patch_size),
                            yb[..., n_pix:].transpose(1, 2).reshape(yb.shape[0], self.code_dim, gb, gb) if self.code_dim > 0 else None)

        x_trunk = x
        rep_pred = self.rep_head(x_trunk) if self.rep_dim > 0 else None    # [N, T, rep_dim], Dino Forcing prediction
        if self.ddt_head_dim > 0:
            s = self.ddt_s_proj(F.silu(c.unsqueeze(1) + x))                      # [N, T, D] per-token condition
            h = self.ddt_x_embedder(x_in).flatten(2).transpose(1, 2)               # large patchify, full width
            for block in self.ddt_blocks:
                h = block(h, s, self.ddt_rope)
            x = self.ddt_final(h, s)
        else:
            x = self.final_layer(x, c)
        if self.code_head != 'shared':   # pixels from the wide head's final layer, the code from its own read-out
            ct = self.code_final(h, s) if self.code_head == 'split' else self.code_final(x_trunk, c)    # [N, T, code_dim]
            g = int(ct.shape[1] ** 0.5)
            return self.unpatchify(x, self.patch_size), ct.transpose(1, 2).reshape(x.shape[0], self.code_dim, g, g)
        if self.code_dim > 0:
            n_pix = self.patch_size * self.patch_size * self.out_channels
            h = int(x.shape[1] ** 0.5)
            code = x[..., n_pix:].transpose(1, 2).reshape(x.shape[0], self.code_dim, h, h)
            return self.unpatchify(x[..., :n_pix], self.patch_size), code
        output = self.unpatchify(x, self.patch_size)
        if self.rep_dim > 0:
            return output, rep_pred

        return output


def JiT_B_16(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=kwargs.pop('bottleneck_dim', 128), in_context_len=32, in_context_start=4, patch_size=16, **kwargs)

def JiT_B_32(**kwargs):
    return JiT(depth=12, hidden_size=768, num_heads=12,
               bottleneck_dim=kwargs.pop('bottleneck_dim', 128), in_context_len=32, in_context_start=4, patch_size=32, **kwargs)

def JiT_L_16(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=kwargs.pop('bottleneck_dim', 128), in_context_len=32, in_context_start=8, patch_size=16, **kwargs)

def JiT_L_32(**kwargs):
    return JiT(depth=24, hidden_size=1024, num_heads=16,
               bottleneck_dim=kwargs.pop('bottleneck_dim', 128), in_context_len=32, in_context_start=8, patch_size=32, **kwargs)

def JiT_XL_16(**kwargs):   # DiT/SiT-XL size: 28 blocks, width 1152, 16 heads; in-context tokens from block 9 (1/3 depth, as B/L)
    return JiT(depth=28, hidden_size=1152, num_heads=16,
               bottleneck_dim=kwargs.pop('bottleneck_dim', 128), in_context_len=32, in_context_start=9, patch_size=16, **kwargs)

def JiT_XL_32(**kwargs):   # XL at patch 32 (ImageNet 512: 16 x 16 tokens, same grid as XL/16 at 256)
    return JiT(depth=28, hidden_size=1152, num_heads=16,
               bottleneck_dim=kwargs.pop('bottleneck_dim', 128), in_context_len=32, in_context_start=9, patch_size=32, **kwargs)

def JiT_H_16(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=kwargs.pop('bottleneck_dim', 256), in_context_len=32, in_context_start=10, patch_size=16, **kwargs)

def JiT_H_32(**kwargs):
    return JiT(depth=32, hidden_size=1280, num_heads=16,
               bottleneck_dim=kwargs.pop('bottleneck_dim', 256), in_context_len=32, in_context_start=10, patch_size=32, **kwargs)


JiT_models = {
    'JiT-B/16': JiT_B_16,
    'JiT-B/32': JiT_B_32,
    'JiT-L/16': JiT_L_16,
    'JiT-L/32': JiT_L_32,
    'JiT-XL/16': JiT_XL_16,
    'JiT-XL/32': JiT_XL_32,
    'JiT-H/16': JiT_H_16,
    'JiT-H/32': JiT_H_32,
}
