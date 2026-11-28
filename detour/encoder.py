"""The frozen encoder that produces the Detour code: DINOv2 / DINOv3 variants, each with the layers it sums
and the optional per-channel statistics (--raev2_dir). RAEEncoder.encode(x) returns the per-token code of x.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# RAEv2 stage-1 ImageNet encoders: name -> (family, hub model, weight file or None (hub default), layers summed
# (None = last layer only, RAEv2 `dinov3-vit-*` / `dinov2-vit-*`), stats file)
RAE_ENCODERS = {
    'dinov3l-k7': ('dinov3', 'dinov3_vitl16', 'dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth', (11, 13, 15, 17, 19, 21, 23)),
    'dinov3b-k1': ('dinov3', 'dinov3_vitb16', 'dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth', None),
    'dinov3s-k1': ('dinov3', 'dinov3_vits16', 'dinov3_vits16_pretrain_lvd1689m-08c60483.pth', None),
    'dinov2b-k1': ('dinov2', 'dinov2_vitb14_reg', None, None),
    'dinov2s-k1': ('dinov2', 'dinov2_vits14_reg', None, None),
    # '-cat' encoders concatenate the normed tokens of several blocks (no averaging) and have no RAEv2 stats file
    # (identity normalisation; the Detour code basis does the centring / PCA)
    'dinov2b-cat4': ('dinov2', 'dinov2_vitb14_reg', None, (5, 7, 9, 11)),
    # RAEv2-style average of the normed tokens of blocks 6, 8, 10, 12 plus the last block's token mean (768-d, no stats file)
    'dinov2b-k4': ('dinov2', 'dinov2_vitb14_reg', None, (5, 7, 9, 11)),
    # DINOv2-L k4: the same relative depths in 24 blocks (12, 16, 20, 24) plus the last block's token mean, 1024-d.
    # 1024 = 4 x 16 x 16, so the pixel-shuffle embedding runs on a 4-channel state (Denoiser.state_ch).
    'dinov2l-k4': ('dinov2', 'dinov2_vitl14_reg', None, (11, 15, 19, 23)),
    # timm ViT-B/16 encoders, 768-d like DINOv2-B (so 3 state channels and the unmodified pixel-shuffle path) but a
    # patch-16 grid: 256 px gives 16 x 16 tokens natively, with no resize to 224. Same k4 depths as DINOv2-B.
    'maeb-k4': ('timm', 'vit_base_patch16_224.mae', None, (5, 7, 9, 11)),
    'clipb-k4': ('timm', 'vit_base_patch16_clip_224.openai', None, (5, 7, 9, 11)),
    # LeJEPA ViT-B/16. Its SIGReg objective drives the embedding towards an isotropic Gaussian, i.e. towards the
    # channel balance the Detour code basis otherwise has to impose by hand. 768-d, patch 16, no register tokens,
    # and a DINOv2-derived ViT whose get_intermediate_layers signature matches, so it takes the DINOv2 call path.
    # Third-party reproduction (OK-AI, Apache-2.0, ImageNet-1k only, linear probe 72.0 at 300 epochs), not an
}
DINOV3_HUB = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov3_94a96ac83c2446f15f9bdcfae23cad3c6a9d4988')
DINOV2_HUB = os.path.expanduser('~/.cache/torch/hub/facebookresearch_dinov2_main')


class RAEEncoder(nn.Module):
    def __init__(self, raev2_dir, name='dinov3l-k7', eps=1e-5, compile=False, res=224):
        super().__init__()
        # DINOv2 input size (patch 14): 224 -> 16 x 16 tokens, 448 -> 32 x 32; 0 = one token per 16 px of the image,
        # any shape (H, W) -> (H / 16 * 14, W / 16 * 14) (position embedding kept at 32 x 32 and interpolated by DINOv2
        # for other grids); -1 = one token per 32 px, (H / 32 * 14, W / 32 * 14): the ImageNet-512 recipe (512 -> 224,
        # 16 x 16 code, upsampled x2 by Denoiser.embed) for any aspect bucket (position embedding at 16 x 16)
        self.res = res
        family, hub_name, weights, layers = RAE_ENCODERS[name]
        self.family = family
        self.compiled = None
        self.patch = 14                       # DINOv2 / DINOv3 are driven on a patch-14 grid (see forward)
        img_mean, img_std = IMAGENET_MEAN, IMAGENET_STD
        if family == 'timm':
            # patch 16 at 256 px -> 16 x 16 tokens, so no resize; timm resamples the position embedding for img_size.
            # CLIP was trained with its own input statistics, so take mean/std from the model's pretrained_cfg.
            import timm
            self.model = timm.create_model(hub_name, pretrained=True, num_classes=0, img_size=256)
            self.patch = self.model.patch_embed.patch_size[0]
            cfg = self.model.pretrained_cfg
            img_mean, img_std = tuple(cfg['mean']), tuple(cfg['std'])
        elif family == 'dinov3':
            self.model = torch.hub.load(DINOV3_HUB, hub_name, source='local', trust_repo=True, skip_validation=True,
                                        weights=os.path.join(raev2_dir, 'pretrained_models/encoders/dinov3', weights))
        else:  # DINOv2 with registers at 224px (patch 14 -> 16x16 tokens), pos-embed resampled as in RAEv2
            import timm
            self.model = torch.hub.load(DINOV2_HUB, hub_name, source='local', trust_repo=True, skip_validation=True)
            self.model.head = nn.Identity()
            self.model.pos_embed.data = timm.layers.pos_embed.resample_abs_pos_embed(self.model.pos_embed.data, [{0: 448, -1: 224}.get(res, res) // 14] * 2)
        # RAEv2 strips the final-norm affine params (default for both DINOv2 and DINOv3 encoders)
        self.model.norm = nn.LayerNorm(self.model.embed_dim, elementwise_affine=False)
        self.model.eval().requires_grad_(False)
        self.layers = list(layers) if layers is not None else None
        self.concat = '-cat' in name
        stats_path = os.path.join(raev2_dir, 'pretrained_models/stage1/imagenet/{}/stats.pt'.format(name))
        if self.concat or not os.path.exists(stats_path):   # no RAEv2 stats: identity (the Detour code basis centres/scales)
            d = self.model.embed_dim * (len(self.layers) if self.concat else 1)
            self.register_buffer('lat_mean', torch.zeros(1, d, 1, 1))
            self.register_buffer('lat_std', torch.ones(1, d, 1, 1))
        else:
            stats_rel = 'pretrained_models/stage1/imagenet/{}/stats.pt'.format(name)
            stats = torch.load(os.path.join(raev2_dir, stats_rel), map_location='cpu', weights_only=False)
            self.register_buffer('lat_mean', stats['mean'][None].float())       # [1, C, 16, 16]
            self.register_buffer('lat_std', torch.sqrt(stats['var'][None].float() + eps))
        self.register_buffer('img_mean', torch.tensor(img_mean).view(1, 3, 1, 1))
        self.register_buffer('img_std', torch.tensor(img_std).view(1, 3, 1, 1))
        if compile:
            self.compiled = torch.compile(self.forward)  # used for plain forward/VJP; the JVP stays eager

    def encode(self, x):
        return self.compiled(x) if self.compiled is not None else self(x)

    def train(self, mode=True):
        return super().train(False)  # always frozen / eval

    def forward(self, x):
        """x: images in JiT range [-1, 1], [B, 3, 256, 256] -> normalized RAE latent [B, C, 16, 16]."""
        x = ((x + 1) / 2 - self.img_mean) / self.img_std
        if self.family == 'dinov2':
            # antialias only for large inputs (512 -> 224), so the 256 runs stay bit-identical
            r = 32 if self.res == -1 else 16                 # 0 / -1: one token per 16 / 32 px of the image
            size = self.res if self.res > 0 else (x.shape[-2] // r * 14, x.shape[-1] // r * 14)
            x = F.interpolate(x, size, mode='bicubic', antialias=x.shape[-1] > 256)
        if self.layers is None:
            z = self.model.forward_features(x)['x_norm_patchtokens']                 # last layer, normed
        else:
            if self.family == 'timm':
                outs = self.model.get_intermediate_layers(x, n=self.layers, reshape=False,
                                                          return_prefix_tokens=False, norm=True)
            else:
                outs = self.model.get_intermediate_layers(x, n=self.layers, reshape=False,
                                                          return_class_token=False, norm=True)
            if self.concat:
                z = torch.cat(outs, dim=-1)                                             # [B, N, C * k]
            else:
                z = torch.stack(outs, 0).mean(0) + outs[-1].mean(dim=1, keepdim=True)   # [B, N, C]
        b, n, c = z.shape
        h, w = x.shape[-2] // self.patch, x.shape[-1] // self.patch
        z = z.transpose(1, 2).reshape(b, c, h, w)
        return (z.float() - self.lat_mean) / self.lat_std
