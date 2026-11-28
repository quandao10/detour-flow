"""Frozen Qwen3 text encoder for T2I, as in the reference text encoder (last hidden state, at most 256 tokens, padded
tokens masked), returning one packed tensor that takes the place of the class labels in Denoiser / JiT:

    cond = [B, L, D + 1]:  cond[..., :D] = Qwen hidden states, cond[..., D] = 1 for a real token, 0 for padding.

An all-zero row is the null (unconditional) condition: no valid text token. CFG dropout zeroes rows, and the
Denoiser's torch.full_like(labels, num_classes) with num_classes = 0 gives exactly that row at sampling.

Padding is trimmed to the longest caption of the batch, rounded up to a multiple of 32 (at most 8 different lengths,
so torch.compile recompiles a bounded number of times). The padding side is right and Qwen is causal, so a real
token's hidden state does not depend on how much padding follows it: the trim is exact.
"""
import torch
import torch.nn as nn


class TextEncoder(nn.Module):
    def __init__(self, model_name='Qwen/Qwen3-0.6B', max_length=256, pad_multiple=32, device='cuda', layers=None):
        """layers: None = the last hidden state (the reference setting); a list of 0-based decoder layers = their outputs concatenated
        (Linum JiT-DDT: Qwen3.5-4B layers 7, 15, 27 -> 3 x 2560 = 7680). Weights: fp32 for small models, bf16 from 1B."""
        super().__init__()
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = 'right'
        cfg = transformers.AutoConfig.from_pretrained(model_name)
        tcfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
        big = tcfg.num_hidden_layers * tcfg.hidden_size ** 2 * 12 > 1e9
        key = 'torch_dtype' if transformers.__version__.startswith('4.') else 'dtype'
        self.model = AutoModelForCausalLM.from_pretrained(model_name, **{key: torch.bfloat16 if big else torch.float32})
        self.model = self.model.to(device).eval()
        self.model.requires_grad_(False)
        self.layers = list(layers) if layers else None
        self.dim = tcfg.hidden_size * (len(self.layers) if self.layers else 1)
        self.max_length, self.pad_multiple = max_length, pad_multiple
        self.device = device
        if self.layers:
            self._drop_unused_layers()

    @torch.no_grad()
    def _drop_unused_layers(self):
        """Keep decoder layers 0 .. max(layers) + 1 only (e.g. 29 of Qwen3.5-4B's 32 for layers 7/15/27): a causal stack's
        layer i never sees later layers, and the extra layer keeps the requested outputs un-normalised (the model's final
        RMSNorm applies to the last kept layer's output, which is not read). Checked on test captions against the full
        model: the features must be bit-identical, else the full model is kept."""
        body = getattr(self.model, 'model', None)
        layers = getattr(body, 'layers', None)
        cfg = getattr(body, 'config', None)
        keep = max(self.layers) + 2
        if layers is None or cfg is None or keep >= len(layers) or not str(self.device).startswith('cuda'):
            return
        caps = ['a cat', 'A red bicycle leaning against a brick wall under a street lamp at night, with wet cobblestones '
                'reflecting the light.', 'two dogs and three birds on a wooden fence']
        ref = self.forward(caps)
        n_all = cfg.num_hidden_layers
        cfg.num_hidden_layers = keep
        new = self.forward(caps)
        if torch.equal(ref, new):
            body.layers = nn.ModuleList(list(layers)[:keep])
            torch.cuda.empty_cache()
            print('text encoder: running decoder layers 0-{} of {} (outputs of layers {} unchanged, checked)'.format(
                keep - 1, n_all, self.layers), flush=True)
        else:
            cfg.num_hidden_layers = n_all
            print('text encoder: truncated features differ from the full model (max diff {:.3g}); keeping all {} layers'.format(
                (ref - new).abs().max().item(), n_all), flush=True)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, captions, length=None):
        lens = [len(ids) for ids in self.tokenizer(list(captions), truncation=True, max_length=self.max_length)['input_ids']]
        if length is None:
            m = self.pad_multiple
            length = min(self.max_length, max(m, -(-max(lens) // m) * m))
        tok = self.tokenizer(list(captions), padding='max_length', truncation=True, max_length=length, return_tensors='pt')
        ids, mask = tok['input_ids'].to(self.device), tok['attention_mask'].to(self.device)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out = self.model(input_ids=ids, attention_mask=mask, use_cache=False, output_hidden_states=True, logits_to_keep=1)
        hs = out.hidden_states                                          # [0] = embeddings, [i + 1] = output of layer i
        h = torch.cat([hs[i + 1] for i in self.layers], -1) if self.layers else hs[-1]
        h = h.float() * mask[..., None]
        return torch.cat([h, mask[..., None].float()], dim=-1)          # [B, L, D + 1]
