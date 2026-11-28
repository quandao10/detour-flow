"""Flux2M-256 WebDataset loader for T2I (shards/*.tar with jpg + txt + json, 256x256, as in the T2I baseline).

Same surface as util/imagenet_wds.ImageNetWDSLoader (set_epoch, __len__, __iter__, sampler=None), but yields
(images uint8 [B, 3, H, W], captions list[str]). No horizontal flip: prompts name left and right.

An epoch is virtual: `epoch_steps` micro-batches per rank (default: as many as one ImageNet epoch at the same global
batch, so epoch counts compare with the ImageNet runs). Every rank reads its own subset of shards (split by node, then
by worker), repeated, with shard and sample order reshuffled every epoch (seed + epoch).
"""
import glob
import io
import json
import math
import os
import random

import numpy as np
import torch
import webdataset as wds
from PIL import Image

from util.crop import center_crop_arr

IMAGENET_TRAIN = 1281167


def _collate(samples):
    imgs, caps = zip(*samples)
    return torch.stack(imgs), list(caps)


class FluxWDSLoader:
    def __init__(self, data_dir, img_size=256, batch_size=128, num_workers=8, world_size=1, epoch_steps=0,
                 shuffle_buffer=2000, seed=42):
        self.urls = sorted(glob.glob(os.path.join(data_dir, 'shards', '*.tar')))
        assert len(self.urls) >= world_size * num_workers, f'{len(self.urls)} shards for {world_size} ranks x {num_workers} workers'
        self.img_size = img_size
        self.batch_size, self.num_workers = batch_size, num_workers
        self.shuffle_buffer, self.seed = shuffle_buffer, seed
        self.steps = epoch_steps or IMAGENET_TRAIN // (batch_size * world_size)
        self.sampler = None
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.steps

    def _decode(self, sample):
        img = sample['jpg']
        if img.size != (self.img_size, self.img_size):
            img = center_crop_arr(img, self.img_size)
        x = torch.from_numpy(np.array(img.convert('RGB'), dtype=np.uint8)).permute(2, 0, 1)
        cap = sample['txt']
        cap = cap.decode('utf-8') if isinstance(cap, bytes) else cap
        return x, ' '.join(cap.split())

    def __iter__(self):
        dataset = (
            wds.WebDataset(self.urls, repeat=True, shardshuffle=len(self.urls), seed=self.seed + self.epoch,
                           nodesplitter=wds.split_by_node, empty_check=False)
            .shuffle(self.shuffle_buffer, initial=self.shuffle_buffer)
            .decode('pil')
            .map(self._decode)
            .batched(self.batch_size, collation_fn=_collate, partial=False)
        )
        loader = wds.WebLoader(dataset, batch_size=None, num_workers=self.num_workers, pin_memory=True)
        return iter(loader.with_epoch(len(self)))


# The training sources. Paths are relative to --data_root, and the 'mix' ones are the published corpus
# (jpg + json with caption_dense and caption_short, downloaded by scripts/t2i/download_data.sh); the '_raw'
# ones read an unprocessed download and clean the captions on the fly (t2i/captions.py). Per-source rules:
# short_no_quotes, dense_only, short_only, max_aspect, holdout.
MIX_SOURCES = {
    'flux2m': dict(glob='t2i-mix/flux2m/*.tar', kind='mix'),          # FLUX.2-dev synthetic, prompts, 256 px
    # the same without its last 3 shards, which are held out for scoring
    'flux2m_train': dict(glob='t2i-mix/flux2m/*.tar', kind='mix', shards=(None, -3)),
    'journeydb': dict(glob='t2i-mix/journeydb/*.tar', kind='mix'),    # Midjourney, BLIP3o captions, 256 px
    'sa1b': dict(glob='t2i-mix/sa1b/*.tar', kind='mix'),              # real, no people (faces blurred), 256 px
    'megalith': dict(glob='t2i-mix/megalith/*.tar', kind='mix', short_no_quotes=True),  # real Flickr, 512 px short side
    'finet2i': dict(glob='t2i-mix/finet2i/*.tar', kind='mix', holdout=True),  # real HQ photos, 1024 px short side
    'flux2m_512': dict(glob='t2i-mix/flux2m_512/*.tar', kind='mix'),  # the flux2m images at 512 px (same prompts)
    'finet2i_syn_enhanced': dict(glob='t2i-mix/finet2i_syn_enhanced/*.tar', kind='mix', dense_only=True, holdout=True),  # <=1024 px square
    'finet2i_syn_original': dict(glob='t2i-mix/finet2i_syn_original/*.tar', kind='mix', holdout=True),  # synthetic, short prompts only
    # 512-px sources. Real non-square sources get
    # max_aspect: a square center crop of a wider image can cut out what the dense caption describes (or quoted text)
    'commoncatalog': dict(glob='t2i-mix/commoncatalog/*.tar', kind='mix', max_aspect=1.6),  # real CC-BY photos, Gemma-4 captions, 1024 px
    'mjv6': dict(glob='t2i-mix/mjv6/*.tar', kind='mix'),              # Midjourney v6, Qwen3 recaptions, square
    'fluxreason': dict(glob='t2i-mix/fluxreason/*.tar', kind='mix'),
    # the same FLUX-Reason shards, composition captions only (counts, arrangement, positions; median ~30 words), images
    # with the dataset's composition score >= 8 (35% of them): stage B, for GenEval position / colour binding / counting
    'fluxreason_comp': dict(glob='t2i-mix/fluxreason/*.tar', kind='mix', short_only=True, min_flag=('score_composition', 8)),  # FLUX.1-dev Aesthetics, detail / composition captions
    'textground_hq': dict(glob='t2i-mix/textground_hq/*.tar', kind='mix', max_aspect=1.6),  # rendered text, quoted spans
    'textground_web': dict(glob='t2i-mix/textground_web/*.tar', kind='mix', max_aspect=1.6),  # web images with text
    # the 1024-px subsets (caption-selected, filtered, >= 0.9 MP,
    # copied to t2i-mix/stagec/<subset>). Also used late in the 512 stage, as half of its mix. inner_holdout:
    # the subset holds Fine-T2I images; with --holdout exclude, samples from Fine-T2I's reserved shards are skipped
    # (json stagec.src / stagec.shard), so stage C still gets unseen Fine-T2I images.
    'c_geneval_finet2i': dict(glob='t2i-mix/stagec/geneval_finet2i/*.tar', kind='mix', short_only=True, inner_holdout=True),
    'c_geneval_fluxcomp': dict(glob='t2i-mix/stagec/geneval_fluxcomp/*.tar', kind='mix', short_only=True),
    'c_dpg_finet2i': dict(glob='t2i-mix/stagec/dpg_finet2i/*.tar', kind='mix', dense_only=True, inner_holdout=True),
    'c_dpg_flux': dict(glob='t2i-mix/stagec/dpg_flux/*.tar', kind='mix', dense_only=True),
    'c_text_textground': dict(glob='t2i-mix/stagec/text_textground/*.tar', kind='mix', max_aspect=1.6),
    'c_text_finet2i': dict(glob='t2i-mix/stagec/text_finet2i/*.tar', kind='mix', inner_holdout=True),
    'c_style_anime': dict(glob='t2i-mix/stagec/style_anime/*.tar', kind='mix', inner_holdout=True),
    'c_style_cartoon': dict(glob='t2i-mix/stagec/style_cartoon/*.tar', kind='mix', inner_holdout=True),
    'c_style_named': dict(glob='t2i-mix/stagec/style_named/*.tar', kind='mix', dense_only=True, inner_holdout=True),
    'c_style_mjv6': dict(glob='t2i-mix/stagec/style_mjv6/*.tar', kind='mix'),
    'c_real_finet2i': dict(glob='t2i-mix/stagec/real_finet2i/*.tar', kind='mix', inner_holdout=True),
    'c_real_commoncatalog': dict(glob='t2i-mix/stagec/real_commoncatalog/*.tar', kind='mix', max_aspect=1.6),
    'c_real_landmark': dict(glob='t2i-mix/stagec/real_landmark/*.tar', kind='mix', inner_holdout=True),
    # people subsets (YuNet face detection over the candidate lists). The samples
    # carry the detected boxes, so a face-weighted loss can be switched on later without re-detecting.
    'c_faces': dict(glob='t2i-mix/stagec/faces/*.tar', kind='mix', max_aspect=1.6, inner_holdout=True),
    'c_groups': dict(glob='t2i-mix/stagec/groups/*.tar', kind='mix', max_aspect=1.6, inner_holdout=True),
    # raw downloads (same cleaning on the fly)
    'flux2_raw': dict(glob='flux2-dev-synthetic-2M-256/shards/*.tar', kind='txt'),
    'jdb_raw': dict(glob='raev2/blip3o-256/long-caption/webdataset_JDB_*.tar', kind='blip3o'),
    'sa1b_raw': dict(glob='raev2/blip3o-256/long-caption/sa_*.tar', kind='blip3o', no_people=True),
    'megalith_raw': dict(glob='megalith-512/shards/*.tar', kind='megalith'),
}


# Aspect buckets (stage B): (height, width) in 32 px units at 512 px, area within -6% / +4% of 512^2, the
# portrait shapes too. An image is resized whole to the bucket of the closest aspect ratio (log scale) and only the
# rest is cut (< 4% of a side), instead of a square center crop, which cut what the caption describes in ~17% of the
# non-square photos. Multiples of 32 px: whole encoder patches, and DINOv2 then gives one code per 16 px token.
_BUCKETS_512 = [(16, 16), (15, 17), (14, 18), (14, 19), (13, 19), (13, 20), (12, 20), (12, 21), (11, 22)]


def aspect_buckets(size):
    """[(h, w)] in pixels for a training size (512 -> 512 x 512, 480 x 544, ..., 352 x 704 and the portrait ones)."""
    u = 32 * size // 512
    out = []
    for h, w in _BUCKETS_512:
        out += [(h * u, w * u)] + ([(w * u, h * u)] if h != w else [])
    return out


def parse_res_mix(spec):
    """'1024:0.7,512:0.3' -> [(1024, 0.7), (512, 0.3)], weights normalised. Stage C trains both resolution classes
    in one run; one micro-batch is one shape, so a batch is always a single resolution and a single aspect."""
    out = []
    for part in str(spec).split(','):
        size, _, w = part.partition(':')
        out.append((int(size), float(w) if w else 1.0))
    tot = sum(w for _, w in out)
    return [(s, w / tot) for s, w in out]


def res_of(hw, sizes):
    """The training size an image belongs to: the one whose square area is closest in log space. The 1024-class
    buckets are 0.96-1.09 MP and the 512-class 0.24-0.27 MP, so the classes never overlap."""
    a = max(int(hw[0]) * int(hw[1]), 1)
    return min(sizes, key=lambda s: abs(math.log(a / float(s * s))))


def cover(w, h, buckets):
    """Scale factor needed to cover the closest-aspect bucket; < 1 means resize_to_bucket would UPSCALE."""
    bh, bw = min(buckets, key=lambda b: abs(math.log((w / h) / (b[1] / b[0]))))
    return min(w / bw, h / bh)


def resize_to_bucket(img, buckets):
    """PIL image -> the closest-aspect bucket (h, w): resized to cover it (ADM-style: halve with BOX while possible,
    then BICUBIC), then the small excess cut from both ends."""
    w, h = img.size
    bh, bw = min(buckets, key=lambda b: abs(math.log((w / h) / (b[1] / b[0]))))
    while min(w / bw, h / bh) >= 2:
        img = img.resize((w // 2, h // 2), resample=Image.BOX)
        w, h = img.size
    sc = max(bw / w, bh / h)
    nw, nh = max(bw, round(w * sc)), max(bh, round(h * sc))
    img = img.resize((nw, nh), resample=Image.BICUBIC)
    x0, y0 = (nw - bw) // 2, (nh - bh) // 2
    return img.crop((x0, y0, x0 + bw, y0 + bh))


HOLDOUT_EVERY = 10     # sources with holdout=True: every 10th shard (sorted index % 10 == 9) is reserved for stage C


def holdout_split(urls, mode):
    """mode 'off': all shards; 'exclude': without the reserved 10% (stages A2 / B); 'only': the reserved 10% (stage C)."""
    if mode == 'off':
        return urls
    keep = (lambda i: i % HOLDOUT_EVERY != HOLDOUT_EVERY - 1) if mode == 'exclude' else (lambda i: i % HOLDOUT_EVERY == HOLDOUT_EVERY - 1)
    return [u for i, u in enumerate(urls) if keep(i)]


def holdout_shards(data_root):
    """{(source, shard basename)} of the reserved shards of every holdout=True source (as holdout_split 'only')."""
    out = set()
    for name, src in MIX_SOURCES.items():
        if src.get('holdout') and not name.startswith('c_'):
            urls = sorted(glob.glob(os.path.join(data_root, src['glob'])))
            out |= {(name, os.path.basename(u)) for u in holdout_split(urls, 'only')}
    return out


def parse_mix(spec):
    """'flux2m:0.4,journeydb:0.3,megalith:0.2,sa1b:0.1' -> [(name, weight)], weights normalised."""
    items = [(k.strip(), float(v)) for k, v in (p.split(':') for p in spec.split(',') if p.strip())]
    for k, _ in items:
        assert k in MIX_SOURCES, f'unknown source {k} (have {sorted(MIX_SOURCES)})'
    tot = sum(w for _, w in items)
    return [(k, w / tot) for k, w in items if w > 0]


class MixedWDSLoader:
    """Several WebDataset sources sampled with fixed probabilities (per sample, in every worker); yields the same
    (images uint8 [B, 3, H, W], captions list[str]) batches as FluxWDSLoader. Each source is split over ranks and
    workers on its own and repeats forever. Captions are chosen and cleaned per sample (t2i/captions.py): dense with
    probability p_dense, else a short one; samples left without a usable caption are skipped."""

    def __init__(self, data_root, mix, img_size=256, batch_size=128, num_workers=8, world_size=1, epoch_steps=0,
                 shuffle_buffer=1000, seed=42, p_dense=0.6, len_group=16, holdout='off', max_aspect=0.0, buckets=False,
                 res_mix='', replay_512=''):
        self.len_group = len_group           # batches per length-sorted pool (0 = off), see _LengthGrouped
        self.mix = parse_mix(mix) if isinstance(mix, str) else mix
        # longest / shortest side allowed: the source's max_aspect, or max_aspect for every source (0 = no limit)
        self.max_aspect = {n: max_aspect or MIX_SOURCES[n].get('max_aspect', 0.0) for n, _ in self.mix}
        self.urls = {}
        self.holdout = holdout
        self.reserved = holdout_shards(data_root) if holdout == 'exclude' and any(
            MIX_SOURCES[n].get('inner_holdout') for n, _ in self.mix) else set()
        for name, _ in self.mix:
            urls = sorted(glob.glob(os.path.join(data_root, MIX_SOURCES[name]['glob'])))
            if MIX_SOURCES[name].get('holdout'):
                urls = holdout_split(urls, holdout)
            if MIX_SOURCES[name].get('shards'):
                urls = urls[slice(*MIX_SOURCES[name]['shards'])]
            assert len(urls) >= world_size * num_workers, f'{name}: {len(urls)} shards for {world_size} x {num_workers}'
            self.urls[name] = urls
        self.img_size, self.p_dense = img_size, p_dense
        # Stage C: several resolution classes in one run (--res_mix '1024:0.7,512:0.3'). Each class gets its own
        # bucket set and a sample is assigned a class at decode time, so _LengthGrouped's per-shape batching leaves
        # every micro-batch at one resolution and one aspect; training then switches pos_scale / t_shift per batch.
        self.res_mix = parse_res_mix(res_mix) if res_mix else [(img_size, 1.0)]
        # A source may override the resolution draw (MIX_SOURCES[...]['res_mix']). Stage C uses it for the B-mix
        # replay sources, which are there to keep 512 from drifting and so are always 512-class, while the C
        # subsets draw 1024/512. That is what makes "70% of micro-batches 1024, and half the 512 ones are B
        # replay" expressible without the batcher knowing anything about sources.
        self.src_res = {n: parse_res_mix(MIX_SOURCES[n]['res_mix']) for n, _ in self.mix
                        if MIX_SOURCES[n].get('res_mix')}
        for n in (x.strip() for x in replay_512.split(',') if x.strip()):   # --replay_512: pin these to 512
            self.src_res[n] = [(512, 1.0)]
        self.buckets = aspect_buckets(img_size) if buckets else None   # else square center crops
        sizes = {s for s, _ in self.res_mix} | {s for m in getattr(self, 'src_res', {}).values() for s, _ in m}
        self.bucket_sets = {s: aspect_buckets(s) for s in sizes} if buckets else None
        assert not buckets or len_group, 'aspect buckets need --len_group > 0 (batches are formed per bucket there)'
        self.batch_size, self.num_workers = batch_size, num_workers
        self.shuffle_buffer, self.seed = shuffle_buffer, seed
        self.steps = epoch_steps or IMAGENET_TRAIN // (batch_size * world_size)
        self.sampler = None
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.steps

    def describe(self):
        return ', '.join(f'{n} {w:.0%} ({len(self.urls[n])} shards)' for n, w in self.mix)

    @staticmethod
    def _text(v):
        return v.decode('utf-8', 'replace') if isinstance(v, bytes) else (v or '')

    def _keep(self, name, sample):          # before decoding: SA-1B samples that mention people are skipped
        if self.reserved and MIX_SOURCES[name].get('inner_holdout'):   # stage C subsets: skip Fine-T2I reserved shards
            if isinstance(sample.get('json'), bytes):
                sample['json'] = json.loads(sample['json'])
            sc = (sample.get('json') or {}).get('stagec') or {}
            if (sc.get('src'), sc.get('shard')) in self.reserved:
                return False
        if MIX_SOURCES[name].get('no_people'):
            from t2i.captions import PERSON
            return not PERSON.search(self._text(sample.get('txt')))
        return True

    def _caption(self, name, sample):
        from t2i import captions as C
        kind = MIX_SOURCES[name]['kind']
        if kind == 'txt':
            return C.tidy(self._text(sample.get('txt')))
        if kind == 'blip3o':
            return C.blip3o_caption(self._text(sample.get('txt')), self.p_dense)
        j = sample.get('json') or {}
        if kind == 'mix':
            src = MIX_SOURCES[name]
            dense, shorts = j.get('caption_dense', ''), j.get('caption_short', [])
            if src.get('min_flag'):          # keep only samples whose upstream score reaches the bar (else skipped)
                k, v = src['min_flag']
                if ((j.get('flags') or {}).get(k) or 0) < v:
                    return ''
            if src.get('short_only'):        # short captions only (fluxreason_comp: the composition caption)
                shorts = [x for x in shorts if x]
                return C.tidy(random.choice(shorts)) if shorts else ''
            if src.get('dense_only'):        # Fine-T2I enhanced: the image was generated from the long prompt; the short
                return dense                 # seed prompt can disagree with it ("a couple in their 80s" -> young couple)
            if src.get('short_no_quotes'):   # Megalith: VLM short captions that quote text often invent it (8.9% quote)
                shorts = [x for x in shorts if not C._QUOTE.search(x)]
            return C.pick(dense, shorts, self.p_dense)
        if kind == 'megalith':
            return C.megalith_caption(j, self.p_dense)
        if kind == 'finet2i':
            p = j.get('prompt') or ''
            return '' if C.has_cjk(p) else C.tidy(p)
        raise ValueError(kind)

    def _decode(self, name, sample):
        if isinstance(sample.get('json'), bytes):
            sample['json'] = json.loads(sample['json'])
        cap = self._caption(name, sample)
        data = next((sample[k] for k in ('jpg', 'jpeg', 'png', 'webp') if k in sample), None)
        if not cap or data is None:
            return None
        img = Image.open(io.BytesIO(data))
        mx = self.max_aspect.get(name)
        if mx and max(img.size) > mx * min(img.size):     # header only: no pixels decoded for a skipped image
            return None
        if self.buckets:
            bk = self.bucket_sets[self._pick_res(name, sample, img.size)]
            img.draft('RGB', (min(b[1] for b in bk), min(b[0] for b in bk)))
            img = resize_to_bucket(img.convert('RGB'), bk)
            return torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1), cap
        img.draft('RGB', (self.img_size, self.img_size))   # JPEG: decode at the smallest 1/2^k scale >= the target
        if img.size != (self.img_size, self.img_size):
            img = center_crop_arr(img, self.img_size)
        return torch.from_numpy(np.array(img.convert('RGB'), dtype=np.uint8)).permute(2, 0, 1), cap

    def _pick_res(self, name, sample, size):
        """Resolution class for one sample: drawn from --res_mix, but never one the image cannot fill.

        A class is allowed only if the image covers that class's closest-aspect bucket without upscaling, and
        (stage C subsets) only up to the 'res' that stagec_materialize tagged it with. Stage C exists to teach
        1024 detail, so an upscaled image teaches the opposite; an image that cannot fill a 1024 bucket still
        fills a 512 one and feeds the 512-class micro-batches instead of being dropped."""
        mix = self.src_res.get(name, self.res_mix)
        if len(mix) == 1:
            return mix[0][0]
        w, h = size
        cap = 0
        j = sample.get('json')
        if isinstance(j, dict):
            cap = int(j.get('stagec', {}).get('res', 0) or 0)
        ok = [(s, p) for s, p in mix
              if (not cap or s <= cap) and cover(w, h, self.bucket_sets[s]) >= 1.0]
        if not ok:                                  # smaller than every class: use the smallest
            return min(s for s, _ in mix)
        r = random.random() * sum(p for _, p in ok)
        for s, p in ok:
            r -= p
            if r <= 0:
                return s
        return ok[-1][0]

    def _source(self, i, name):
        return (
            # Each worker reads its shards to the end, then again in a new order (detshuffle: seed + cycle), forever.
            # (webdataset 0.2.111 ignores WebDataset(repeat=True): without .repeat() a source stopped after one cycle.)
            wds.WebDataset(self.urls[name], shardshuffle=len(self.urls[name]), detshuffle=True,
                           seed=self.seed + 1000 * self.epoch + i, nodesplitter=wds.split_by_node, empty_check=False)
            .repeat()
            .select(lambda s, n=name: self._keep(n, s))
            .shuffle(self.shuffle_buffer, initial=self.shuffle_buffer)
            .map(lambda s, n=name: self._decode(n, s))
            .select(lambda x: x is not None)
        )

    def __iter__(self):
        sources = [self._source(i, n) for i, (n, _) in enumerate(self.mix)]
        mixed = wds.RandomMix(sources, probs=[w for _, w in self.mix])
        if self.len_group:
            loader = wds.WebLoader(_LengthGrouped(mixed, self.batch_size, self.len_group), batch_size=None,
                                   num_workers=self.num_workers, pin_memory=True)
        else:
            loader = wds.WebLoader(mixed, batch_size=self.batch_size, collate_fn=_collate, drop_last=True,
                                   num_workers=self.num_workers, pin_memory=True)
        return iter(loader.with_epoch(len(self)))


class _LengthGrouped(torch.utils.data.IterableDataset):
    """Batches of similar caption length. Text is padded to the longest caption of a micro-batch, and with dense
    captions almost every random batch of 16 holds one long caption (mean padded length 231 tokens on the A1 mix);
    sorting a pool of `group` batches by caption length first gives 100. Batch order within a pool is shuffled, and
    an optimizer step still averages many micro-batches (accumulation x ranks), each from the same random mix."""

    def __init__(self, src, batch_size, group):
        super().__init__()
        self.src, self.bs, self.group = src, batch_size, group

    def __iter__(self):
        """With aspect buckets, batches are formed per image shape; a bucket's leftover (< batch) waits for the next pool.
        With one shape this is the plain length grouping."""
        import random
        pool = []
        for s in self.src:
            pool.append(s)
            if len(pool) >= self.bs * self.group:
                by_shape = {}
                for x in pool:
                    by_shape.setdefault(tuple(x[0].shape), []).append(x)
                batches, pool = [], []
                for v in by_shape.values():
                    v.sort(key=lambda x: len(x[1]))
                    k = len(v) // self.bs * self.bs
                    batches += [v[i:i + self.bs] for i in range(0, k, self.bs)]
                    pool += v[k:]
                random.shuffle(batches)
                for b in batches:
                    yield _collate(b)


class TextCondLoader:
    """Wraps a loader of (images, captions) and encodes the captions on the GPU, yielding (images, cond) with cond the
    packed text condition of t2i.text.TextEncoder, so engine_jit.train_one_epoch runs unchanged (cond takes the
    place of the class labels)."""

    def __init__(self, loader, text_encoder):
        self.loader, self.text_encoder = loader, text_encoder
        self.sampler = None

    def set_epoch(self, epoch):
        self.loader.set_epoch(epoch)

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for x, caps in self.loader:
            yield x, self.text_encoder(caps)
