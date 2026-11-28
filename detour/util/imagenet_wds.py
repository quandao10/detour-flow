"""ImageNet train from WebDataset shards made by tools/make_imagenet256_wds.py (pre-cropped 256x256 + labels). Copied from RAEv2/src/data/imagenet_wds_dataset.py for JiT (--data_wds)."""
import json
import os
from pathlib import Path

import webdataset as wds
from torch.utils.data import default_collate
from torchvision import transforms


class ImageNetWDSLoader:
    """Loader with the map-style DataloaderResult surface (set_epoch, __len__, __iter__, sampler=None).

    Each rank reads a disjoint 1/world_size of the shards (split by node, then by worker), repeats them, and
    yields exactly num_samples // (batch_size * world_size) full batches per epoch, so all ranks take the same
    number of steps. Shard order is reshuffled every epoch (seed + epoch); the shards are already globally
    shuffled at creation, so a small sample buffer suffices. Batches are (images [B, 3, H, W], labels [B]).
    """

    def __init__(self, data_dir, transform=None, batch_size=64, num_workers=8, world_size=1, shuffle_buffer=1000,
                 seed=42):
        with open(os.path.join(data_dir, 'meta.json')) as f:
            meta = json.load(f)
        self.urls = sorted(str(p) for p in Path(data_dir).glob('train-*.tar'))
        assert len(self.urls) == meta['num_shards'], f'{len(self.urls)} shards found, meta says {meta["num_shards"]}'
        assert len(self.urls) % world_size == 0, (
            '{} shards do not split evenly across {} ranks: train on a GPU count that divides the shard count '
            '(1024 shards suit 1, 2, 4 or 8 GPUs), or rebuild them with --num-shards a multiple of it'
            .format(len(self.urls), world_size))
        self.num_samples = meta['num_samples'] - meta.get('failed', 0)
        self.transform = transform if transform is not None else transforms.ToTensor()
        self.batch_size, self.num_workers = batch_size, num_workers
        self.shuffle_buffer, self.seed = shuffle_buffer, seed
        self.steps = self.num_samples // (batch_size * world_size)
        self.sampler = None
        self.virtual_epoch_steps = None
        self.epoch = 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.virtual_epoch_steps or self.steps

    def _decode(self, sample):
        return self.transform(sample['jpg']), int(sample['cls'])

    def __iter__(self):
        dataset = (
            wds.WebDataset(self.urls, repeat=True, shardshuffle=len(self.urls), seed=self.seed + self.epoch,
                           nodesplitter=wds.split_by_node, empty_check=False)
            .shuffle(self.shuffle_buffer, initial=self.shuffle_buffer)
            .decode('pil')
            .map(self._decode)
            .batched(self.batch_size, collation_fn=default_collate, partial=False)
        )
        loader = wds.WebLoader(dataset, batch_size=None, num_workers=self.num_workers, pin_memory=True)
        return iter(loader.with_epoch(len(self)))
