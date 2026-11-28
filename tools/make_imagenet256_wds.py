"""Pack ImageNet train (ImageFolder of class dirs) into WebDataset tar shards of 256x256 center crops.

Each sample is the exact stage-2 training input before flip/ToTensor: `center_crop_arr(img, 256)` (the ADM
crop) of the RGB image, stored as a JPEG (quality 95, 4:4:4), with its ImageFolder class index (sorted synset
dirs) in `cls` and the source path as the key. Samples are globally shuffled with a fixed seed before sharding,
so every shard mixes classes. Shards are written to a temp name and renamed, so a rerun skips finished shards.

  python tools/make_imagenet256_wds.py --src /path/to/imagenet/train \
      --dst /path/to/imagenet-256-wds --num-shards 1024 --procs 32
"""
import argparse
import io
import json
import os
import random
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'detour'))
from util.crop import center_crop_arr  # noqa: E402

IMG_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.ppm', '.bmp', '.pgm', '.tif', '.tiff', '.webp')  # torchvision's


def list_class(args):
    root, cls = args
    with os.scandir(os.path.join(root, cls)) as it:
        names = sorted(e.name for e in it if e.is_file() and e.name.lower().endswith(IMG_EXTENSIONS))
    return cls, names


def add_bytes(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    tar.addfile(info, io.BytesIO(data))


def write_shard(job):
    shard_id, items, src, dst, size, quality = job
    out = os.path.join(dst, f'train-{shard_id:06d}.tar')
    if os.path.exists(out):
        return shard_id, len(items), 0
    tmp = out + f'.tmp{os.getpid()}'
    failed = 0
    with tarfile.open(tmp, 'w') as tar:
        for rel, label in items:
            try:
                with Image.open(os.path.join(src, rel)) as im:
                    img = center_crop_arr(im.convert('RGB'), size)
                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=quality, subsampling=0)
            except Exception as e:  # keep going; report the count
                print(f'[shard {shard_id}] skip {rel}: {e}', flush=True)
                failed += 1
                continue
            key = os.path.splitext(rel)[0].replace('.', '_')
            add_bytes(tar, f'{key}.jpg', buf.getvalue())
            add_bytes(tar, f'{key}.cls', str(label).encode())
    os.rename(tmp, out)
    return shard_id, len(items) - failed, failed


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--src', required=True)
    p.add_argument('--dst', required=True)
    p.add_argument('--num-shards', type=int, default=1024)
    p.add_argument('--procs', type=int, default=32)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--quality', type=int, default=95)
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.dst, exist_ok=True)

    t0 = time.time()
    classes = sorted(e.name for e in os.scandir(args.src) if e.is_dir())  # ImageFolder's class order
    with ThreadPoolExecutor(32) as ex:
        listing = dict(ex.map(list_class, [(args.src, c) for c in classes]))
    samples = [(f'{c}/{n}', i) for i, c in enumerate(classes) for n in listing[c]]
    print(f'{len(classes)} classes, {len(samples)} images listed in {time.time() - t0:.0f}s', flush=True)

    random.Random(args.seed).shuffle(samples)
    n = len(samples)
    bounds = [round(k * n / args.num_shards) for k in range(args.num_shards + 1)]
    jobs = [(k, samples[bounds[k]:bounds[k + 1]], args.src, args.dst, args.size, args.quality)
            for k in range(args.num_shards)]
    meta = dict(num_samples=n, num_shards=args.num_shards, size=args.size, quality=args.quality, seed=args.seed,
                crop='center_crop_arr (ADM)', classes=classes, src=args.src,
                shard_sizes=[bounds[k + 1] - bounds[k] for k in range(args.num_shards)])

    done = written = failed = 0
    with Pool(args.procs) as pool:
        for shard_id, ok, bad in pool.imap_unordered(write_shard, jobs):
            done += 1
            written += ok
            failed += bad
            if done % 16 == 0 or done == args.num_shards:
                el = time.time() - t0
                print(f'{done}/{args.num_shards} shards, {written} images, {failed} failed, {el / 60:.1f} min, '
                      f'eta {el / done * (args.num_shards - done) / 60:.0f} min', flush=True)
    meta['failed'] = failed
    with open(os.path.join(args.dst, 'meta.json'), 'w') as f:
        json.dump(meta, f)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
