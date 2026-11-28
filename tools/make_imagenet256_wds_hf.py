"""ImageNet train from Hugging Face (ILSVRC/imagenet-1k parquet) -> the same 256x256 WebDataset shards as
tools/make_imagenet256_wds.py, without extracting 1.28M files first.

The HF train split stores the original JPEGs as `<wnid>_<id>_<wnid>.JPEG` with the class index in sorted-synset order.
This rebuilds the ImageFolder listing (`<wnid>/<wnid>_<id>.JPEG`, classes and names sorted), shuffles it with the same
seed, and crops and encodes exactly like the folder tool, so the shards (and meta.json, except `src`) should come out
byte-identical. The listing is checked: 1000 classes, every label equal to its synset's sorted index.

  python tools/make_imagenet256_wds_hf.py --cache /mnt/localssd/imagenet-hf --dst /mnt/localssd/imagenet-256-wds --procs 96
Auth for the gated repo: HF_TOKEN, HF_TOKEN_PATH or `hf auth login`. Download is plain HTTPS, 16 files at a time
(~1 GB/s here); finished files are skipped on a rerun, and so are finished shards.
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

import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, get_token, hf_hub_url
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'detour'))
from util.crop import center_crop_arr  # noqa: E402

REPO = 'ILSVRC/imagenet-1k'


def download(job):
    path, size, cache, headers = job
    out = os.path.join(cache, os.path.basename(path))
    if os.path.exists(out) and os.path.getsize(out) == size:
        return out
    tmp = out + '.tmp'
    for attempt in range(5):
        try:
            with requests.get(hf_hub_url(REPO, path, repo_type='dataset'), headers=headers, stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, 'wb') as f:
                    for chunk in r.iter_content(8 << 20):
                        f.write(chunk)
            if os.path.getsize(tmp) == size:
                os.rename(tmp, out)
                return out
            print(f'{path}: got {os.path.getsize(tmp)} bytes, expected {size}; retrying', flush=True)
        except Exception as e:
            print(f'{path}: {e}; retrying', flush=True)
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f'download failed: {path}')


def folder_name(hf_path):
    """'n01440764_10026_n01440764.JPEG' -> ('n01440764', 'n01440764_10026.JPEG')"""
    stem, ext = os.path.splitext(hf_path)
    stem, wnid = stem.rsplit('_', 1)
    return wnid, stem + ext


def list_file(f):
    t = pq.read_table(f, columns=['image.path', 'label'])
    return f, t.column(0).to_pylist(), t.column('label').to_pylist()


def crop_file(job):
    """Crop + encode every image of one parquet file; returns {key: jpeg bytes} and the failures."""
    f, size, quality = job
    out, failed = {}, []
    pf = pq.ParquetFile(f)
    for g in range(pf.num_row_groups):
        for row in pf.read_row_group(g, columns=['image']).column(0).to_pylist():
            wnid, name = folder_name(row['path'])
            rel = f'{wnid}/{name}'
            try:
                with Image.open(io.BytesIO(row['bytes'])) as im:
                    img = center_crop_arr(im.convert('RGB'), size)
                buf = io.BytesIO()
                img.save(buf, format='JPEG', quality=quality, subsampling=0)
                out[rel] = buf.getvalue()
            except Exception as e:  # keep going; report the count (as the folder tool does)
                failed.append(f'{rel}: {e}')
    return out, failed


def add_bytes(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    tar.addfile(info, io.BytesIO(data))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', required=True, help='where the parquet files are downloaded')
    p.add_argument('--dst', required=True)
    p.add_argument('--num-shards', type=int, default=1024)
    p.add_argument('--procs', type=int, default=64)
    p.add_argument('--size', type=int, default=256)
    p.add_argument('--quality', type=int, default=95)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--download-only', action='store_true')
    args = p.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    os.makedirs(args.dst, exist_ok=True)
    t0 = time.time()

    # 1. download the train parquet files
    tree = [f for f in HfApi().list_repo_tree(REPO, repo_type='dataset', path_in_repo='data')
            if os.path.basename(f.path).startswith('train-') and f.path.endswith('.parquet')]
    headers = {'Authorization': f'Bearer {get_token()}'}
    with ThreadPoolExecutor(16) as ex:
        files = sorted(ex.map(download, [(f.path, f.size, args.cache, headers) for f in tree]))
    print(f'{len(files)} parquet files, {sum(f.size for f in tree) / 1e9:.1f} GB, in {(time.time() - t0) / 60:.1f} min',
          flush=True)
    if args.download_only:
        return

    # 2. rebuild the ImageFolder listing and check the labels
    with Pool(min(args.procs, 32)) as pool:
        listing = pool.map(list_file, files)
    rows = [(folder_name(path), label) for _, paths, labels in listing for path, label in zip(paths, labels)]
    classes = sorted({wnid for (wnid, _), _ in rows})
    index = {c: i for i, c in enumerate(classes)}
    bad = [(w, n, l) for (w, n), l in rows if index[w] != l]
    assert len(classes) == 1000 and not bad, f'{len(classes)} classes, {len(bad)} label mismatches, e.g. {bad[:3]}'
    samples = sorted((index[w], n) for (w, n), _ in rows)  # class order, then file name (ImageFolder)
    assert len({(c, n) for c, n in samples}) == len(samples), 'duplicate file names'
    samples = [(f'{classes[c]}/{n}', c) for c, n in samples]
    print(f'{len(classes)} classes, {len(samples)} images listed and labels checked in {time.time() - t0:.0f}s', flush=True)

    random.Random(args.seed).shuffle(samples)
    n = len(samples)
    bounds = [round(k * n / args.num_shards) for k in range(args.num_shards + 1)]
    meta = dict(num_samples=n, num_shards=args.num_shards, size=args.size, quality=args.quality, seed=args.seed,
                crop='center_crop_arr (ADM)', classes=classes, src=f'hf:{REPO}',
                shard_sizes=[bounds[k + 1] - bounds[k] for k in range(args.num_shards)])
    todo = [k for k in range(args.num_shards) if not os.path.exists(os.path.join(args.dst, f'train-{k:06d}.tar'))]
    if not todo:
        print('all shards exist', flush=True)
    else:
        # 3. crop + encode everything into memory (~51 GB), one parquet file per task
        jpgs, failed = {}, []
        with Pool(args.procs) as pool:
            for k, (out, bad) in enumerate(pool.imap_unordered(crop_file, [(f, args.size, args.quality) for f in files])):
                jpgs.update(out)
                failed += bad
                if (k + 1) % 16 == 0 or k + 1 == len(files):
                    el = time.time() - t0
                    print(f'{k + 1}/{len(files)} files cropped, {len(jpgs)} images, {len(failed)} failed, {el / 60:.1f} min',
                          flush=True)
        for msg in failed:
            print('skip', msg, flush=True)

        # 4. write the shards in the folder tool's order and format
        def write_shard(k):
            out = os.path.join(args.dst, f'train-{k:06d}.tar')
            tmp = out + f'.tmp{os.getpid()}'
            with tarfile.open(tmp, 'w') as tar:
                for rel, label in samples[bounds[k]:bounds[k + 1]]:
                    if rel not in jpgs:
                        continue
                    key = os.path.splitext(rel)[0].replace('.', '_')
                    add_bytes(tar, f'{key}.jpg', jpgs[rel])
                    add_bytes(tar, f'{key}.cls', str(label).encode())
            os.rename(tmp, out)

        with ThreadPoolExecutor(16) as ex:
            list(ex.map(write_shard, todo))
        meta['failed'] = len(failed)
    meta.setdefault('failed', 0)
    with open(os.path.join(args.dst, 'meta.json'), 'w') as f:
        json.dump(meta, f)
    print(f'done in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
