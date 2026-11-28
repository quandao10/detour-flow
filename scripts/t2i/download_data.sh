#!/bin/bash
# Download the data of one text-to-image stage from the published corpus, into the layout the loader expects
# ($DATA_ROOT/t2i-mix/<source>/*.tar, the globs in detour/t2i/data.py).
#
#   DATA_ROOT=/mnt/localssd/data bash scripts/t2i/download_data.sh <1|2|3|4>
#
# Each stage only needs its own sources, and a later stage reuses what an earlier one downloaded, so run them in
# order and skip what is already there. Sizes are large (the full corpus is about 31M image-text pairs); pass
# WORKERS to change the parallelism.
set -eu
STAGE=${1:?usage: download_data.sh <1|2|3|4>}
REPO=${REPO:-quandao10/t2i-pretrain-mix}
DST=${DATA_ROOT:-/mnt/localssd/data}/t2i-mix
WORKERS=${WORKERS:-16}

case "$STAGE" in
    1)  # 256 px, synthetic only: FLUX.2-dev images with their generation prompts
        SRC="flux2m" ;;
    2)  # 256 px, the full mix: about 70% synthetic, 30% real
        SRC="flux2m journeydb finet2i_syn_enhanced finet2i_syn_original megalith sa1b finet2i" ;;
    3)  # about 512 px, weighted towards real photographs, plus rendered text
        SRC="commoncatalog megalith finet2i finet2i_syn_enhanced mjv6 fluxreason flux2m_512 \
             finet2i_syn_original textground_hq textground_web" ;;
    4)  # about 1024 px: the caption-selected subsets, plus the 512 sources replayed
        SRC="stagec commoncatalog finet2i_syn_enhanced flux2m_512 textground_hq" ;;
    *)  echo "stage must be 1, 2, 3 or 4"; exit 2 ;;
esac

mkdir -p "$DST"
for s in $SRC; do
    echo "=== $s"
    hf download "$REPO" --repo-type dataset --include "$s/*" --local-dir "$DST" --max-workers "$WORKERS"
done
echo "done: $DST"
du -sh "$DST" 2>/dev/null || true
