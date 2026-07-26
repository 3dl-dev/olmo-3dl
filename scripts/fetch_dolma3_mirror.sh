#!/usr/bin/env bash
# Resumable Dolma3 (dolma2-tokenizer) preprocessed-shard mirror fetch — same pattern as
# fetch_c4_mirror.sh (resumable wget --continue through olmo-data.org 524 throttling,
# idempotent, safe to re-run). Target = tank, pod-readable at /data/huggingface (ro in
# rail pods, rw at the host — this script MUST run on the trainer/mainframe HOST, not
# inside a `gpu submit` job: rail pods mount /data/huggingface read-only, confirmed
# empirically 2026-07-26 (a probe job's `mkdir` there failed "Read-only file system").
#
# FIXED SHARD SET (matched-arm data contract — same set/order for baseline AND every
# treatment arm; do not change once noise-floor runs start referencing it):
#
#   Source root: https://olmo-data.org/preprocessed/dolma3-0625/v0.1-official/allenai/dolma3-tokenizer
#   Subset:      common_crawl/religion  (a real bucket of AI2's official OLMo-3 pretraining
#                mix — see OLMo-core src/olmo_core/data/mixes/OLMo-mix-0625-official.txt,
#                row "common_crawl_religion". Picked for shard size: ~11GB/shard, vs. e.g.
#                common_crawl/science_math_and_technology whose shard 000000 alone is
#                117GB, or the harness's stale in-code default
#                `olmocr_science_pdfs/science_math_and_technology/000000.npy`, which is a
#                single 235GB file — neither is fetchable in a "few hours" budget.)
#
#   TRAIN (fixed order, 2 shards):
#     common_crawl/religion/000000.npy   (11,500,937,396 bytes) + 000000.csv.gz (doc-index)
#     common_crawl/religion/000001.npy   (11,366,313,184 bytes) + 000001.csv.gz (doc-index)
#   HELD-OUT (for --lm-eval; never trained on):
#     common_crawl/religion/000002.npy   (11,642,816,544 bytes) + 000002.csv.gz (doc-index)
#
#   Total: ~34.5GB net (3 .npy + 3 .csv.gz). Sizes verified via `curl -sI` HEAD requests
#   2026-07-26 — hardcode expected byte counts below so this script can detect completion
#   without an olmo-data.org directory listing (there isn't one; 404 on bare dirs).
#
# Point the harness at this mirror with:
#   --tokenizer dolma2 --data-root /data/huggingface/dolma3-mirror \
#   --data-glob common_crawl/religion/000000.npy common_crawl/religion/000001.npy \
#   --eval-glob common_crawl/religion/000002.npy --lm-eval
set -uo pipefail
MIRROR="${MIRROR:-/data/huggingface/dolma3-mirror}"
BASE=https://olmo-data.org/preprocessed/dolma3-0625/v0.1-official/allenai/dolma3-tokenizer/common_crawl/religion
SUBDIR="$MIRROR/common_crawl/religion"
mkdir -p "$SUBDIR"

# file:expected_bytes  (relative to $BASE / $SUBDIR)
FILES=(
  "000000.npy:11500937396"
  "000000.csv.gz:47836283"
  "000001.npy:11366313184"
  "000001.csv.gz:46430937"
  "000002.npy:11642816544"
  "000002.csv.gz:47042653"
)

for entry in "${FILES[@]}"; do
  f="${entry%%:*}"; want="${entry##*:}"; dst="$SUBDIR/$f"
  for i in $(seq 1 500); do
    have=$(stat -c%s "$dst" 2>/dev/null || echo 0)
    if [ "$have" -ge "$want" ]; then echo "$(date -u +%FT%TZ) DONE $f ($have bytes)"; break; fi
    echo "$(date -u +%FT%TZ) fetch $f: $have/$want ($((have*100/want))%) attempt $i"
    wget --continue --timeout=60 --tries=3 -q -O "$dst" "$BASE/$f" 2>/dev/null || true
    sleep 5
  done
done
echo "$(date -u +%FT%TZ) MIRROR COMPLETE:"; ls -la "$SUBDIR"
