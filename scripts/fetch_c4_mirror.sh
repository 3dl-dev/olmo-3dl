#!/usr/bin/env bash
# Resumable c4/gpt2 mirror fetch — keeps resuming through olmo-data.org 524s until each file
# reaches its exact expected size. Idempotent; safe to re-run. Target = tank (pod-readable).
set -uo pipefail
MIRROR="${MIRROR:-/data/training/olmo-3dl/c4-mirror}"; mkdir -p "$MIRROR"
BASE=http://olmo-data.org/examples/c4-en/gpt2
# file:expected_bytes
FILES=( "c4-validation.00000-00008.npy:348067804" "c4-train.00000-00099.npy:34111721038" )
for entry in "${FILES[@]}"; do
  f="${entry%%:*}"; want="${entry##*:}"; dst="$MIRROR/$f"
  for i in $(seq 1 500); do
    have=$(stat -c%s "$dst" 2>/dev/null || echo 0)
    if [ "$have" -ge "$want" ]; then echo "$(date -u +%FT%TZ) DONE $f ($have bytes)"; break; fi
    echo "$(date -u +%FT%TZ) fetch $f: $have/$want ($((have*100/want))%) attempt $i"
    wget --continue --timeout=60 --tries=3 -q -O "$dst" "$BASE/$f" 2>/dev/null || true
    sleep 5
  done
done
echo "$(date -u +%FT%TZ) MIRROR COMPLETE:"; ls -la "$MIRROR"
