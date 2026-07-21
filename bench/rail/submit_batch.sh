#!/usr/bin/env bash
# Submit a batch of generated specs to the GPU rail and report. The rail queues and
# schedules them across GPUs — we do NOT parallelize or hold a lock ourselves anymore.
# Six-verb contract (agent-gpu-rail-guide §2): submit / status / logs / wait / cancel /
# artifacts. Spec is passed with `-spec` (positional/stdin are NOT accepted).
#
# Usage:
#   bench/rail/submit_batch.sh                 # submit every spec in specs/
#   bench/rail/submit_batch.sh specs/muon-*    # submit a subset
#   WAIT=1 bench/rail/submit_batch.sh          # also block on each via `gpu wait`
set -uo pipefail
cd "$(dirname "$0")"
SPECS=("$@"); [ ${#SPECS[@]} -eq 0 ] && SPECS=(specs/*.yaml)

for s in "${SPECS[@]}"; do
  echo "=== gpu submit -spec $s ==="
  gpu submit -spec "$s"
done

echo "=== gpu status ==="
gpu status

if [ "${WAIT:-0}" = "1" ]; then
  for s in "${SPECS[@]}"; do
    name=$(sed -n 's/^name:[[:space:]]*//p' "$s" | head -1)
    echo "=== gpu wait $name ==="
    gpu wait "$name"
    echo "--- gpu artifacts $name ---"; gpu artifacts "$name"
  done
fi
