#!/usr/bin/env bash
# DEPRECATED 2026-07-21 — the mkdir-lock convention is superseded by the GPU rail (leases
#   via the `gpu` CLI). New batches: bench/rail/ — see docs/rail-migration.md. Kept for
#   provenance of the 2026-07 floor + Muon runs.
# Coordinated GPU run wrapper for the SHARED trainer (trainer.lan == mainframe).
#
# The trainer's two GPUs (gpu0 = RTX 3090 24GB, gpu1 = A4500 20GB) are shared with
# other agents (VAT search, analyst0 judge-evals). Coordination is an advisory
# convention, NOT a scheduler:
#   * atomic lock  = `mkdir /tmp/gpu-lock`  (mkdir is atomic; winner holds it)
#   * holder info  = /tmp/gpu-lock/holder  +  /tmp/gpu-lock/owner.json (heartbeat mtime)
#   * announcement = APPEND a line to /tmp/gpu-collab  (NEVER truncate — the log warns
#                    about the `cat >` truncate hazard; we only ever use `>>`)
#
# This wrapper: waits for the lock, acquires it, announces, runs your command with
# CUDA_VISIBLE_DEVICES pinned, then ALWAYS releases + announces on exit.
#
# Usage (run ON the trainer):
#   CUDA_VISIBLE_DEVICES=1 scripts/gpu_run.sh "olmo3-60M smoke" \
#       torchrun --nproc-per-node=1 bench/train_olmo3.py smoke-01 --model-factory olmo3_60M
#
# Convention default: analyst0 tends to use gpu0; VAT uses gpu1. Pick a FREE gpu via
# `nvidia-smi` first. Default here = gpu1 to stay off analyst0's usual card.
set -euo pipefail

WHO="${GPU_WHO:-claude-olmo3dl}"
GPUS="${CUDA_VISIBLE_DEVICES:-1}"
LOCK=/tmp/gpu-lock
COLLAB=/tmp/gpu-collab
STALE_SECS="${GPU_STALE_SECS:-1800}"   # heartbeat age past which a lock MAY be stale
POLL_SECS="${GPU_POLL_SECS:-30}"

if [ "$#" -lt 2 ]; then
  echo "usage: [CUDA_VISIBLE_DEVICES=N] $0 \"<what>\" <command> [args...]" >&2
  exit 2
fi
WHAT="$1"; shift

now_utc() { date -u +%FT%TZ; }

release() {
  # Only remove the lock if WE hold it (holder line names us).
  if [ -d "$LOCK" ] && grep -q "^$WHO " "$LOCK/holder" 2>/dev/null; then
    rm -rf "$LOCK"
    echo "$(now_utc) | $WHO | RELEASED gpu-lock: $WHAT" >> "$COLLAB"
  fi
}
trap release EXIT INT TERM

acquire() {
  while true; do
    if mkdir "$LOCK" 2>/dev/null; then
      printf '%s | %s | gpus:%s | started:%s\n' "$WHO" "$WHAT" "$GPUS" "$(now_utc)" > "$LOCK/holder"
      printf '{"agent":"%s","purpose":"%s","gpus":"%s","acquired":"%s"}\n' \
        "$WHO" "$WHAT" "$GPUS" "$(now_utc)" > "$LOCK/owner.json"
      echo "$(now_utc) | $WHO | ACQUIRED gpu-lock: $WHAT (gpus:$GPUS)" >> "$COLLAB"
      return
    fi
    holder="$(cat "$LOCK/holder" 2>/dev/null || echo '?')"
    # Conservative stale detection: heartbeat old AND no live python/torch proc running.
    if [ -f "$LOCK/owner.json" ]; then
      age=$(( $(date +%s) - $(stat -c %Y "$LOCK/owner.json" 2>/dev/null || echo "$(date +%s)") ))
      if [ "$age" -gt "$STALE_SECS" ]; then
        if ! pgrep -f 'torchrun|train_olmo3|python.*train' >/dev/null 2>&1; then
          echo "[gpu_run] lock looks STALE (age=${age}s, no live train proc). Reclaiming." >&2
          echo "$(now_utc) | $WHO | RECLAIMED stale gpu-lock (was: $holder)" >> "$COLLAB"
          rm -rf "$LOCK"
          continue
        fi
      fi
    fi
    echo "[gpu_run] waiting on gpu-lock held by: $holder (retry ${POLL_SECS}s)" >&2
    sleep "$POLL_SECS"
  done
}

acquire
echo "[gpu_run] running on gpus:$GPUS -> $*" >&2
CUDA_VISIBLE_DEVICES="$GPUS" "$@"
