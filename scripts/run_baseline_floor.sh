#!/usr/bin/env bash
# Overnight BASELINE NOISE FLOOR: N seeds of the baseline arm (AdamW) on the real OLMo 3
# flow (olmo3_190M), sequentially, each under the GPU lock (acquired+released per seed so
# other agents can interleave). Produces the loss + hellaswag bands the 2026 "transfer at
# 1-3B" methodology requires before any technique arm can claim a delta.
#
# Env knobs (all optional):
#   MODEL (olmo3_190M)  STEPS (900)  EVAL_INTERVAL (300)  SEEDS ("0 1 2")
#   DOWNSTREAM ("" | "--downstream")  GPU (1)
set -uo pipefail
cd ~/projects/olmo-3dl
export HF_HOME=/data/huggingface TMPDIR=/data/training/tmp

MODEL="${MODEL:-olmo3_190M}"
STEPS="${STEPS:-900}"
EVAL_INTERVAL="${EVAL_INTERVAL:-300}"
DOWNSTREAM="${DOWNSTREAM:-}"
SEEDS="${SEEDS:-0 1 2}"
GPU="${GPU:-1}"
LOGDIR=/data/training/olmo-3dl/floor-logs
mkdir -p "$LOGDIR"

echo "$(date -u +%FT%TZ) === FLOOR RUN: model=$MODEL steps=$STEPS seeds=[$SEEDS] downstream='${DOWNSTREAM:-off}' gpu=$GPU ==="
for s in $SEEDS; do
  run="floor-${MODEL}-s${s}"
  echo "$(date -u +%FT%TZ) --- starting $run ---"
  CUDA_VISIBLE_DEVICES="$GPU" GPU_WHO=claude-olmo3dl bash scripts/gpu_run.sh \
    "baseline floor $MODEL seed$s ($STEPS steps)" \
    /data/training/olmo-3dl/venv/bin/torchrun --nproc-per-node=1 bench/train_olmo3.py "$run" \
    --model-factory "$MODEL" --attn-backend torch --seed "$s" \
    --max-steps "$STEPS" --warmup-steps 100 $DOWNSTREAM --eval-interval "$EVAL_INTERVAL" \
    > "$LOGDIR/${run}.log" 2>&1
  rc=$?
  echo "$(date -u +%FT%TZ) --- finished $run (exit $rc) ---"
done
echo "$(date -u +%FT%TZ) === ALL SEEDS DONE ==="
