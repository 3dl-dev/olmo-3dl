#!/usr/bin/env bash
# Parallel BASELINE NOISE FLOOR: 3 seeds of olmo3_190M baseline across BOTH trainer GPUs.
# seed0 -> gpu0 (3090), seed1 -> gpu1 (A4500) run simultaneously; seed2 -> gpu0 after.
# Uses both cards for the duration (announce on /tmp/gpu-collab; hold the box for the batch).
# Distinct --master-port per concurrent torchrun to avoid rendezvous collisions.
set -uo pipefail
cd ~/projects/olmo-3dl
export HF_HOME=/data/huggingface TMPDIR=/data/training/tmp
MODEL=olmo3_190M; STEPS="${STEPS:-900}"; EI="${EI:-300}"
LOG=/data/training/olmo-3dl/floor-logs; mkdir -p "$LOG"
TR=/data/training/olmo-3dl/venv/bin/torchrun

run_seed() {  # gpu seed port
  local gpu=$1 seed=$2 port=$3
  CUDA_VISIBLE_DEVICES=$gpu $TR --nproc-per-node=1 --master-port=$port \
    bench/train_olmo3.py "floor-${MODEL}-s${seed}" \
    --model-factory $MODEL --attn-backend torch --seed $seed \
    --max-steps $STEPS --warmup-steps 100 --downstream --eval-interval $EI \
    > "$LOG/floor-${MODEL}-s${seed}.log" 2>&1
}

echo "$(date -u +%FT%TZ) === PARALLEL FLOOR: $MODEL x seeds[0,1,2] @ ${STEPS} steps; seed0->gpu0 seed1->gpu1 ==="
run_seed 0 0 29500 & P0=$!
run_seed 1 1 29501 & P1=$!
wait $P0; echo "$(date -u +%FT%TZ) --- seed0 (gpu0) done (exit $?) ---"
wait $P1; echo "$(date -u +%FT%TZ) --- seed1 (gpu1) done (exit $?) ---"
echo "$(date -u +%FT%TZ) === seed2 -> gpu0 ==="
run_seed 0 2 29500
echo "$(date -u +%FT%TZ) --- seed2 done (exit $?) ---"
echo "$(date -u +%FT%TZ) === ALL SEEDS DONE ==="
