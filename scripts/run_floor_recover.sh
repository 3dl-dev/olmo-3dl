#!/usr/bin/env bash
# Recovery orchestrator: seed0 is ALREADY running on gpu1. Launch seed1 on the idle gpu0
# now (parallel), then seed2 on gpu1 once seed0 finishes. Hands-off; logs per seed.
# Requires SEED0_PID (the running seed0 training worker) in the environment.
set -uo pipefail
cd ~/projects/olmo-3dl
export HF_HOME=/data/huggingface TMPDIR=/data/training/tmp
MODEL=olmo3_190M; STEPS="${STEPS:-900}"; EI="${EI:-300}"
LOG=/data/training/olmo-3dl/floor-logs; mkdir -p "$LOG"
TR=/data/training/olmo-3dl/venv/bin/torchrun
SEED0_PID="${SEED0_PID:?set SEED0_PID}"

run_seed() {  # gpu seed port
  local gpu=$1 seed=$2 port=$3
  CUDA_VISIBLE_DEVICES=$gpu $TR --nproc-per-node=1 --master-port=$port \
    bench/train_olmo3.py "floor-${MODEL}-s${seed}" \
    --model-factory $MODEL --attn-backend torch --seed $seed \
    --max-steps $STEPS --warmup-steps 100 --downstream --eval-interval $EI \
    > "$LOG/floor-${MODEL}-s${seed}.log" 2>&1
}

echo "$(date -u +%FT%TZ) === RECOVER: seed1->gpu0 now (parallel w/ running seed0 pid $SEED0_PID on gpu1) ==="
run_seed 0 1 29501 & P1=$!
while kill -0 "$SEED0_PID" 2>/dev/null; do sleep 30; done
echo "$(date -u +%FT%TZ) === seed0 finished; seed2->gpu1 ==="
run_seed 1 2 29500 & P2=$!
wait $P1; echo "$(date -u +%FT%TZ) --- seed1 done ---"
wait $P2; echo "$(date -u +%FT%TZ) --- seed2 done ---"
echo "$(date -u +%FT%TZ) === ALL SEEDS DONE ==="
