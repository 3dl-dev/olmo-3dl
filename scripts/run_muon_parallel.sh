#!/usr/bin/env bash
# DEPRECATED 2026-07-21 — direct-torchrun path superseded by the GPU rail.
#   New batches: bench/rail/ (gen_specs.sh + submit_batch.sh) — see docs/rail-migration.md.
#   Kept only for provenance of the 2026-07 Muon results. Do NOT launch new runs with this
#   (it holds GPUs outside the rail's lease accounting and blocks `gpu submit`).
# Muon arm — full 9-run matched matrix across BOTH trainer GPUs at once (like
# run_floor_parallel.sh: direct torchrun, distinct master-ports, no per-run mkdir-lock —
# we hold the whole box; START/END announced on /tmp/gpu-collab so other agents see it).
# Matched to the floor: olmo3_190M, c4/gpt2, 900 steps, warmup 100, torch SDPA, --downstream.
# gpu0 takes jobs 0,2,4,6,8 ; gpu1 takes 1,3,5,7.
set -uo pipefail
cd ~/projects/olmo-3dl
export HF_HOME=/data/huggingface TMPDIR=/data/training/tmp
MODEL=olmo3_190M; STEPS="${STEPS:-900}"; EI="${EI:-300}"
TR=/data/training/olmo-3dl/venv/bin/torchrun
LOG=/data/training/olmo-3dl/muon-logs; mkdir -p "$LOG"
COLLAB=/tmp/gpu-collab
now(){ date -u +%FT%TZ; }

# job = "run-name|extra train_olmo3.py args"
JOBS=(
 "base25-190M-s0|--optimizer adamw --seed 0"
 "base25-190M-s1|--optimizer adamw --seed 1"
 "base25-190M-s2|--optimizer adamw --seed 2"
 "muon-slaw-190M-s0|--optimizer muon --muon-lr 0.0039 --muon-num-params 190000000 --seed 0"
 "muon-slaw-190M-s1|--optimizer muon --muon-lr 0.0039 --muon-num-params 190000000 --seed 1"
 "muon-slaw-190M-s2|--optimizer muon --muon-lr 0.0039 --muon-num-params 190000000 --seed 2"
 "muon-adamlr-190M-s0|--optimizer muon --muon-lr 1e-3 --muon-num-params 190000000 --seed 0"
 "muon-adamlr-190M-s1|--optimizer muon --muon-lr 1e-3 --muon-num-params 190000000 --seed 1"
 "muon-adamlr-190M-s2|--optimizer muon --muon-lr 1e-3 --muon-num-params 190000000 --seed 2"
)

run_job(){ # gpu port name args...
  local gpu=$1 port=$2 name=$3; shift 3
  echo "$(now) | claude-olmo3dl | START muon $name (gpu$gpu)" >> "$COLLAB"
  CUDA_VISIBLE_DEVICES=$gpu "$TR" --nproc-per-node=1 --master-port=$port \
    bench/train_olmo3.py "$name" --model-factory $MODEL --attn-backend torch \
    --max-steps $STEPS --warmup-steps 100 --downstream --eval-interval $EI "$@" \
    > "$LOG/${name}.log" 2>&1
  local rc=$?
  echo "$(now) | claude-olmo3dl | END muon $name (gpu$gpu exit $rc)" >> "$COLLAB"
}

worker(){ # gpu port start_index
  local gpu=$1 port=$2 i=$3
  while [ $i -lt ${#JOBS[@]} ]; do
    IFS='|' read -r name args <<< "${JOBS[$i]}"
    echo "$(now) --- gpu$gpu starting $name ---"
    run_job "$gpu" "$port" "$name" $args
    echo "$(now) --- gpu$gpu finished $name (exit $?) ---"
    i=$((i+2))
  done
}

echo "$(now) === MUON PARALLEL: ${#JOBS[@]} jobs across gpu0+gpu1 @ ${STEPS} steps ==="
worker 0 29520 0 &   # jobs 0,2,4,6,8
worker 1 29521 1 &   # jobs 1,3,5,7
wait
echo "$(now) === ALL MUON JOBS DONE ==="
