#!/usr/bin/env bash
# Rail-native successor to scripts/run_muon_parallel.sh. It does NOT launch anything or
# touch GPUs — it only emits one declarative `gpu` spec per (arm, seed). The rail
# schedules them across GPUs itself (that's the point of the migration: we declare WHAT,
# the façade decides WHERE/WHICH card). Submit them with submit_batch.sh.
#
# Usage:  bench/rail/gen_specs.sh            # regenerate the Muon batch (9 specs)
# Output: bench/rail/specs/<name>.yaml
#
# To add a future arm/batch: append "name|train_olmo3.py args" lines to JOBS and re-run.
set -euo pipefail
cd "$(dirname "$0")"
OUT=specs; mkdir -p "$OUT"

IMAGE="${IMAGE:-olmo3-bench-v2}"      # env name pushed to the rail registry (see Dockerfile).
                                      # v1 was a from-scratch build that FAILS on real GPUs
                                      # ("no NVIDIA driver"); v2 is FROM torch-base — see docs/rail-migration.md.
GPUS="${GPUS:-1}"                     # per-job GPU request: 1 | 2 | either
MODEL="${MODEL:-olmo3_190M}"
COMMON="--model-factory $MODEL --attn-backend torch --max-steps 900 --warmup-steps 100 --downstream --eval-interval 300 --no-checkpoints --data-root /data/training/olmo-3dl/c4-mirror"

# job = "run-name|arm-specific args" — matches run_muon_parallel.sh's matrix exactly.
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

for job in "${JOBS[@]}"; do
  IFS='|' read -r name args <<< "$job"
  # CONFIRMED via rail probe (2026-07-21): pods start with PWD=/outputs (the rw outputs
  # mount; host path /data/training/<name>), so the harness must be the ABSOLUTE baked-in
  # path, and results go to /outputs. /data/models + /data/huggingface are mounted ro.
  cat > "$OUT/${name}.yaml" <<EOF
name: ${name}
gpus: ${GPUS}
image: ${IMAGE}
outputs: ${name}
command: python /opt/olmo-3dl/bench/train_olmo3.py ${name} ${COMMON} ${args} --save-folder /outputs
EOF
  echo "wrote $OUT/${name}.yaml"
done
echo "generated ${#JOBS[@]} specs in $OUT/"
