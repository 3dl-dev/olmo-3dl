#!/usr/bin/env bash
# DEPRECATED 2026-07-21 — direct-torchrun path superseded by the GPU rail.
#   New batches: bench/rail/ (gen_specs.sh + submit_batch.sh) — see docs/rail-migration.md.
# Arm #1 (Muon) matched A/B on the OLMo 3 flow (olmo3_190M), matched to the noise floor.
# Full matrix = 9 runs, each under the GPU lock (acquired+released per run so other agents
# interleave — same convention as run_baseline_floor.sh):
#
#   PHASE=base  -> 3x baseline AdamW on olmo_core 2.5.0  (re-establish the floor on 2.5.0)
#   PHASE=muon  -> 3x Muon @ scaling-law LR (0.0039)  +  3x Muon @ AdamW LR (1e-3)
#   PHASE=all   -> base then muon
#
# WHY re-run the baseline: the 2.4.0 floor (4.081 +/- 0.023) can't be compared to Muon, which
# needs olmo_core >= 2.5.0 + the `dion` package. Matched A/B => baseline and treatment on the
# SAME code. Run PHASE=base first, confirm the 2.5.0 baseline lands within noise of 4.081
# (docs/results/floor-olmo3_190M.md), THEN run PHASE=muon. See docs/results/muon-arm.md.
#
# PREREQ (run once, on the trainer, in the venv) — Muon is absent until this is done:
#   pip install "git+https://github.com/allenai/OLMo-core.git@<COMMIT>"   # >= 2.5.0, ships muon.py
#   pip install "git+https://github.com/microsoft/dion.git"               # Muon/NorMuon impl
#   python -c "from olmo_core.optim import MuonConfig; print('muon ok')"
#
# Env knobs: MODEL(olmo3_190M) STEPS(900) EVAL_INTERVAL(300) SEEDS("0 1 2") GPU(1)
#            PHASE(all) SLAW_LR(0.0039) ADAM_LR(1e-3) NUM_PARAMS(190000000)
set -uo pipefail
cd ~/projects/olmo-3dl
export HF_HOME=/data/huggingface TMPDIR=/data/training/tmp

MODEL="${MODEL:-olmo3_190M}"
STEPS="${STEPS:-900}"
EVAL_INTERVAL="${EVAL_INTERVAL:-300}"
SEEDS="${SEEDS:-0 1 2}"
GPU="${GPU:-1}"
PHASE="${PHASE:-all}"
SLAW_LR="${SLAW_LR:-0.0039}"     # Ai2 scaling law for N=190M, cosine (no WSD halving)
ADAM_LR="${ADAM_LR:-1e-3}"       # same LR as the AdamW baseline (drop-in swap sub-arm)
NUM_PARAMS="${NUM_PARAMS:-190000000}"
TR=/data/training/olmo-3dl/venv/bin/torchrun
LOGDIR=/data/training/olmo-3dl/muon-logs
mkdir -p "$LOGDIR"

# run <run-name> <extra-args...> : one seeded run under the GPU lock, logged.
run_one() {
  local run="$1"; shift
  echo "$(date -u +%FT%TZ) --- starting $run ---"
  CUDA_VISIBLE_DEVICES="$GPU" GPU_WHO=claude-olmo3dl bash scripts/gpu_run.sh \
    "muon-arm $run ($STEPS steps)" \
    "$TR" --nproc-per-node=1 bench/train_olmo3.py "$run" \
    --model-factory "$MODEL" --attn-backend torch \
    --max-steps "$STEPS" --warmup-steps 100 --downstream --eval-interval "$EVAL_INTERVAL" \
    "$@" \
    > "$LOGDIR/${run}.log" 2>&1
  echo "$(date -u +%FT%TZ) --- finished $run (exit $?) ---"
}

echo "$(date -u +%FT%TZ) === MUON ARM: phase=$PHASE model=$MODEL steps=$STEPS seeds=[$SEEDS] gpu=$GPU ==="

if [ "$PHASE" = "base" ] || [ "$PHASE" = "all" ]; then
  echo "$(date -u +%FT%TZ) === PHASE base: AdamW baseline on olmo_core 2.5.0 ==="
  for s in $SEEDS; do
    run_one "base25-${MODEL}-s${s}" --optimizer adamw --seed "$s"
  done
fi

if [ "$PHASE" = "muon" ] || [ "$PHASE" = "all" ]; then
  echo "$(date -u +%FT%TZ) === PHASE muon: scaling-law LR ($SLAW_LR) ==="
  for s in $SEEDS; do
    run_one "muon-slaw-${MODEL}-s${s}" \
      --optimizer muon --muon-lr "$SLAW_LR" --muon-num-params "$NUM_PARAMS" --seed "$s"
  done
  echo "$(date -u +%FT%TZ) === PHASE muon: AdamW-matched LR ($ADAM_LR) ==="
  for s in $SEEDS; do
    run_one "muon-adamlr-${MODEL}-s${s}" \
      --optimizer muon --muon-lr "$ADAM_LR" --muon-num-params "$NUM_PARAMS" --seed "$s"
  done
fi

echo "$(date -u +%FT%TZ) === MUON ARM (phase=$PHASE) DONE ==="
