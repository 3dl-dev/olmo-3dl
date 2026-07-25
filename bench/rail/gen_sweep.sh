#!/usr/bin/env bash
# Generate the MUON DEEP-DIVE sweep: extend the single-point 190M Muon positive
# (docs/results/muon-arm.md) into a rigorous multi-budget, multi-scale, multi-seed
# study. Everything matched to the existing result: c4/gpt2 smoke data, torch SDPA,
# olmo3 presets, cosine schedule, warmup 100, --downstream. ONLY the optimizer / budget
# / scale vary — the matched-arm contract holds within every comparison.
#
# Emits one declarative rail spec per run into specs/ (sw-*.yaml) and an ORDERED backlog
# (sweep_backlog.txt) the orchestrator drains top-down. Fast/cheap + highest-value runs
# are ordered first so early results are reviewable quickly.
#
# Usage:  bench/rail/gen_sweep.sh
# Then:   scripts/rail_orchestrator.sh   (feeds the rail, harvests results)
set -euo pipefail
cd "$(dirname "$0")"
OUT=specs; mkdir -p "$OUT"
BACKLOG=sweep_backlog.txt; : > "$BACKLOG"

IMAGE="${IMAGE:-olmo3-bench-v4}"          # v4 = TrainerConfig(no_checkpoints=True): the REAL disable (removing the callback left
                                          # with ephemeral checkpoints and crashed on ENOSPC).
COMMON="--attn-backend torch --warmup-steps 100 --downstream --eval-interval 300 --no-checkpoints --data-root /data/training/olmo-3dl/c4-mirror"

emit() {  # emit <name> <extra-args...>
  local name="$1"; shift
  cat > "$OUT/${name}.yaml" <<EOF
name: ${name}
gpus: 1
image: ${IMAGE}
outputs: ${name}
command: python /opt/olmo-3dl/bench/train_olmo3.py ${name} ${COMMON} $* --save-folder /outputs
EOF
  echo "bench/rail/${OUT}/${name}.yaml" >> "$BACKLOG"   # repo-root-relative (orchestrator resolves from $REPO)
}

SEEDS="0 1 2"

# --- Wave 1: cross-scale at 60M, 900 steps (FAST ~45min; quick cross-scale signal) ------
# Invariant #3: does the Muon win hold at a smaller scale? adamw@1e-3 vs muon@scaling-law.
for s in $SEEDS; do emit "sw-xs-60M-adamw-b900-s$s"  --model-factory olmo3_60M  --optimizer adamw --lr 1e-3 --max-steps 900 --seed $s; done
for s in $SEEDS; do emit "sw-xs-60M-muon-b900-s$s"   --model-factory olmo3_60M  --optimizer muon  --muon-num-params 60000000  --max-steps 900 --seed $s; done

# --- Wave 2: 190M efficiency curve @1800 steps (HEADLINE: is the gap permanent?) --------
# Matches the existing 900-step point exactly (muon-lr 0.0039) but at 2x budget.
for s in $SEEDS; do emit "sw-eff-190M-adamw-b1800-s$s" --model-factory olmo3_190M --optimizer adamw --lr 1e-3 --max-steps 1800 --seed $s; done
for s in $SEEDS; do emit "sw-eff-190M-muon-b1800-s$s"  --model-factory olmo3_190M --optimizer muon  --muon-lr 0.0039 --muon-num-params 190000000 --max-steps 1800 --seed $s; done

# --- Wave 3: 190M Muon LR sweep @900 (characterize the optimum; have 1e-3 + 0.0039) -----
for s in $SEEDS; do emit "sw-lr-190M-muon2e3-b900-s$s" --model-factory olmo3_190M --optimizer muon --muon-lr 2e-3 --muon-num-params 190000000 --max-steps 900 --seed $s; done
for s in $SEEDS; do emit "sw-lr-190M-muon3e3-b900-s$s" --model-factory olmo3_190M --optimizer muon --muon-lr 3e-3 --muon-num-params 190000000 --max-steps 900 --seed $s; done
for s in $SEEDS; do emit "sw-lr-190M-muon5e3-b900-s$s" --model-factory olmo3_190M --optimizer muon --muon-lr 5e-3 --muon-num-params 190000000 --max-steps 900 --seed $s; done

# --- Wave 4: 190M efficiency curve @2700 steps (3rd point on the token-matched curve) ---
for s in $SEEDS; do emit "sw-eff-190M-adamw-b2700-s$s" --model-factory olmo3_190M --optimizer adamw --lr 1e-3 --max-steps 2700 --seed $s; done
for s in $SEEDS; do emit "sw-eff-190M-muon-b2700-s$s"  --model-factory olmo3_190M --optimizer muon  --muon-lr 0.0039 --muon-num-params 190000000 --max-steps 2700 --seed $s; done

# --- Wave 5: cross-scale at 370M, 900 steps (SLOW ~5-6h; smaller microbatch for headroom) -
# Scale-check the Muon win upward. rank-microbatch 4096 to avoid OOM on the 20GB A4500.
for s in $SEEDS; do emit "sw-xs-370M-adamw-b900-s$s" --model-factory olmo3_370M --optimizer adamw --lr 1e-3 --rank-microbatch-size 4096 --max-steps 900 --seed $s; done
for s in $SEEDS; do emit "sw-xs-370M-muon-b900-s$s"  --model-factory olmo3_370M --optimizer muon  --muon-num-params 370000000 --rank-microbatch-size 4096 --max-steps 900 --seed $s; done

n=$(wc -l < "$BACKLOG")
echo "generated $n sweep specs in $OUT/ ; ordered backlog -> $BACKLOG"
