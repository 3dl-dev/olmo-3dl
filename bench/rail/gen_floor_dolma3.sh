#!/usr/bin/env bash
# GQA-baseline NOISE FLOOR on the faithful Dolma3 flow (olmo3dl-ea34). Mirrors
# gen_specs.sh's structure exactly, but on the real Dolma3 mirror + dolma2 tokenizer +
# olmo3-bench-v5 image (the same image the MLA verdict will run on) so this floor is a
# clean matched-arm reference for that verdict. --attn defaults to gqa in the harness
# (v5's gqa path is byte-identical to v4 — config-hash-verified in olmo3dl-ea3), so this
# is the byte-identical baseline; only --attn mla would differ for the treatment arm.
#
# DO NOT deviate from this budget/protocol — it is the noise floor the MLA verdict (da0)
# will reference verbatim. To build the MLA side of that comparison, copy this file,
# rename the JOBS/run-names (e.g. mla-dolma3-*), and change `--attn gqa` -> `--attn mla`
# (all other args — image, COMMON, MODEL per scale, seeds — must stay identical).
#
# Usage:  bench/rail/gen_floor_dolma3.sh     # emits 6 specs (60M x3 seeds + 190M x3 seeds)
# Output: bench/rail/specs/floor-dolma3-*.yaml
set -euo pipefail
cd "$(dirname "$0")"
OUT=specs; mkdir -p "$OUT"

IMAGE="${IMAGE:-olmo3-bench-v5}"      # GQA is byte-identical v4<->v5 (code-only bump for MLA);
                                      # v5 is required so this floor matches the MLA verdict's image exactly.
GPUS="${GPUS:-1}"

# Matched-arm contract: same step budget as the Muon floor, real Dolma3 mirror (locked
# shard set from olmo3dl-5e7), dolma2 tokenizer, GQA attention arm, AdamW@1e-3 (the OLMo3
# default — the MLA verdict uses the same optimizer so attention is the only axis under test).
COMMON="--attn-backend torch --max-steps 900 --warmup-steps 100 --eval-interval 300 --optimizer adamw --lr 1e-3 --attn gqa --tokenizer dolma2 --data-root /data/huggingface/dolma3-mirror --data-glob common_crawl/religion/000000.npy common_crawl/religion/000001.npy --eval-glob common_crawl/religion/000002.npy --lm-eval --downstream --no-checkpoints"

# job = "run-name|model-factory seed" (arm/optimizer/data are identical across all 6 —
# only scale and seed vary, per the noise-floor discipline: 3 seeds per scale).
JOBS=(
 "floor-dolma3-60M-adamw-s0|olmo3_60M|0"
 "floor-dolma3-60M-adamw-s1|olmo3_60M|1"
 "floor-dolma3-60M-adamw-s2|olmo3_60M|2"
 "floor-dolma3-190M-adamw-s0|olmo3_190M|0"
 "floor-dolma3-190M-adamw-s1|olmo3_190M|1"
 "floor-dolma3-190M-adamw-s2|olmo3_190M|2"
)

for job in "${JOBS[@]}"; do
  IFS='|' read -r name model seed <<< "$job"
  # Pods start with PWD=/outputs (rw outputs mount); /data/huggingface is ro (mirror
  # already fetched there by olmo3dl-5e7). See docs/rail-migration.md.
  cat > "$OUT/${name}.yaml" <<EOF
name: ${name}
gpus: ${GPUS}
image: ${IMAGE}
outputs: ${name}
command: python /opt/olmo-3dl/bench/train_olmo3.py ${name} --model-factory ${model} ${COMMON} --seed ${seed} --save-folder /outputs
EOF
  echo "wrote $OUT/${name}.yaml"
done
echo "generated ${#JOBS[@]} specs in $OUT/"
