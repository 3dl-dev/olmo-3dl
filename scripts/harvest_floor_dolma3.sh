#!/usr/bin/env bash
# Harvest the 6 GQA-baseline Dolma3 noise-floor jobs (olmo3dl-ea34) as they finish.
# Same pattern as harvest_gaps.sh. Writes runs/orchestrator/floor_dolma3_results.csv.
# NOTE: floor-dolma3-60M-adamw-s1 was resubmitted as floor-dolma3-60M-adamw-s1-a2 (the
# original submit accidentally used default priority/submitter; cancelled while still
# queued and resubmitted correctly under a fresh name per the "burned name" rule).
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/orchestrator/floor_dolma3_results.csv
mkdir -p runs/orchestrator
[ -s "$OUT" ] || echo "job,status,final_step,max_step,final_ce,heldout_ce,hellaswag,ts" > "$OUT"
JOBS=(
 floor-dolma3-60M-adamw-s0 floor-dolma3-60M-adamw-s1-a2 floor-dolma3-60M-adamw-s2
 floor-dolma3-190M-adamw-s0 floor-dolma3-190M-adamw-s1 floor-dolma3-190M-adamw-s2
)
term(){ case "$1" in succeeded|failed|error|cancelled) return 0;; *) return 1;; esac; }
for round in $(seq 1 400); do
  done=0
  for j in "${JOBS[@]}"; do
    if grep -q "^$j," "$OUT"; then done=$((done+1)); continue; fi
    st=$(gpu status "$j" 2>/dev/null | python3 -c 'import json,sys;print(json.load(sys.stdin)["status"])' 2>/dev/null || echo MISSING)
    if term "$st"; then
      log=$(gpu logs "$j" 2>/dev/null)
      ce=$(printf '%s\n' "$log"|grep -oP 'train/CE loss=\K[0-9.]+'|tail -5|awk '{s+=$1;n++}END{if(n)printf "%.4f",s/n;else print "NA"}')
      hce=$(printf '%s\n' "$log"|grep -oP 'heldout/CE loss=\K[0-9.]+'|tail -1); [ -z "$hce" ]&&hce=NA
      hs=$(printf '%s\n' "$log"|grep -oP 'hellaswag \(length-normalized accuracy\)=\K[0-9.]+'|tail -1); [ -z "$hs" ]&&hs=NA
      stp=$(printf '%s\n' "$log"|grep -oP 'step=\K[0-9]+(?=/900)'|tail -1); [ -z "$stp" ]&&stp=NA
      mx=$(printf '%s\n' "$log"|grep -oP 'step=[0-9]+/\K[0-9]+'|tail -1); [ -z "$mx" ]&&mx=NA
      echo "$j,$st,$stp,$mx,$ce,$hce,$hs,$(date -u +%FT%TZ)" >> "$OUT"
      echo "HARVESTED $j status=$st ce=$ce heldout_ce=$hce hellaswag=$hs"
      done=$((done+1))
    fi
  done
  [ "$done" -ge "${#JOBS[@]}" ] && { echo "ALL 6 FLOOR-DOLMA3 JOBS DONE"; break; }
  sleep 60
done
