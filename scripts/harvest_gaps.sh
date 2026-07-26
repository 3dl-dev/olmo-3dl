#!/usr/bin/env bash
# Harvest the 8 mirror-run gap jobs (370M x6 + muon@2700 x2) as they finish. Writes
# runs/orchestrator/mirror_results.csv. Rail queues/runs them; we just collect.
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=runs/orchestrator/mirror_results.csv
[ -s "$OUT" ] || echo "job,status,final_step,max_step,final_ce,hellaswag,ts" > "$OUT"
JOBS=(
 sw-xs-370M-adamw-b900-s1-m3 sw-xs-370M-adamw-b900-s2-m3
 sw-xs-370M-muon-b900-s0-m3  sw-xs-370M-muon-b900-s1-m3  sw-xs-370M-muon-b900-s2-m3
 sw-eff-190M-muon-b2700-s1-m3 sw-eff-190M-muon-b2700-s2-m3
)
term(){ case "$1" in succeeded|failed|error|cancelled) return 0;; *) return 1;; esac; }
for round in $(seq 1 400); do
  done=0
  for j in "${JOBS[@]}"; do
    grep -q "^$j," "$OUT" && { done=$((done+1)); continue; }
    st=$(gpu status "$j" 2>/dev/null | python3 -c 'import json,sys;print(json.load(sys.stdin)["status"])' 2>/dev/null || echo MISSING)
    if term "$st"; then
      log=$(gpu logs "$j" 2>/dev/null)
      ce=$(printf '%s\n' "$log"|grep -oP 'train/CE loss=\K[0-9.]+'|tail -5|awk '{s+=$1;n++}END{if(n)printf "%.4f",s/n;else print "NA"}')
      hs=$(printf '%s\n' "$log"|grep -oP 'hellaswag \(length-normalized accuracy\)=\K[0-9.]+'|tail -1); [ -z "$hs" ]&&hs=NA
      stp=$(printf '%s\n' "$log"|grep -oP 'step=\K[0-9]+(?=/900|/2700)'|tail -1); [ -z "$stp" ]&&stp=NA
      mx=$(printf '%s\n' "$log"|grep -oP 'step=[0-9]+/\K[0-9]+'|tail -1); [ -z "$mx" ]&&mx=NA
      echo "$j,$st,$stp,$mx,$ce,$hs,$(date -u +%FT%TZ)" >> "$OUT"
      done=$((done+1))
    fi
  done
  [ "$done" -ge "${#JOBS[@]}" ] && { echo "ALL 8 GAP JOBS DONE" >> "$OUT.log"; break; }
  sleep 180
done
