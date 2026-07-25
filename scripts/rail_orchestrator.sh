#!/usr/bin/env bash
# olmo-3dl rail orchestrator — keep the GPUs busy with the sweep backlog, unattended.
#
# THE RAIL DOES NOT QUEUE. `gpu submit` when all cards are busy FAILS
# ("insufficient free GPUs") AND burns the job name (name = permanent identity). So we:
#   * submit ONLY into genuinely free cards: free = TOTAL_CARDS - (cluster-wide
#     non-terminal jobs, incl. other agents' — read from `gpu status`);
#   * give each (re)try a monotonic `-aN` name suffix so a burned name never wedges a seed.
#
# Each cycle:
#   1. `gpu status` (the ONLY rail introspection — never kubectl).
#   2. HARVEST my finished jobs -> results.csv (final CE = mean last 5 train/CE loss,
#      hellaswag len-norm acc).
#   3. FEED: while free>=1 and backlog has un-submitted specs -> `gpu submit -name <uniq>`.
#   4. Exit when backlog drained (all specs submitted-ok or DEAD) AND no live jobs of mine.
#
# HARD RULES (operator directives):
#   * NEVER `gpu cancel`. This script only ever submits.
#   * Act only on jobs WE launched (tracked in submitted.tsv). Other agents' jobs (e.g. vat)
#     are read-only context for the free-card count — we take free cards, we never hoard.
#   * Six-verb `gpu` contract only. No kubectl.
#
# Resumable: re-running picks up from submitted.tsv / results.csv. Backlog =
# bench/rail/sweep_backlog.txt (ordered, repo-root-relative spec paths).
set -uo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
BACKLOG="$REPO/bench/rail/sweep_backlog.txt"
STATE="$REPO/runs/orchestrator"; mkdir -p "$STATE"
SUBMITTED="$STATE/submitted.tsv"     # logical<TAB>jobname<TAB>specpath<TAB>epoch (successful submits)
ATTEMPTS="$STATE/attempts.log"       # one line per submit ATTEMPT: specpath
RESULTS="$STATE/results.csv"
HARVESTED="$STATE/harvested.txt"     # jobnames already harvested
DEAD="$STATE/failed_submit.txt"      # specpaths given up on (real errors, >=MAX_TRIES)
RETRYLOG="$STATE/train_retries.log"  # one line per training-failure retry of a specpath
LOG="$STATE/orchestrator.log"
HEARTBEAT="$STATE/heartbeat"
STATUSMAP="$STATE/.statusmap"

TOTAL_CARDS="${TOTAL_CARDS:-2}"
INTERVAL="${INTERVAL:-120}"
MAX_TRIES="${MAX_TRIES:-6}"          # give-up threshold for REAL (non-capacity) submit errors
TRAIN_RETRY_CAP="${TRAIN_RETRY_CAP:-2}"  # re-run a job that FAILED during training up to N times.
# Lowered 4->2: the LONG runs (@2700, 370M) reliably hit olmo-data.org 524s, so 5x retries just
# burned ~45h/seed for coin-flips. Fail fast to whatever seed-band lands (usually 1-2) instead of
# wasting days. Short runs still complete 3/3. See docs/results/muon-deep-dive.md.

touch "$SUBMITTED" "$ATTEMPTS" "$HARVESTED" "$DEAD" "$RETRYLOG"
[ -s "$RESULTS" ] || echo "name,status,final_step,max_step,final_ce,hellaswag_lnacc,harvested_at" > "$RESULTS"

log(){ echo "$(date -u +%FT%TZ) $*" >> "$LOG"; }
term_status(){ case "$1" in succeeded|failed|error|canceled|cancelled) return 0;; *) return 1;; esac; }

refresh_status(){
  gpu status 2>/dev/null > "$STATE/.status.json" || return 1
  python3 - "$STATE/.status.json" > "$STATUSMAP" <<'PY'
import json,sys
try: d=json.load(open(sys.argv[1]))
except Exception: sys.exit(0)
for j in d: print(f"{j.get('name','')}\t{j.get('status','')}")
PY
}
status_of(){ awk -F'\t' -v n="$1" '$1==n{print $2; f=1} END{if(!f)print "MISSING"}' "$STATUSMAP" | head -1; }
# cluster-wide occupancy: every non-terminal job holds (or is acquiring) a card.
occupied(){ awk -F'\t' '$2!="" && $2!="succeeded" && $2!="failed" && $2!="error" && $2!="canceled" && $2!="cancelled"{c++} END{print c+0}' "$STATUSMAP"; }
# live jobs that are NOT ours (mine = names starting sw- or base25-). Used to RESERVE a
# card for other tenants (vat, ...) while the rail lacks server-side queueing — so another
# agent can always land a submit instead of racing us and burning a job name.
others_live(){ awk -F'\t' '$2!="" && $2!="succeeded" && $2!="failed" && $2!="error" && $2!="canceled" && $2!="cancelled" && $1 !~ /^(sw-|base25-)/{c++} END{print c+0}' "$STATUSMAP"; }

harvest(){  # harvest <logical> <jobname> <status>
  local logical="$1" job="$2" st="$3" logs ce hs step maxstep
  logs="$(gpu logs "$job" 2>/dev/null)"
  ce="$(printf '%s\n' "$logs" | grep -oP 'train/CE loss=\K[0-9.]+' | tail -5 | awk '{s+=$1;n++} END{if(n)printf "%.4f",s/n; else print "NA"}')"
  hs="$(printf '%s\n' "$logs" | grep -oP 'hellaswag \(length-normalized accuracy\)=\K[0-9.]+' | tail -1)"; [ -z "$hs" ] && hs="NA"
  step="$(printf '%s\n' "$logs" | grep -oP 'step=\K[0-9]+(?=/[0-9]+)' | tail -1)"; [ -z "$step" ] && step="NA"
  maxstep="$(printf '%s\n' "$logs" | grep -oP 'step=[0-9]+/\K[0-9]+' | tail -1)"; [ -z "$maxstep" ] && maxstep="NA"
  echo "$logical,$st,$step,$maxstep,$ce,$hs,$(date -u +%FT%TZ)" >> "$RESULTS"
  echo "$job" >> "$HARVESTED"
  log "HARVEST $logical ($job) status=$st step=$step/$maxstep final_ce=$ce hellaswag=$hs"
}

spec_done(){ awk -F'\t' -v s="$1" '$3==s{f=1} END{exit !f}' "$SUBMITTED"; }   # successfully submitted?

log "orchestrator START (total_cards=$TOTAL_CARDS interval=${INTERVAL}s max_tries=$MAX_TRIES)"

while true; do
  date -u +%FT%TZ > "$HEARTBEAT"
  if ! refresh_status; then log "WARN gpu status failed; backing off"; sleep "$INTERVAL"; continue; fi

  # 1) HARVEST finished jobs; auto-retry ones that FAILED during training (infra blips like
  #    ENOSPC) up to TRAIN_RETRY_CAP by re-queuing the spec (feeder resubmits with a new -aN name).
  requeue=""
  while IFS=$'\t' read -r logical job spec epoch; do
    [ -z "$job" ] && continue
    grep -qxF "$job" "$HARVESTED" && continue
    st="$(status_of "$job")"
    term_status "$st" || continue
    harvest "$logical" "$job" "$st"
    if [ "$st" = "failed" ] || [ "$st" = "error" ]; then
      r="$(grep -cxF "$spec" "$RETRYLOG")"
      if [ "$r" -lt "$TRAIN_RETRY_CAP" ]; then
        echo "$spec" >> "$RETRYLOG"; requeue="$requeue$spec"$'\n'
        log "REQUEUE $logical (training $st, retry $((r+1))/$TRAIN_RETRY_CAP)"
      else
        log "GAVEUP $logical — failed training $((r+1))x, not retrying"
      fi
    fi
  done < "$SUBMITTED"
  # remove requeued specs' successful-submit rows so the feeder re-picks them
  if [ -n "$requeue" ]; then
    printf '%s' "$requeue" | while IFS= read -r sp; do
      [ -z "$sp" ] && continue
      awk -F'\t' -v s="$sp" '$3!=s' "$SUBMITTED" > "$SUBMITTED.tmp" && mv "$SUBMITTED.tmp" "$SUBMITTED"
    done
  fi

  # 2) How many cards may I fill this cycle?
  #    actual free = total - all live jobs; but RESERVE 1 for others if any non-mine job is
  #    live (good-citizen sharing until the rail queues). I never take the last card from a
  #    tenant that's already active; when the cluster is otherwise idle I use both.
  occ="$(occupied)"; lo="$(others_live)"; mine_now=$(( occ - lo ))
  reserve=0; [ "$lo" -ge 1 ] && reserve=1
  actual_free=$(( TOTAL_CARDS - occ )); [ "$actual_free" -lt 0 ] && actual_free=0
  allowed=$(( TOTAL_CARDS - reserve - mine_now )); [ "$allowed" -lt 0 ] && allowed=0
  free=$actual_free; [ "$allowed" -lt "$free" ] && free=$allowed

  # 3) FEED my allotted cards from the ordered backlog
  while [ "$free" -ge 1 ]; do
    spec=""
    while IFS= read -r sp; do
      [ -z "$sp" ] && continue
      spec_done "$sp" && continue
      grep -qxF "$sp" "$DEAD" && continue
      spec="$sp"; break
    done < "$BACKLOG"
    [ -z "$spec" ] && break                                   # backlog exhausted
    base="$(basename "$spec" .yaml)"
    n="$(grep -cxF "$spec" "$ATTEMPTS")"                       # prior attempts
    job="$base"; [ "$n" -gt 0 ] && job="${base}-a$((n+1))"
    echo "$spec" >> "$ATTEMPTS"
    out="$(gpu submit -spec "$REPO/$spec" -name "$job" 2>&1)"; rc=$?
    if [ $rc -eq 0 ] && printf '%s' "$out" | grep -q '"status"'; then
      printf '%s\t%s\t%s\t%s\n' "$base" "$job" "$spec" "$(date +%s)" >> "$SUBMITTED"
      free=$((free-1)); log "SUBMIT $job  (free now $free)"
    elif printf '%s' "$out" | grep -qi 'insufficient free GPUs'; then
      log "WARN capacity race on $job — no free card; wait"; free=0; break   # real free is 0
    elif printf '%s' "$out" | grep -qi 'already exists'; then
      log "WARN name $job existed; will retry with higher suffix"; continue  # suffix bumps next pick
    else
      log "WARN submit error for $job: $(printf '%s' "$out" | tail -1)"
      [ "$((n+1))" -ge "$MAX_TRIES" ] && { echo "$spec" >> "$DEAD"; log "DEAD giving up on $base after $((n+1)) tries"; }
      continue                                                 # skip broken spec, fill card with next
    fi
  done

  # 4) DONE? no un-submitted specs remain and none of my jobs are still live
  remaining=0
  while IFS= read -r sp; do
    [ -z "$sp" ] && continue
    spec_done "$sp" && continue
    grep -qxF "$sp" "$DEAD" && continue
    remaining=$((remaining+1))
  done < "$BACKLOG"
  mine_live=0
  while IFS=$'\t' read -r logical job spec epoch; do
    [ -z "$job" ] && continue
    term_status "$(status_of "$job")" || mine_live=$((mine_live+1))
  done < "$SUBMITTED"
  if [ "$remaining" -eq 0 ] && [ "$mine_live" -eq 0 ]; then
    log "orchestrator DONE — backlog drained. Harvested $(($(wc -l < "$RESULTS")-1)) results."
    break
  fi

  sleep "$INTERVAL"
done
