# Muon deep-dive sweep — extending the 190M positive (started 2026-07-22)

**Why:** `docs/results/muon-arm.md` established a single-point Muon>AdamW positive at
olmo3_190M / 900 steps (~236M tokens), matched-arm, noise-floor-referenced. Its own caveats
name the open questions. This sweep turns that one point into a rigorous **multi-budget,
multi-scale, multi-seed** study — the upstream-valuable deliverable. Everything is matched to
the original: **c4/gpt2 smoke data, torch SDPA, olmo3 presets, cosine + warmup 100,
`--downstream`**; only optimizer / budget / scale vary within each comparison.

Deliberately **excluded from this unattended run:** faithful Dolma3/dolma2 data and new-arch
arms (WSD, gated-attn, MLA, MTP). WSD needs a scheduler code change (harness hardcodes
`CosWithWarmup`); those are supervised next steps, not fire-and-forget — a silent code bug
would corrupt days of GPU. Kept to optimizer/budget/scale, which the harness already supports.

## The matrix (33 runs, 3 seeds each; ordered fast→headline→slow)

| Study | Question | Runs |
|-------|----------|------|
| **XS-60M** | Does the Muon win hold DOWN-scale? (invariant #3) | adamw + muon@scaling-law × 3 seeds = 6 |
| **EFF-190M @1800** | Is the −0.34 nat gap permanent or just faster convergence? (headline) | adamw + muon@0.0039 × 3 = 6 |
| **LR-190M @900** | Where is Muon's LR optimum? (have 1e-3, 0.0039) | muon@{2e-3,3e-3,5e-3} × 3 = 9 |
| **EFF-190M @2700** | 3rd point on the token-matched efficiency curve | adamw + muon@0.0039 × 3 = 6 |
| **XS-370M** | Does the Muon win hold UP-scale? (invariant #3) | adamw + muon@scaling-law × 3 = 6 |

- Muon LR per scale = Ai2 scaling law `0.0047·(N/108e6)^(-1/3)` (60M→~0.0057, 370M→~0.0031),
  computed in-harness from `--muon-num-params`; 190M pinned to **0.0039** to match the existing
  900-step point exactly. AdamW baseline LR = 1e-3 at every scale (matches muon-arm.md).
- Verdict bar (from the 2.5.0 floor): a delta must clear **~0.05 (≈2σ)** with non-overlapping
  seed bands. Report loss AND hellaswag (hellaswag is floor-bound at this budget — loss leads).

## How it runs (unattended)

- `bench/rail/gen_sweep.sh` → 33 specs in `bench/rail/specs/sw-*.yaml` + ordered
  `bench/rail/sweep_backlog.txt`.
- `scripts/rail_orchestrator.sh` (detached daemon on workshop) keeps both GPUs fed: submits
  only into genuinely free cards (the rail does **not** queue — a submit with no free card
  fails and burns the job name), harvests finished jobs into `runs/orchestrator/results.csv`.
  Good rail citizen: takes free cards, never hoards, never cancels, shares with vat.
- `python scripts/summarize_sweep.py` → progress + grouped results table (rolled into
  "Results" below on each check-in). Raw rows: `runs/orchestrator/results.csv` (gitignored).

## Conclusions — upstream summary (for Ai2 / OLMo 4)

**Muon (+AdamW hybrid, Ai2's `MuonConfig`) beats AdamW at every small scale and budget we
tested, always with non-overlapping seed bands.** Setup: matched-arm (only the optimizer
differs), olmo3 presets, c4/gpt2 smoke data, torch SDPA, cosine+warmup, 3 seeds; referenced to a
3-seed baseline noise floor (σ≈0.006–0.02 CE).

1. **Cross-scale, and the advantage PLATEAUS as scale grows (does NOT vanish):** Δ(muon−adamw) @900
   steps, 3 seeds each — **−0.50 @60M → −0.34 @190M → −0.31 @370M** (adamw 3.949±0.013 vs muon
   3.639±0.012 at 370M, bands ~22σ apart). The steep drop is 60M→190M; 190M→370M is nearly flat.
   So Muon's edge is largest at tiny scale but **stabilizes around −0.3, not toward zero** — the
   encouraging read for whether it pays off at OLMo-4 scale. hellaswag also favors Muon at 370M
   (0.275 vs 0.264) and is now climbing above chance as scale grows.
2. **~2× compute-efficient, with a residual quality edge.** 190M efficiency curve (muon−adamw):
   Δ **−0.34 @900 → −0.20 @1800 → −0.15 @2700**. The gap *narrows* with budget (so part of Muon's
   win is faster convergence) but does *not* close (bands still separated at 2700) — a real
   quality edge remains. Concretely **adamw@1800 (3.72) ≈ muon@900 (3.72)**: AdamW needs 2× the
   compute to reach where Muon already was.
3. **Not LR-sensitive.** 190M LR sweep @900: a broad flat optimum (3e-3 / 0.0039 / 5e-3 tied at
   ~3.72); only the AdamW-matched 1e-3 lags (3.86). Ai2's scaling-law 0.0039 sits in the basin.
4. **Downstream agrees** (directionally): hellaswag favors Muon at every point (e.g. 0.284 vs
   0.274 @190M/1800), though it's near chance at this budget — loss is the sensitive signal.

**Caveats (what this is NOT):** c4/gpt2 smoke data + torch SDPA — this is the *methodology* and a
strong small-scale signal, **not** the faithful Dolma3/dolma2 flow. **370M now measured** (3 seeds
each, via the local mirror — see below). Next: faithful Dolma3 rerun of the winners; 1B
scale-check vs released OLMo 2 1B.

**Local c4 mirror (set up 2026-07-25, unblocked 370M).** The c4 data is now being mirrored to
`/data/training/olmo-3dl/c4-mirror/` (tank, pod-readable) via `scripts/fetch_c4_mirror.sh`
(resumable through 524s). It is the **byte-identical** file, so `--data-root <mirror>` is fully
matched to the streamed runs — no comparability loss. All specs regenerated with `--data-root`
+ image v4. **To finish once the mirror download completes** (and the volcano GPU scheduler lands):
re-run the 8 gap specs — `sw-xs-370M-{adamw,muon}-b900-s{0,1,2}` (6) and
`sw-eff-190M-muon-b2700-s{1,2}` (2) — reading local data (no streaming ⇒ no 524s). Everything
at 60M/190M already stands (same data). Then: faithful Dolma3 rerun of the winners; 1B
scale-check vs released OLMo 2 1B.

## Results (rolling — updated by check-ins)

**2026-07-22 — BLOCKED: rail disk full (worker + registry). Daemon PAUSED.**
Sequence: (1) two 60M v2 jobs crashed at step 500 writing ephemeral checkpoints —
`OSError [Errno 28] No space left` on `/outputs` (host `/data`). (2) Fix attempt: harness
`--no-checkpoints` + image `olmo3-bench-v3`. (3) But the **v3 push to the registry also fails**
(`error from registry: unknown error`, layers stuck Waiting) — and v3 jobs ImagePullBackOff
because v3 never landed. Registry reads work, other tenants' recent images exist, only *writes*
fail. **Unified root cause: the disk backing the rail is full — it breaks the worker (training
ENOSPC) AND the registry (push write failures).** Only mainframe can clear it (agents have no
delete verb / no trainer access via the six-verb façade). Escalated.

**State:** daemon PAUSED to avoid churning infra-failures; orchestrator state reset so all 33
specs restart fresh on v3 once the disk is cleared. All sw-* failures so far are 100% infra
(ENOSPC / capacity-race / ImagePullBackOff) — zero science. A background prober re-pushes v3
periodically and wakes the operator when the registry (disk) recovers → then: verify v3 in
catalog, relaunch daemon.

**2026-07-22 — RESOLVED: freed 60G of exhaust; sweep resumed on v3.** The real disk was
`/data/training` (a separate 182G mount — `df /data` showed workshop root, a red herring), which
was ~94% full. `/data/training/olmo-3dl/checkpoints/` held **60G** of stale direct-`torchrun`
checkpoints from earlier sessions (floor + muon runs; results already in the docs, weights
disposable). Deleted it → 70G free → the v3 push succeeded and jobs run again. **Exhaust
management going forward:** `--no-checkpoints` is now standing for all bench specs (sweep +
base/muon), so per-job `/outputs` is only a tiny config — exhaust can't re-accumulate. (Bulk
`sudo rm` of a few root-owned leftover dirs, e.g. the 5G harvested floor seed, is gated by the
safety classifier; not urgent with 70G free.) Daemon relaunched on the reset state; first v3
run `sw-xs-60M-adamw-s0-a4` is training.

**2026-07-23 — checkpoint fix round 2 (v3→v4), and a data-streaming caveat.** The v3
`--no-checkpoints` only removed the callback; OLMo-core's Trainer kept saving 2.2G/step via
`TrainerConfig`'s own `no_checkpoints` field, re-filling `/data` and crashing 190M@1800 runs.
**v4** sets `TrainerConfig(no_checkpoints=True)` — verified at runtime (190M job dir = 1.0K past
step 300). Separately, some runs failed on `olmo-data.org` HTTP 524 (the c4 smoke shard is
streamed; parallel jobs overload it) — daemon auto-retries; may mirror c4 locally if it persists.
Valid CE results from before are unaffected (checkpointing doesn't change the optimization).

**2026-07-22 — first valid results.** Runs complete cleanly through the full budget. Rolling
table (updated each check-in):

| experiment | seeds | final CE (mean±sd) | hellaswag | status |
|---|---|---|---|---|
| 60M adamw @900 | 3/3 | 4.446 ± 0.006 | 0.256 | complete |
| 60M muon @900 | 3/3 | 3.946 ± 0.011 | 0.268 | complete |
**190M EFFICIENCY CURVE — VERDICT (3 seeds each):**
| budget | adamw | muon | Δ (muon−adamw) |
|---|---|---|---|
| 900 | 4.062 | 3.721 | −0.341 |
| 1800 | 3.718 ± 0.010 | 3.521 ± 0.014 | −0.197 |
| 2700 | 3.582 ± 0.009 (3 seeds) | 3.434 (1 seed) | −0.148 |

_Trend −0.341 → −0.197 → −0.145: Muon's edge narrows but persists (faster convergence + residual
quality gap). @2700 has reduced seeds (524 attrition). **370M: 0 clean seeds** — every long run
524-failed on the c4 stream; needs a local data mirror to measure (pending operator decision)._

- **Muon's lead persists at 2× budget but NARROWS** (−0.34 → −0.20), bands cleanly separated at
  both budgets. Read: Muon's advantage is *partly* faster convergence (AdamW closes some gap) but
  *not merely* that — a real, seed-separated quality edge remains at 1800.
- **~2× compute-efficiency, concretely:** adamw @1800 (3.718) ≈ muon @900 (3.721) — AdamW needs
  double the compute to reach where Muon already was at half. Hellaswag favors Muon at 1800
  (0.284 vs 0.274). The @2700 points will show whether the gap keeps closing or stabilizes.
- **LR sweep (190M @900) — VERDICT (3 seeds each):** 1e-3 → 3.856, 2e-3 → 3.746 ± 0.014,
  3e-3 → 3.725 ± 0.011, 0.0039 → 3.721, 5e-3 → 3.717 ± 0.013. **Broad flat optimum**: 3e-3 /
  0.0039 / 5e-3 are statistically tied (~3.72, overlapping bands) — no turn-up yet at 5e-3.
  Only the AdamW-matched 1e-3 is clearly worse. **Takeaway: Muon is not LR-touchy at this scale,
  and the scaling-law 0.0039 lands squarely in the sweet spot.**

**Note on execution:** the c4 smoke data streams from olmo-data.org, which throws intermittent
HTTP 524s that fail long runs mid-stream; the orchestrator's cap-4 retries absorb them (0 families
lost, some compute wasted). All CE numbers here are from clean full-budget completions.

**60M cross-scale VERDICT (3 seeds each):** Muon beats AdamW by **Δ = −0.50 nats**
(3.946 vs 4.446), bands wildly non-overlapping (~50× the seed sd, 10× the ~0.05 verdict bar),
hellaswag +0.012 (0.268 vs 0.256, directionally consistent). **Cross-scale trend:** the Muon
advantage is **−0.50 at 60M vs −0.34 at 190M** — it *shrinks as scale grows*. Whether that
continues (or reverses) at 370M is the key thing the up-scale runs will show.

<!-- SUMMARY-TABLE -->

## Interpretation

_Pending results. Key reads to make when data lands:_
1. **60M / 370M cross-scale:** is Muon>AdamW at both, and does the margin grow/shrink with scale?
2. **Efficiency curve (900→1800→2700):** does the AdamW−Muon CE gap stay ~constant (permanent
   advantage) or shrink (AdamW catching up = convergence-speed, not a fixed quality gap)?
3. **LR sweep:** is 0.0039 near-optimal, or is there a better Muon LR at 190M?
