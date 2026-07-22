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

## Results (rolling — updated by check-ins)

_No harvested results yet. First to land will be the 60M cross-scale runs (~45 min each)._

<!-- SUMMARY-TABLE -->

## Interpretation

_Pending results. Key reads to make when data lands:_
1. **60M / 370M cross-scale:** is Muon>AdamW at both, and does the margin grow/shrink with scale?
2. **Efficiency curve (900→1800→2700):** does the AdamW−Muon CE gap stay ~constant (permanent
   advantage) or shrink (AdamW catching up = convergence-speed, not a fixed quality gap)?
3. **LR sweep:** is 0.0039 near-optimal, or is there a better Muon LR at 190M?
