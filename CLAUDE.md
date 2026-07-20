# CLAUDE.md — olmo-3dl

> OS-level instructions inherited from `~/.claude/CLAUDE.md`. This file is project-specific.

## What this is

Port frontier-paper techniques ("arms") into the **real OLMo 3 training flow** at small
scale (60M–1B), measure matched baseline-vs-arm deltas with a proper noise floor, and
contribute findings (positive *and* negative) upstream to Ai2 for OLMo 4.

Read first: `docs/bench-plan.md` (candidate arms, build order, the low-end-OLMo finding,
the noise-floor discipline). Then `docs/gpu-coordination.md` before any GPU run.

## Invariants (checked every session)

- **Matched arms** — identical init / data order / seq-len / token budget across baseline
  and treatment; ONLY the technique differs. In `bench/train_olmo3.py` that is the single
  optimizer block; everything else is shared.
- **Noise floor before verdict** — ≥3 seeds of baseline; a delta must clear that band.
  Report loss AND downstream (hellaswag), never loss alone (2026 1-3B transfer lesson).
- **Faithful OLMo 3 flow** — use OLMo-core presets (`olmo3_*`) + the dolma2 tokenizer +
  Dolma 3 data for real runs. c4/gpt2 is smoke-test only.
- **Small-scale first** — 60M/190M for the science; 1B only to scale-check a winner
  (anchor against released OLMo 2 1B). Rent burst compute for a decisive 1B, don't grind
  it on one card.
- **Never write to the trainer's root fs** — `/` is ~full; weights/caches/tmp go to `/data`.

## Hardware

Shared trainer (trainer.lan == mainframe): gpu0 = RTX 3090 24GB, gpu1 = A4500 20GB.
Coordinate via the mkdir-lock convention — always launch through `scripts/gpu_run.sh`.
Baseline on one card, treatment on the other for a matched A/B.

## Source of truth

1. `docs/bench-plan.md` — the plan, arms, and disciplines.
2. This CLAUDE.md — operating rules.
3. Experiment results under `runs/` / checkpoints on `/data` — ground truth beats any prior
   conclusion; re-derive.

## Related

- Frontier survey + full arm rationale: session 2026-07-20 (see `docs/bench-plan.md` table).
- Sibling project `vat` — the "evolve a brain" initiative this detour spun out of; its
  `docs/design/vat-technique-retrofit.md` is the methodology template. VAT board item
  `vat-812` tracks the reverse flow (frontier primitives → VAT's search space).
