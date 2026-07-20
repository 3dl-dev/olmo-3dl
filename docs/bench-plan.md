# olmo-3dl — bench plan & candidate arms

## What this project is

Port techniques ("arms") from frontier papers (DeepSeek et al.) into the **real OLMo 3
training flow** at small scale (60M–1B), measure matched baseline-vs-arm deltas, and
contribute the findings (positive *or* negative) upstream to Ai2 for OLMo 4. This is the
same matched-arm methodology drafted for the VAT/Pythia detour
(`vat/docs/design/vat-technique-retrofit.md`), pointed at a better vehicle (OLMo 3, which
Ai2 actively iterates) and a richer technique source.

## Does a low-end OLMo exist? (resolved)

**No released checkpoint** below OLMo 2 1B (OLMo 3 bottoms out at 7B). Pythia ships the
full 70M→12B ladder with 154 checkpoints — that's why the VAT detour used it. BUT the
OLMo-core trainer **ships the small architecture presets in code**: `olmo3_60M / 100M /
190M / 370M / 600M / 760M / 1B` (each = the OLMo 2 preset + OLMo 3 sliding-window
`[4096,4096,4096,-1]` + flash-attn-2, so faithful to the OLMo 3 architecture). Ai2 trains
tiny models internally (30M data-mix proxies) but doesn't release them.

**Conclusion:** we mint our own small OLMo from OLMo-core — which is the correct path for
matched-arm ablation anyway (you want shared init/data/optimizer, not a released final
checkpoint). Ladder: **olmo3_60M (≈Pythia-70M, smoke) → olmo3_190M (workhorse) →
olmo3_370M (scale-check) → olmo3_1B (decisive; anchor against released OLMo 2 1B)**.

## The load-bearing discipline (why the old harness was insufficient)

The 2026 replication *"Most Transformer Modifications Still Do Not Transfer at 1-3B"*
found only ~2/20 published mods survived multi-seed Bonferroni at 1.2B, and loss can move
2–3% while downstream drops 6–16 points. So the bench MUST have, before any technique:

1. **Multi-seed noise floor** — ≥3 seeds of baseline; an arm's delta must clear that band.
   (`bench/train_olmo3.py --seed {0,1,2}` — seed drives both init and data order.)
2. **Downstream eval, not just loss** — hellaswag + held-out LM loss are wired in the bench
   (from OLMo-core's example). Do not disable them for real runs.
3. **Cross-scale stability** — a 60M/190M win that breaks or vanishes at 1B is a fail.
4. **Matched arms** — identical init / data order / seq-len / token budget; ONLY the
   technique differs. The baseline AdamW block in `train_olmo3.py` is the one thing each
   arm swaps.

The scarce, upstream-valuable deliverable is a rigorous result **with a noise floor** —
including clean negatives.

## Candidate arms (ranked; full rationale in the frontier survey, session 2026-07-20)

| # | Arm | Why it can show at ≤1B | Hardware | Status |
|---|-----|------------------------|----------|--------|
| 1 | **Muon (+AdamW hybrid) optimizer** | ~2× compute-eff vs AdamW, dense, small-scale validated; OLMo uses AdamW | Best — memory-light | **lead** |
| 2 | **WSD vs cosine schedule** | matches/beats cosine; OLMo's mid/long stages ARE decay-phase injections | Excellent | #2 |
| 3 | **MLA vs GQA quality A/B** | DS-V2 ablations MLA≥MHA>GQA; input to OLMo-MoE | Good | crowded; do carefully |
| 4 | **Gated attention** (Qwen, NeurIPS'25) | stability/LR-tolerance; but noise-floor paper flags it non-sig at 1.2B | Excellent | scale-dependent |
| 5 | **MTP** (DeepSeek V3) | likely a clean NEGATIVE sub-1B dense (NTP>MTP w/o curriculum) | Good | science-value negative |
| — | Aux-loss-free balancing, DeepSeekMoE experts | MoE-only — **hold for OLMo-MoE (2026)** | needs MoE substrate | parked |

Not gaps (OLMo already does): QK-norm, post/reordered-norm, z-loss, sliding-window, RoPE+YaRN,
RLVR/DPO, data-mix optimization. Irrelevant here: NoPE, MLA-for-inference-only.

## Build order

1. **Baseline bench runs** — `train_olmo3.py` at olmo3_60M smoke on c4/gpt2 (does the loop
   run on our GPUs), then dolma2 tokenizer + Dolma 3 shards for the faithful baseline.
2. **Noise floor** — 3 seeds of baseline at olmo3_190M; record the loss + hellaswag bands.
3. **Arm #1 (Muon)** — swap the optimizer block; same everything else; 3 seeds; compare vs floor.
4. **1B anchor** — reproduce released OLMo 2 1B baseline numbers to trust the harness, then
   run the winning arm at 1B (reduced budget or rented burst).

## Files

- `bench/train_olmo3.py` — the matched-arm harness (baseline arm; other arms swap the optim block).
- `scripts/gpu_run.sh` — coordinated GPU launch (mkdir-lock + collab-append). See `docs/gpu-coordination.md`.
- `docs/gpu-coordination.md` — shared-trainer convention + storage rules.
