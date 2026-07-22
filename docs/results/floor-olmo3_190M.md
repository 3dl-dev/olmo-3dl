# Baseline noise floor — olmo3_190M (2026-07-20)

**The load-bearing first result.** Establishes the seed-variance band that any technique arm
(Muon, WSD, …) must clear to count as a real effect. Per the 2026 "transfer at 1-3B" paper,
this floor is a prerequisite, not optional.

## 2.5.0 floor (3-seed, completed 2026-07-22) — CURRENT reference

The original floor below was measured on olmo_core **2.4.0**. The Muon arm needs **2.5.0**, so a
matched A/B required re-running the baseline floor on 2.5.0 (see `muon-arm.md`). Two clean 2.5.0
seeds landed first; the third (`base25-s0`) died at step 583 and was re-run on the GPU rail as
`base25-190M-s0-r3` (v2 image), which **succeeded 2026-07-22**. The clean 3-seed 2.5.0 floor:

| seed (2.5.0) | final CE (mean last 5) | hellaswag (len-norm) |
|---|---|---|
| 1 | 4.057 | ~0.263 |
| 2 | 4.060 | ~0.263 |
| 0 (`-s0-r3`) | 4.068 | 0.2613 |
| **mean** | **4.062** | **~0.262 (at chance)** |
| **sample sd** | **0.006** | — |

- **Verdict bar (current):** an arm must lower mean final CE by **> ~0.05 (≈2σ, using the wider
  2.4.0 σ=0.023 to stay conservative)** with non-overlapping seed bands. The Muon-deepening sweep
  is referenced to this 2.5.0 floor.
- **Version check:** 2.5.0 mean (4.062) sits within ~1σ of the 2.4.0 floor (4.081 ± 0.023) — the
  upgrade did **not** materially shift the baseline, as predicted. Muon@0.0039 (3.721) clears this
  floor by ~0.34 nats regardless of which floor you reference.

The 2.4.0 measurement (original, still valid as an independent replication) follows.

## Setup (matched across seeds — only the seed differs)

| | |
|---|---|
| Model | `TransformerConfig.olmo3_190M` (real OLMo3 arch: reordered-norm, QK-norm, RoPE, SWA `[4096,4096,4096,-1]`) |
| Arm | **baseline** — AdamW (lr 1e-3, wd 0.1, β 0.9/0.95), cosine w/ 100 warmup |
| Attention backend | `torch` (SDPA) — flash-attn not available on these Ampere cards |
| Data / tokenizer | c4-en / gpt2 (streamed) — **smoke-grade, not the faithful Dolma3 flow yet** |
| Seq len / batch | 2048 / 262 144 tokens per step |
| Budget | **900 steps ≈ 236M tokens** (~1.25 tok/param — deliberately undertrained) |
| Seeds | 0, 1, 2 (seed drives init AND data order) |
| Hardware | seed0+seed1 parallel on gpu0 (3090) + gpu1 (A4500); seed2 on gpu1 after. ~20.9k tok/s actual-avg/card, ~3h/seed |

## Results

| seed | final CE loss | min CE loss | hellaswag (len-norm acc) @900 |
|------|--------------|-------------|-------------------------------|
| 0 | 4.093 | 4.055 | 0.2625 |
| 1 | 4.054 | 4.003 | 0.2613 |
| 2 | 4.096 | 4.019 | 0.2635 |
| **mean** | **4.081** | 4.026 | **0.2624** |
| **sample std** | **0.023** | 0.028 | **0.0011** |

Downsampled CE-loss curves (every ~60 steps, all three seeds), clean and tightly overlapping:

```
step→   0     60    120   180   240   300   360   420   480   540   600   660   720   780   840  900
seed0  11.00 6.75  6.08  5.67  5.33  5.01  4.83  4.60  4.42  4.37  4.33  4.21  4.19  4.17  4.13 4.09
seed1  11.00 6.67  6.03  5.61  5.28  4.98  4.73  4.61  4.43  4.35  4.33  4.20  4.15  4.07  4.11 4.05
seed2  10.99 6.73  6.04  5.59  5.30  5.14  4.83  4.64  4.44  4.39  4.21  4.24  4.17  4.09  4.10 4.10
```

## The noise floor (what an arm must beat)

- **Loss:** final CE = **4.081 ± 0.023** (seed spread 0.042). A technique arm must lower final CE
  by **> ~0.05 (≈2σ)** — same budget, same 3 seeds — to be a real effect, not seed noise.
- **Hellaswag:** **0.2624 ± 0.0011**, i.e. **at chance (0.25)**. Honest read: at 236M tokens,
  190M-scale hellaswag is floor-bound and **not a discriminating metric** — LOSS is the sensitive
  signal at this budget. Downstream only becomes usable with more tokens and/or larger models.

## Caveats (all fixable, tracked as next steps)

1. **c4/gpt2, not Dolma3/dolma2** — this validates the *pipeline + methodology*, not the faithful
   OLMo3-flow numbers. Next floor should use the dolma2 tokenizer + Dolma3 shards (they ship the
   doc-index metadata the c4 sample lacked).
2. **Undertrained (236M tokens)** — enough for a clean, low-variance floor and a descending curve,
   but a headline number wants a larger budget. The floor σ is what matters here, and it's tight.
3. **torch SDPA, not flash-attn** — correct but slower; fine for ≤1B on these cards.

## How this is used

Arm #1 (**Muon**) runs the identical config with only the optimizer block swapped, same 3 seeds.
Verdict rule: Muon "wins" iff mean final CE < 4.081 − ~0.05 with non-overlapping seed bands.
