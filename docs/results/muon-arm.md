# Arm #1 — Muon (+AdamW hybrid) — run prep (2026-07-21)

Status: **RAN 2026-07-21 — clear positive for Muon at 190M (matched 236M-token budget).** See RESULT below.

## RESULT (2026-07-21) — Muon beats AdamW at olmo3_190M by a wide margin

Ran on the trainer (olmo_core 2.5.0 @ fa6c501 + dion 0.1.0 @ dd6c02f), matched to the floor:
olmo3_190M, c4/gpt2, 900 steps (~236M tokens), warmup 100, torch SDPA, `--downstream`.
Final CE = mean of the last 5 per-step `train/CE loss` readings (smooths single-step noise).

| Arm | seeds | final CE (mean) | Δ vs baseline | hellaswag (len-norm) |
|-----|-------|-----------------|---------------|----------------------|
| **AdamW baseline** (2.5.0) | s1, s2 | **4.058** | — | 0.263 |
| **Muon @ 0.0039** (scaling-law LR) | s0,s1,s2 | **3.721 ± 0.011** | **−0.337 (~15σ)** | 0.272 |
| **Muon @ 1e-3** (AdamW-matched LR) | s0,s1,s2 | **3.856 ± 0.017** | **−0.202 (~9σ)** | 0.266 |

- **Both Muon variants clear the ~0.05 (2σ) verdict bar by a wide margin** — 15σ and 9σ of the
  0.023 floor. Muon wins even at AdamW's own LR (1e-3); the scaling-law LR (0.0039) wins by more.
- **hellaswag** nudges up (0.263 → 0.272) and is directionally consistent (Muon > baseline), but
  stays near chance (0.25) — exactly the "downstream not discriminating at this budget" the floor
  doc predicted. **Loss is the signal here.**
- **Baseline validated across versions:** the two good 2.5.0 baseline seeds (4.057, 4.060) sit
  within noise of the old 2.4.0 floor (4.081 ± 0.023) — the upgrade didn't shift the baseline.

### Caveats / what this is NOT (yet)
1. ~~**base25-s0 died at step 583/900**~~ **RESOLVED 2026-07-22:** re-run on the rail as
   `base25-190M-s0-r3` (v2 image) → **final CE 4.068**. The clean **3-seed 2.5.0 floor is now
   4.062 ± 0.006** (see `floor-olmo3_190M.md`). Muon@0.0039 (3.721) clears it by ~0.34 nats;
   verdict unchanged and now rests on a full 3-seed floor.
2. **Short/undertrained budget (236M tokens).** A faster optimizer shows a large *fixed-budget*
   loss gap partly because it's further along the same curve. Whether −0.34 nats is a permanent
   gap or faster-convergence needs a **longer-budget / token-matched-efficiency** run. This is the
   headline next experiment (run it on the rail).
3. **c4/gpt2 smoke data, torch SDPA** — validates methodology, not the faithful Dolma3/dolma2 flow.
4. Upstream-valuable as-is (matched A/B, noise-floor-referenced, clean positive), but frame it as
   "matched-budget CE at 190M," not "2× efficiency," until the longer-budget check is done.

### Follow-ups (as future rail batches — see docs/rail-migration.md)
- Re-run base25-s0 (clean 3-seed 2.5.0 floor).
- Longer-budget Muon vs AdamW (token-matched efficiency: is the gap permanent?).
- Faithful Dolma3/dolma2 re-run at 190M; then the 1B scale-check (anchor vs OLMo 2 1B).

---

## Original prep (pre-run) below

Status: **code + runner ready, decisions locked; blocked on (a) trainer env upgrade, (b) free GPU.**

**Decisions locked (2026-07-21):** (1) run **both** Muon LR sub-arms — scaling-law 0.0039 AND
AdamW-matched 1e-3, 3 seeds each; (2) **re-run the 3-seed baseline floor on 2.5.0** and compare
Muon against that, not the 2.4.0 floor. Full matrix = 9 runs (3 base + 3 muon@0.0039 + 3
muon@1e-3). Queue it with **`scripts/run_muon_arm.sh`** — `PHASE=base` first (validate the 2.5.0
floor lands within noise of 4.081), then `PHASE=muon`.

Baseline floor to beat: `docs/results/floor-olmo3_190M.md` — final CE **4.081 ± 0.023**; an arm
must lower mean final CE by **> ~0.05 (≈2σ)** with non-overlapping seed bands.

## What Muon is here

OLMo-core ships `olmo_core.optim.MuonConfig` — a **Muon+AdamW hybrid**: Muon (SGD-momentum +
Newton-Schulz orthogonalization) on the 2D hidden weight matrices; AdamW on embeddings, the
lm_head, and all vectors/gains/biases. MuonConfig does this split itself via
`default_group_overrides` — we pass **no** `group_overrides` (it raises if we do). `adjust_lr=
rms_norm` (Kimi/Moonlight) keeps Muon's effective update on the same scale as AdamW.

Reference: Ai2's own `src/scripts/train/ladder/2026Q1/muon_ladder.py` uses
`MuonConfig(lr=<scaling-law>, weight_decay=0.1, adjust_lr=rms_norm, use_triton=True)`.

## Harness support (done)

`bench/train_olmo3.py` now has an arm switch — `--optimizer {adamw,muon}` (default `adamw`,
so the baseline path is byte-identical to the floor). Muon flags: `--muon-lr`,
`--muon-num-params`, `--muon-mu`, `--muon-adjust-lr`, `--muon-triton`. `MuonConfig` is imported
lazily inside the muon branch, so the baseline still runs on 2.4.0 where Muon is absent.

## BLOCKER 1 — environment upgrade (hard)

- Trainer venv (`/data/training/olmo-3dl/venv`) has **olmo_core 2.4.0**, which has **no Muon**
  (no `muon.py`, no `MatrixAwareOptimConfig`). Muon first appears in **2.5.0**.
- Muon also needs the external **`dion`** package (provides `Muon`/`NorMuon` + Newton-Schulz).

Upgrade steps (run ON the trainer, in the venv):
```bash
# pin the exact commit that ships muon.py (clone HEAD used for prep: fa6c501)
pip install "git+https://github.com/allenai/OLMo-core.git@<COMMIT>"
pip install "git+https://github.com/microsoft/dion.git"
python -c "from olmo_core.optim import MuonConfig; print('muon ok')"
```

## BLOCKER 2 — the baseline floor was measured on 2.4.0 (matched-arm consequence)

The noise floor (4.081 ± 0.023) was produced on **2.4.0**. Running Muon requires **2.5.0**.
A matched A/B needs baseline and treatment on **identical code** — otherwise the 2.4.0→2.5.0
delta (any change to init / data loader / model / AdamW) confounds the Muon delta.

**⇒ Re-run the 3-seed baseline floor on 2.5.0 first**, then run Muon on the same 2.5.0.
Compare Muon against the *2.5.0* floor, not the 2.4.0 floor. (Sanity check: the 2.5.0 baseline
should land within noise of 4.081; if it doesn't, that's itself a finding to record.)

## Locked parameters

- **LR:** both sub-arms — `--muon-lr 0.0039` (scaling law `0.0047·(N/108e6)^(-1/3)`, N=190M,
  cosine so no WSD halving) and `--muon-lr 1e-3` (AdamW-matched drop-in). 3 seeds each.
- **`use_triton`:** `False` for first-run safety on Ampere (3090 / A4500) — the runner passes
  no `--muon-triton`. Flip on once the arm is green if we want Ai2-exact throughput.
- Everything else matched to the floor: olmo3_190M, c4/gpt2, 900 steps, warmup 100, torch SDPA,
  `--downstream`, seeds 0/1/2.

## Launch (via `scripts/run_muon_arm.sh`, run ON the trainer after the env upgrade)

```bash
# 1. validate the 2.5.0 baseline floor first (3 seeds), confirm within noise of 4.081
PHASE=base bash scripts/run_muon_arm.sh
# 2. then both Muon sub-arms (3 seeds @ 0.0039, 3 seeds @ 1e-3)
PHASE=muon bash scripts/run_muon_arm.sh
# (PHASE=all does both back-to-back). Logs -> /data/training/olmo-3dl/muon-logs/
```

Dry-run to eyeball the Muon config (needs 2.5.0 + dion installed; no GPU):
```bash
python bench/train_olmo3.py muon-dry --model-factory olmo3_190M --optimizer muon \
  --muon-lr 0.0039 --dry-run
```

Verdict rule: Muon "wins" iff mean final CE < (2.5.0 baseline mean) − ~0.05 with
non-overlapping seed bands. Report loss AND hellaswag (hellaswag is floor-bound at this budget —
loss is the sensitive signal). Negative result is a valid, upstream-valuable finding.
