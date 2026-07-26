# MLA numerical de-risk (olmo3dl-b0e)

**Verdict: GREEN — `bench/mla.py` MLAAttention is a correct DeepSeek-V2 MLA.**

A subtly-wrong MLA produces a FALSE NEGATIVE in the downstream matched-arm verdict, so
"it ran" is not enough. This is the load-bearing correctness gate before MLA is used as
Arm #2. All four DONE checks pass, including allclose-to-an-independent-reference.

Harnesses (this worktree):
- `bench/tests/mla_reference_check.py` — checks 2, 3, 4 (numerical; venv, CPU, deterministic)
- `bench/tests/mla_train_smoke.py` — check 1 (loss descent / no-NaN; real olmo3_60M + MLA on c4)

Environment: `/data/training/olmo-3dl/venv` (olmo_core 2.5.0 @ fa6c501 — the exact commit
image `olmo3-bench-v5` builds from). No GPU queue needed for the numerical checks.

---

## Check 4 (KEY) — allclose to an INDEPENDENT reference

The reference in `mla_reference_check.py` is a from-scratch pure-torch DeepSeek-V2 MLA:
its own RMSNorm, its own rotate_half RoPE (matching OLMo-core's NeoX layout + theta), its
own einsum attention and causal/sliding-window masks. It reads ONLY the built module's
weights, never its forward. Comparison in float64 (`full_precision=False` on RoPE/RMSNorm so
neither path silently down-casts to fp32).

| config | shape | max_abs_diff vs reference |
|---|---|---|
| q_direct (no q-LoRA) | (2,12,64) | 4.98e-10 |
| q_lora (q_lora_rank=48) | (2,12,64) | 9.56e-11 |
| sliding_window (w=6) | (2,12,64) | 1.14e-09 |
| custom_dims (kv_lora=24, qk_rope=8) | (2,12,64) | 1.35e-09 |

**max over all configs = 1.35e-09, tolerance = 1e-8** (float64 matmul/masked-softmax
accumulation noise). No NaN/inf in any forward.

### Teeth — the allclose has discriminating power
Three deliberately-WRONG references must NOT match bench (proves bench isn't accidentally
GQA-equivalent or a broken hybrid, and that the 1e-8 tolerance can't hide a logic bug):

| wrong variant | max_abs_diff vs bench | result |
|---|---|---|
| RoPE applied to nope/content slice | 2.59e-02 | DIVERGES ✓ |
| KV latent RMSNorm removed (no compression) | 1.29e+00 | DIVERGES ✓ |
| decoupled rope key zeroed (GQA-collapse) | 3.03e-02 | DIVERGES ✓ |

A real logic bug diverges by O(1e-2 .. 1e0) — seven+ orders of magnitude above the pass band.

## Check 2 — KV compression is REAL

- `kv_lora_rank = 64` + decoupled rope key `8` → **cached latent = 72** per token.
- Reconstructed full per-token KV width `H*(qk_nope+v_hd) = 4*(16+16) = 128`.
- `w_ukv`: in=64 → out=128 (genuine up-projection). Latent **72 < 128** (ratio 0.562 < 1).

The compression is not a pass-through: `w_ukv.out_features > w_ukv.in_features` asserted.

## Check 3 — decoupled-RoPE routing + position dependence

- **(a) RoPE touches only the rope slice.** Change in the leading `qk_nope` (content) dims
  under RoPE = **0.000e+00** (exact); change in the trailing rope dims = 3.38 (>0). Content
  is provably position-free; only the decoupled slice rotates.
- **(b) RoPE relative-position property.** For fixed content vectors, rope-logit(i,j) at
  (5,3) vs (8,6) — same offset — differ by **8.88e-16** (invariant to absolute shift), while
  a different offset changes the logit by 6.63e-01 (>0). Position genuinely encoded, and only
  the relative offset matters — the DeepSeek-V2 decoupled-RoPE guarantee.

## Check 1 — loss descends, no NaN (real model, real data)

`mla_train_smoke.py`: builds the REAL `olmo3_60M` TransformerConfig, swaps in MLA via the
harness's own `_swap_in_mla` (confirmed **8 MLAAttention blocks**, 57.6M params), runs 60
AdamW steps on real c4 tokens (local mirror), CPU.

```
step   0  loss=10.8983
step  10  loss=9.7331
step  20  loss=9.1072
step  30  loss=8.3204
step  40  loss=7.7147
step  59  loss=7.5970
mean(first5)=10.6755  mean(last5)=7.6691  drop=3.0064
```

Gradients through the low-rank KV latent + decoupled RoPE are all finite at every step
(asserted per-parameter each step); loss descends monotonically-ish with a 3.0-nat drop.

### On-device confirmation (rail)
Spec `bench/rail/specs/mla-smoke-60M-s0.yaml` (image `olmo3-bench-v5`, `--attn mla`,
gpt2/c4, 80 steps, `--no-checkpoints`, `--priority low`). Job `mla-smoke-60M-s0`. This is a
faithful full-harness (FSDP + compile) confirmation of the CPU smoke above; the numerical
correctness verdict rests on checks 2-4 in the venv, which do not depend on it.

---

## Reproduce

```bash
/data/training/olmo-3dl/venv/bin/python bench/tests/mla_reference_check.py   # checks 2,3,4
/data/training/olmo-3dl/venv/bin/python bench/tests/mla_train_smoke.py       # check 1
```
