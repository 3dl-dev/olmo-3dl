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

---

# Addendum (olmo3dl-ed2) — compiled-bf16 faithfulness on-GPU

**Closes the gap adversarial review olmo3dl-143 (finding #2) flagged.** b0e's
`mla_reference_check.py` and 143's `mla_scale_check.py` both run EAGER, fp64/fp32, on **CPU**;
`mla_train_smoke.py` is fp32-CPU loss-descent only. NONE exercise the ACTUAL verdict path da0
takes: **torch.compile + bf16** over MLA's split / cat / `k_rope.expand` → SDPA
(`train_olmo3.py`: `compile_model=True`, FSDP `param_dtype=bfloat16`). ea3's rail smoke
`mla-smoke-60M-a2` already ruled out GROSS corruption (CE 10.89→7.65 under compile+FSDP). This
addendum is the FINER assertion: the compiled-bf16 MLA forward is NUMERICALLY FAITHFUL, not
merely "it descends".

`bench/tests/mla_compile_check.py` builds the real `MLAAttention` directly from the baked
`bench/mla.py` at the OLMo3 preset attention geometry (60M: d=384,H=8; 190M: d=768,H=12) and
compares three quantities, all **relative to output magnitude** so the noise bands and the teeth
band are directly comparable:

1. **compile effect** — compiled-bf16 forward vs eager-bf16 forward (torch.compile must not
   change numerics beyond inductor bf16 reassociation noise).
2. **bf16 band** — eager-bf16 forward vs eager-fp32 forward (the bf16 rounding floor).
3. **discrimination (teeth)** — b0e's deliberately-wrong references (rope-on-nope, gqa-collapse)
   must still diverge from the correct forward WELL ABOVE both noise bands, so the bf16
   tolerance is not so loose it would hide a real bug.

Building the module directly (rather than the full transformer) still exercises the compile+bf16
path over exactly the MLA ops — the point of the check.

### CPU pre-flight (indicative only — NOT the verdict)

Run in the workshop CPU venv to validate the harness before spending a GPU lease:

| preset | compile effect (rel) | bf16 band (rel) | teeth min (rel) | ref-sanity (fp64 vs fp32) |
|---|---|---|---|---|
| 60M  | 9.12e-04 | 5.31e-03 | 6.30e-01 | 2.05e-06 |
| 190M | 2.24e-03 | 1.22e-02 | 8.97e-01 | 3.43e-06 |

Teeth diverge ~2 orders of magnitude above the noise even on CPU. **But CPU is not the verdict
path** (no inductor GPU kernels, no GPU SDPA), so the authoritative numbers are the GPU run below.

### GPU run (authoritative)

Rail spec `bench/rail/specs/mla-compile-check-ed2.yaml` — image `olmo3-bench-v5` (baked
`bench.mla`), inline base64 command (no image rebuild), `gpus:1`, `--priority low`,
`-submitter olmo-3dl`. Job **`mla-compile-check-ed2`**.

The first submission (`mla-compile-check-ed2`) crashed with `NameError: __file__` — the
inline `python -c` invocation left `__file__` undefined while the script's sys.path block
referenced it eagerly. Fixed with no image rebuild by defining `__file__` in the inline
command; resubmitted as **`mla-compile-check-ed2-v2`** (device=cuda, torch 2.13.0+cu130).

| preset | compile effect (rel) | bf16 band (rel) | teeth min (rel) | ref-sanity (fp64 vs fp32) |
|---|---|---|---|---|
| 60M  | **0.000e+00** | 6.393e-03 | 6.578e-01 | 1.901e-06 |
| 190M | **2.016e-03** | 1.013e-02 | 8.527e-01 | 3.104e-06 |

**VERDICT: GREEN — compiled-bf16 MLA is FAITHFUL.** compile effect ≤ bf16 band at both
presets (at 60M the compiled and eager bf16 forwards are bitwise-equal); teeth (rope-on-nope,
gqa-collapse) diverge 0.66–0.85, ≥10× the noise band and far above the 2.6e-2 discrimination
floor, so the tolerance is meaningful, not vacuous. The compile+bf16 path introduces nothing
beyond expected bf16 rounding. Matched-arm-neutral (same for the GQA baseline). 143 finding #2
closed on-GPU.

### Reproduce

```bash
# GPU (rail): submit the baked-image inline check
gpu submit -spec bench/rail/specs/mla-compile-check-ed2.yaml -priority low -submitter olmo-3dl
gpu logs mla-compile-check-ed2
# CPU pre-flight (harness sanity only):
/data/training/olmo-3dl/venv/bin/python bench/tests/mla_compile_check.py
```
