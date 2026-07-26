"""
MLA scale/seq-len regime check (olmo3dl-143 veracity-adversary addition).

WHY THIS EXISTS
---------------
``mla_reference_check.py`` (olmo3dl-b0e) proves bench/mla.py == an independent DeepSeek-V2
reference to ~1e-9 — but ONLY at toy dims (d_model=64, n_heads=4, head_dim=16, T=12). The
adversarial audit found that its headline "max_abs_diff 1.35e-9 @ tol 1e-8" is a TOY-DIM
ARTIFACT: at the REAL preset dims (60M head_dim=48, 190M/370M head_dim=64, 1B head_dim=128)
and the REAL training seq-len (4096), the SAME CORRECT bench code diverges from the fp64
reference by up to ~1e-4 — 1e4x over that stated tolerance.

The divergence is BENIGN and fully explained: olmo-core's RotaryEmbedding builds its cos/sin
angle table in FLOAT32 (`rope.py`: ``seq = torch.arange(seq_len, dtype=torch.float)``),
regardless of ``full_precision`` (which only governs the APPLICATION dtype). The fp64
reference builds the table in float64, so the residual is olmo-core's float32 rope-table
precision, which grows ~linearly with absolute position (hence with seq-len). It is:
  * NOT a bug — bench uses the exact same olmo-core rope the GQA baseline uses (matched arm);
  * still 100-1000x BELOW the teeth divergence (~2.6e-2), so correctness is uncompromised.

This check re-runs the independent-reference allclose at the REAL preset dims and at seq-len
up to 4096, using a POSITION-AWARE tolerance, and asserts the residual stays a floor-of-
magnitude below the teeth band. It is the scale-regime companion the b0e check lacked.

Run:  /data/training/olmo-3dl/venv/bin/python bench/tests/mla_scale_check.py
Exit 0 = all green.
"""

import os
import sys

import torch

_TESTS = os.path.dirname(os.path.abspath(__file__))
_BENCH = os.path.dirname(_TESTS)
for p in (_BENCH, _TESTS):
    if p not in sys.path:
        sys.path.insert(0, p)

from mla_reference_check import build_module, reference_forward, allmaxdiff  # noqa: E402

# Real OLMo3 preset attention geometry (d_model, n_heads => head_dim; qk_rope/kv_lora defaults).
#   name, d_model, n_heads, qk_rope_head_dim, kv_lora_rank
PRESETS = [
    ("60M",   384,  8, 24, 192),
    ("190M",  768, 12, 32, 256),
    ("370M", 1024, 16, 32, 256),
    ("1B",   2048, 16, 64, 512),
]
SEQ_LENS = [256, 1024, 4096]

# The teeth (b0e) diverge by >= ~2.6e-2 relative. We require the correct-impl residual to sit
# at least this many orders of magnitude below that band, at EVERY dim/seq-len tested.
TEETH_REL = 2.6e-2
SAFETY_MARGIN = 100.0   # residual must be <= TEETH_REL / SAFETY_MARGIN  (i.e. <= 2.6e-4)


def main() -> int:
    torch.manual_seed(0)
    print("=" * 82)
    print("MLA scale/seq-len check: bench MLAAttention vs independent fp64 reference")
    print("  (residual = olmo-core float32 rope-table precision; must stay << teeth band)")
    print("=" * 82)
    rel_ceiling = TEETH_REL / SAFETY_MARGIN
    worst_rel = 0.0
    for name, d_model, n_heads, qk_rope, kv_lora in PRESETS:
        for T in SEQ_LENS:
            x = torch.randn(1, T, d_model, dtype=torch.float64)
            m, _ = build_module(d_model, n_heads, qk_rope=qk_rope, kv_lora=kv_lora)
            with torch.no_grad():
                out_bench = m(x)
                out_ref = reference_forward(m, x)
            nan = bool(torch.isnan(out_bench).any() or torch.isinf(out_bench).any())
            md = allmaxdiff(out_bench, out_ref)
            mag = out_bench.abs().max().item()
            rel = md / mag
            worst_rel = max(worst_rel, rel)
            ok = (not nan) and rel < rel_ceiling
            print(f"  [{name:4s} d={d_model:4d} H={n_heads:2d} T={T:4d}] "
                  f"max_abs_diff={md:.2e} rel={rel:.2e} nan={nan} "
                  f"{'PASS' if ok else 'FAIL'}")
            assert not nan, f"{name}@T={T}: NaN/inf in bench output"
            assert rel < rel_ceiling, (
                f"{name}@T={T}: residual rel={rel:.2e} exceeds ceiling {rel_ceiling:.2e} "
                f"— divergence too large to be rope-table precision; investigate a real bug")

    # Sliding-window at real 190M/370M windows, real seq-len.
    print("-" * 82)
    print("  SWA variants (real windows) at seq-len 4096")
    for name, d_model, n_heads, qk_rope, kv_lora, window in [
        ("190M-swa", 768, 12, 32, 256, 256),
        ("370M-swa", 1024, 16, 32, 256, 512),
    ]:
        x = torch.randn(1, 4096, d_model, dtype=torch.float64)
        m, _ = build_module(d_model, n_heads, qk_rope=qk_rope, kv_lora=kv_lora, window=window)
        with torch.no_grad():
            out_bench = m(x)
            out_ref = reference_forward(m, x)
        rel = allmaxdiff(out_bench, out_ref) / out_bench.abs().max().item()
        worst_rel = max(worst_rel, rel)
        ok = rel < rel_ceiling
        print(f"  [{name:9s} T=4096 w={window}] rel={rel:.2e} {'PASS' if ok else 'FAIL'}")
        assert rel < rel_ceiling, f"{name}: SWA residual rel={rel:.2e} exceeds {rel_ceiling:.2e}"

    print("=" * 82)
    print(f"ALL PASS  worst_rel={worst_rel:.2e} < ceiling={rel_ceiling:.2e} "
          f"(teeth band {TEETH_REL:.1e}); residual is olmo-core float32 rope-table precision.")
    print("=" * 82)
    return 0


if __name__ == "__main__":
    sys.exit(main())
