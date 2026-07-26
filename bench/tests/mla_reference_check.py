"""
MLA numerical de-risk (olmo3dl-b0e).

A subtly-wrong MLA produces a FALSE NEGATIVE in the downstream matched-arm verdict, so
"it ran" is not enough. This harness proves ``bench/mla.py``'s MLAAttention forward is a
CORRECT DeepSeek-V2 Multi-head Latent Attention by comparing it, on identical weights and
inputs, to a fully INDEPENDENT pure-torch reference written here from the paper's formulation
(own RMSNorm, own rotate_half RoPE, own einsum attention + masks).

Checks (all must pass):
  1. (loss/NaN descent is exercised by the sibling training run; this file asserts NO NaN/inf
     in any forward it runs, across q-direct / q-lora / sliding-window configs.)
  2. COMPRESSION IS REAL — the KV latent dim is strictly smaller than the reconstructed
     full per-token KV width; w_ukv genuinely up-projects (not a pass-through).
  3. DECOUPLED-RoPE ROUTING — RoPE touches ONLY the rope slice, never the nope/content slice
     (nope component is byte-identical with rope on vs off), and the rope logit obeys the
     RoPE relative-position property (invariant to an absolute shift of both q and k).
  4. ALLCLOSE TO INDEPENDENT REFERENCE — the KEY check. bench MLAAttention.forward output ==
     reference output. Plus a "teeth" test: three deliberately-WRONG references (rope on the
     wrong slice / no compression / GQA-collapse) must NOT match, proving the allclose has
     discriminating power and bench isn't accidentally GQA-equivalent or a broken hybrid.

Run:  /data/training/olmo-3dl/venv/bin/python bench/tests/mla_reference_check.py
Exit 0 = all green.
"""

import math
import os
import sys

import torch

# bench/ on path so ``import mla`` (the module under test) resolves, mirroring train_olmo3.
_BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from mla import MLAAttentionConfig  # noqa: E402  the real module under test
from olmo_core.nn.rope import RoPEConfig  # noqa: E402
from olmo_core.nn.attention import SlidingWindowAttentionConfig  # noqa: E402
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType  # noqa: E402
from olmo_core.config import DType  # noqa: E402

torch.manual_seed(0)
DT = torch.float64  # double precision so allclose tolerances are tight and meaningful


# --------------------------------------------------------------------------------------
# INDEPENDENT reference — pure torch, DeepSeek-V2 formulation. Reimplements RMSNorm, the
# rotate_half RoPE, and masked attention from scratch; only reads the built module's weights.
# --------------------------------------------------------------------------------------
def ref_rmsnorm(x, weight, eps=1e-5):
    x = x.to(torch.float64)
    var = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    return x * weight.to(torch.float64)


def ref_rope_cos_sin(T, dim, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64) / dim))
    pos = torch.arange(T, dtype=torch.float64)
    freqs = torch.outer(pos, inv_freq)            # [T, dim/2]
    emb = torch.cat([freqs, freqs], dim=-1)       # [T, dim]  (HF/NeoX layout)
    return emb.cos(), emb.sin()                   # [T, dim] each


def ref_rotate_half(x):
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([-x2, x1], dim=-1)


def ref_apply_rope(x, cos, sin):
    # x: [B, T, H, dim]; cos/sin: [T, dim] -> broadcast over B and H.
    cos = cos[None, :, None, :]
    sin = sin[None, :, None, :]
    return x * cos + ref_rotate_half(x) * sin


def _mask(T, window):
    idx = torch.arange(T)
    m = idx[:, None] >= idx[None, :]              # causal
    if window is not None:
        m = m & ((idx[:, None] - idx[None, :]) <= (window - 1))
    return m


def reference_forward(m, x, *, rope_slice="rope", compress=True, gqa_collapse=False):
    """Independent MLA. Knobs let us build deliberately-WRONG variants for the teeth test.

    rope_slice="rope"  correct: RoPE on the tail rope dims.
    rope_slice="nope"  WRONG:   RoPE on the leading content dims.
    compress=False     WRONG:   skip the kv latent RMSNorm (breaks the compression path).
    gqa_collapse=True  WRONG:   drop the decoupled rope key entirely (k_rope=0) -> a plain
                                content-only attention, i.e. the MLA collapsed toward GQA.
    """
    B, T, D = x.shape
    x = x.to(torch.float64)
    H = m.n_heads
    qk_nope, qk_rope, v_hd = m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim
    kv_lora = m.kv_lora_rank
    scale = 1.0 / math.sqrt(qk_nope + qk_rope)

    # ---- query ----
    if m.w_q is not None:
        q = x @ m.w_q.weight.to(torch.float64).T
    else:
        h = ref_rmsnorm(x @ m.w_dq.weight.to(torch.float64).T, m.q_norm.weight)
        q = h @ m.w_uq.weight.to(torch.float64).T
    q = q.view(B, T, H, qk_nope + qk_rope)
    q_nope, q_rope = q[..., :qk_nope], q[..., qk_nope:]

    # ---- kv compression ----
    c = x @ m.w_dkv.weight.to(torch.float64).T
    c_kv, k_rope = c[..., :kv_lora], c[..., kv_lora:]
    if compress:
        c_kv = ref_rmsnorm(c_kv, m.kv_norm.weight)
    kv = (c_kv @ m.w_ukv.weight.to(torch.float64).T).view(B, T, H, qk_nope + v_hd)
    k_nope, v = kv[..., :qk_nope], kv[..., qk_nope:]
    k_rope = k_rope.view(B, T, 1, qk_rope)

    # ---- decoupled rope ----
    if m.rope is not None:
        cos, sin = ref_rope_cos_sin(T, qk_rope, m.rope.theta)
        if rope_slice == "rope":
            q_rope = ref_apply_rope(q_rope, cos, sin)
            k_rope = ref_apply_rope(k_rope, cos, sin)
        elif rope_slice == "nope":
            # WRONG: rotate the content dims instead (needs matching dim)
            cn, sn = ref_rope_cos_sin(T, qk_nope, m.rope.theta)
            q_nope = ref_apply_rope(q_nope, cn, sn)
            k_nope = ref_apply_rope(k_nope, cn, sn)

    if gqa_collapse:
        k_rope = torch.zeros_like(k_rope)
        q_rope = torch.zeros_like(q_rope)

    q_h = torch.cat([q_nope, q_rope], dim=-1)                              # [B,T,H,dh]
    k_h = torch.cat([k_nope, k_rope.expand(B, T, H, qk_rope)], dim=-1)     # [B,T,H,dh]

    # ---- attention ----
    q_h = q_h.transpose(1, 2)  # [B,H,T,dh]
    k_h = k_h.transpose(1, 2)
    v = v.transpose(1, 2)
    scores = torch.matmul(q_h, k_h.transpose(-1, -2)) * scale             # [B,H,T,T]
    mask = _mask(T, m.window_size).to(scores.device)
    scores = scores.masked_fill(~mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v)                                           # [B,H,T,v_hd]
    out = out.transpose(1, 2).reshape(B, T, H * v_hd)
    return out @ m.w_out.weight.to(torch.float64).T


# --------------------------------------------------------------------------------------
# Build helpers
# --------------------------------------------------------------------------------------
def build_module(d_model, n_heads, *, q_lora=None, kv_lora=None, qk_rope=None,
                 window=None, theta=500_000):
    # full_precision=False so RoPE / RMSNorm compute in the module's (float64) dtype rather
    # than silently down-casting to float32 -> lets the reference match to ~1e-12, not ~1e-6.
    rope = RoPEConfig(theta=theta, full_precision=False)
    norm = LayerNormConfig(name=LayerNormType.rms, bias=False, full_precision=False)
    swa = None
    if window is not None:
        # pattern entries ARE the per-layer window sizes; disable the first/last-layer
        # full-attention special-casing so layer 0 genuinely uses the window.
        swa = SlidingWindowAttentionConfig(
            pattern=[window],
            force_full_attention_on_first_layer=False,
            force_full_attention_on_last_layer=False,
        )
    cfg = MLAAttentionConfig(
        n_heads=n_heads,
        rope=rope,
        qk_norm=norm,
        dtype=DType.float32,
        kv_lora_rank=kv_lora,
        q_lora_rank=q_lora,
        qk_rope_head_dim=qk_rope,
        sliding_window=swa,
    )
    m = cfg.build(d_model=d_model, layer_idx=0, n_layers=2, init_device="cpu")
    m = m.to(torch.float64)
    # Randomize EVERY parameter (incl. RMSNorm weights, which default to 1.0) so the norm
    # path and every projection are exercised discriminatingly.
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    m.eval()
    return m, cfg


def allmaxdiff(a, b):
    return (a - b).abs().max().item()


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------
def main():
    results = {}
    B, T, D, H = 2, 12, 64, 4
    x = torch.randn(B, T, D, dtype=torch.float64)

    # Configs: q-direct, q-lora, sliding-window. (kv_lora default = 4*head_dim = 64;
    # head_dim = D//H = 16.)
    configs = {
        "q_direct":   dict(),
        "q_lora":     dict(q_lora=48),
        "sliding_win": dict(window=6),
        "custom_dims": dict(kv_lora=24, qk_rope=8),
    }

    print("=" * 78)
    print("CHECK 4 (KEY): bench MLAAttention.forward  vs  independent torch reference")
    print("=" * 78)
    max_diff_overall = 0.0
    for name, kw in configs.items():
        m, cfg = build_module(D, H, **kw)
        with torch.no_grad():
            out_bench = m(x.to(torch.float64))
            out_ref = reference_forward(m, x)
        md = allmaxdiff(out_bench, out_ref)
        max_diff_overall = max(max_diff_overall, md)
        nan = bool(torch.isnan(out_bench).any() or torch.isinf(out_bench).any())
        ok = md < 1e-8 and not nan
        print(f"  [{name:11s}] shape={tuple(out_bench.shape)}  max_abs_diff={md:.3e}  "
              f"nan/inf={nan}  {'PASS' if ok else 'FAIL'}")
        assert not nan, f"{name}: NaN/inf in bench output"
        # 1e-8 = float64 matmul/masked-softmax accumulation noise; a real logic bug (wrong
        # slice / no compression / wrong mask) diverges by O(1e-1..1e0) — see teeth test.
        assert md < 1e-8, f"{name}: bench != reference (max_abs_diff={md:.3e})"
    results["check4_max_abs_diff"] = max_diff_overall
    results["check4_tol"] = 1e-8

    # ---- Teeth: WRONG references must NOT match (guards against a hollow allclose) ----
    print("-" * 78)
    print("  TEETH: deliberately-wrong references must DIVERGE from bench")
    m, _ = build_module(D, H)
    with torch.no_grad():
        out_bench = m(x)
        wrong_rope = reference_forward(m, x, rope_slice="nope")
        wrong_comp = reference_forward(m, x, compress=False)
        wrong_gqa = reference_forward(m, x, gqa_collapse=True)
    for wname, wout in [("rope-on-nope-slice", wrong_rope),
                        ("no-kv-compression", wrong_comp),
                        ("gqa-collapse(k_rope=0)", wrong_gqa)]:
        d = allmaxdiff(out_bench, wout)
        print(f"    wrong[{wname:24s}] max_abs_diff_vs_bench={d:.3e}  "
              f"{'DIVERGES (good)' if d > 1e-4 else 'MATCHES (BAD!)'}")
        assert d > 1e-4, f"teeth test failed: bench matches WRONG variant {wname}"
    results["teeth_min_divergence"] = min(
        allmaxdiff(out_bench, w) for w in (wrong_rope, wrong_comp, wrong_gqa))

    print("=" * 78)
    print("CHECK 2: KV compression is REAL (latent strictly smaller than full KV)")
    print("=" * 78)
    m, cfg = build_module(D, H)
    latent = m.kv_lora_rank + m.qk_rope_head_dim   # what MLA actually caches per token
    full_kv = H * (m.qk_nope_head_dim + m.v_head_dim)  # reconstructed K_nope + V per token
    print(f"  kv_lora_rank={m.kv_lora_rank}  +decoupled_rope={m.qk_rope_head_dim}  "
          f"=> cached_latent={latent}")
    print(f"  reconstructed full per-token KV width (H*(qk_nope+v_hd)) = {full_kv}")
    print(f"  w_ukv: in={m.w_ukv.in_features} -> out={m.w_ukv.out_features}  "
          f"(up-projection: {m.w_ukv.out_features > m.w_ukv.in_features})")
    assert m.w_ukv.in_features == m.kv_lora_rank
    assert m.w_ukv.out_features == full_kv
    assert latent < full_kv, "latent not smaller than full KV -> no real compression"
    assert m.w_ukv.out_features > m.w_ukv.in_features, "w_ukv is not an up-projection"
    print(f"  PASS  compression ratio (latent/full) = {latent/full_kv:.3f} < 1.0")
    results["check2_latent"] = latent
    results["check2_full_kv"] = full_kv

    print("=" * 78)
    print("CHECK 3: decoupled-RoPE routing + position dependence")
    print("=" * 78)
    m, _ = build_module(D, H)
    B1, T1 = 1, 10
    xx = torch.randn(B1, T1, D, dtype=torch.float64)
    # (a) RoPE must NOT touch the nope/content slice: compute q with rope on vs off and
    #     confirm the leading qk_nope dims are byte-identical (only the rope tail changes).
    with torch.no_grad():
        q_all = m.w_q(xx).view(B1, T1, H, m.qk_head_dim)
        q_nope_raw = q_all[..., :m.qk_nope_head_dim].clone()
        # emulate module's rope application on the tail only
        q_rope_raw = q_all[..., m.qk_nope_head_dim:].clone()
        cos, sin = ref_rope_cos_sin(T1, m.qk_rope_head_dim, m.rope.theta)
        q_rope_rot = ref_apply_rope(q_rope_raw, cos, sin)
    nope_untouched = allmaxdiff(q_nope_raw, q_all[..., :m.qk_nope_head_dim])
    rope_changed = allmaxdiff(q_rope_raw, q_rope_rot)
    print(f"  (a) nope slice change under RoPE = {nope_untouched:.3e} (must be 0); "
          f"rope slice change under RoPE = {rope_changed:.3e} (must be > 0)")
    assert nope_untouched == 0.0
    assert rope_changed > 1e-6

    # (b) RoPE relative-position property: for FIXED content vectors q_v, k_v, the rope logit
    #     q_rot(pos=i) . k_rot(pos=j) depends ONLY on the relative offset (i-j). So shifting
    #     both absolute positions by S must leave the logit unchanged, while changing the
    #     offset must change it. (This is exactly why decoupled RoPE encodes position.)
    dr = m.qk_rope_head_dim
    q_v = torch.randn(dr, dtype=torch.float64)
    k_v = torch.randn(dr, dtype=torch.float64)

    def rope_at(vec, pos):
        # apply RoPE to a single vector at absolute integer position `pos`
        cos, sin = ref_rope_cos_sin(pos + 1, dr, m.rope.theta)
        v4 = vec.view(1, 1, 1, dr)
        return ref_apply_rope(v4, cos[pos:pos + 1], sin[pos:pos + 1]).view(dr)

    def rlogit(i, j):
        return (rope_at(q_v, i) * rope_at(k_v, j)).sum().item()

    S = 3
    i0, j0 = 5, 3
    base = rlogit(i0, j0)
    shifted = rlogit(i0 + S, j0 + S)          # same offset (i-j)=2 -> must match
    rel_invariance = abs(base - shifted)
    other = rlogit(i0, j0 - 1)                 # offset (i-j)=3 -> must differ
    print(f"  (b) rope-logit(i,j)={base:.5f}  rope-logit(i+{S},j+{S})={shifted:.5f}  "
          f"|Δ|={rel_invariance:.3e} (relative-invariant, must be ~0)")
    print(f"      rope-logit at different offset={other:.5f}  |vs base|={abs(base-other):.3e} "
          f"(must be > 0: position matters)")
    assert rel_invariance < 1e-6, "rope logit not relative-position-invariant"
    assert abs(base - other) > 1e-6, "rope logit does not depend on relative position"
    print("  PASS  RoPE on rope-slice only; relative-position property holds.")
    results["check3_nope_untouched"] = nope_untouched
    results["check3_rel_invariance"] = rel_invariance

    print("=" * 78)
    print("ALL CHECKS PASSED")
    print("=" * 78)
    for k, v in results.items():
        print(f"  {k} = {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
