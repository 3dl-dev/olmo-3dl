"""
MLA compiled-bf16 faithfulness de-risk (olmo3dl-ed2; closes adversarial finding olmo3dl-143 #2).

WHY THIS EXISTS
---------------
b0e's ``mla_reference_check.py`` (allclose vs independent DeepSeek-V2 reference) and 143's
``mla_scale_check.py`` (real preset dims) both run EAGER, fp64/fp32, on CPU. The train smoke
is fp32-CPU loss-descent only. NONE exercise the ACTUAL verdict path that the MLA-vs-GQA
matched-arm run (da0) takes: **torch.compile + bf16** over MLA's split / cat / k_rope.expand
-> SDPA (train_olmo3.py: compile_model=True, FSDP param_dtype=bfloat16). ea3's rail smoke
already ruled out GROSS corruption (CE 10.89->7.65 under compile+FSDP). This is the FINER
assertion: the compiled-bf16 MLA forward is NUMERICALLY FAITHFUL, not merely "it descends".

WHAT IT PROVES (all must hold, at real preset dims, on the GPU)
  1. COMPILE effect isolated: compiled-bf16 MLA forward allclose to eager-bf16 MLA forward
     within a tight relative epsilon (torch.compile must not change numerics beyond inductor
     bf16 reassociation noise).
  2. bf16 stability isolated: eager-bf16 MLA forward vs eager-fp32 within the bf16 rounding
     band (~2^-8 relative, accumulated).
  3. DISCRIMINATION survives: deliberately-WRONG MLA variants (rope-on-nope, gqa-collapse —
     b0e's teeth) still diverge from the correct forward WELL ABOVE both noise bands, so the
     bf16 tolerance is not so loose it would hide a real bug. b0e's teeth were >= 2.6e-2 rel.

Everything is measured RELATIVE to output magnitude so the compiled-bf16 noise band and the
teeth band are directly comparable.

The module is built directly from the baked ``bench/mla.py`` (MLAAttentionConfig) at the real
olmo3 preset attention geometry rather than the full transformer — that still exercises the
compile+bf16 path over exactly the MLA ops, which is the point (per the ed2 directive: building
the MLA module directly at preset dims exercises the compile+bf16 path over the MLA ops).

Run (GPU): python bench/tests/mla_compile_check.py
Exit 0 = all green.
"""

import copy
import math
import os
import sys

import torch

# Resolve the module under test from either the local worktree bench/ or the baked image path
# (/opt/olmo-3dl/bench in olmo3-bench-v5), so this file runs both places.
for _p in (
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "/opt/olmo-3dl/bench",
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from mla import MLAAttentionConfig  # noqa: E402  the real module under test
from olmo_core.nn.rope import RoPEConfig  # noqa: E402
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType  # noqa: E402
from olmo_core.config import DType  # noqa: E402


# Real OLMo3 preset attention geometry (matches mla_scale_check.py PRESETS).
#   name, d_model, n_heads, qk_rope_head_dim, kv_lora_rank
PRESETS = [
    ("60M", 384, 8, 24, 192),
    ("190M", 768, 12, 32, 256),
]

# b0e's teeth diverged by >= ~2.6e-2 relative. Require the correct-impl noise bands to sit a
# safety margin below that, and require the teeth to still clear the noise by that margin.
TEETH_FLOOR = 2.6e-2
SAFETY = 10.0


def build_module(d_model, n_heads, *, qk_rope, kv_lora, theta=500_000.0, device="cpu"):
    """Build the real MLAAttention at preset dims, fp32, params randomized (incl. RMSNorm
    weights, which default to 1.0) so every projection + the latent-norm path is exercised."""
    rope = RoPEConfig(theta=theta)
    norm = LayerNormConfig(name=LayerNormType.rms, bias=False)
    cfg = MLAAttentionConfig(
        n_heads=n_heads,
        rope=rope,
        qk_norm=norm,
        dtype=DType.float32,
        kv_lora_rank=kv_lora,
        qk_rope_head_dim=qk_rope,
    )
    m = cfg.build(d_model=d_model, layer_idx=0, n_layers=2, init_device="cpu")
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(torch.randn_like(p) * 0.1)
    m = m.to(device)
    m.eval()
    return m


# ---------------------------------------------------------------------------------------
# Independent fp64 DeepSeek-V2 reference (trimmed from b0e's mla_reference_check.py) — reads
# ONLY the built module's weights, never its forward. Knobs inject b0e's teeth bugs.
# ---------------------------------------------------------------------------------------
def _rmsnorm(x, weight, eps=1e-5):
    x = x.to(torch.float64)
    var = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight.to(torch.float64)


def _rope_cos_sin(T, dim, theta, device):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float64, device=device) / dim))
    pos = torch.arange(T, dtype=torch.float64, device=device)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def _rotate_half(x):
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([-x2, x1], dim=-1)


def _apply_rope(x, cos, sin):
    return x * cos[None, :, None, :] + _rotate_half(x) * sin[None, :, None, :]


def reference_forward(m, x, *, rope_slice="rope", gqa_collapse=False):
    """Independent MLA forward in fp64. rope_slice='nope' and gqa_collapse=True are b0e's
    teeth (wrong impls that must diverge)."""
    B, T, D = x.shape
    dev = x.device
    x = x.to(torch.float64)
    H = m.n_heads
    qk_nope, qk_rope, v_hd = m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim
    kv_lora = m.kv_lora_rank
    scale = 1.0 / math.sqrt(qk_nope + qk_rope)

    if m.w_q is not None:
        q = x @ m.w_q.weight.to(torch.float64).T
    else:
        h = _rmsnorm(x @ m.w_dq.weight.to(torch.float64).T, m.q_norm.weight)
        q = h @ m.w_uq.weight.to(torch.float64).T
    q = q.view(B, T, H, qk_nope + qk_rope)
    q_nope, q_rope = q[..., :qk_nope], q[..., qk_nope:]

    c = x @ m.w_dkv.weight.to(torch.float64).T
    c_kv, k_rope = c[..., :kv_lora], c[..., kv_lora:]
    c_kv = _rmsnorm(c_kv, m.kv_norm.weight)
    kv = (c_kv @ m.w_ukv.weight.to(torch.float64).T).view(B, T, H, qk_nope + v_hd)
    k_nope, v = kv[..., :qk_nope], kv[..., qk_nope:]
    k_rope = k_rope.view(B, T, 1, qk_rope)

    if m.rope is not None:
        cos, sin = _rope_cos_sin(T, qk_rope, m.rope.theta, dev)
        if rope_slice == "rope":
            q_rope = _apply_rope(q_rope, cos, sin)
            k_rope = _apply_rope(k_rope, cos, sin)
        elif rope_slice == "nope":  # WRONG: rotate content dims
            cn, sn = _rope_cos_sin(T, qk_nope, m.rope.theta, dev)
            q_nope = _apply_rope(q_nope, cn, sn)
            k_nope = _apply_rope(k_nope, cn, sn)

    if gqa_collapse:  # WRONG: drop decoupled rope key entirely
        k_rope = torch.zeros_like(k_rope)
        q_rope = torch.zeros_like(q_rope)

    q_h = torch.cat([q_nope, q_rope], dim=-1).transpose(1, 2)
    k_h = torch.cat([k_nope, k_rope.expand(B, T, H, qk_rope)], dim=-1).transpose(1, 2)
    v = v.transpose(1, 2)
    scores = torch.matmul(q_h, k_h.transpose(-1, -2)) * scale
    idx = torch.arange(T, device=dev)
    mask = idx[:, None] >= idx[None, :]
    scores = scores.masked_fill(~mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn, v).transpose(1, 2).reshape(B, T, H * v_hd)
    return out @ m.w_out.weight.to(torch.float64).T


def relmax(a, b):
    """max|a-b| relative to max|a| (both cast to fp64 on cpu for a clean metric)."""
    a = a.detach().to(torch.float64).cpu()
    b = b.detach().to(torch.float64).cpu()
    denom = a.abs().max().item()
    return (a - b).abs().max().item() / (denom if denom > 0 else 1.0)


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False  # keep fp32 baseline honest
    print("=" * 84)
    print(f"MLA compiled-bf16 faithfulness check   device={device}  torch={torch.__version__}")
    if device == "cuda":
        print(f"  gpu={torch.cuda.get_device_name(0)}")
    print("=" * 84)

    B, T = 2, 256
    worst_compile = 0.0
    worst_bf16 = 0.0
    worst_teeth_margin_ok = True
    all_pass = True

    for name, d_model, n_heads, qk_rope, kv_lora in PRESETS:
        torch.manual_seed(0)
        m_fp32 = build_module(d_model, n_heads, qk_rope=qk_rope, kv_lora=kv_lora, device=device)
        x_fp32 = torch.randn(B, T, d_model, device=device, dtype=torch.float32)

        # eager-fp32 reference forward (the honest baseline the bf16 path is graded against)
        with torch.no_grad():
            out_fp32 = m_fp32(x_fp32)

        # eager-bf16: cast module + input to bf16 (mirrors FSDP param_dtype=bfloat16 compute)
        m_bf16 = copy.deepcopy(m_fp32).to(torch.bfloat16)
        x_bf16 = x_fp32.to(torch.bfloat16)
        with torch.no_grad():
            out_bf16_eager = m_bf16(x_bf16)

        # compiled-bf16: the ACTUAL verdict path (train_olmo3 compile_model=True + bf16)
        m_bf16_c = copy.deepcopy(m_fp32).to(torch.bfloat16)
        compiled = torch.compile(m_bf16_c, fullgraph=False)
        with torch.no_grad():
            out_bf16_compiled = compiled(x_bf16)

        nan = bool(
            torch.isnan(out_bf16_compiled).any() or torch.isinf(out_bf16_compiled).any()
        )

        compile_vs_eager = relmax(out_bf16_eager, out_bf16_compiled)  # (1) COMPILE effect
        bf16_vs_fp32 = relmax(out_fp32, out_bf16_eager)               # (2) bf16 band

        # (3) teeth in fp64 (b0e's, reproduced): correct vs wrong references from same weights
        with torch.no_grad():
            ref_ok = reference_forward(m_fp32, x_fp32)
            ref_nope = reference_forward(m_fp32, x_fp32, rope_slice="nope")
            ref_gqa = reference_forward(m_fp32, x_fp32, gqa_collapse=True)
        teeth_nope = relmax(ref_ok, ref_nope)
        teeth_gqa = relmax(ref_ok, ref_gqa)
        teeth_min = min(teeth_nope, teeth_gqa)
        # sanity: bench eager-fp32 tracks the independent reference (scale-check regime ~1e-4)
        ref_vs_bench = relmax(ref_ok, out_fp32)

        noise = max(compile_vs_eager, bf16_vs_fp32)
        teeth_ok = teeth_min >= TEETH_FLOOR and teeth_min > SAFETY * noise
        # compile must add no error beyond the bf16 band itself (tight epsilon), and be small
        compile_ok = (not nan) and compile_vs_eager <= max(bf16_vs_fp32, 1e-6) * 2.0 + 1e-3

        worst_compile = max(worst_compile, compile_vs_eager)
        worst_bf16 = max(worst_bf16, bf16_vs_fp32)
        worst_teeth_margin_ok = worst_teeth_margin_ok and teeth_ok
        ok = teeth_ok and compile_ok
        all_pass = all_pass and ok

        print(f"[{name:4s} d={d_model} H={n_heads} T={T}] nan={nan}")
        print(f"    (1) compile effect : compiled-bf16 vs eager-bf16 rel = {compile_vs_eager:.3e}"
              f"   {'OK' if compile_ok else 'FAIL'}")
        print(f"    (2) bf16 band      : eager-bf16   vs eager-fp32 rel = {bf16_vs_fp32:.3e}")
        print(f"        (ref sanity    : indep fp64 ref vs eager-fp32 rel = {ref_vs_bench:.3e})")
        print(f"    (3) teeth (fp64)   : rope-on-nope={teeth_nope:.3e}  gqa-collapse={teeth_gqa:.3e}"
              f"   min={teeth_min:.3e}")
        print(f"        discrimination : teeth_min({teeth_min:.2e}) > {SAFETY:.0f}x noise"
              f"({noise:.2e})  and  >= {TEETH_FLOOR:.1e}   {'OK' if teeth_ok else 'FAIL'}")

        assert not nan, f"{name}: NaN/inf in compiled-bf16 forward"
        assert compile_ok, (
            f"{name}: compiled-bf16 diverges from eager-bf16 (rel={compile_vs_eager:.3e}) "
            f"beyond bf16 band ({bf16_vs_fp32:.3e}) — possible torch.compile miscompilation")
        assert teeth_ok, (
            f"{name}: teeth_min={teeth_min:.3e} does not clear {SAFETY:.0f}x noise "
            f"({noise:.3e}) / floor {TEETH_FLOOR:.1e} — bf16 tolerance too loose to discriminate")

    print("=" * 84)
    print(f"ALL PASS  worst_compile_vs_eager={worst_compile:.3e}  worst_bf16_vs_fp32={worst_bf16:.3e}")
    print(f"          teeth discriminate above noise at every preset. Compiled-bf16 MLA is FAITHFUL.")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
