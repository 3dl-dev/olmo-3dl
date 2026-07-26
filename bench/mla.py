"""
Multi-head Latent Attention (MLA) — DeepSeek-V2 style — as an olmo-3dl matched arm.

OLMo-core (2.5.0 @ fa6c501) ships MHA/GQA, sliding-window, RoPE, qk-norm, gating and
GatedDeltaNet, but NO latent attention. This module implements MLA and plugs into
OLMo-core's transformer via the ``SequenceMixerConfig`` seam (the same seam GQA attention
and GatedDeltaNet use): a block's ``sequence_mixer`` is any ``SequenceMixerConfig`` whose
``.build(...)`` returns a ``SequenceMixer`` ``nn.Module``. We register ``MLAAttentionConfig``
as ``"mla"`` and swap ONLY the block's sequence_mixer for the MLA arm — norms, feed-forward,
optimizer, schedule, data order and init seed are untouched (matched-arm contract).

MLA (DeepSeek-V2, https://arxiv.org/abs/2405.04434):
  * KV is compressed to a low-rank joint latent  c_kv = W_dkv x   (dim = kv_lora_rank),
    RMS-normed, then up-projected per-head to the content keys (k_nope) and values (v).
  * RoPE cannot ride on the compressed latent (it must stay position-free so the latent is
    the only thing you'd cache at inference), so MLA carries a small DECOUPLED rope key
    k_rope = W_kr x  (shared across heads) and a per-head rope query slice q_rope, applies
    RoPE only to those, and concatenates them onto the content component:
        q_h = [ q_nope_h ; q_rope_h ]      k_h = [ k_nope_h ; k_rope (shared) ]
    Attention runs with head_dim = qk_nope_head_dim + qk_rope_head_dim; scale = 1/sqrt(that).
  * Query may optionally be compressed too (q_lora_rank); default None = project q directly.

Everything about masking (causal + OLMo3 sliding-window pattern) mirrors OLMo-core's
``TorchAttentionBackend`` so the MLA arm sees the SAME attention mask the GQA baseline does.
"""

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed import DeviceMesh
from torch.distributed.tensor import Placement

from olmo_core.config import DType
from olmo_core.exceptions import OLMoConfigurationError
from olmo_core.nn.attention import SlidingWindowAttentionConfig
from olmo_core.nn.attention.base import SequenceMixer, SequenceMixerConfig
from olmo_core.nn.attention.ring import RingContextParallelStyle, UlyssesContextParallelStyle
from olmo_core.nn.buffer_cache import BufferCache
from olmo_core.nn.layer_norm import LayerNormConfig, LayerNormType
from olmo_core.nn.rope import RoPEConfig, RotaryEmbedding

if TYPE_CHECKING:
    from olmo_core.nn.transformer.init import InitMethod

log = logging.getLogger(__name__)


@SequenceMixerConfig.register("mla")
@dataclass
class MLAAttentionConfig(SequenceMixerConfig["SequenceMixer"]):
    """
    Config for :class:`MLAAttention`. Built from the baseline attention config's shared
    fields (n_heads, head_dim, rope, qk_norm, sliding_window, dtype) so the MLA arm inherits
    the exact OLMo3 head count / rope / norm / SWA-pattern surrounding attention.
    """

    n_heads: int = 16
    head_dim: Optional[int] = None
    """Base head dim (defaults to d_model // n_heads). Drives the MLA sub-dims below."""

    # MLA rank / head-dim structure. Defaults scale off the base head_dim so the arm is
    # sensible across the 60M-1B ladder without per-model tuning.
    kv_lora_rank: Optional[int] = None
    """Compressed KV latent dim (d_c). Default: 4 * head_dim."""
    q_lora_rank: Optional[int] = None
    """Compressed query latent dim. Default None = project the query directly (no q compression)."""
    qk_nope_head_dim: Optional[int] = None
    """Per-head content (non-rope) dim. Default: head_dim."""
    qk_rope_head_dim: Optional[int] = None
    """Per-head decoupled-RoPE dim. Default: head_dim // 2."""
    v_head_dim: Optional[int] = None
    """Per-head value dim. Default: head_dim."""

    rope: Optional[RoPEConfig] = None
    qk_norm: Optional[LayerNormConfig] = None
    """Norm applied to the compressed latents (kv, and q if q_lora_rank set). MLA always norms
    the latent; if this is None a default RMSNorm is used."""
    dtype: DType = DType.float32
    sliding_window: Optional[SlidingWindowAttentionConfig] = None

    # ---- resolved sub-dim helpers -------------------------------------------------
    def _dims(self, d_model: int):
        head_dim = self.head_dim or (d_model // self.n_heads)
        qk_nope = self.qk_nope_head_dim or head_dim
        qk_rope = self.qk_rope_head_dim if self.qk_rope_head_dim is not None else max(head_dim // 2, 1)
        v_hd = self.v_head_dim or head_dim
        kv_lora = self.kv_lora_rank or (4 * head_dim)
        return head_dim, qk_nope, qk_rope, v_hd, kv_lora

    def num_params(self, d_model: int) -> int:
        _, qk_nope, qk_rope, v_hd, kv_lora = self._dims(d_model)
        H = self.n_heads
        p = 0
        # Query path.
        if self.q_lora_rank is not None:
            p += d_model * self.q_lora_rank                       # W_dq
            p += self.q_lora_rank * H * (qk_nope + qk_rope)       # W_uq
            p += self.q_lora_rank                                 # q latent norm (RMS weight)
        else:
            p += d_model * H * (qk_nope + qk_rope)                # W_q
        # KV path.
        p += d_model * (kv_lora + qk_rope)                        # W_dkv (+ decoupled key rope)
        p += kv_lora * H * (qk_nope + v_hd)                       # W_ukv
        p += kv_lora                                              # kv latent norm (RMS weight)
        # Output.
        p += H * v_hd * d_model                                   # W_out
        return p

    def build(
        self,
        d_model: int,
        *,
        layer_idx: int,
        n_layers: int,
        init_device: str = "cpu",
        cache: Optional[BufferCache] = None,
    ) -> "SequenceMixer":
        head_dim, qk_nope, qk_rope, v_hd, kv_lora = self._dims(d_model)

        # Resolve per-layer sliding window exactly like AttentionConfig.build does, and honor
        # rope.no_global_rope on global (full-attention) layers.
        window_size: Optional[int] = None
        rope = self.rope
        if self.sliding_window is not None and self.sliding_window.should_use_swa(layer_idx, n_layers):
            window_size = self.sliding_window.get_window_size(layer_idx, n_layers)
        else:  # global (non-SWA) layer
            if rope is not None and rope.no_global_rope:
                rope = None

        return MLAAttention(
            d_model=d_model,
            n_heads=self.n_heads,
            qk_nope_head_dim=qk_nope,
            qk_rope_head_dim=qk_rope,
            v_head_dim=v_hd,
            kv_lora_rank=kv_lora,
            q_lora_rank=self.q_lora_rank,
            rope=rope,
            qk_norm=self.qk_norm,
            window_size=window_size,
            dtype=self.dtype.as_pt(),
            init_device=init_device,
            cache=cache,
        )


class MLAAttention(SequenceMixer):
    """DeepSeek-V2 Multi-head Latent Attention. See module docstring for the math."""

    def __init__(
        self,
        *,
        d_model: int,
        n_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        kv_lora_rank: int,
        q_lora_rank: Optional[int] = None,
        rope: Optional[RoPEConfig] = None,
        qk_norm: Optional[LayerNormConfig] = None,
        window_size: Optional[int] = None,
        dtype: torch.dtype = torch.float32,
        init_device: str = "cpu",
        cache: Optional[BufferCache] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.softmax_scale = 1.0 / math.sqrt(self.qk_head_dim)

        # Latent norm config (MLA always RMS-norms its compressed latents).
        norm_cfg = qk_norm if qk_norm is not None else LayerNormConfig(name=LayerNormType.rms, bias=False, dtype=DType.from_pt(dtype))

        # ---- Query path -----------------------------------------------------------
        if q_lora_rank is not None:
            self.w_dq = nn.Linear(d_model, q_lora_rank, bias=False, dtype=dtype, device=init_device)
            self.q_norm = norm_cfg.build(size=q_lora_rank, init_device=init_device)
            self.w_uq = nn.Linear(
                q_lora_rank, n_heads * self.qk_head_dim, bias=False, dtype=dtype, device=init_device
            )
            self.w_q = None
        else:
            self.w_q = nn.Linear(
                d_model, n_heads * self.qk_head_dim, bias=False, dtype=dtype, device=init_device
            )
            self.w_dq = None
            self.w_uq = None
            self.q_norm = None

        # ---- KV path --------------------------------------------------------------
        # W_dkv produces [ compressed kv latent (kv_lora_rank) | decoupled key rope (qk_rope) ].
        self.w_dkv = nn.Linear(
            d_model, kv_lora_rank + qk_rope_head_dim, bias=False, dtype=dtype, device=init_device
        )
        self.kv_norm = norm_cfg.build(size=kv_lora_rank, init_device=init_device)
        self.w_ukv = nn.Linear(
            kv_lora_rank, n_heads * (qk_nope_head_dim + v_head_dim), bias=False, dtype=dtype, device=init_device
        )

        # ---- Output ---------------------------------------------------------------
        self.w_out = nn.Linear(
            n_heads * v_head_dim, d_model, bias=False, dtype=dtype, device=init_device
        )

        # ---- Decoupled RoPE (dim = qk_rope_head_dim) ------------------------------
        self.rope: Optional[RotaryEmbedding] = None
        if rope is not None:
            if rope.name == "fused":
                raise OLMoConfigurationError("fused RoPE is not compatible with MLAAttention")
            built = rope.build(self.qk_rope_head_dim, cache=cache)
            if not isinstance(built, RotaryEmbedding):
                raise OLMoConfigurationError(
                    f"MLAAttention requires the default RotaryEmbedding, got {type(built).__name__}"
                )
            self.rope = built

        # OLMo-core's torch backend uses a left-only window of (window_size - 1, 0).
        self.window_size = window_size

    def _attn_mask(self, T: int, device: torch.device) -> Optional[torch.Tensor]:
        """Causal (+ left sliding-window) boolean mask, True = keep. None => pure causal."""
        if self.window_size is None:
            return None
        idx = torch.arange(T, device=device)
        causal = idx[:, None] >= idx[None, :]
        # left window of size (window_size - 1): keep keys within [i-(w-1), i].
        within = (idx[:, None] - idx[None, :]) <= (self.window_size - 1)
        return causal & within

    def forward(
        self,
        x: torch.Tensor,
        cu_doc_lens: Optional[torch.Tensor] = None,
        cu_doc_lens_q: Optional[torch.Tensor] = None,
        cu_doc_lens_k: Optional[torch.Tensor] = None,
        max_doc_len: Optional[int] = None,
        max_doc_len_q: Optional[int] = None,
        max_doc_len_k: Optional[int] = None,
        local_k_slice: Optional[slice] = None,
        pos_sin: Optional[torch.Tensor] = None,
        pos_cos: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
        cache_leftpad: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        if any(
            v is not None
            for v in (cu_doc_lens, cu_doc_lens_q, cu_doc_lens_k, max_doc_len, max_doc_len_q, max_doc_len_k)
        ):
            # Mirrors TorchAttentionBackend, which also rejects intra-document masking.
            raise RuntimeError("MLAAttention does not support intra-document masking (cu_doc_lens)")
        if cache_leftpad is not None:
            raise NotImplementedError("cache_leftpad is not supported by MLAAttention")

        B, T, _ = x.shape
        H = self.n_heads

        # ---- Query ----------------------------------------------------------------
        if self.w_q is not None:
            q = self.w_q(x)
        else:
            q = self.w_uq(self.q_norm(self.w_dq(x)))
        q = q.view(B, T, H, self.qk_head_dim)
        q_nope, q_rope = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # ---- KV compression -------------------------------------------------------
        c = self.w_dkv(x)
        c_kv, k_rope = torch.split(c, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        c_kv = self.kv_norm(c_kv)
        kv = self.w_ukv(c_kv).view(B, T, H, self.qk_nope_head_dim + self.v_head_dim)
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        # Decoupled key rope is shared across heads: (B, T, 1, qk_rope_head_dim).
        k_rope = k_rope.view(B, T, 1, self.qk_rope_head_dim)

        # ---- Decoupled RoPE -------------------------------------------------------
        if self.rope is not None:
            q_rope, k_rope = self.rope(q_rope, k_rope, head_first=False)

        # Assemble per-head q / k (content ++ rope). k_rope broadcast to all heads.
        q = torch.cat([q_nope, q_rope], dim=-1)                       # (B, T, H, qk_head_dim)
        k = torch.cat([k_nope, k_rope.expand(B, T, H, self.qk_rope_head_dim)], dim=-1)

        # ---- SDPA (B, H, T, D) ----------------------------------------------------
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        attn_mask = self._attn_mask(T, x.device)
        att = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            is_causal=attn_mask is None,
            scale=self.softmax_scale,
        )
        att = att.transpose(1, 2).reshape(B, T, H * self.v_head_dim)
        return self.w_out(att)

    # ---- init / parallel / flops --------------------------------------------------
    def init_weights(
        self,
        *,
        init_method: "InitMethod",
        d_model: int,
        block_idx: int,
        num_blocks: int,
        std: float = 0.02,
        generator: Optional[torch.Generator] = None,
    ) -> None:
        from olmo_core.nn.transformer.init import InitMethod, init_linear

        in_projs = [p for p in (self.w_q, self.w_dq, self.w_uq, self.w_dkv, self.w_ukv) if p is not None]
        for w in in_projs:
            if init_method == InitMethod.fan_in:
                w_std = w.in_features**-0.5
            elif init_method == InitMethod.normalized:
                w_std = d_model**-0.5
            else:
                w_std = std
            init_linear(w, std=w_std, generator=generator)

        # Output projection: depth-scaled like the baseline Attention.w_out.
        if init_method == InitMethod.fan_in:
            out_std = self.w_out.in_features**-0.5
        elif init_method == InitMethod.llama:
            out_std = std / (2 * num_blocks) ** 0.5
        elif init_method == InitMethod.llama_depth:
            out_std = std / (2 * (block_idx + 1)) ** 0.5
        elif init_method == InitMethod.normalized:
            out_std = (d_model**-0.5) / (2 * num_blocks) ** 0.5
        else:
            out_std = std
        init_linear(self.w_out, std=out_std, generator=generator)

    def apply_tp(
        self,
        tp_mesh: DeviceMesh,
        input_layout: Optional[Placement] = None,
        output_layout: Optional[Placement] = None,
        use_local_output: bool = True,
        float8_enabled: bool = False,
    ):
        del tp_mesh, input_layout, output_layout, use_local_output, float8_enabled
        raise NotImplementedError("Tensor parallelism is not implemented for MLAAttention")

    def apply_cp(
        self,
        cp_mesh: DeviceMesh,
        ring: Optional[RingContextParallelStyle] = None,
        uly: Optional[UlyssesContextParallelStyle] = None,
    ):
        del cp_mesh, ring, uly
        raise NotImplementedError("Context parallelism is not implemented for MLAAttention")

    def num_flops_per_token(self, seq_len: int) -> int:
        # 6 FLOPs/param (fwd+bwd) for the projections.
        param_flops = 6 * sum(p.numel() for p in self.parameters())
        # Attention QK^T and Attn@V. Effective seq len limited by the window.
        eff = min(self.window_size, seq_len) if self.window_size else seq_len
        attn_flops = 6 * self.n_heads * (self.qk_head_dim + self.v_head_dim) * eff
        return param_flops + attn_flops
