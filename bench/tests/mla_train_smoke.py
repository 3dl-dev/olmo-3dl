"""
MLA tiny training smoke (olmo3dl-b0e, DONE check 1).

Builds the REAL olmo3_60M TransformerConfig, swaps in MLA via the same ``_swap_in_mla`` the
harness uses, materializes on CPU, and runs a short AdamW loop on REAL c4 tokens (from the
local mirror). Asserts: loss descends (roughly monotone, final << initial) and NO NaN/inf in
loss OR any gradient at any step. This exercises the full model+MLA fwd/bwd path — gradients
must flow through the low-rank KV latent and decoupled RoPE without blowing up.

CPU-only, no GPU queue, deterministic. The faithful rail run (train_olmo3.py --attn mla on
c4) is the on-device confirmation; this is the fast local gate.

Run: /data/training/olmo-3dl/venv/bin/python bench/tests/mla_train_smoke.py
"""

import os
import sys

import numpy as np
import torch

_BENCH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)

from olmo_core.nn.transformer import TransformerConfig  # noqa: E402
from olmo_core.data import TokenizerConfig  # noqa: E402
from train_olmo3 import _swap_in_mla  # noqa: E402  (same swap the harness uses)

C4 = "/data/huggingface/c4-mirror/c4-train.00000-00099.npy"
STEPS = 60
B, T = 4, 128
SEED = 0


class _Opts:
    mla_kv_lora_rank = None
    mla_q_lora_rank = None
    mla_qk_rope_head_dim = None


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    tok = TokenizerConfig.gpt2()
    mc = TransformerConfig.olmo3_60M(vocab_size=tok.padded_vocab_size(), attn_backend="torch")
    _swap_in_mla(mc, _Opts())  # MLA arm
    model = mc.build(init_device="cpu")
    model.init_weights(device=torch.device("cpu"))
    model.train()

    n_params = sum(p.numel() for p in model.parameters())
    # Confirm MLA modules are actually in the model (not silently left as GQA).
    from mla import MLAAttention
    n_mla = sum(1 for m in model.modules() if isinstance(m, MLAAttention))
    assert n_mla > 0, "no MLAAttention modules in model — swap failed"
    print(f"model: olmo3_60M+MLA  params={n_params/1e6:.1f}M  mla_blocks={n_mla}")

    # Real c4 tokens: STEPS distinct contiguous windows -> a small streaming batch per step.
    raw = np.fromfile(C4, dtype=np.uint16, count=(STEPS * B * (T + 1)) + 16)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1)

    losses = []
    ptr = 0
    for step in range(STEPS):
        rows = []
        for _ in range(B):
            seg = raw[ptr:ptr + T + 1].astype(np.int64)
            ptr += T + 1
            rows.append(seg)
        batch = torch.from_numpy(np.stack(rows))          # [B, T+1]
        input_ids = batch[:, :-1].contiguous()
        labels = batch[:, 1:].contiguous()

        opt.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels, return_logits=False)
        loss = out.loss if hasattr(out, "loss") else out
        assert torch.isfinite(loss).all(), f"step {step}: non-finite loss {loss.item()}"
        loss.backward()

        bad = [n for n, p in model.named_parameters()
               if p.grad is not None and not torch.isfinite(p.grad).all()]
        assert not bad, f"step {step}: non-finite grads in {bad[:3]}"

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))
        if step % 10 == 0 or step == STEPS - 1:
            print(f"  step {step:3d}  loss={losses[-1]:.4f}")

    first = sum(losses[:5]) / 5
    last = sum(losses[-5:]) / 5
    print(f"\nmean(first5)={first:.4f}  mean(last5)={last:.4f}  drop={first-last:.4f}")
    assert all(np.isfinite(losses)), "non-finite loss encountered"
    assert last < first - 0.3, f"loss did not descend meaningfully ({first:.3f} -> {last:.3f})"
    # roughly monotone: final loss below the run's own early median, no runaway
    assert last < np.median(losses[: STEPS // 2]), "loss trajectory not descending"
    print("PASS  loss descends, no NaN/inf in loss or grads across", STEPS, "steps.")
    print(f"RESULT loss_first5={first:.4f} loss_last5={last:.4f} drop={first-last:.4f} "
          f"mla_blocks={n_mla} params_M={n_params/1e6:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
