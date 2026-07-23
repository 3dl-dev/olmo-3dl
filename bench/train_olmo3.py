"""
olmo-3dl bench: matched-arm training harness on the real OLMo 3 flow (OLMo-core).

This is a lightly-adapted copy of OLMo-core's local example
(`src/examples/llm/train.py`) — kept close to the known-good original on purpose —
with the changes we need for a small-scale, matched-arm A/B testbed:

  * model factory defaults to an OLMo *3* preset (sliding-window + QK-norm + RoPE +
    post-norm + z-loss, faithful to the OLMo 3 architecture); pass --model-factory
    olmo3_60M / olmo3_190M / olmo3_370M / olmo3_1B to move up the ladder.
  * a --tokenizer switch:
      - gpt2   (default): streams the c4-en sample from olmo-data.org. FAST, known-good.
                          Use for the SMOKE TEST — "does the loop run on our GPUs".
      - dolma2          : the faithful OLMo 3 tokenizer. Point --data-root/--data-glob
                          at Dolma 3 preprocessed shards (olmo-data.org/preprocessed/
                          dolma3-0625/...) for the REAL matched-arm runs.
  * --seed exposed (init_seed + data seed) so we can run the multi-seed NOISE FLOOR
    the 2026 "Do Transformer Modifications Transfer at 1-3B" replication requires
    before trusting any single arm's delta.
  * save/work dirs default under /data on the trainer (root fs is ~full).
  * built-in LM eval + hellaswag downstream eval (from the upstream example) — this is
    the downstream-not-just-loss discipline; do NOT disable it for real runs.

There is NO technique in this file yet. It is the BASELINE arm and the substrate every
other arm plugs into. Arm #1 (Muon) will be a variant that swaps AdamWConfig for a Muon
optimizer config; keep init/data-order/seq-len/token-budget identical across arms.

Run (single GPU) on the trainer, always via scripts/gpu_run.sh so the GPU lock is held:
    torchrun --nproc-per-node=1 bench/train_olmo3.py smoke-01 --model-factory olmo3_60M
Dry-run the config (no GPU, no torchrun) to eyeball it:
    python bench/train_olmo3.py smoke-01 --model-factory olmo3_60M --dry-run
"""

import argparse
import logging
import os
import sys
from dataclasses import dataclass
from typing import List, Optional, cast

import rich

from olmo_core.config import Config, DType
from olmo_core.data import (
    NumpyDataLoaderConfig,
    NumpyFSLDatasetConfig,
    NumpyPaddedFSLDatasetConfig,
    TokenizerConfig,
)
from olmo_core.data.numpy_dataset import NumpyDatasetConfig
from olmo_core.distributed.parallel import DataParallelType
from olmo_core.distributed.utils import get_rank
from olmo_core.nn.transformer import TransformerConfig
from olmo_core.optim import AdamWConfig, CosWithWarmup, OptimGroupOverride
from olmo_core.train import (
    Duration,
    TrainerConfig,
    prepare_training_environment,
    teardown_training_environment,
)
from olmo_core.train.callbacks import (
    CheckpointerCallback,
    ConfigSaverCallback,
    DownstreamEvaluatorCallbackConfig,
    GPUMemoryMonitorCallback,
    LMEvaluatorCallbackConfig,
)
from olmo_core.train.train_module import (
    TransformerDataParallelConfig,
    TransformerTrainModuleConfig,
)
from olmo_core.utils import seed_all

log = logging.getLogger(__name__)

# --- Data roots -------------------------------------------------------------------
# gpt2 / c4-en sample (smoke test): streamed from olmo-data.org unless a local mirror
# exists. dolma2 / Dolma 3 shards (faithful runs): pass --data-root + --data-glob.
GPT2_DATA_ROOT = "http://olmo-data.org/examples/c4-en/gpt2"
# One real Dolma 3 preprocessed shard (dolma3 tokenizer). More shards under the same
# prefix; list them explicitly for a matched, fixed data order across arms/seeds.
DOLMA3_DATA_ROOT = "https://olmo-data.org/preprocessed/dolma3-0625/v0.1-official/allenai/dolma3-tokenizer"


@dataclass
class ExperimentConfig(Config):
    model: TransformerConfig
    dataset: NumpyDatasetConfig
    data_loader: NumpyDataLoaderConfig
    trainer: TrainerConfig
    train_module: TransformerTrainModuleConfig
    init_seed: int = 12536


def _resolve_data(opts):
    """Return (tokenizer_config, train_paths, eval_paths) for the chosen tokenizer."""
    if opts.tokenizer == "gpt2":
        tok = TokenizerConfig.gpt2()
        root = (opts.data_root or GPT2_DATA_ROOT).rstrip("/")
        train_paths = [f"{root}/c4-train.00000-00099.npy"]
        eval_paths = [f"{root}/c4-validation.00000-00008.npy"]
    elif opts.tokenizer == "dolma2":
        tok = TokenizerConfig.dolma2()
        root = (opts.data_root or DOLMA3_DATA_ROOT).rstrip("/")
        # For a faithful run, list explicit shard paths here (fixed order across arms).
        # --data-glob lets you override; default is a single science shard for a first pass.
        globs = opts.data_glob or ["olmocr_science_pdfs/science_math_and_technology/000000.npy"]
        train_paths = [f"{root}/{g}" for g in globs]
        # Hold out a shard for LM eval; caller should supply a real held-out shard via
        # --eval-glob for the matched runs. Fall back to the last train shard (smoke only).
        eval_globs = opts.eval_glob or globs[-1:]
        eval_paths = [f"{root}/{g}" for g in eval_globs]
    else:
        raise ValueError(f"unknown tokenizer: {opts.tokenizer}")
    return tok, train_paths, eval_paths


def _muon_scaling_lr(num_params: int) -> float:
    """Ai2's Muon LR scaling law (OLMo-core 2026Q1 muon_ladder.py; CorpusID:270764838).

        lr = 0.0047 * (N / 108e6) ** (-1/3)

    Ai2 additionally halve it for a WSD schedule; our floor uses cosine, so we do NOT halve.
    N here is the model's param count passed to their run-configurator. Used only as the
    DEFAULT when --muon-lr is not given — override explicitly for a tuned run.
    """
    return 0.0047 * (num_params / 108_000_000.0) ** (-1.0 / 3.0)


def _build_optim(opts):
    """Return the optimizer config for the selected arm.

    BASELINE (adamw): byte-for-byte the OLMo-core AdamW block the noise floor was run on.
    MUON: swap in olmo_core.optim.MuonConfig (a Muon+AdamW hybrid — Muon on 2D hidden
    matrices, AdamW on embeddings / norms / lm_head, handled internally by MuonConfig's
    default_group_overrides; do NOT pass group_overrides, it raises). Everything else
    (init, data order, seq-len, token budget, schedule, grad-clip) stays identical — the
    matched-arm contract. MuonConfig requires olmo_core >= 2.5.0 AND the `dion` package;
    it is imported lazily so the baseline arm still runs on 2.4.0 where Muon is absent.
    """
    if opts.optimizer == "adamw":
        return AdamWConfig(
            lr=opts.lr,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            group_overrides=[
                OptimGroupOverride(params=["embeddings.weight"], opts=dict(weight_decay=0.0))
            ],
            fused=True,
        )
    elif opts.optimizer == "muon":
        try:
            from olmo_core.optim import MuonConfig  # olmo_core >= 2.5.0
            from olmo_core.optim.muon import MuonAdjustLRStrategy
        except ImportError as e:
            raise RuntimeError(
                "Muon arm needs olmo_core >= 2.5.0 (installed 2.4.0 has no Muon) and the "
                "`dion` package (pip install git+https://github.com/microsoft/dion.git). "
                "See docs/results/muon-arm.md for the env-upgrade + baseline-rerun plan."
            ) from e
        lr = opts.muon_lr if opts.muon_lr is not None else _muon_scaling_lr(opts.muon_num_params)
        log.info(f"[muon] base lr={lr:.6f} (adjust_lr={opts.muon_adjust_lr}, mu={opts.muon_mu})")
        return MuonConfig(
            lr=lr,
            mu=opts.muon_mu,
            betas=(0.9, 0.95),          # AdamW side of the hybrid — matched to baseline
            weight_decay=0.1,           # matched to baseline
            adjust_lr=MuonAdjustLRStrategy(opts.muon_adjust_lr),
            use_triton=opts.muon_triton,
        )
    else:
        raise ValueError(f"unknown optimizer arm: {opts.optimizer}")


def build_config(opts, overrides: List[str]) -> ExperimentConfig:
    save_folder = opts.save_folder or f"/data/training/olmo-3dl/checkpoints/{opts.run_name}"
    work_dir = opts.work_dir or "/data/training/olmo-3dl/dataset-cache"

    tokenizer_config, train_paths, eval_paths = _resolve_data(opts)

    try:
        factory = getattr(TransformerConfig, opts.model_factory)
    except AttributeError:
        raise ValueError(f"Unknown model factory: {opts.model_factory}")
    # olmo3_* presets default attn_backend=flash_2 (needs the flash-attn wheel). Override to
    # "torch" (PyTorch SDPA, works everywhere) when flash-attn isn't installed. Sliding-window
    # is still honored by the torch backend; it's just slower than flash-attn.
    fkwargs = {}
    if opts.attn_backend:
        fkwargs["attn_backend"] = opts.attn_backend
    model_config = factory(vocab_size=tokenizer_config.padded_vocab_size(), **fkwargs)

    log.info(f"tokenizer={opts.tokenizer} train_paths={train_paths}")
    dataset_config = NumpyFSLDatasetConfig(
        paths=train_paths,
        sequence_length=opts.sequence_length,
        tokenizer=tokenizer_config,
        work_dir=work_dir,
    )

    data_loader_config = NumpyDataLoaderConfig(
        global_batch_size=opts.global_batch_size,  # tokens, not instances
        seed=opts.seed,  # data order — part of the matched-arm contract
        num_workers=4,
    )

    optim_config = _build_optim(opts)

    train_module_config = TransformerTrainModuleConfig(
        rank_microbatch_size=opts.rank_microbatch_size,  # tokens; shrink if OOM on 20-24GB
        max_sequence_length=opts.sequence_length,
        optim=optim_config,  # arm swap: AdamW baseline vs Muon (see _build_optim). ONLY thing that differs.
        compile_model=True,
        dp_config=TransformerDataParallelConfig(
            name=DataParallelType.fsdp, param_dtype=DType.bfloat16, reduce_dtype=DType.float32
        ),
        max_grad_norm=1.0,
        scheduler=CosWithWarmup(warmup_steps=opts.warmup_steps),
    )

    trainer_config = (
        TrainerConfig(
            save_folder=save_folder,
            save_overwrite=True,
            metrics_collect_interval=5,
            cancel_check_interval=5,
            max_duration=Duration.steps(opts.max_steps),
            # OLMo-core's Trainer saves checkpoints on its OWN via this native flag,
            # independent of the CheckpointerCallback — removing the callback alone did NOT
            # stop the 2.2G/step saves that filled /data. This is the real disable knob.
            no_checkpoints=opts.no_checkpoints,
        )
        .with_callback("gpu_monitor", GPUMemoryMonitorCallback())
        .with_callback("config_saver", ConfigSaverCallback())
    )
    # Checkpointing is opt-out. These matched-arm bench runs only consume metrics from the
    # logs (final CE + hellaswag) — the weights are never used — and ephemeral checkpoints
    # every 250 steps fill /data (host path behind the /outputs mount), which crashed sweep
    # runs mid-training with ENOSPC. Skip it with --no-checkpoints. Disabling checkpoint I/O
    # does NOT change the optimization, so arms stay matched.
    if not opts.no_checkpoints:
        trainer_config = trainer_config.with_callback(
            "checkpointer",
            CheckpointerCallback(save_interval=1000, ephemeral_save_interval=250, save_async=True),
        )

    # Evaluators are opt-in. The held-out LM-loss evaluator needs a per-shard doc-index
    # metadata file (.csv.gz) alongside the eval .npy — Dolma 3 shards ship this; the
    # streamed c4/gpt2 example validation set does NOT, so keep --lm-eval off for c4 smoke.
    if opts.lm_eval:
        trainer_config = trainer_config.with_callback(
            "lm_evaluator",
            LMEvaluatorCallbackConfig(
                eval_dataset=NumpyPaddedFSLDatasetConfig(
                    paths=eval_paths,
                    metadata=[{"label": "heldout"}],
                    sequence_length=opts.sequence_length,
                    tokenizer=tokenizer_config,
                    work_dir=work_dir,
                ),
                eval_interval=opts.eval_interval,
                eval_duration=Duration.steps(50),
            ),
        )
    # Downstream signal (hellaswag) — not just loss (2026 noise-floor lesson). Uses OLMo-core's
    # own in-loop eval data bucket, independent of the training corpus.
    if opts.downstream:
        trainer_config = trainer_config.with_callback(
            "downstream_evaluator",
            DownstreamEvaluatorCallbackConfig(
                tasks=["hellaswag"],
                tokenizer=tokenizer_config,
                eval_interval=opts.eval_interval,
            ),
        )

    config = ExperimentConfig(
        model=model_config,
        dataset=dataset_config,
        data_loader=data_loader_config,
        train_module=train_module_config,
        trainer=trainer_config,
        init_seed=opts.seed,
    )
    return config.merge(overrides)


def train(config: ExperimentConfig):
    if get_rank() == 0:
        rich.print(config)
    seed_all(config.init_seed)
    model = config.model.build(init_device="meta")
    train_module = config.train_module.build(model)
    dataset = config.dataset.build()
    data_loader = config.data_loader.build(dataset, dp_process_group=train_module.dp_process_group)
    trainer = config.trainer.build(train_module, data_loader)
    config_dict = config.as_config_dict()
    cast(ConfigSaverCallback, trainer.callbacks["config_saver"]).config = config_dict
    trainer.fit()


def parser_args():
    p = argparse.ArgumentParser(
        prog=sys.argv[0],
        usage=f"torchrun --nproc-per-node=1 {sys.argv[0]} RUN_NAME [OPTIONS...] [OVERRIDES...]",
        description="olmo-3dl matched-arm bench on the OLMo 3 flow.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("run_name", type=str)
    p.add_argument("--model-factory", type=str, default="olmo3_60M",
                   help="Any TransformerConfig classmethod. Ladder: olmo3_60M/190M/370M/1B.")
    p.add_argument("--tokenizer", type=str, default="gpt2", choices=["gpt2", "dolma2"],
                   help="gpt2 = fast smoke on c4; dolma2 = faithful OLMo3 flow on Dolma 3.")
    p.add_argument("--attn-backend", type=str, default=None,
                   choices=["flash_2", "flash_3", "flash_4", "torch", "te"],
                   help="Override the olmo3 preset's flash_2 default. Use 'torch' (SDPA) if "
                        "flash-attn isn't installed.")
    p.add_argument("--data-root", type=str, default=None)
    p.add_argument("--data-glob", type=str, nargs="*", default=None,
                   help="dolma2: shard paths under --data-root (fixed order = matched-arm contract).")
    p.add_argument("--eval-glob", type=str, nargs="*", default=None)
    p.add_argument("--sequence-length", type=int, default=2048)
    p.add_argument("--global-batch-size", type=int, default=256 * 1024, help="tokens")
    p.add_argument("--rank-microbatch-size", type=int, default=8 * 1024,
                   help="tokens; drop to 4*1024 if OOM on the A4500 (20GB).")
    p.add_argument("--lr", type=float, default=1e-3, help="AdamW baseline LR (ignored by --optimizer muon).")
    # --- Arm selection --------------------------------------------------------------
    p.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon"],
                   help="adamw = BASELINE arm (noise floor). muon = Arm #1 (needs olmo_core>=2.5.0 + dion).")
    p.add_argument("--muon-lr", type=float, default=None,
                   help="Muon base LR. Default: Ai2 scaling law from --muon-num-params (cosine, no WSD halving).")
    p.add_argument("--muon-num-params", type=int, default=190_000_000,
                   help="Param count fed to the Muon LR scaling law when --muon-lr is unset.")
    p.add_argument("--muon-mu", type=float, default=0.95, help="Muon momentum.")
    p.add_argument("--muon-adjust-lr", type=str, default="rms_norm",
                   choices=["rms_norm", "spectral_norm"],
                   help="rms_norm = Kimi/Moonlight, keeps Muon LR compatible with AdamW's scale (Ai2 default).")
    p.add_argument("--muon-triton", action="store_true",
                   help="Use Triton Newton-Schulz kernels (Ai2 uses this; off by default for first-run safety on Ampere).")
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--max-steps", type=int, default=200, help="smoke default; raise for real runs.")
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--lm-eval", action="store_true",
                   help="Attach held-out LM-loss evaluator (needs eval-shard .csv.gz metadata; "
                        "use for Dolma3 runs, NOT the c4/gpt2 smoke).")
    p.add_argument("--downstream", action="store_true",
                   help="Attach hellaswag downstream evaluator (OLMo-core's own eval data).")
    p.add_argument("--seed", type=int, default=0,
                   help="init + data seed. Sweep this (>=3 values) to build the noise floor.")
    p.add_argument("--no-checkpoints", action="store_true",
                   help="Skip the CheckpointerCallback. Bench runs only need metrics from logs; "
                        "ephemeral checkpoints fill /data and crash runs with ENOSPC. No effect on "
                        "the optimization, so arms stay matched.")
    p.add_argument("--save-folder", type=str, default=None)
    p.add_argument("--work-dir", type=str, default=None)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_known_args()


def main():
    opts, overrides = parser_args()
    config = build_config(opts, overrides)
    if opts.dry_run:
        rich.print(config)
        return
    prepare_training_environment()
    try:
        train(config)
    finally:
        teardown_training_environment()


if __name__ == "__main__":
    main()
