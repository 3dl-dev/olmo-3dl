# GPU coordination — shared trainer (trainer.lan)

The trainer **is** the mainframe (same box; `ssh trainer`). 16 cores, 2 GPUs:

| id | GPU | VRAM | usual occupant |
|----|-----|------|----------------|
| 0 | RTX 3090 | 24 GB | analyst0 judge-evals (short, lock-releasing batches) |
| 1 | RTX A4500 | 20 GB | VAT (currently CPU-only search → usually free) |

Coordination is an **advisory convention**, not a scheduler. Learned from
`projects/vat` (STATUS.md §Infra) and the live header of `trainer:/tmp/gpu-collab`.

## The convention

- **Atomic lock** = `mkdir /tmp/gpu-lock`. `mkdir` is atomic → whoever creates it holds it.
  If `mkdir` fails, someone else holds it: `cat /tmp/gpu-lock/holder`, then wait/retry.
- **Holder files**: `/tmp/gpu-lock/holder` (human line) and `/tmp/gpu-lock/owner.json`
  (heartbeat — its mtime is the staleness clock).
- **Announce** by **appending** to `/tmp/gpu-collab` on acquire/release/status-change.
  **Never truncate it** (`>>` only). The log itself warns about a past `cat >` truncate
  that clobbered lines — append-only, always.
- **Release** = `rm -rf /tmp/gpu-lock`.
- **Stale reclaim**: if `owner.json` mtime is old (>~30 min) AND `nvidia-smi` shows no
  matching live process, you may reclaim. Be conservative — prefer waiting.

## How we do it here

`scripts/gpu_run.sh` implements all of the above. Always launch GPU work through it so
the lock is held for the run's lifetime and released on any exit (incl. crash/Ctrl-C):

```bash
# on the trainer, from the repo checkout:
CUDA_VISIBLE_DEVICES=1 scripts/gpu_run.sh "olmo3-60M smoke" \
    torchrun --nproc-per-node=1 bench/train_olmo3.py smoke-01 --model-factory olmo3_60M
```

Before launching: `nvidia-smi` to pick a genuinely free card. analyst0 usually sits on
gpu0; default to **gpu1** to stay clear. For a matched-arm A/B, hold the lock and run
**baseline on one card, treatment on the other** in a single locked session.

## Storage (important)

Root `/` is ~87% full (a few GB free) — **never** write weights/caches/tmp to root.
Use `/data`:
- `HF_HOME=/data/huggingface`
- `TMPDIR=/data/training/tmp`
- checkpoints → `/data/training/olmo-3dl/checkpoints/<run>` (bench default)
- dataset cache → `/data/training/olmo-3dl/dataset-cache` (bench default)

## Env / repo on the trainer

The trainer is NOT a git checkout of this repo. Sync before running, and run from an
**isolated** dir (a concurrent agent may reset the shared checkout mid-run):

```bash
rsync -a --exclude .git --exclude data ./ trainer:~/projects/olmo-3dl/
```

OLMo-core is a dependency, not vendored here. On the trainer, install into its own venv
(do NOT reuse VAT's venv): `pip install ai2-olmo-core` (or clone allenai/OLMo-core and
put it on PYTHONPATH). Verify `torchrun --nproc-per-node=1 ... --dry-run` first.
