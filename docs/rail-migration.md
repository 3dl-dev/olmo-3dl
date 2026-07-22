# olmo-3dl → GPU rail migration (2026-07-21)

How olmo-3dl batches run **from now on**. Supersedes the direct-`torchrun` +
mkdir-lock path (`scripts/gpu_run.sh`, `scripts/run_floor_parallel.sh`,
`scripts/run_muon_parallel.sh`, `scripts/run_muon_arm.sh` — all now **DEPRECATED**).
Authority: `~/projects/mainframe/docs/ops/agent-gpu-rail-guide.md`.

## Why the old path had to go

The Muon batch (2026-07-21) ran the old way: `nohup` on the trainer, direct `torchrun`
pinned to `CUDA_VISIBLE_DEVICES`, coordinated by the advisory `mkdir /tmp/gpu-lock`.
While it held both cards at ~99%, a rail submit failed with
**`insufficient free GPUs: need 1, none available`** — a direct-`torchrun` job occupies
the GPUs *outside* the rail's lease accounting, so the two schemes cannot share the same
cards. **Quiescing the old path (no more direct `torchrun`) is a precondition for the
rail to own the GPUs.**

## The model (rail guide, condensed)

- One CLI, `gpu`; six frozen verbs: `submit` `status` `logs` `wait` `cancel` `artifacts`.
  **Zero credentials** — the broker/kubeconfig/registry live behind the façade.
- You declare a **spec** (WHAT), never WHERE/WHICH card. Submit with **`gpu submit -spec <file>`**
  (a `-spec` flag — positional/stdin are rejected; per-field `-name/-gpus/-image/-command/...`
  overrides exist).
- Job identity = its **`name`**; a rebooted/compacted agent resumes with `gpu status <name>`.
- Jobs run as k3s Jobs on the GPU-worker node with tank mounted: `/data/models` (ro),
  `/data/huggingface` (ro), and a per-job **outputs** mount (rw) that survives the pod.
- **GPUs advertise 0 until the human-gated cutover** — pre-cutover, `gpus: either|1|2` only
  schedules once cards are actually free (there is no `gpus: 0` CPU lane; schema is `1|2|either`).
  Nothing in a spec changes at cutover.

## olmo-3dl specifics (built this session)

- **Environment image:** `bench/rail/Dockerfile` → env name **`olmo3-bench-v1`**. Reproduces
  the exact trainer venv that produced the Muon arm: olmo_core 2.5.0 @ `fa6c501`, dion 0.1.0
  @ `dd6c02f`, torch 2.13.0, triton 3.7.1, numpy 2.5.1, ai2-olmo-eval 0.9.0. Env names are
  **immutable** — deps change ⇒ bump to `olmo3-bench-v2`.
- **Specs:** `bench/rail/gen_specs.sh` emits one declarative spec per (arm, seed) into
  `bench/rail/specs/` — same matrix as the old `run_muon_parallel.sh`, but the rail schedules
  them (we no longer fan out or hold a lock). `bench/rail/submit_batch.sh` submits them and
  reports; `WAIT=1` blocks on each and prints its artifacts path.
- **Harness:** `bench/train_olmo3.py` is unchanged except results go to the outputs mount via
  `--save-folder /outputs/<name>` (set in each spec).

## Run a batch (post-cutover, or whenever cards are free)

```bash
# ON workshop, once per env. $R = the rail registry LAN address (internal rail guide;
# never committed). Image builds FROM the shared torch-base, so it's a thin/fast push.
R=<rail-registry>
docker build --build-arg RAIL_REGISTRY=$R -f bench/rail/Dockerfile -t $R/olmo3-bench-v1:latest .
docker push $R/olmo3-bench-v1:latest

# then, entirely through `gpu`:
bench/rail/gen_specs.sh                 # (re)generate specs/
bench/rail/submit_batch.sh              # gpu submit -spec each; rail schedules them
gpu status                             # what's running/queued/where
gpu logs muon-slaw-190M-s0             # tail a job
WAIT=1 bench/rail/submit_batch.sh       # or block + collect artifacts paths
```

## Proven this session (rail probe, cards free)

- **Six-verb contract works for our account:** submit → status → logs → artifacts all behave.
  A busybox probe (`gpus: either`) scheduled + ran to exit 0.
- **Runtime confirmed:** pods start with **`PWD=/outputs`** (rw outputs mount; host path
  `/data/training/<name>`). `/data/models` + `/data/huggingface` are mounted **ro**. Specs now use
  the **absolute** baked-in harness path (`/opt/olmo-3dl/bench/train_olmo3.py`) and `--save-folder
  /outputs` (fixed in `gen_specs.sh`).
- **Pre-cutover = FAKE-GPU leases.** The rail schedules jobs now on `k3s-worker:FAKE-GPU-N`, but
  there is no real CUDA device until cutover — so a GPU *training* smoke can't truly run yet.
  (Also: fake-GPU capacity is finite; a submit can transiently fail `insufficient free GPUs` when
  other agents hold the fake leases — just resubmit.)

## CUTOVER HAPPENED (2026-07-21) + the "no NVIDIA driver" episode (rail-side, fixed)

- **Cutover is done:** the rail now hands out real CUDA leases (real GPU UUIDs, not
  `FAKE-GPU-N`). Two real GPUs on the worker: `GPU-0adf3166…` (3090) and `GPU-a12d6c7e…`
  (A4500).
- **The "Found no NVIDIA driver" failures were a RAIL bug, NOT our image.** On 2026-07-21
  every `gpus: 1` job (both `olmo3-bench-v1` and `olmo3-bench-v2`) died at
  `torch.cuda.set_device()` with `RuntimeError: Found no NVIDIA driver`. **Root cause (per the
  rail owner):** a stale shared `gpu` binary + a fragile env-var flip (`GPU_FACADE_ENABLE_GPU`)
  meant `--gpus 1` silently produced a pod that **never requested `nvidia.com/gpu`** — so it ran
  on no GPU. The runtime itself was fine. **This had nothing to do with from-scratch vs
  `FROM torch-base`** — my earlier "v1 broken, v2 fixes it" note was a misdiagnosis.
- **Rail fix landed (façade now fails loud):** the façade checks the node's live allocatable GPU
  count at submit and either requests the GPU or fails clearly ("node advertises 0 — use
  gpus:0"). `GPU_FACADE_ENABLE_GPU` is gone. A wrong/never-pushed image name now fails in
  seconds with a reason; `gpu status` says why a job is queued (pulling vs stuck). **Agents must
  use the shared PATH `gpu` (`~/.local/bin/gpu`) — a stale self-built copy is what bit us.**
  Proven live by the owner: `gpu submit --gpus 1 --image olmo3-bench-v2` → CUDA True on the 3090.
- **Use `olmo3-bench-v2`** (built + pushed 2026-07-21). Committed lean Dockerfile (`FROM
  192.168.2.43:30500/torch-base:latest` + olmo_core 2.5.0 @ fa6c501, dion 0.1.0, ai2-olmo-eval
  0.9.0); push shows layers **Mounted from torch-base** (proper dedup). It's the leaner recipe and
  now the `gen_specs.sh` default — NOT because it "fixed" anything (v1 would work now too), just
  the correct committed build. Env names are immutable.
- **When resubmitting after a failed run:** the rail holds job **name** as permanent identity —
  a failed `base25-190M-s0` cannot be resubmitted under that name; use a fresh `-name` (e.g.
  `-r3`). The `command`/`outputs` in the spec are unchanged, so results still land correctly.

## Open items

1. **DID IT TRAIN? (verify, don't assume).** `base25-190M-s0-r3` submitted on v2 with the fixed
   binary — confirm via `gpu logs` that it clears CUDA init and logs training steps before
   claiming the floor seed. That single job doubles as the v2 real-GPU training smoke and
   supplies the 3rd clean baseline seed (the one that died at 583/900 — see muon-arm.md).
2. **Then the `longer-budget Muon efficiency` run.** Full 9-spec matrix on v2 is available via
   `bench/rail/submit_batch.sh`; only `base25-s0` is strictly needed for the clean floor (the
   other 8 already ran on the old direct-torchrun path and produced the Muon positive).

## Deprecated (do not use for new batches)

`scripts/gpu_run.sh`, `scripts/run_floor_parallel.sh`, `scripts/run_baseline_floor.sh`,
`scripts/run_floor_recover.sh`, `scripts/run_muon_parallel.sh`, `scripts/run_muon_arm.sh` —
direct-`torchrun` + mkdir-lock. Kept for provenance of the 2026-07 floor + Muon results only.
