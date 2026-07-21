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

## Open items

1. **Image `olmo3-bench-v1` is pushed and in the registry catalog** (CPU dry-run smoke passed).
   NOTE: that pushed image was a from-scratch build (installed torch itself). The committed
   Dockerfile is the *leaner* recipe (`FROM torch-base`, per the guidance). Because rail env
   names are immutable, a lean rebuild should go out as **`olmo3-bench-v2`** — deferred (not worth
   a rebuild right before the reboot; v1 works). A real GPU training smoke waits for cutover.
2. **First real GPU batch is cutover-gated.** At cutover, `bench/rail/submit_batch.sh` runs the
   9-spec matrix unchanged. Immediate first batch to queue: **re-run base25-s0** (died at 583/900 —
   see muon-arm.md) for a clean 3-seed 2.5.0 floor, then the **longer-budget Muon efficiency** run.

## Deprecated (do not use for new batches)

`scripts/gpu_run.sh`, `scripts/run_floor_parallel.sh`, `scripts/run_baseline_floor.sh`,
`scripts/run_floor_recover.sh`, `scripts/run_muon_parallel.sh`, `scripts/run_muon_arm.sh` —
direct-`torchrun` + mkdir-lock. Kept for provenance of the 2026-07 floor + Muon results only.
