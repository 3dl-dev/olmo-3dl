# olmo3-bench rail environment — reproduces the trainer venv that produced the
# Muon arm (olmo_core 2.5.0 @ fa6c501 + dion 0.1.0 @ dd6c02f).
#
# v5 (2026-07-26): deps UNCHANGED from v4 — this bump is a CODE change only. Adds the
# MLA attention arm (bench/mla.py + `--attn {gqa,mla}` in bench/train_olmo3.py). Rail env
# names are immutable, so a code change to the baked-in bench/ COPY must go out under a new
# tag (olmo3-bench-v5). --attn gqa is byte-identical to v4's baseline (verified by config hash).
#
# Built FROM the shared torch base (torch + CUDA + numpy already pinned to the trainer,
# per the rail guide) so this image is just our thin deps + code — fast build, small push,
# layers dedup on the worker. Env names are IMMUTABLE on the rail: to change deps, bump the
# tag AND the --image name (olmo3-bench-v2), never re-push the same name.
#
# The rail registry address is a BUILD-TIME coordinate only — never in a `gpu` spec, never
# committed. Pass it via --build-arg (real value lives in the internal rail guide). Build +
# push ON workshop (docker wired to the rail registry); build context = repo root so the
# COPY lines see bench/ and scripts/:
#   R=<rail-registry>   # the real LAN address, from the internal rail guide
#   docker build --build-arg RAIL_REGISTRY=$R -f bench/rail/Dockerfile -t $R/olmo3-bench-v1:latest .
#   docker push $R/olmo3-bench-v1:latest
ARG RAIL_REGISTRY=rail-registry.local
FROM ${RAIL_REGISTRY}/torch-base:latest

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
# git is needed for the git+ installs below (torch-base is a slim debian base).
RUN (command -v git >/dev/null || (apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*))

# torch / numpy / triton already come from torch-base — add only our thin deps + code.
RUN pip install "ai2-olmo-eval==0.9.0" "dataclass-extensions==0.5.0" \
 && pip install "git+https://github.com/allenai/OLMo-core.git@fa6c501" \
 && pip install "git+https://github.com/microsoft/dion.git@dd6c02f5173dc43cc7a0974535d7011a74bda494" \
 && python -c "from olmo_core.optim import MuonConfig; from olmo_core.version import VERSION; print('muon-ok', VERSION)"

# Bake the bench code in (matched-arm harness + runners). Build context = repo root.
COPY bench/ /opt/olmo-3dl/bench/
COPY scripts/ /opt/olmo-3dl/scripts/
WORKDIR /opt/olmo-3dl
