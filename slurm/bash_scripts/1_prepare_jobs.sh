#!/bin/bash

EXAMPLE="$1"
MAX_RUNNING="${2:-}"   # optional: step 2 jobs running at once
if [ ! -f "slurm/julia_scripts/examples/${EXAMPLE}.jl" ]; then
  echo "Usage: bash slurm/bash_scripts/1_prepare_jobs.sh <Example>, one of: $(ls slurm/julia_scripts/examples/ | sed 's/\.jl$//' | tr '\n' ' ')" >&2
  exit 1
fi

source ./slurm/bash_scripts/paths.sh || exit 1

echo "[$(date +%H:%M:%S)] Step 1: preparing ${EXAMPLE} (configs, job list)" >&2

mkdir -p "${REPO}/slurm/output"

apptainer exec \
  --bind "${REPO}/data:/opt/project/data" \
  --bind "${REPO}/slurm:/opt/project/slurm" \
  "${SIF}" \
  julia \
    --threads 1 \
    --project=/opt/project \
    --sysimage=/usr/local/share/julia/sys.so \
    --startup-file=no \
    --history-file=no \
    /opt/project/slurm/julia_scripts/create_jobs.jl "${EXAMPLE}" ${MAX_RUNNING:+"${MAX_RUNNING}"}
