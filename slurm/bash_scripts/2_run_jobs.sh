#!/bin/bash
# `batch_commands` in src/precision.jl maps array indices to jobs.

#SBATCH --ntasks=1
# The submission flags from step2_flags in src/pipeline.jl override these defaults.
#SBATCH --cpus-per-task=3
#SBATCH --mem=32G
#SBATCH --partition=short
#SBATCH --time=23:30:00
#SBATCH --output=./slurm/output/array_%A_%a.out
#SBATCH --mail-type=FAIL,TIME_LIMIT

EXAMPLE="$1"
if [ ! -f "slurm/julia_scripts/examples/${EXAMPLE}.jl" ]; then
  echo "Usage: sbatch --mem=<mem> --time=<time> --array=1-<count> slurm/bash_scripts/2_run_jobs.sh <Example>, one of: $(ls slurm/julia_scripts/examples/ | sed 's/\.jl$//' | tr '\n' ' ')" >&2
  exit 1
fi

source ./slurm/bash_scripts/paths.sh || exit 1

apptainer exec \
  --bind "${REPO}/data:/opt/project/data" \
  "${SIF}" \
  julia \
    --threads 1 \
    --project=/opt/project \
    --sysimage=/usr/local/share/julia/sys.so \
    --startup-file=no \
    --history-file=no \
    /opt/project/slurm/julia_scripts/run_single_job.jl "${EXAMPLE}" "$(( SLURM_ARRAY_TASK_ID + ${JOB_OFFSET:-0} ))"
rc=$?

OUTFILE="./slurm/output/array_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.out"
if [ "$rc" -eq 0 ] && [ -f "$OUTFILE" ] && [ ! -s "$OUTFILE" ]; then
  rm -f "$OUTFILE"
fi

exit "$rc"
