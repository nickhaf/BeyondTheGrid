#!/bin/bash
#SBATCH --job-name=benchmark
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --output=./slurm/output/benchmark_%j.out
#SBATCH --mail-type=FAIL,TIME_LIMIT

EXAMPLE="$1"
JOB_IDS="$2"
if [ ! -f "slurm/julia_scripts/examples/${EXAMPLE}.jl" ] || [ -z "${JOB_IDS}" ]; then
  echo "Usage: sbatch slurm/bash_scripts/5_benchmark.sh <Example> <job ids>, <Example> one of: $(ls slurm/julia_scripts/examples/ | sed 's/\.jl$//' | tr '\n' ' ')" >&2
  exit 1
fi

source ./slurm/bash_scripts/paths.sh || exit 1

mkdir -p "${REPO}/slurm/output"

# Pipe accounting records directly to Julia to avoid saving task IDs.
set -o pipefail
sacct -j "${JOB_IDS}" --noheader --parsable2 --format=JobID,State,Elapsed,MaxRSS | apptainer exec \
  --bind "${REPO}/data:/opt/project/data" \
  --bind "${REPO}/slurm:/opt/project/slurm" \
  "${SIF}" \
  julia \
    --threads 1 \
    --project=/opt/project \
    --sysimage=/usr/local/share/julia/sys.so \
    --startup-file=no \
    --history-file=no \
    /opt/project/slurm/julia_scripts/benchmark_jobs.jl "${EXAMPLE}"
