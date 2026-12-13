#!/bin/bash
# See README.md, "Step 0 for prebuilt test sets", for both array ranges.
#SBATCH --job-name=test_sets
#SBATCH --ntasks=1
# Slurm decides how many array tasks run at once. Each task starts one Julia
# process with one compute thread per requested CPU. See README.md for details. 
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --partition=short
#SBATCH --time=23:30:00
#SBATCH --output=./slurm/output/test_sets_%A_%a.out
#SBATCH --mail-type=FAIL,TIME_LIMIT

EXAMPLE="$1"
if [ ! -f "slurm/julia_scripts/examples/${EXAMPLE}.jl" ]; then
  echo "Usage: sbatch --array=<tasks> slurm/bash_scripts/0_build_test_sets.sh <Example>, one of: $(ls slurm/julia_scripts/examples/ | sed 's/\.jl$//' | tr '\n' ' ')" >&2
  exit 1
fi
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
  echo "Submit as an array, one task per group of test sets and run: sbatch --array=<tasks> slurm/bash_scripts/0_build_test_sets.sh ${EXAMPLE} (step 1 prints the command)" >&2
  exit 1
fi

source ./slurm/bash_scripts/paths.sh || exit 1

mkdir -p "${REPO}/slurm/output"

apptainer exec \
  --bind "${REPO}/data:/opt/project/data" \
  --bind "${REPO}/slurm:/opt/project/slurm" \
  "${SIF}" \
  julia \
    --threads "${SLURM_CPUS_PER_TASK:-1}" \
    --project=/opt/project \
    --sysimage=/usr/local/share/julia/sys.so \
    --startup-file=no \
    --history-file=no \
    /opt/project/slurm/julia_scripts/build_test_sets.jl "${EXAMPLE}" "${SLURM_ARRAY_TASK_ID}" "${@:2}"
rc=$?

OUTFILE="./slurm/output/test_sets_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out"
if [ "$rc" -eq 0 ] && [ -f "$OUTFILE" ] && [ ! -s "$OUTFILE" ]; then
  rm -f "$OUTFILE"
fi

exit "$rc"
