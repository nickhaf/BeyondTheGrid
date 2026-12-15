# Beyond the Grid

Code for the Registered Report "Beyond the Grid: Simulation Studies as Response Surface
Problems". For four example simulations (the power of a t-test, the power of an ANCOVA, the
MSE of three correlation estimators, and Sobol's G* function), it compares experimental
designs (grid, random, Latin hypercube, also under a fixed simulation budget) by how well
surrogate models (exact and sparse GPs, XGBoost, a neural net) fitted on them recover the
true surface. The manuscript and the supplement with the preregistration are on the
[project website](https://formal-methods-mpi.github.io/SimulationStrategies/).

The Julia package in this repository is called `SimulationStrategies`. 
It is not registered, so start Julia in the repository root with `julia --project=.` and load it with `using SimulationStrategies`.
For a small worked example, step through [pipeline_walkthrough.jl](pipeline_walkthrough.jl) in a Julia session.

## Setup and tests

Use the Julia version recorded in `julia_version` at the top of
[Manifest.toml](Manifest.toml). The [test workflow](.github/workflows/tests.yml)
runs the same suite as the local command below.

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=test -t 4 test/runtests.jl   # about 10 minutes
```

## Running the project on HPC

Run the [Slurm scripts](slurm/bash_scripts/) from the repository root.
Use the example filename without `.jl` for `<Example>`, e.g. `PowerTExample`.
The Julia functions below are in [pipeline.jl](src/pipeline.jl).

| Step | Script | Run with | Julia entry point |
|---|---|---|---|
| 0 | `0_build_test_sets.sh <Example> [sobol]` | `sbatch --array` | `build_prebuilt_test_set` or `build_sobol_reference` |
| 1 | `1_prepare_jobs.sh <Example> [max_running]` | `bash` on the login node | `prepare_jobs` |
| 2 | `2_run_jobs.sh <Example>` | `sbatch` commands from step 1 or 4 | `run_job` |
| 3 | `3_summarize_jobs.sh <Example>` | `sbatch` | `summarize_results` |
| 4 | `4_next_batch.sh <Example> [max_running]` | `bash` on the login node | `next_batch` |
| Benchmark | `5_benchmark.sh <Example> <comma-separated job IDs>` | `sbatch` | `summarize_benchmark` |

### Cluster setup

Slurm runs a copy of each submitted script, so the scripts locate
[paths.sh](slurm/bash_scripts/paths.sh) relative to the working directory.
Export `REPO` or `SIF` to override the paths defined there.

Check the partition, CPU, memory and time requests against your cluster's limits.
These requests come from the scripts' `#SBATCH` directives and, for step 2, the
example's `sbatch` settings.

### Before the first run: the images

Build both images on Linux or in WSL (`wsl.exe -d Ubuntu` on Windows).
Allow about 26 GB of RAM.

```bash
apptainer build apptainer/base.sif  apptainer/base.def
apptainer build apptainer/image.sif apptainer/image.def
```

Rebuild both images after dependency changes (`Project.toml` or `Manifest.toml`).
For changes in `src/` or `slurm/julia_scripts/`, rebuild only `image.sif`. All steps
use the image's package code, and step 2 also uses its copy of the Julia scripts.
Copy `image.sif` to the cluster separately because Git ignores `.sif` files.

For a GitHub build, choose Actions → Build image → Run workflow, or push to `main`
with `rebuild apptainer` in a commit message. The [build workflow](.github/workflows/build-image.yml)
prints the exact `apptainer pull` command and SHA-256 in the run summary.

### Step 0 for prebuilt test sets

Skip this step for examples without `test_sets`. For an example such as
[CorrelationExample](slurm/julia_scripts/examples/CorrelationExample.jl), run step 1
to get the exact array command for any missing or stale test sets.

```bash
bash slurm/bash_scripts/1_prepare_jobs.sh CorrelationExample
```

If step 1 stops with a missing-set message, submit the printed `sbatch` command.
You can add `--cpus-per-task` to parallelize a small number of large tasks.
Step 4 gives the same instructions for later batches.

Build the Sobol references separately. To find the array size, start
`julia --project=.` in the project root and load the example or pilot you plan
to submit.

```julia
using SimulationStrategies
example = load_example(abspath("slurm/julia_scripts/examples/CorrelationExample.jl"))
length(SimulationStrategies.prebuilt_groups(example.test_sets))
```

Replace `<groups>` with that number and use the same example name in the command
below. Wait for both arrays to finish before submitting the first batch.

```bash
sbatch --array=1-<groups> --cpus-per-task=32 slurm/bash_scripts/0_build_test_sets.sh CorrelationExample sobol
```

### The usual workflow

Use `submit.sh` on the login node. Adjust `--max-running` for the cluster.
The example's `precision` settings determine which jobs run in each batch.

```bash
# First batch
bash slurm/bash_scripts/submit.sh <Example> --max-running 300

# Once the summary finishes, inspect the stopping decision without submitting jobs
bash slurm/bash_scripts/4_next_batch.sh <Example>

# Only if more runs are needed
bash slurm/bash_scripts/submit.sh <Example> --next-batch --max-running 300
```

Run step 4 after every summary, including the last, to record the final run counts.
If a step 2 task fails, step 3 does not start. Rerun the failed tasks and submit
step 3 manually with `sbatch slurm/bash_scripts/3_summarize_jobs.sh <Example>`.

### Pilot and benchmark

Use the corresponding `<Name>Pilot` for every step, including both parts of
[step 0](#step-0-for-prebuilt-test-sets) when applicable. Pass `--benchmark` to
queue the benchmark in place of step 3. The pilot writes to `data/<Name>Pilot/`.
See [pilot and summarize_benchmark](src/pipeline.jl) for blinding and output tables.

```bash
bash slurm/bash_scripts/submit.sh PowerTPilot --benchmark
```

### Exact GP check of the Sobol example

Run [SobolExactExample](slurm/julia_scripts/examples/SobolExactExample.jl)
through the [usual workflow](#the-usual-workflow).

```bash
bash slurm/bash_scripts/submit.sh SobolExactExample
```

## Running locally

From the repository root, run [run_local.jl](slurm/julia_scripts/run_local.jl)
with the example name, maximum levels per factor and number of runs. This executes
steps 0–3 for the selected jobs. Read the resulting tables in Julia with
`load_results(datadir("local", "<Example>", "results_summary"))`.

```bash
julia --project=. -p 3 slurm/julia_scripts/run_local.jl PowerANCOVAExample 3 2
```

`-p 3` starts three worker processes. Omit `-p` to run in one process. For the
Correlation example's test-set generation, set Julia's threads at startup with
`-t <n>`.

To step through it in a session instead, set `example_name`, `max_m` and `runs` at the top
of the script. Run `using Distributed; addprocs(n)` in the project session before
including the script to use workers interactively.
