## See README.md, "Running locally", for command-line and interactive use.

using Distributed

example_name = "PowerTExample"
max_m = 3 ## levels per factor
runs = 2 ## replications per design cell

# Arguments from the command line replace the values above.
isempty(ARGS) || ((example_name, max_m, runs) = (ARGS[1], parse(Int, ARGS[2]), parse(Int, ARGS[3])))

@everywhere using Distributed, SimulationStrategies
using SimulationStrategies: JLD2, prebuilt_tasks
using Logging

example_file = joinpath(pkgdir(SimulationStrategies), "slurm", "julia_scripts", "examples", "$example_name.jl")

# Keep local results separate from the cluster summaries.
root = datadir("local", example_name)

## Restrict each worker's pool to itself so fits stay on the worker running the job.
@everywhere begin
    const example = load_example($example_file)
    myid() == 1 || Distributed.default_worker_pool!(WorkerPool([myid()]))
    run_local_job(i) = run_job($root, i, example)
end

# Filter after numbering to preserve the cluster's job IDs and random streams.
configs = first.(example.designs())
foreach(config -> write_design(root, config), configs)
redirect_stdout(devnull) do   # silences the sbatch commands it prints
    with_logger(() -> write_job_list(root, configs; runs=1:runs), NullLogger())
end

jobs = JLD2.load(joinpath(root, "jobs", "all_jobs.jld2"), "jobs")
indices = findall(job -> job.run <= runs && job.dim_size <= max_m, jobs)
# Checked before step 0, which can take hours.
isempty(indices) && error("No job of $example_name is in runs 1 to $runs with at most $max_m levels per factor; " *
                          "its smallest training sets have $(minimum(job -> job.dim_size, jobs)) levels per factor.")

for task_id in findall(task -> last(task) <= runs, prebuilt_tasks(example))
    build_prebuilt_test_set(root, example, task_id)
end

@info "Step 2: $(length(indices)) of the $(length(jobs)) jobs, on $(nworkers()) processes."

pmap(run_local_job, indices)

summarize_results(root)


