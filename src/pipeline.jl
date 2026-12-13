## In each Slurm step, `root` is the example's data directory.

"""
    datadir(parts...) -> String

Build a path under the package's `data/` directory, independent of the working directory.
"""
datadir(parts...) = joinpath(pkgdir(@__MODULE__), "data", parts...)

"""
    Example(; designs, y_factory, fit_configs=default_fit_configs,
            sobol=config -> nothing, sbatch="", test_sets=(;), precision=PrecisionSettings())

Study definition returned by each file in `slurm/julia_scripts/examples/`.
`designs()` pairs each config with a reference function or a name in `test_sets`.
`y_factory(y_kind; kwargs...)` supplies the training simulator.
`fit_configs(training_data)` selects the surrogates, and `sobol(config)` returns a
`SobolConfig` or `nothing`.

Supply `sbatch` flags as a string or a function of the number of levels per factor.
"""
struct Example
    designs::Function
    y_factory::Function
    fit_configs::Function
    sobol::Function
    sbatch::Function
    test_sets::NamedTuple
    precision::PrecisionSettings
    blind::Bool
end

function Example(; designs::Function, y_factory::Function,
                 fit_configs::Function=default_fit_configs, sobol::Function=config -> nothing,
                 sbatch::Union{AbstractString,Function}="", test_sets::NamedTuple=(;),
                 precision::PrecisionSettings=PrecisionSettings())
    all(set -> set isa PrebuiltTestSet, test_sets) ||
        throw(ArgumentError("Every entry of test_sets must be a PrebuiltTestSet."))
    for names in prebuilt_groups(test_sets)
        allequal((test_points(test_sets[name].config)..., test_sets[name].config.n_training_runs) for name in names) ||
            throw(ArgumentError("The test sets $(join(names, ", ")) share a truth, so step 0 builds them together, " *
                                "but they differ in box, master_seed, n_test_points or n_training_runs."))
    end
    return Example(designs, y_factory, fit_configs, sobol, sbatch isa Function ? sbatch : Returns(String(sbatch)),
                   test_sets, precision, false)
end

"""
    load_example(file) -> Example

Load an `Example` in its own module so different files can reuse names.
"""
function load_example(file::AbstractString)
    name = splitext(basename(file))[1]
    example = Base.include(Module(Symbol(name)), file)
    example isa Example || error("$file must end with an Example, but evaluates to a $(typeof(example)).")
    return example
end

const PILOT_SEED = 20_261_112

"""
    pilot(example::Example) -> Example

Set up one run per design to estimate computing costs. Pilot files keep only timings
and convergence from each fit so accuracy comparisons stay blind.

Each distinct study seed gets a new value `PILOT_SEED + k` in order of appearance,
starting at `k = 1`. This gives the pilot its own config IDs and preserves test set sharing.
"""
function pilot(example::Example)
    # `load_example` can define `designs` in the same statement that calls `pilot`.
    seeds = unique(config.master_seed for (config, _) in Base.invokelatest(example.designs))
    pilot_seed = Dict(seed => PILOT_SEED + k for (k, seed) in enumerate(seeds))
    once(config) = StudyConfig(config; master_seed=pilot_seed[config.master_seed], n_training_runs=1)
    precision = PrecisionSettings(; (f => getfield(example.precision, f) for f in fieldnames(PrecisionSettings))..., r_start=1)
    return Example(() -> [once(config) => truth for (config, truth) in example.designs()],
        example.y_factory, example.fit_configs, example.sobol, example.sbatch,
        map(set -> PrebuiltTestSet(once(set.config), set.truth, set.settings), example.test_sets), precision, true)
end

## Step 0. Prebuilt test sets
"""
    PrebuiltTestSet(config; truth, settings=(;))

Cache expensive reference values by run. Include extra simulation parameters such as
the replication count in `settings` so a change invalidates the cache.

Sets with the same `truth` share draws. `truth(x; rng)` returns one output per set
in a named tuple keyed by the names in `example.test_sets`.
"""
struct PrebuiltTestSet
    config::StudyConfig
    truth::Function
    settings::NamedTuple
end

PrebuiltTestSet(config::StudyConfig; truth::Function, settings::NamedTuple=(;)) =
    PrebuiltTestSet(config, truth, settings)

prebuilt_test_set_file(root::AbstractString, name::Symbol, run::Integer) =
    joinpath(root, "test_data", "test_data_$(name)_run_$(run).jld2")

## Designs can share test points only if these settings agree.
test_points(config::StudyConfig) = (config.lower_bounds, config.upper_bounds, config.master_seed, config.n_test_points)

prebuilt_fingerprint(name::Symbol, set::PrebuiltTestSet) = (
    family=name,
    lower_bounds=set.config.lower_bounds,
    upper_bounds=set.config.upper_bounds,
    master_seed=set.config.master_seed,
    n_test_points=set.config.n_test_points,
    set.settings...,
)

function prebuilt_is_current(root::AbstractString, example::Example, name::Symbol, run::Integer)
    file = prebuilt_test_set_file(root, name, run)
    return isfile(file) && JLD2.load(file, "fingerprint") == prebuilt_fingerprint(name, example.test_sets[name])
end

prebuilt_groups(test_sets::NamedTuple) =
    [[name for (name, set) in pairs(test_sets) if set.truth === truth] for truth in unique(set.truth for set in test_sets)]

## Order tasks by run so an initial array range covers the first runs of all groups.
function prebuilt_tasks(example::Example)
    tasks = [(names, run) for names in prebuilt_groups(example.test_sets)
             for run in 1:example.test_sets[first(names)].config.n_training_runs]
    return sort(tasks; by=last)
end

## `needed` contains the missing or stale `(name, run)` pairs.
function step_0_command(root::AbstractString, example::Example, needed)
    indices = findall(((names, run),) -> any(name -> (name, run) in needed, names), prebuilt_tasks(example))
    return "sbatch --array=$(array_ranges(indices)) slurm/bash_scripts/0_build_test_sets.sh $(basename(root))"
end

"""
    build_prebuilt_test_set(root, example::Example, task_id) -> Vector{String}

Build one run of a `PrebuiltTestSet` group, splitting the work by point across
threads. Reuse current files and return all paths for this array task.
"""
function build_prebuilt_test_set(root::AbstractString, example::Example, task_id::Integer)
    tasks = prebuilt_tasks(example)
    1 <= task_id <= length(tasks) || error(
        "Array task $task_id is out of range: $(basename(root)) has $(length(tasks)) step 0 tasks. Submit with: " *
        "sbatch --array=1-$(length(tasks)) slurm/bash_scripts/0_build_test_sets.sh $(basename(root))")
    names, run = tasks[task_id]
    files = [prebuilt_test_set_file(root, name, run) for name in names]
    stale = filter(name -> !prebuilt_is_current(root, example, name, run), names)
    isempty(stale) && return files

    (; config, truth) = example.test_sets[first(names)]
    n = config.n_test_points
    elapsed = @elapsed begin
        X = build_test_doe(config, n; run)
        rngs = test_point_rngs(config.master_seed, n; run)
        outputs = Vector{NamedTuple}(undef, n)
        Threads.@threads :dynamic for i in 1:n
            outputs[i] = truth(X[i]; rng=rngs[i])
        end
    end
    cost = (seconds=elapsed, threads=Threads.nthreads(), peak_gb=Sys.maxrss() / 2^30)
    for name in stale
        set = example.test_sets[name]
        test_data = SimulationData(X, [output[name] for output in outputs], test_job(set.config, n; run))
        file = prebuilt_test_set_file(root, name, run)
        JLD2.jldsave(joinpath(mkpath(dirname(file)), basename(file)); test_data,
            fingerprint=prebuilt_fingerprint(name, set), (name == first(stale) ? (; cost) : (;))...)
    end
    return files
end

## Plots use these references, so keep them in the tracked `results_summary/` directory.
sobol_reference_file(root::AbstractString, name::Symbol) =
    joinpath(root, "results_summary", "sobol_reference_$(name).jld2")

sobol_reference_fingerprint(example::Example, name::Symbol) = (
    prebuilt_fingerprint(name, example.test_sets[name])...,
    n_sobol_samples=example.sobol(example.test_sets[name].config).n_samples,
)

"""
    build_sobol_reference(root, example::Example, task_id) -> Vector{String}

Compute one group's reference indices once for all runs. Return the paths to the
cached results, rebuilding only missing or stale files.
"""
function build_sobol_reference(root::AbstractString, example::Example, task_id::Integer)
    groups = prebuilt_groups(example.test_sets)
    1 <= task_id <= length(groups) || error(
        "Array task $task_id is out of range: $(basename(root)) has $(length(groups)) groups of prebuilt test " *
        "sets that share a truth, one task each. Submit with --array=1-$(length(groups)).")
    names = groups[task_id]
    files = [sobol_reference_file(root, name) for name in names]
    stale = [name for (name, file) in zip(names, files)
             if !(isfile(file) && JLD2.load(file, "fingerprint") == sobol_reference_fingerprint(example, name))]
    isempty(stale) && return files

    (; config, truth) = example.test_sets[first(names)]
    function simulate(xs)
        rngs = [rng_purpose(config.master_seed, 5)]
        for _ in 2:length(xs)
            push!(rngs, Random.jump_128(last(rngs)))
        end
        outputs = Vector{NamedTuple}(undef, length(xs))
        Threads.@threads :dynamic for i in eachindex(xs)
            outputs[i] = truth(xs[i]; rng=rngs[i])
        end
        return outputs
    end
    # Cache the full `gsa` sample so all sets in the group use the same draws.
    simulated = Dict{Vector,Vector{NamedTuple}}()
    y_of(name) = xs -> [outcome(output[name]) for output in get!(() -> simulate(xs), simulated, xs)]
    sobol = example.sobol(config)
    elapsed = @elapsed indices = [compute_sobol_indices(y_of(name), sobol) for name in stale]
    cost = (seconds=elapsed, threads=Threads.nthreads(), peak_gb=Sys.maxrss() / 2^30)
    for (name, set_indices) in zip(stale, indices)
        file = sobol_reference_file(root, name)
        JLD2.jldsave(joinpath(mkpath(dirname(file)), basename(file)); indices=set_indices,
            fingerprint=sobol_reference_fingerprint(example, name), (name == first(stale) ? (; cost) : (;))...)
    end
    return files
end

function check_prebuilt_set(example::Example, name::Symbol, config::StudyConfig)
    haskey(example.test_sets, name) ||
        error("Design $(config.design_tag) uses the test set :$name, which is not in the example's test_sets.")
    set = example.test_sets[name]
    test_points(config) == test_points(set.config) || error(
        "Design $(config.design_tag) does not draw the test points of test set :$name " *
        "(box, master_seed or n_test_points differ).")
    config.n_training_runs <= set.config.n_training_runs || error(
        "Design $(config.design_tag) has $(config.n_training_runs) runs, but test set :$name is " *
        "built for $(set.config.n_training_runs).")
end

"""
    require_prebuilt_test_sets(root, example::Example, designs, runs_of)

Check the test sets for `runs_of(config)`. If any are missing or stale, report the
step 0 command to rebuild them.
"""
function require_prebuilt_test_sets(root::AbstractString, example::Example, designs, runs_of::Function)
    needed = Tuple{Symbol,Int}[]
    for (config, truth) in designs
        truth isa Symbol || continue
        check_prebuilt_set(example, truth, config)
        append!(needed, (truth, run) for run in intersect(runs_of(config), 1:config.n_training_runs))
    end

    missing_sets = [(name, run) for (name, run) in unique(needed) if !prebuilt_is_current(root, example, name, run)]
    isempty(missing_sets) && return nothing
    error("$(length(missing_sets)) prebuilt test sets are missing or were built with other settings than " *
          "the example file's. Build them first (step 0), then rerun this step: $(step_0_command(root, example, missing_sets))")
end

"""
    load_prebuilt_test_set(root, example::Example, name, config; run=1) -> SimulationData

Load the test set for `run` and label it with the current design's job.
"""
function load_prebuilt_test_set(root::AbstractString, example::Example, name::Symbol, config::StudyConfig; run::Int=1)
    test_data = JLD2.load(prebuilt_test_set_file(root, name, run), "test_data")
    return SimulationData(test_data.X, test_data.Y, test_job(config, config.n_test_points; run))
end

## Reference noise can inflate errors and mask differences between designs.
## Express it on the same scale as test NRMSE.
reference_nrmse(test_data::SimulationData) =
    sqrt(mean(outcome_noise_var.(test_data.Y))) / std(outcome.(test_data.Y))

## Step 1. Designs and jobs
"""
    write_design(root, config) -> String

Save the design to `configs/config_<tag>.jld2` and return its path.
"""
function write_design(root::AbstractString, config::StudyConfig)
    config_file = joinpath(mkpath(joinpath(root, "configs")), "config_$(config.design_tag).jld2")
    JLD2.jldsave(config_file; config)
    @info "Wrote $config_file (config id $(config.id))."
    return config_file
end

"""
    write_job_list(root, configs; runs, sbatch=Returns(""), max_running=DEFAULT_MAX_RUNNING) -> Int

Save all designs' jobs in `jobs/all_jobs.jld2` and return the total count. Positions in this
list identify step 2 tasks across batches. Print `sbatch` commands only for the requested
`runs`. Design tags must be unique because they determine the config filenames.
"""
function write_job_list(root::AbstractString, configs::AbstractVector{StudyConfig};
                        runs, sbatch::Function=Returns(""),
                        max_running::Integer=DEFAULT_MAX_RUNNING)
    tags = [config.design_tag for config in configs]
    allunique(tags) || error("Several designs are tagged $(join(unique(filter(t -> count(==(t), tags) > 1, tags)), ", ")).")

    jobs = reduce(vcat, build_job_list.(configs); init=SimulationJob[])
    jobs_dir = mkpath(joinpath(root, "jobs"))
    configs_by_id = Dict(config.id => config for config in configs)
    JLD2.jldsave(joinpath(jobs_dir, "all_jobs.jld2"); jobs, configs=configs_by_id)
    n = length(jobs)

    indices = [i for (i, job) in enumerate(jobs) if job.run in runs]
    @info "$n jobs in $(length(configs)) designs, $(length(indices)) of them in runs $runs. " *
          "Submit them as step 2 from the repo root with:"
    foreach(println, batch_commands(indices, "slurm/bash_scripts/2_run_jobs.sh $(basename(root))";
        sbatch_flags=i -> step2_flags(sbatch, jobs[i].dim_size, configs_by_id[jobs[i].config_id]), max_running))
    return n
end

## Unless the example specifies a CPU count, request one CPU per GP in `default_fit_configs`.
function step2_flags(sbatch::Function, m::Integer, config::StudyConfig)
    flags = sbatch(m)
    occursin("--cpus-per-task", flags) && return String(flags)
    return String(lstrip("$flags --cpus-per-task=$(reports_noise(config) ? 4 : 3)"))
end

## Steps 1 and 4 request CPUs before the training data exist.
reports_noise(config::StudyConfig) =
    config.y_kind in (:simulated, :adaptive) && get(config.y_kwargs, :known_noise, true)

"""
    prepare_jobs(root, example::Example; max_running=DEFAULT_MAX_RUNNING) -> Int

Save the designs and job list, print submission commands for the first `r_start` runs
and return the job count across all batches.
"""
function prepare_jobs(root::AbstractString, example::Example; max_running::Integer=DEFAULT_MAX_RUNNING)
    designs = example.designs()
    first_runs = 1:example.precision.r_start
    require_prebuilt_test_sets(root, example, designs, config -> first_runs)

    configs = first.(designs)
    for config in configs
        design_cells(config, example.precision)   # throws now, not after the first batch
        write_design(root, config)
    end
    return write_job_list(root, configs; sbatch=example.sbatch, runs=first_runs, max_running)
end


## Step 2. Run one job
"""
    job_y_function(y_factory, job, config)

Build the training simulator with the design's `y_kwargs` and, when specified, `job.n_emp`
replications.
"""
job_y_function(y_factory::Function, job::SimulationJob, config::StudyConfig) =
    job.n_emp === nothing ? y_factory(job.y_kind; config.y_kwargs...) :
                            y_factory(job.y_kind; n_reps=job.n_emp, config.y_kwargs...)

"""
    run_job(root, array_task_id, example::Example) -> String

Simulate training data, fit the surrogates and score them on this run's test set.
Return the path to `results_large/jobs_<tag>_results/job_<id>.jld2`.

With `SLURM_CPUS_PER_TASK` above 1, the default setup schedules GP kernels first.
Workers take on XGBoost and the neural net as they free up. Extra threads per worker
allow parallel GP optimizer starts.
"""
function run_job(root::AbstractString, array_task_id::Integer, example::Example)
    jobs_dir = joinpath(root, "jobs")
    jobs, configs = JLD2.load(joinpath(jobs_dir, "all_jobs.jld2"), "jobs", "configs")
    job = jobs[array_task_id]
    config = configs[job.config_id]
    test_data = example_test_set(root, example, config, job.run)

    training_data = build_training_data_per_job(job, config, job_y_function(example.y_factory, job, config))
    # Each kernel gets the same initial seeds whether fitted separately or together.
    fits = reduce(vcat, [hasfield(typeof(c), :kernel_functions) ?
        [typeof(c)(; (f => getfield(c, f) for f in fieldnames(typeof(c)))..., kernel_functions=[K]) for K in c.kernel_functions] :
        [c] for c in example.fit_configs(training_data)])
    sobol_config = example.sobol(config)

    # Parallel optimizer starts gave a larger speedup than threaded BLAS. Keeping BLAS
    # single-threaded also avoids small rounding differences in sparse GP fits.
    LinearAlgebra.BLAS.set_num_threads(1)
    n_cpus = parse(Int, get(ENV, "SLURM_CPUS_PER_TASK", "1"))
    if n_cpus > 1
        n_workers = min(n_cpus, count(c -> hasfield(typeof(c), :kernel_functions), fits))
        Distributed.addprocs(n_workers; exeflags=`--threads=$(n_cpus ÷ n_workers)`)
        # `@everywhere` only works at top level.
        Distributed.remotecall_eval(Main, Distributed.workers(),
            :(using SimulationStrategies; SimulationStrategies.LinearAlgebra.BLAS.set_num_threads(1)))
    end

    evaluations = Distributed.pmap(fits) do fit_config
        fit_and_evaluate(training_data, test_data, fit_config; sobol=sobol_config)
    end
    fit_results = merge(evaluations...)
    if example.blind
        fit_results = Dict(key => fit isa SurrogateEvaluation ? SurrogateEvaluation(Float64[], NaN, nothing,
            fit.converged, nothing, nothing, fit.fit_seconds, fit.sobol_seconds) : fit for (key, fit) in fit_results)
    end

    outdir = mkpath(joinpath(root, "results_large", "jobs_$(config.design_tag)_results"))
    file = joinpath(outdir, "job_$(job.job_id).jld2")
    JLD2.jldsave(file; training_data_point=training_data, fit_results, config_id=config.id)
    return file
end

function example_test_set(root::AbstractString, example::Example, config::StudyConfig, run::Integer)
    truths = [truth for (design, truth) in example.designs() if design.id == config.id]
    isempty(truths) && error(
        "$(basename(root)) has no design with the config id $(config.id) of design $(config.design_tag): " *
        "its example file has changed since step 1. Rerun step 1.")
    truth = only(truths)
    truth isa Symbol && return load_prebuilt_test_set(root, example, truth, config; run)
    return build_test_data(config, config.n_test_points, truth; run)
end

"""
    anova_sobol_rows(example, config, job_ids) -> DataFrame

Compute ANOVA indices for the selected `grid_even` jobs. This baseline uses the
training data directly, so we recreate them from the job seeds.
"""
function anova_sobol_rows(example::Example, config::StudyConfig, job_ids)
    jobs = filter(job -> job.DOE === :grid_even && job.job_id in job_ids, build_job_list(config))
    rows = map(jobs) do job
        td = build_training_data_per_job(job, config, job_y_function(example.y_factory, job, config))
        sobol_result_rows(training_data_key(td), :ANOVA, anova_sobol_indices(td.X, outcome.(td.Y)))
    end
    return DataFrame(reduce(vcat, rows))
end

"""
    true_sobol_indices(example, config; root=nothing) -> SobolIndices

Evaluate the reference function with the design's `SobolConfig`. For prebuilt test
sets, pass the example directory as `root` to read the indices saved by
`build_sobol_reference`.
"""
function true_sobol_indices(example::Example, config::StudyConfig; root::Union{AbstractString,Nothing}=nothing)
    truth = only(t for (design, t) in example.designs() if design.id == config.id)
    truth isa Symbol || return compute_sobol_indices(xs -> [outcome(truth(x)) for x in xs], example.sobol(config))
    root === nothing && throw(ArgumentError(
        "The truth of design $(config.design_tag) is the prebuilt test set :$truth, whose Sobol reference " *
        "step 0 saved: pass the example folder, e.g. root=datadir(\"CorrelationExample\")."))
    file = sobol_reference_file(root, truth)
    isfile(file) && JLD2.load(file, "fingerprint") == sobol_reference_fingerprint(example, truth) || error(
        "The Sobol reference of test set :$truth is missing from $root or was built with other settings " *
        "than the example file's. Build it on the cluster, then push results_summary/: sbatch " *
        "--array=1-$(length(prebuilt_groups(example.test_sets))) --cpus-per-task=32 " *
        "slurm/bash_scripts/0_build_test_sets.sh $(basename(root)) sobol")
    return JLD2.load(file, "indices")
end

"""
    default_fit_configs(training_data; gps) -> Vector{FitConfig}

Configure exact GPs, XGBoost and a neural net. Pass `gps` to replace the default GPs.
Training budgets are upper limits because training sizes vary across jobs.

When all training points report Monte Carlo variances, a second Matérn-5/2 fit with a
homoscedastic nugget checks sensitivity to the noise model.
"""
function default_fit_configs(training_data::SimulationData; gps::Vector{<:FitConfig}=
        known_noise_var(training_data.Y) === nothing ? FitConfig[FitGPConfig()] : FitConfig[FitGPConfig(),
            FitGPConfig(noise_model=:homoscedastic, kernel_functions=[KernelFunctions.Matern52Kernel])])
    return FitConfig[gps..., FitXGBoostConfig(), FitNeuralNetConfig()]
end

## `slurm_gb` returns zero for tasks that finish before Slurm samples memory.
function slurm_hours(s)
    days, clock = occursin('-', s) ? split(s, '-') : ("0", s)
    seconds = foldl((total, part) -> 60total + parse(Float64, part), split(clock, ':'); init=0.0)
    return parse(Int, days) * 24 + seconds / 3600
end
function slurm_gb(s)
    m = match(r"^([\d.]+)([KMGT]?)", s)
    m === nothing && return 0.0
    return parse(Float64, m[1]) * Dict("" => 1024.0^-3, "K" => 1024.0^-2, "M" => 1 / 1024, "G" => 1.0, "T" => 1024.0)[m[2]]
end

"""
    summarize_benchmark(root, sacct) -> String

Summarize costs by design and size, pooling DOEs to keep pilot comparisons blind.
`benchmark_tasks.csv` uses Slurm accounting from `sacct`. `benchmark.csv` breaks down
convergence and timings by surrogate. For prebuilt test sets, `benchmark_step0.csv` records
elapsed seconds, threads and peak memory per task. Only the first file produced
by each task carries its cost, so shared simulations count once.

Write the tables to `root/results_summary/` and return the path to `benchmark.csv`.
"""
function summarize_benchmark(root::AbstractString, sacct)
    jobs, configs = JLD2.load(joinpath(root, "jobs", "all_jobs.jld2"), "jobs", "configs")
    summary_dir = mkpath(joinpath(root, "results_summary"))
    # Task IDs would reveal the DOE through job order.
    condition(job) = (design_tag=configs[job.config_id].design_tag, n_per_dim=job.dim_size)

    tasks = [(; condition(job)..., completed=false, hours=0.0, gb=0.0) for job in jobs]
    for line in eachline(sacct)
        id, state, elapsed, max_rss = split(line, '|')
        task = match(r"^\d+_(\d+)(\.batch)?$", id)
        task === nothing && continue   # a task that never started, or another step than .batch
        i = parse(Int, task[1])
        # Slurm reports MaxRSS on the .batch line.
        tasks[i] = task[2] === nothing ? (; tasks[i]..., completed=(state == "COMPLETED"), hours=slurm_hours(elapsed)) :
                                         (; tasks[i]..., gb=slurm_gb(max_rss))
    end
    CSV.write(joinpath(summary_dir, "benchmark_tasks.csv"),
        combine(groupby(DataFrame(tasks), [:design_tag, :n_per_dim]; sort=true), nrow => :tasks,
            :completed => count => :completed, :hours => maximum => :max_hours, :gb => maximum => :max_gb))

    fits = NamedTuple[]
    for dir in readdir(joinpath(root, "results_large"); join=true), file in readdir(dir; join=true)
        result = JLD2.load(file)
        for (key, fit) in result["fit_results"]
            timed = fit isa SurrogateEvaluation
            push!(fits, (; condition(result["training_data_point"].job)..., surrogate=surrogate_name(key),
                converged=timed && fit.converged, fit_seconds=timed ? fit.fit_seconds : missing,
                sobol_seconds=timed ? something(fit.sobol_seconds, missing) : missing))
        end
    end
    test_data_dir = joinpath(root, "test_data")
    step_0_files = [(isdir(test_data_dir) ? readdir(test_data_dir; join=true) : String[]);
                    filter(contains(r"^sobol_reference_.+\.jld2$") ∘ basename, readdir(summary_dir; join=true))]
    step_0 = NamedTuple[]
    for file in step_0_files
        cost = get(JLD2.load(file), "cost", nothing)
        cost === nothing || push!(step_0,
            (; step=startswith(basename(file), "sobol") ? "Sobol reference" : "test set", file=basename(file), cost...))
    end
    isempty(step_0) || CSV.write(joinpath(summary_dir, "benchmark_step0.csv"), DataFrame(step_0))

    longest(seconds) = all(ismissing, seconds) ? missing : maximum(skipmissing(seconds))
    file = joinpath(summary_dir, "benchmark.csv")
    CSV.write(file, combine(groupby(DataFrame(fits), [:design_tag, :n_per_dim, :surrogate]; sort=true), nrow => :fits,
        :converged => (c -> count(!, c)) => :not_converged, :fit_seconds => longest => :max_fit_seconds,
        :sobol_seconds => longest => :max_sobol_seconds))
    return file
end

## Step 3. Summary tables
"""
    summarize_results(root) -> String

Summarize jobs in `root/results_large/` and return the output directory
`root/results_summary/`. Reject results with stale config IDs.
"""
function summarize_results(root::AbstractString)
    results_large_dir = joinpath(root, "results_large")
    result_dirs = filter(
        d -> isdir(d) && occursin(r"^jobs_.*_results$", basename(d)),
        readdir(results_large_dir; join=true),
    )
    isempty(result_dirs) && error("No jobs_*_results directories found in $results_large_dir")

    # Process one design at a time to limit memory use during pointwise comparisons.
    design_rows = NamedTuple[]
    jobs, fits, sobol, local_comparison, binned = DataFrame[], DataFrame[], DataFrame[], DataFrame[], DataFrame[]
    for dir in result_dirs
        design_tag = replace(basename(dir), r"^jobs_" => "", r"_results$" => "")
        config = load_config(root, design_tag)
        fields = (f => fingerprint_value(getfield(config, f)) for f in fieldnames(StudyConfig) if !(f in (:id, :design_tag)))
        push!(design_rows, (; config_id=config.id, design_tag, fields...))
        summary = tabulate_evaluations([dir]; config)
        if summary === nothing
            @warn "No job results found, skipping" design_tag dir
            continue
        end
        push!(jobs, summary.jobs_df)
        push!(fits, summary.fit_results_df)
        summary.sobol_df === nothing || push!(sobol, summary.sobol_df)
        nrow(summary.local_df) == 0 || push!(local_comparison, summary.local_df)
        summary.binned_df === nothing || push!(binned, summary.binned_df)
    end
    designs = DataFrame(design_rows)
    stack_tables(dfs) = isempty(dfs) ? nothing : reduce(vcat, dfs; cols=:union)
    jobs = stack_tables(jobs)

    if jobs !== nothing
        outdated = setdiff(unique(jobs.config_id), designs.config_id)
        isempty(outdated) || error(
            "Job files in $results_large_dir were produced by configs that are no longer in " *
            "$(joinpath(root, "configs")): $(join(outdated, ", ")). Rerun their jobs, or move them out of results_large/.")
    end

    # Filter by run number in the filename before loading large test sets.
    test_data_dir = joinpath(root, "test_data")
    result_runs = jobs === nothing ? Set{Int}() : Set(jobs.run)
    test_sets = NamedTuple[]
    for file in (isdir(test_data_dir) ? readdir(test_data_dir; join=true) : String[])
        m = match(r"^test_data_(.+)_run_(\d+)\.jld2$", basename(file))
        run = parse(Int, m[2])
        run in result_runs || continue
        push!(test_sets, (test_set=String(m[1]), run, reference_nrmse=reference_nrmse(JLD2.load(file, "test_data"))))
    end

    return write_result_tables(joinpath(root, "results_summary");
        designs, jobs, fits=stack_tables(fits), sobol=stack_tables(sobol),
        local_comparison=stack_tables(local_comparison),
        test_sets=isempty(test_sets) ? nothing : DataFrame(test_sets),
        binned_errors=stack_tables(binned))
end

const RESULT_TABLE_KEYS = (
    designs=[:config_id],
    jobs=[:config_id, :job_id],
    fits=[:config_id, :job_id, :kernel, :metric],
    sobol=[:config_id, :job_id, :kernel, :index, :factor, :factor2],
    local_comparison=[:config_id, :job_id, :kernel],
    test_sets=[:test_set, :run],
    binned_errors=[:config_id, :kernel, :DOE, :n_per_dim, :factor, :factor2, :x, :y],
)

"""
    write_result_tables(summary_dir; designs, jobs, fits, sobol=nothing, local_comparison=nothing,
                        test_sets=nothing, binned_errors=nothing) -> String

Sort by `RESULT_TABLE_KEYS` for reproducible CSV output and return `summary_dir`.
Remove files for absent tables so `load_results` cannot pick up stale results.
"""
function write_result_tables(summary_dir::AbstractString; designs, jobs, fits, sobol=nothing, local_comparison=nothing,
                             test_sets=nothing, binned_errors=nothing)
    mkpath(summary_dir)
    tables = (; designs, jobs, fits, sobol, local_comparison, test_sets, binned_errors)
    for (name, df) in pairs(tables)
        file = joinpath(summary_dir, "$name.csv")
        if df === nothing
            rm(file; force=true)
        else
            CSV.write(file, sort(df, intersect(RESULT_TABLE_KEYS[name], propertynames(df))))
        end
    end
    return summary_dir
end

## Step 4. Next batch
"""
    next_batch(root, example::Example; max_running=DEFAULT_MAX_RUNNING) -> DataFrame

Return `precision_status` and write the run counts and stopping settings to
`results_summary/precision.csv`. Print `batch_commands` for any outstanding jobs.
"""
function next_batch(root::AbstractString, example::Example; max_running::Integer=DEFAULT_MAX_RUNNING)
    jobs, configs = JLD2.load(joinpath(root, "jobs", "all_jobs.jld2"), "jobs", "configs")
    results = load_results(joinpath(root, "results_summary"))
    status = precision_status(results, configs; precision=example.precision)
    done = Set(zip(results.jobs.config_id, results.jobs.job_id))
    indices = batch_indices(jobs, status, done)

    table = select(status, Not([:next_runs, :next_jobs]))
    for setting in (:r_start, :batch, :sesoi, :level, :surrogate, :max_nonconverged)
        table[!, setting] .= getfield(example.precision, setting)
    end
    CSV.write(joinpath(root, "results_summary", "precision.csv"), table)

    show(stderr, select(status, :design_tag, :comparison, :DOE, :n_per_dim, :R, :nonconverged, :evaluable,
            :half_width, :status);
        allrows=true, allcols=true, summary=false, eltypes=false)
    println(stderr)
    n_done, n_at_max, n_more = (count(==(s), status.status) for s in (:done, :at_max, :more))

    batch_runs(config) = unique(jobs[i].run for i in indices if jobs[i].config_id == config.id)
    require_prebuilt_test_sets(root, example, example.designs(), batch_runs)

    if !isempty(indices)
        @info "Next batch: $(length(indices)) jobs. Submit them as step 2 from the repo root with:" n_done n_at_max n_more
        foreach(println, batch_commands(indices, "slurm/bash_scripts/2_run_jobs.sh $(basename(root))";
            sbatch_flags=i -> step2_flags(example.sbatch, jobs[i].dim_size, configs[jobs[i].config_id]), max_running))
    elseif n_more > 0
        @warn "$n_more cells need more runs, but every job they need has a result: some lack a fit of the " *
              "surrogate \"$(example.precision.surrogate)\". Check those jobs' files." n_done n_at_max
    else
        @info "No further batch: every cell is done or at R_max." n_done n_at_max
    end
    return status
end
