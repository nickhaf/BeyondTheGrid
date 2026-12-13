"""
    PrecisionSettings(; kwargs...)

Start with `r_start` complete runs. Add `batch` runs at a time until the confidence
interval for the mean log RMSE ratio has half-width at most `sesoi / 2`.
`level` sets the confidence level and `n_training_runs` caps attempts.

The `surrogate` prefix selects the fit used for stopping. Only complete runs count.
A cell is unevaluable if the fraction of attempts lost to non-convergence exceeds
`max_nonconverged`. For budget designs, `budget_m0` sets the reference size.
"""
Base.@kwdef struct PrecisionSettings
    r_start::Int = 50
    batch::Int = 25
    sesoi::Float64 = log(1.10)   # a 10% difference in RMSE
    level::Float64 = 0.95
    budget_m0::Union{Int,Nothing} = nothing
    surrogate::String = "Matern52Kernel_"   # _het, not the homoscedastic check (SobolExample names its sparse key)
    max_nonconverged::Float64 = 0.10
end

## Each cell is one comparison. Job keys are `(n_per_dim, DOE, run)`.
abstract type PrecisionCell end

## The marginally random grid has no separate hypothesis. It runs until the last
## comparison against the even grid stops at that size.
const FOLLOWER_DOE = :grid_uneven

struct GridCell <: PrecisionCell
    config::StudyConfig
    DOE::Symbol
    n_per_dim::Int
end

struct BudgetCell <: PrecisionCell
    config::StudyConfig
    DOE::Symbol
    m0::Int
end

## Numerator and denominator jobs for the RMSE ratio in run `r`.
compared_jobs(cell::GridCell, r::Integer) =
    ((cell.n_per_dim, cell.DOE, r), (cell.n_per_dim, GRID_REFERENCE_DOE, r))

compared_jobs(cell::BudgetCell, r::Integer) =
    ((maximum(cell.config.n_per_dim), cell.DOE, r), (cell.m0, cell.DOE, r))

needed_jobs(cell::GridCell, r::Integer) = collect(compared_jobs(cell, r))
needed_jobs(cell::BudgetCell, r::Integer) = [(m, cell.DOE, r) for m in cell.config.n_per_dim]

function design_cells(config::StudyConfig, settings::PrecisionSettings)
    if config.budget === nothing
        grid = GRID_REFERENCE_DOE
        grid in config.DOEs ||
            throw(ArgumentError("Design $(config.design_tag) has no $grid to compare its DOEs with."))
        return [GridCell(config, DOE, m) for m in config.n_per_dim for DOE in config.DOEs if DOE ∉ (grid, FOLLOWER_DOE)]
    end

    m0 = settings.budget_m0
    (m0 isa Integer && m0 in config.n_per_dim) || throw(ArgumentError(
        "Budget design $(config.design_tag): set `budget_m0` in the example's `precision` " *
        "to one of its sizes $(collect(config.n_per_dim))."))
    return [BudgetCell(config, DOE, m0) for DOE in config.DOEs]
end

## Older summaries lack a convergence flag. Treat those fits as converged.
function deciding_fits(results, settings::PrecisionSettings)
    decides(row) = row.metric in (:RMSE, :converged) && startswith(String(row.kernel), settings.surrogate)
    table = innerjoin(
        select(filter(decides, results.fits), :config_id, :job_id, :kernel, :metric, :value),
        select(results.jobs, :config_id, :job_id, :DOE, :n_per_dim, :run);
        on=[:config_id, :job_id])

    rmse, tried = Dict{Tuple,Float64}(), Set{Tuple}()
    for job in groupby(table, [:config_id, :job_id])
        allequal(job.kernel) || error("Job $(first(job.job_id)) of design $(first(job.config_id)) has several " *
            "surrogates starting with \"$(settings.surrogate)\": $(join(unique(job.kernel), ", ")).")
        key = (first(job.config_id), first(job.n_per_dim), first(job.DOE), first(job.run))
        push!(tried, key)
        converged = all(row -> row.metric !== :converged || row.value == 1, eachrow(job))
        converged && (rmse[key] = only(job.value[job.metric .=== :RMSE]))
    end
    return (; rmse, tried)
end

"""
    precision_status(results, configs; precision=PrecisionSettings()) -> DataFrame

Report one stopping decision per cell. `GridCell` compares a DOE with the even grid
at one size. `BudgetCell` compares the largest size with `budget_m0` within a DOE.
All sizes must converge for a budget run to count, so they share the same runs.

`R` counts complete runs. `status` records whether the cell reached its precision
target (`:done`), needs more runs (`:more`) or exhausted its attempts (`:at_max`).
`next_runs` and `next_jobs` identify outstanding work.
"""
function precision_status(results, configs::AbstractDict; precision::PrecisionSettings=PrecisionSettings())
    fits = deciding_fits(results, precision)
    rows = NamedTuple[]
    for config in sort(collect(values(configs)); by=config -> String(config.design_tag))
        for cell in design_cells(config, precision)
            push!(rows, cell_status(cell, fits, precision))
        end
    end
    return DataFrame(rows)
end

function cell_status(cell::PrecisionCell, fits, settings::PrecisionSettings)
    config = cell.config
    r_max = config.n_training_runs
    key(job) = (config.id, job...)

    # An attempt needs results for every required fit. A complete run also needs convergence.
    runs = [r for r in 1:r_max if all(job -> haskey(fits.rmse, key(job)), needed_jobs(cell, r))]
    tried = [r for r in 1:r_max if all(job -> key(job) in fits.tried, needed_jobs(cell, r))]
    R = length(runs)
    nonconverged = length(tried) - R

    log_ratios = [log(fits.rmse[key(numerator)]) - log(fits.rmse[key(denominator)])
                  for (numerator, denominator) in (compared_jobs(cell, r) for r in runs)]
    # Keep the estimated effect out of the status table so it cannot guide stopping.
    half_width = ci_half_width(log_ratios, settings.level)

    status = decide_status(R, half_width, length(tried), r_max, settings)

    # Include earlier attempts so missing marginally random grid jobs can be retried.
    add = status == :more ? runs_to_add(R, tried, r_max, settings) : Int[]
    jobs = Tuple{Int,Symbol,Int}[job for r in add for job in needed_jobs(cell, r)]
    if cell isa GridCell && FOLLOWER_DOE in config.DOEs
        append!(jobs, [(cell.n_per_dim, FOLLOWER_DOE, r) for r in [tried; add]])
    end
    jobs = unique([(config.id, job...) for job in jobs])

    return (; design_tag=String(config.design_tag), config_id=config.id,
        comparison=cell isa GridCell ? "DOE / grid" : "m_max / m_0", DOE=cell.DOE,
        n_per_dim=cell isa GridCell ? cell.n_per_dim : missing,   # a budget cell spans all sizes
        R=R, R_max=r_max, nonconverged=nonconverged,
        evaluable=nonconverged <= settings.max_nonconverged * length(tried),
        half_width=half_width, target=settings.sesoi / 2, status=status,
        next_runs=add, next_jobs=jobs)
end

function decide_status(R::Integer, half_width::Real, n_tried::Integer, r_max::Integer, settings::PrecisionSettings)
    R >= settings.r_start && half_width <= settings.sesoi / 2 && return :done
    n_tried >= r_max && return :at_max
    return :more
end

## Retry missing jobs under their original run IDs. Replace non-converged runs
## with new ones, filling any shortfall in `r_start` first.
function runs_to_add(R::Integer, tried, r_max::Integer, settings::PrecisionSettings)
    target = R < settings.r_start ? settings.r_start : R + settings.batch
    return first(setdiff(1:r_max, tried), target - R)
end

## Slurm arrays

const DEFAULT_MAX_RUNNING = 100
## Largest array index on the cluster (MaxArraySize - 1 in `scontrol show config`).
## Can be increased of course, se README.md. 

const MAX_ARRAY_INDEX = 2000
"""
    batch_indices(jobs, status, done) -> Vector{Int}

Return the step 2 indices of outstanding jobs in `status.next_jobs`. Skip `(config_id,
job_id)` pairs already in `done` and count shared grid jobs once.
"""
function batch_indices(jobs::AbstractVector{SimulationJob}, status::DataFrame, done)
    position = Dict((job.config_id, job.dim_size, job.DOE, job.run) => i for (i, job) in enumerate(jobs))
    indices = Set{Int}()
    for row in eachrow(status), key in row.next_jobs
        i = get(position, key, nothing)
        i === nothing && error("No job $key in the job list: rerun step 1 for $(row.design_tag).")
        already_done = (jobs[i].config_id, jobs[i].job_id) in done
        already_done || push!(indices, i)
    end
    return sort!(collect(indices))
end

"""
    batch_commands(indices, script; sbatch_flags=Returns(""), max_running=DEFAULT_MAX_RUNNING) -> Vector{String}

Group sorted indices by Slurm flags and blocks of `MAX_ARRAY_INDEX`. Each `sbatch`
command sets `JOB_OFFSET` to recover the original job indices. Slurm throttles each
array separately, so split `max_running` across arrays with at least one slot each.
"""
function batch_commands(indices::AbstractVector{<:Integer}, script::AbstractString;
                        sbatch_flags::Function=Returns(""), max_running::Integer=DEFAULT_MAX_RUNNING)
    isempty(indices) && return String[]

    chunk_offset(i) = (i - 1) ÷ MAX_ARRAY_INDEX * MAX_ARRAY_INDEX
    array_of(i) = (sbatch_flags(i), chunk_offset(i))
    arrays = unique(array_of.(indices))

    per_array = max(1, max_running ÷ length(arrays))

    commands = String[]
    for (flags, offset) in arrays
        sbatch = isempty(flags) ? "sbatch" : "sbatch $flags"
        local_indices = [i - offset for i in indices if array_of(i) == (flags, offset)]
        push!(commands, "$sbatch --export=ALL,JOB_OFFSET=$offset --array=$(array_ranges(local_indices))%$per_array $script")
    end
    return commands
end

## Sorted indices as a Slurm array list, e.g. `[1, 2, 3, 7, 9, 10]` -> `1-3,7,9-10`.
function array_ranges(sorted::AbstractVector{<:Integer})
    groups = [[first(sorted)]]   # runs of consecutive indices
    for i in sorted[2:end]
        if i == last(last(groups)) + 1
            push!(last(groups), i)
        else
            push!(groups, [i])
        end
    end
    return join((length(g) == 1 ? "$(only(g))" : "$(first(g))-$(last(g))" for g in groups), ",")
end
