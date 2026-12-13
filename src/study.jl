## Simulation inputs and outputs
"""
    SimulationInput

A design point with one field per factor, in the order used by the surrogate.
All designs preserve integer-valued factors.
"""
abstract type SimulationInput end

"""
    SimulationOutput

A simulator's result at one design point. Each subtype must define `outcome`.
"""
abstract type SimulationOutput end

"""
    outcome(y::SimulationOutput) -> Float64

The scalar response used to fit and score surrogates.
"""
function outcome end

"""
    outcome_noise_var(y::SimulationOutput) -> Union{Float64,Nothing}

Monte Carlo variance of `outcome(y)`, or `nothing` if unavailable.
"""
outcome_noise_var(::SimulationOutput) = nothing

"""
    outcome_mcse(y::SimulationOutput) -> Union{Float64,Nothing}

Monte Carlo standard error of `outcome(y)`, or `nothing` if its variance is unknown.
"""
function outcome_mcse(y::SimulationOutput)
    v = outcome_noise_var(y)
    return v === nothing ? nothing : sqrt(v)
end

"""
    outcome_reps(y::SimulationOutput) -> Union{Int,Nothing}

Number of replications behind `outcome(y)`, or `nothing` if unrecorded.
"""
outcome_reps(::SimulationOutput) = nothing

function known_noise_var(Y::AbstractVector{<:SimulationOutput})
    vs = outcome_noise_var.(Y)
    any(isnothing, vs) && return nothing
    return Float64.(vs)
end

"""
    StudyConfig(; lower_bounds, upper_bounds, n_per_dim, n_training_runs, n_test_points,
                master_seed, DOEs, design_tag, y_kind=:analytical,
                n_emp=nothing, budget=nothing, y_kwargs=(;))
    StudyConfig(base::StudyConfig; overrides...)

One study design. `n_per_dim` gives the range of levels per factor. Choose sampling
methods from `DOE_TYPES`. The simulator factory receives `y_kind` and `y_kwargs`.

Set either `n_emp` or `budget` to control `replications` per point. Omit both if the
simulator chooses its own count or needs none.

`StudyConfig(base; overrides...)` copies a design, checks the changes and recomputes `id`.
"""
struct StudyConfig
    lower_bounds::SimulationInput
    upper_bounds::SimulationInput
    n_per_dim::UnitRange{Int}

    n_training_runs::Int

    n_emp::Union{Int,Nothing}
    budget::Union{Int,Nothing}

    n_test_points::Int

    master_seed::Int

    DOEs::Vector{Symbol}
    design_tag::Symbol

    y_kind::Symbol
    y_kwargs::NamedTuple

    id::String
end

function StudyConfig(;
    lower_bounds::SimulationInput,
    upper_bounds::SimulationInput,
    n_per_dim::UnitRange{Int},
    n_training_runs::Int,
    n_emp::Union{Int,Nothing}=nothing,
    budget::Union{Int,Nothing}=nothing,
    n_test_points::Int,
    master_seed::Int,
    DOEs::Vector{Symbol},
    design_tag::Symbol,
    y_kind::Symbol=:analytical,
    y_kwargs::NamedTuple=(;),
)
    n_emp === nothing || budget === nothing || throw(ArgumentError(
        "Set the replications per point by n_emp or by budget, not both (design $design_tag)."))
    check_design(lower_bounds, upper_bounds, n_per_dim, DOEs, design_tag)
    fields = (; lower_bounds, upper_bounds, n_per_dim, n_training_runs, n_emp, budget,
        n_test_points, master_seed, DOEs, design_tag, y_kind, y_kwargs)
    return StudyConfig(fields..., config_id(config_fingerprint(fields)))
end

function StudyConfig(base::StudyConfig; kwargs...)
    fields = NamedTuple(f => getfield(base, f) for f in fieldnames(StudyConfig) if f !== :id)
    return StudyConfig(; merge(fields, NamedTuple(kwargs))...)
end

"""
    check_design(lower_bounds, upper_bounds, n_per_dim, DOEs, design_tag)

Check bounds, DOE names and grid sizes before submitting jobs. A grid needs at least two
levels and enough distinct values for each integer factor.
"""
function check_design(lower_bounds::T, upper_bounds::T, n_per_dim, DOEs, design_tag) where {T<:SimulationInput}
    unknown = setdiff(DOEs, DOE_TYPES)
    isempty(unknown) || throw(ArgumentError("DOEs must be from $DOE_TYPES, got $unknown (design $design_tag)."))

    lb, ub = box(lower_bounds, upper_bounds)
    for i in 1:fieldcount(T)
        lb[i] <= ub[i] || throw(ArgumentError(
            "lower_bounds.$(fieldname(T, i)) must be ≤ upper_bounds.$(fieldname(T, i)) (design $design_tag)."))
    end

    if :grid_even in DOEs || :grid_uneven in DOEs
        first(n_per_dim) >= 2 || throw(ArgumentError(
            "A grid needs n_per_dim ≥ 2, to include its endpoints (design $design_tag)."))
        for i in integer_fields(T)
            n_available = Int(ub[i] - lb[i]) + 1
            last(n_per_dim) <= n_available || throw(ArgumentError(
                "Grid factor :$(fieldname(T, i)) requests $(last(n_per_dim)) unique levels, but its integer " *
                "bounds contain only $n_available values (design $design_tag). Widen the bounds or use fewer levels."))
        end
    end
end

"""
    replications(config, n_per_dim) -> Union{Int,Nothing}

For a fixed budget and `d` factors, allocate `budget ÷ n_per_dim^d` replications per
training point. Otherwise use `n_emp`, which defaults to `nothing`.

At the largest size, the smaller budget allows just one draw per point, too few to
estimate its variance. We use `known_noise=false` at every size for that budget to
keep the GP noise model comparable.

For ANCOVA, correlation and Sobol, the larger budget gives `budget_n_emp_target`
replications at `budget_base_n`, matching the most common count in Siepe et al. (2024).
"""
function replications(config::StudyConfig, n_per_dim::Integer)
    config.budget === nothing && return config.n_emp
    return config.budget ÷ n_per_dim^fieldcount(typeof(config.lower_bounds))
end

## Design IDs

fingerprint_value(x::SimulationInput) =
    string(nameof(typeof(x)), "(", join(("$f=$(fingerprint_value(getfield(x, f)))" for f in fieldnames(typeof(x))), ", "), ")")
fingerprint_value(x::AbstractVector) = "[" * join(fingerprint_value.(x), ", ") * "]"
fingerprint_value(x::NamedTuple) = "(" * join(("$k=$(fingerprint_value(v))" for (k, v) in pairs(x)), ", ") * ")"
fingerprint_value(x) = string(x)

"""
    config_fingerprint(config::StudyConfig) -> String

Write all fields except `id` in field order, one `name=value` per line. Changing the
format invalidates existing IDs.
"""
config_fingerprint(config::StudyConfig) =
    config_fingerprint(NamedTuple(f => getfield(config, f) for f in fieldnames(StudyConfig) if f !== :id))

config_fingerprint(fields::NamedTuple) = join(("$k=$(fingerprint_value(v))" for (k, v) in pairs(fields)), "\n")

"""
    config_id(fingerprint::AbstractString) -> String
    config_id(config::StudyConfig) -> String

Match jobs, results and summaries by the first 12 hex digits of the fingerprint's SHA-256.
"""
config_id(fingerprint::AbstractString) = SHA.bytes2hex(SHA.sha256(fingerprint))[1:12]
config_id(config::StudyConfig) = config_id(config_fingerprint(config))

## Jobs
"""
    SimulationJob(job_id, dim_size, run, DOE, y_kind, config_id, n_emp=nothing)

One run of a DOE at `dim_size` levels per factor. `job_id` is unique within `config_id`.
"""
struct SimulationJob
    job_id::Int
    dim_size::Int
    run::Int
    DOE::Symbol
    y_kind::Symbol
    config_id::Union{String,Nothing}
    n_emp::Union{Int,Nothing}
end

SimulationJob(job_id::Int, dim_size::Int, run::Int, DOE::Symbol, y_kind::Symbol, config_id::Union{String,Nothing}) =
    SimulationJob(job_id, dim_size, run, DOE, y_kind, config_id, nothing)
SimulationJob(job_id::Int, dim_size::Int, run::Int, DOE::Symbol, y_kind::Symbol) =
    SimulationJob(job_id, dim_size, run, DOE, y_kind, nothing, nothing)

"""
    build_job_list(config::StudyConfig) -> Vector{SimulationJob}

Number the jobs from 1 in `(dim_size, run, DOE)` order. For `:simulated` designs, compute
the replication count for each size with `replications`.
"""
function build_job_list(config::StudyConfig)
    cells = [(dim_size, run, DOE)
             for dim_size in config.n_per_dim
             for run in 1:config.n_training_runs
             for DOE in config.DOEs]
    return [SimulationJob(i, dim_size, run, DOE, config.y_kind, config.id,
                          config.y_kind == :simulated ? replications(config, dim_size) : nothing)
            for (i, (dim_size, run, DOE)) in enumerate(cells)]
end

## Random streams

"""
    rng_purpose(master_seed, purpose) -> Xoshiro

Allocate Xoshiro streams 2^192 draws apart. Streams 0 and 1 generate training points
and outcomes, 2 and 3 generate test points and outcomes, and 4 and 5 generate the
Sobol sample and its simulated reference values.

Within each stream, substreams start 2^128 draws apart. Assigning them by job, run
or point keeps the draws independent of scheduling and thread count.
"""
rng_purpose(master_seed::Int, purpose::Int) = Random.jump_192(Random.Xoshiro(master_seed), purpose)

"""
    job_rngs(job::SimulationJob, master_seed) -> (rng_X, rng_y)

Training point and outcome substreams for `job.job_id`.
"""
function job_rngs(job::SimulationJob, master_seed::Int)
    rng_X = Random.jump_128(rng_purpose(master_seed, 0), job.job_id - 1)
    rng_y = Random.jump_128(rng_purpose(master_seed, 1), job.job_id - 1)
    return rng_X, rng_y
end

"""
    test_doe_rng(master_seed, run=1) -> Xoshiro

The substream for drawing test points in `run`.
"""
test_doe_rng(master_seed::Int, run::Int=1) = Random.jump_128(rng_purpose(master_seed, 2), run - 1)

"""
    test_point_rngs(master_seed, n_test_points; run=1) -> Vector{Xoshiro}

Reserve consecutive outcome substreams for this run, one per test point.
"""
function test_point_rngs(master_seed::Int, n_test_points::Int; run::Int=1)
    rngs = Vector{Random.Xoshiro}(undef, n_test_points)
    rng = Random.jump_128(rng_purpose(master_seed, 3), (run - 1) * n_test_points)
    # Jumping from the initial state for each point would take quadratic time.
    for i in 1:n_test_points
        rngs[i] = rng
        rng = Random.jump_128(rng)
    end
    return rngs
end
