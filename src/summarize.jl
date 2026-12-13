"""
    tabulate_evaluations(job_results; config=nothing, surrogate=PrecisionSettings().surrogate)
        -> (; jobs_df, fit_results_df, local_df, sobol_df, binned_df)
    tabulate_evaluations(resultsdirs::AbstractVector{<:AbstractString}; kwargs...)

Build summary tables from `(; training_data, fit_results)` pairs or stream jobs from
`resultsdirs`. Return `nothing` if there are no fits.

`jobs_df` has one row per job. Use `(config_id, job_id)` to link it to metrics, win rates
against the grid and optional Sobol indices. With `config`, `binned_df` pools errors from
converged fits whose names start with `surrogate`. It is `nothing` if no errors were binned.
"""
function tabulate_evaluations(job_results; config::Union{StudyConfig,Nothing}=nothing,
                              surrogate::AbstractString=PrecisionSettings().surrogate)
    job_rows, metric_table, sobol_table = NamedTuple[], NamedTuple[], NamedTuple[]
    # Cache bin assignments by run for reuse across fits.
    binned, test_bins = Dict{Tuple,NamedTuple}(), Dict{Int,Matrix{Int}}()
    # Keep absolute errors until the matching grid fit is available.
    errors = Dict{Tuple,NamedTuple}()
    for job_result in job_results
        training_data, fit_results = job_result.training_data, job_result.fit_results
        job = training_data.job
        job_key = (config_id=job.config_id, job_id=job.job_id)
        cell = training_data_key(training_data)
        push!(job_rows, (; job_key..., DOE=job.DOE, n_per_dim=job.dim_size, run=job.run, y_kind=job.y_kind,
            mcse_columns(training_data)...))
        for (K, evaluation) in fit_results
            append!(metric_table, metric_rows(job_key, K, evaluation))
            evaluation isa FitFailure && continue   # no test errors
            evaluation.sobol === nothing || append!(sobol_table, sobol_result_rows(job_key, K, evaluation.sobol))
            errors[(cell, K)] = (; job_key, abs_error=abs.(evaluation.diff))
            if config !== nothing && evaluation.converged && startswith(String(surrogate_name(K)), surrogate)
                bins = get!(() -> test_point_bins(config, job.run), test_bins, job.run)
                p = size(bins, 2)
                sums = get!(() -> (sq=zeros(p, p, ERROR_BINS, ERROR_BINS), n=zeros(Int, p, p, ERROR_BINS, ERROR_BINS)),
                    binned, (job.DOE, job.dim_size, surrogate_name(K)))
                for i in eachindex(evaluation.diff), a in 1:p, b in (a + 1):p
                    sums.sq[a, b, bins[i, a], bins[i, b]] += abs2(evaluation.diff[i])
                    sums.n[a, b, bins[i, a], bins[i, b]] += 1
                end
            end
        end
    end
    isempty(metric_table) && return nothing

    return (
        jobs_df=DataFrame(job_rows),
        fit_results_df=DataFrame(metric_table),
        local_df=compare_DOEs_locally(errors),
        sobol_df=isempty(sobol_table) ? nothing : DataFrame(sobol_table),
        binned_df=isempty(binned) ? nothing : binned_errors(config, binned),
    )
end

tabulate_evaluations(resultsdirs::AbstractVector{<:AbstractString}; kwargs...) =
    tabulate_evaluations(read_job_results(resultsdirs); kwargs...)

const ERROR_BINS = 10

## Job files omit test points. Recreate them from the run's seed and assign each factor to
## equal-width bins. Fixed factors fall in bin 1.
function test_point_bins(config::StudyConfig, run::Integer)
    X = inputs_to_matrix(build_test_doe(config, config.n_test_points; run))
    lower, upper = vec(inputs_to_matrix([config.lower_bounds])), vec(inputs_to_matrix([config.upper_bounds]))
    width = max.(upper .- lower, eps())
    return clamp.(floor.(Int, (X .- lower') ./ width' .* ERROR_BINS) .+ 1, 1, ERROR_BINS)
end

"""
    binned_errors(config, binned) -> DataFrame

Map RMSE across each pair of varying factors. For each `(DOE, n_per_dim, kernel)`, pool
squared errors over runs and the remaining factors in an `ERROR_BINS` × `ERROR_BINS` grid.
Each occupied bin reports its centre (`x`, `y`), count `n` and `rmse`.
"""
function binned_errors(config::StudyConfig, binned::AbstractDict)
    factors = fieldnames(typeof(config.lower_bounds))
    lower, upper = vec(inputs_to_matrix([config.lower_bounds])), vec(inputs_to_matrix([config.upper_bounds]))
    centre(f, bin) = lower[f] + (bin - 0.5) * (upper[f] - lower[f]) / ERROR_BINS
    varied = findall(upper .> lower)
    return DataFrame([(; config_id=config.id, DOE, n_per_dim, kernel, factor=String(factors[a]), factor2=String(factors[b]),
                        x=centre(a, i), y=centre(b, j), n=sums.n[a, b, i, j], rmse=sqrt(sums.sq[a, b, i, j] / sums.n[a, b, i, j]))
                      for ((DOE, n_per_dim, kernel), sums) in binned
                      for a in varied for b in varied if a < b
                      for i in 1:ERROR_BINS for j in 1:ERROR_BINS if sums.n[a, b, i, j] > 0])
end

## For adaptive allocation, `n_emp` is missing and `actual_budget` sums `outcome_reps`
## across points. Report the mean and maximum MCSE only when every point has one.
function mcse_columns(training_data::SimulationData)
    n_emp = training_data.job.n_emp
    reps = outcome_reps.(training_data.Y)
    actual_budget = n_emp !== nothing ? n_emp * length(training_data.Y) :
                    any(isnothing, reps) ? missing : sum(reps)
    mcse = outcome_mcse.(training_data.Y)
    reported = !any(isnothing, mcse)
    return (n_emp=something(n_emp, missing), actual_budget,
            mean_mcse_training=reported ? mean(mcse) : missing, max_mcse_training=reported ? maximum(mcse) : missing)
end

## Rows per fit

"""
    metric_rows(key, kernel, evaluation) -> Vector{NamedTuple}

Return one row per error metric, plus convergence (1 or 0), fit time and optional Sobol
time. A `FitFailure` contributes only a zero for convergence.
"""
function metric_rows(key::NamedTuple, kernel, evaluation::SurrogateEvaluation)
    base = (; key..., kernel=surrogate_name(kernel))
    seconds = evaluation.sobol_seconds === nothing ? NamedTuple[] : [(; base..., metric=:sobol_seconds, value=evaluation.sobol_seconds)]
    return [[(; base..., metric, value) for (metric, value) in pairs(error_metrics(evaluation))];
            (; base..., metric=:converged, value=Float64(evaluation.converged));
            (; base..., metric=:fit_seconds, value=evaluation.fit_seconds);
            seconds]
end

metric_rows(key::NamedTuple, kernel, ::FitFailure) =
    [(; key..., kernel=surrogate_name(kernel), metric=:converged, value=0.0)]

"""
    sobol_result_rows(key, kernel, s::SobolIndices) -> Vector{NamedTuple}

Tabulate `S1` and `ST` for each factor (`factor2 = missing`) and `S2` for each pair `i < j`.
Each row includes the job key, surrogate, estimate and sample size.
"""
function sobol_result_rows(key::NamedTuple, kernel, s::SobolIndices)

    base = (; key..., kernel=surrogate_name(kernel))

    row(index, f, f2, value) =
        (; base..., index, factor=f, factor2=f2, value, n_samples=s.n_samples)

    rows = NamedTuple[]
    p = length(s.factors)
    for i in 1:p
        f = String(s.factors[i])
        push!(rows, row(:S1, f, missing, s.S1[i]))
        push!(rows, row(:ST, f, missing, s.ST[i]))
    end
    for i in 1:p, j in (i + 1):p
        push!(rows, row(:S2, String(s.factors[i]), String(s.factors[j]), s.S2[i, j]))
    end
    return rows
end

## Pointwise comparisons

const GRID_REFERENCE_DOE = :grid_even
const COMPARED_DOES = (:random, :lhs)

"""
    compare_DOEs_locally(errors) -> DataFrame

For each random or LHS fit, report the fraction of test points where its absolute error is
strictly smaller than the even grid's. Match on size, run and surrogate, and record the grid
job as `job_id_grid`. Each entry in `errors` supplies a `job_key` and `abs_error`.
"""
function compare_DOEs_locally(errors::AbstractDict{<:Tuple,<:NamedTuple})
    comparisons = NamedTuple[]
    for ((cell, kernel), fit) in errors
        cell.DOE in COMPARED_DOES || continue

        grid = get(errors, (merge(cell, (DOE=GRID_REFERENCE_DOE,)), kernel), nothing)
        grid === nothing && continue

        push!(comparisons, (; fit.job_key..., job_id_grid=grid.job_key.job_id, kernel=surrogate_name(kernel),
            win_rate=mean(fit.abs_error .< grid.abs_error)))
    end
    return DataFrame(comparisons)
end

## Across runs

"""
    summarize_runs(df::DataFrame) -> DataFrame

Summarize each `(DOE, kernel, n_per_dim, metric)` across runs. Report the mean, SD, range,
run count `R` and Monte Carlo standard error (`sd / √R`). The 95% t interval for the mean is
unbounded for a single run.
"""
summarize_runs(df::DataFrame) = _summarize_over_runs(df, [:DOE, :kernel, :n_per_dim, :metric])

"""
    summarize_sobol_runs(sobol_df::DataFrame) -> DataFrame

Apply the statistics in `summarize_runs` to each Sobol index, grouping by DOE, kernel, size,
index type and factor or factor pair.
"""
summarize_sobol_runs(sobol_df::DataFrame) =
    _summarize_over_runs(sobol_df, [:DOE, :kernel, :n_per_dim, :index, :factor, :factor2])

"""
    summarize_local_runs(local_df::DataFrame) -> DataFrame

Apply the statistics in `summarize_runs` to the win rates from `compare_DOEs_locally`,
grouped by DOE, kernel and size.
"""
summarize_local_runs(local_df::DataFrame) =
    _summarize_over_runs(select(local_df, Not(:win_rate), :win_rate => :value), [:DOE, :kernel, :n_per_dim])

"""
    summarize_ratio_runs(df::DataFrame; by=:DOE, reference=GRID_REFERENCE_DOE) -> DataFrame

Compare positive metrics against the even grid at the same size (Hypothesis 1).
Use `by=:n_per_dim, reference=m_0` to compare sizes within a DOE against its base
size (Hypothesis 2).

Within each design, match runs to the reference and drop unmatched runs. `ratio` is
the geometric mean of the `R` paired ratios. `lower` and `upper` back-transform the
95% t interval for the mean log ratio. `half_width` stays on the log scale.

`share_worse` is the fraction of pairs above the reference. For errors, this estimates
the risk of doing worse in one study. More runs make that estimate more precise.
"""
function summarize_ratio_runs(df::DataFrame; by::Symbol=:DOE, reference=GRID_REFERENCE_DOE)
    ref = df[df[!, by] .== reference, :]
    others = df[df[!, by] .!= reference, :]

    pair_on = setdiff([:DOE, :kernel, :metric, :n_per_dim, :run], [by])
    paired = innerjoin(others, select(ref, pair_on..., :value => :reference_value); on=pair_on)
    paired.log_ratio = log.(paired.value) .- log.(paired.reference_value)

    summary = combine(groupby(paired, [:DOE, :kernel, :n_per_dim, :metric]),
        :log_ratio => mean => :mean_log,
        :log_ratio => ci_half_width => :half_width,
        :log_ratio => (l -> mean(l .> 0)) => :share_worse,
        nrow => :R)
    summary.ratio = exp.(summary.mean_log)
    summary.lower = exp.(summary.mean_log .- summary.half_width)
    summary.upper = exp.(summary.mean_log .+ summary.half_width)
    return select(summary, :DOE, :kernel, :n_per_dim, :metric, :R, :ratio, :lower, :upper, :half_width, :share_worse)
end

"""
    summarize_difference_runs(df::DataFrame; by=:DOE, reference=GRID_REFERENCE_DOE) -> DataFrame

Use the run pairs from `summarize_ratio_runs` and subtract the reference value in each
pair. Report the mean difference in the original metric's units, its 95% t interval
and half-width, and the number of pairs `R`.
"""
function summarize_difference_runs(df::DataFrame; by::Symbol=:DOE, reference=GRID_REFERENCE_DOE)
    ref = df[df[!, by] .== reference, :]
    others = df[df[!, by] .!= reference, :]
    pair_on = setdiff([:DOE, :kernel, :metric, :n_per_dim, :run], [by])
    paired = innerjoin(others, select(ref, pair_on..., :value => :reference_value); on=pair_on)
    paired.difference = paired.value .- paired.reference_value

    summary = combine(groupby(paired, [:DOE, :kernel, :n_per_dim, :metric]),
        :difference => mean => :difference,
        :difference => ci_half_width => :half_width,
        nrow => :R)
    summary.lower = summary.difference .- summary.half_width
    summary.upper = summary.difference .+ summary.half_width
    return select(summary, :DOE, :kernel, :n_per_dim, :metric, :R, :difference, :lower, :upper, :half_width)
end

function _summarize_over_runs(df::DataFrame, group_cols)
    summary = combine(
        groupby(df, group_cols),
        :value => mean => :mean,
        :value => std => :sd,
        :value => length => :R,
        :value => minimum => :min,
        :value => maximum => :max,
        :value => (x -> std(x) / sqrt(length(x))) => :mcse,
        :value => ci_half_width => :half_width,
    )
    summary.lower = summary.mean .- summary.half_width
    summary.upper = summary.mean .+ summary.half_width
    return select!(summary, Not(:half_width))
end

## The t interval (@eq-ciT) has infinite half-width with fewer than two observations.
function ci_half_width(x, level=0.95)
    n = length(x)
    n < 2 && return Inf
    return quantile(TDist(n - 1), (1 + level) / 2) * std(x) / sqrt(n)
end
