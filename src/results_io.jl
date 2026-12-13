## Reading results back from disk: the per-job files run_job writes, the summary tables
## summarize_results writes (both pipeline.jl), and the saved StudyConfigs.

"""
    read_job_results(dirs)

Yield `(; training_data, fit_results)` one job file at a time to limit memory use.
"""
read_job_results(dirs) = (
    (training_data=d["training_data_point"], fit_results=d["fit_results"])
    for d in (JLD2.load(file) for dir in dirs for file in readdir(dir; join=true))
)

## Even all-digit hex IDs must survive a CSV round trip as strings.
const SYMBOL_COLUMNS = [:DOE, :kernel, :metric, :index, :y_kind, :status, :surrogate]
const STRING_COLUMNS = [:config_id, :design_tag, :factor, :factor2]

"""
    load_results(summary_dir) -> (; designs, jobs, fits, sobol, local_comparison, test_sets, binned_errors)

Read the summary CSVs and restore their column types. `designs` (configurations as
text), `jobs` and `fits` are required. Missing optional tables return `nothing`.
`test_sets` records `reference_nrmse` for prebuilt sets used in completed jobs.
"""
function load_results(summary_dir::AbstractString)
    names = keys(RESULT_TABLE_KEYS)
    tables = map(names) do name
        file = joinpath(summary_dir, "$name.csv")
        isfile(file) ? _read_table(file) : nothing
    end
    any(isnothing, tables[1:3]) &&
        error("$summary_dir lacks designs.csv, jobs.csv or fits.csv: has summarize_results run?")
    return NamedTuple{names}(tables)
end

function _read_table(file)
    df = CSV.read(file, DataFrame; types=Dict(c => String for c in STRING_COLUMNS),
        validate=false, stringtype=String, pool=false)
    for c in intersect(SYMBOL_COLUMNS, propertynames(df))
        df[!, c] = Symbol.(df[!, c])
    end
    return df
end

"""
    results_by_design(results) -> (; fit_results, sobol_results, local_results, binned_results)

Group metrics, Sobol indices, local comparisons and binned errors by `design_tag`. Each
result is a `Dict{String,DataFrame}`. The first three tables include job details such as
DOE, size, run and MCSE. Drop job columns that are missing throughout a design.

Exclude convergence indicators and non-converged fits. A local comparison requires both fits
to have converged. Binned errors are already aggregated across jobs.
"""
function results_by_design(results)
    nonconverged = Set((row.config_id, row.job_id, row.kernel) for row in eachrow(results.fits)
                       if row.metric === :converged && row.value == 0)
    converged(row, job_id=row.job_id) = (row.config_id, job_id, row.kernel) ∉ nonconverged
    fits = filter(row -> row.metric !== :converged && converged(row), results.fits)
    sobol = results.sobol === nothing ? nothing : filter(converged, results.sobol)
    local_comparison = results.local_comparison === nothing ? nothing :
        filter(row -> converged(row) && converged(row, row.job_id_grid), results.local_comparison)

    jobs = innerjoin(results.jobs, select(results.designs, :config_id, :design_tag); on=:config_id)
    job_columns = setdiff(names(results.jobs), ["config_id", "job_id"])
    with_jobs(table) = table === nothing ? Dict{String,DataFrame}() :
        _split_by_design(innerjoin(table, jobs; on=[:config_id, :job_id]), job_columns)
    return (
        fit_results=with_jobs(fits),
        sobol_results=with_jobs(sobol),
        local_results=with_jobs(local_comparison),
        binned_results=results.binned_errors === nothing ? Dict{String,DataFrame}() :
            _split_by_design(innerjoin(results.binned_errors, select(results.designs, :config_id, :design_tag); on=:config_id), String[]),
    )
end

function _split_by_design(df::DataFrame, optional_columns)
    return Dict(begin
        unused = [c for c in optional_columns if all(ismissing, g[!, c])]
        String(first(g.design_tag)) => select(g, Not(["design_tag"; unused]))
    end for g in groupby(df, :design_tag))
end

"""
    load_config(root, design_tag) -> StudyConfig

Read the file saved by `write_design`. Reject incompatible files that JLD2 can only
reconstruct as a substitute for `StudyConfig`.
"""
function load_config(root::AbstractString, design_tag)
    file = joinpath(root, "configs", "config_$(design_tag).jld2")
    config = JLD2.load(file, "config")
    config isa StudyConfig ||
        error("$file holds a StudyConfig with other fields than the current one. Rerun step 1.")
    return config
end
