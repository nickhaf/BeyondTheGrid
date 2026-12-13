"""
    SimulationData(X, Y, job)

Pair input points `X` with simulator outputs `Y` and the job that generated them.
Test sets use a placeholder job with `DOE = :test` to identify the design and run.
"""
struct SimulationData
    X::Vector{SimulationInput}
    Y::Vector{SimulationOutput}
    job::SimulationJob
end

####################
## Training data ##
####################
"""
    training_data_key(td::SimulationData) -> (; n_per_dim, DOE, run)

Return the grouping key for this training set within its design.
"""
training_data_key(td::SimulationData) = (n_per_dim=td.job.dim_size, DOE=td.job.DOE, run=td.job.run)

"""
    build_training_data_per_job(job, config, y_function) -> SimulationData

Evaluate `y_function(x; rng)` at each training point drawn for the job. Deterministic
simulators also accept `rng` and ignore it.
"""
function build_training_data_per_job(job::SimulationJob, config::StudyConfig, y_function::Function)
    rng_X, rng_y = job_rngs(job, config.master_seed)
    training_input_vec = build_doe(job.DOE, rng_X, config.lower_bounds, config.upper_bounds, job.dim_size)

    training_output_vec = y_function.(training_input_vec; rng=rng_y)

    return SimulationData(training_input_vec, training_output_vec, job)
end

"""
    build_training_data(config; y_function) -> Dict

Build all training sets for one design, keyed by `training_data_key`.
"""
function build_training_data(config::StudyConfig; y_function::Function)
    all_results = map(job -> build_training_data_per_job(job, config, y_function), build_job_list(config))
    return Dict(training_data_key(td) => td for td in all_results)
end


###############
## Test data ##
###############
"""
    build_test_doe(config, n_test_points; run=1) -> Vector{<:SimulationInput}

Draw random test points within the design bounds. All DOEs and sizes in a run
share these points so their errors can be compared point by point. The next run
draws a new set.
"""
build_test_doe(config::StudyConfig, n_test_points::Int; run::Int=1) =
    build_random_doe(test_doe_rng(config.master_seed, run), config.lower_bounds, config.upper_bounds, n_test_points)

test_job(config::StudyConfig, n_test_points::Int; run::Int=1) = SimulationJob(0, n_test_points, run, :test, :na, config.id)

"""
    build_test_data(config, n_test_points, y_function; run=1) -> SimulationData

Evaluate `y_function` in parallel on the points from `build_test_doe`, using
`test_point_rngs` for the simulations.
"""
function build_test_data(config::StudyConfig, n_test_points::Int, y_function::Function; run::Int=1)
    X = build_test_doe(config, n_test_points; run)
    rngs = test_point_rngs(config.master_seed, n_test_points; run)
    Y = Vector{SimulationOutput}(undef, n_test_points)
    Threads.@threads :dynamic for i in 1:n_test_points
        Y[i] = y_function(X[i]; rng=rngs[i])
    end
    return SimulationData(X, Y, test_job(config, n_test_points; run))
end

#####################
## Standardization ##
#####################
"""
    Standardization(mean_X, sd_X, mean_y)

Centre and scale each input factor using training statistics. Only centre the outcomes,
preserving the units of the simulator's noise estimates.
"""
struct Standardization
    mean_X::Vector{Float64}
    sd_X::Vector{Float64}
    mean_y::Float64
end

"""
    SimulationDataStandardized(X, y, scale)

Pair transformed inputs and outcomes with their `Standardization`.
"""
struct SimulationDataStandardized
    X::Matrix{Float64}
    y::Vector{Float64}
    scale::Standardization
end

"""
    inputs_to_matrix(x::Vector{<:SimulationInput}) -> Matrix{Float64}

Arrange input points in rows and factors in columns, following field order.
"""
function inputs_to_matrix(x::Vector{T}) where {T<:SimulationInput}
    p = fieldcount(typeof(first(x)))
    n = length(x)
    return [Float64(getfield(x[i], j)) for i in 1:n, j in 1:p]
end


"""
    standardize(x, y) -> (Xs, ys, scale)
    standardize(x, scale) -> Xs
    standardize(training_data) -> SimulationDataStandardized
    standardize(test_data, scale) -> SimulationDataStandardized

Estimate a `Standardization` from training data. Pass the resulting `scale` when
transforming test points to keep them in the fitted model's coordinates.
"""
function standardize(x::Vector{T}, y::Vector{Float64}) where {T<:SimulationInput}
    Xmat = inputs_to_matrix(x)

    μX = vec(mean(Xmat, dims=1))
    σX = vec(std(Xmat, dims=1))
    μy = mean(y)

    Xs = (Xmat .- μX') ./ σX'
    ys = y .- μy

    return Xs, ys, Standardization(μX, σX, μy)
end

function standardize(x::Vector{T}, scale::Standardization) where {T<:SimulationInput}
    Xmat = inputs_to_matrix(x)
    return (Xmat .- scale.mean_X') ./ scale.sd_X'
end

standardize(training_data::SimulationData) =
    SimulationDataStandardized(standardize(training_data.X, outcome.(training_data.Y))...)

standardize(test_data::SimulationData, scale::Standardization) =
    SimulationDataStandardized(standardize(test_data.X, scale), outcome.(test_data.Y) .- scale.mean_y, scale)

"""
    X_to_svectors(X) -> Vector{SVector}

Convert each row of `X` to an `SVector` for the GP kernels.
"""
function X_to_svectors(X::AbstractMatrix{<:Real})
    p = size(X, 2)
    return [SVector{p,Float64}(ntuple(j -> X[i, j], p)) for i in axes(X, 1)]
end
