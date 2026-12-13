## Exact Gaussian process regression

"""
    FitGPConfig(; fields...)

Fit one exact GP per kernel in `kernel_functions`.

Exact and sparse GPs both fit a common nugget for residual model error.
With `noise_model=:homoscedastic` the noise covariance is `noise_var·I`.
With `:known_plus_nugget` it is `diag(v) + noise_var·I`,
where `v` contains the Monte Carlo variances from `outcome_noise_var`. If any training
point lacks a variance, both options give the same model.
"""
Base.@kwdef struct FitGPConfig <: FitConfig
    n_hyperparameter_starts::Int = 5
    hyperparameter_seed::Xoshiro = Xoshiro(1234)
    kernel_functions::Vector{<:UnionAll} = [KernelFunctions.Matern12Kernel, KernelFunctions.Matern32Kernel, KernelFunctions.Matern52Kernel]
    return_surrogate::Bool = false
    maxiter::Int = 10_000
    noise_model::Symbol = :known_plus_nugget
    show_trace::Bool = false # Print Optim iteration trace and final summary for each start.
end

hyperparameter_div_bounds(::FitGPConfig) = (ℓ_div_bounds=(1.0, 10.0), noise_div_bounds=(2.0, 100.0))

"""
    sample_hyperparameter_divs(fit_config) -> Vector{Vector{Float64}}

Copy `hyperparameter_seed` so repeated calls draw the same divisor pairs.
"""
sample_hyperparameter_divs(fit_config::FitConfig) =
    sample_hyperparameter_divs(copy(fit_config.hyperparameter_seed), fit_config.n_hyperparameter_starts;
        hyperparameter_div_bounds(fit_config)...)

"""
    gp_result_key(fit_config, K) -> Union{Type,Symbol}

Exact homoscedastic GPs use `K` itself. Other keys append `_sparse` for VFE
and `_het` for `:known_plus_nugget` to the kernel name, in that order.
"""
gp_result_key(fit_config::FitGPConfig, K::Type) =
    fit_config.noise_model === :known_plus_nugget ? Symbol(surrogate_name(K), :_het) : K

function fit_and_evaluate(training_data::SimulationData, test_data::SimulationData,
                          fit_config::FitGPConfig; sobol::Union{SobolConfig,Nothing}=nothing)
    prep = prep_fit(training_data, test_data, sample_hyperparameter_divs(fit_config))
    evaluation(K) = evaluation_or_failure(gp_result_key(fit_config, K)) do
        fit_seconds = @elapsed fit = fit_gp_surrogate(prep, K, fit_config, training_data.job)
        evaluate_surrogate(fit.surrogate, test_data, prep.test_s; fit.converged,
            return_surrogate=fit_config.return_surrogate, sobol, fit_seconds)
    end
    return Dict(gp_result_key(fit_config, K) => evaluation(K) for K in fit_config.kernel_functions)
end

# https://juliagaussianprocesses.github.io/AbstractGPs.jl/dev/examples/3-parametric-heteroscedastic/
function gp_noise_var(fit_config::FitConfig, prep::SurrogatePrepped)
    fit_config.noise_model === :homoscedastic && return nothing
    fit_config.noise_model === :known_plus_nugget && return prep.known_noise_var
    throw(ArgumentError("noise_model must be :homoscedastic or :known_plus_nugget, got :$(fit_config.noise_model)."))
end

"""
    fit_gp_surrogate(prep, K, fit_config, label=nothing) -> (; surrogate, θ, converged, scale)

Build the posterior at the hyperparameters selected by [`find_hyperparameters`](@ref).
For both GP families, `label` identifies the fit in convergence warnings.
"""
function fit_gp_surrogate(
    prep::SurrogatePrepped,
    ::Type{K},
    fit_config::FitGPConfig,
    label=nothing,
) where {K<:KernelFunctions.Kernel}

    Xvec = X_to_svectors(prep.train_s.X)
    y_s = prep.train_s.y

    v = gp_noise_var(fit_config, prep)

    θ_optim, converged = find_hyperparameters(
        Xvec, y_s, prep.hyper_sets, K;
        label=label,
        maxiter=fit_config.maxiter,
        show_trace=fit_config.show_trace,
        known_noise_var=v,
    )
    σn2 = ParameterHandling.value(θ_optim.noise_var) + GP_JITTER
    Σy = v === nothing ? σn2 : σn2 .+ v
    post = GPSurrogate(posterior(build_gp_prior(θ_optim, K)(Xvec, Σy), y_s), Σy)
    return (surrogate=post, θ=θ_optim, converged, scale=prep.train_s.scale)
end

# Chunk predictions to avoid storing the full cross-covariance matrix
# (~3 GB for 10^5 Sobol points and 4096 training points).
const GP_PREDICTION_CHUNK = 1000

function predict_surrogate(surrogate::GPSurrogate, xs::Vector{SVector{N,Float64}}) where {N}
    chunks = Iterators.partition(eachindex(xs), GP_PREDICTION_CHUNK)
    return reduce(vcat, [mean(surrogate.gp_posterior(xs[c])) for c in chunks])
end

# Rounding can make the variance at a training point slightly negative.
function predictive_var(surrogate::GPSurrogate, xs::Vector{SVector{N,Float64}}) where {N}
    chunks = Iterators.partition(eachindex(xs), GP_PREDICTION_CHUNK)
    return max.(reduce(vcat, [var(surrogate.gp_posterior(xs[c])) for c in chunks]), 0.0)
end
