"""
    FitConfig

`fit_and_evaluate` selects the surrogate family by its `FitConfig` subtype.
"""
abstract type FitConfig end

"""
    GPSurrogate(gp_posterior, Σy)

Exact or sparse GP posterior. `Σy` gives the observation noise variance, either
common to all training points or one value per point.
"""
struct GPSurrogate{P<:AbstractGPs.AbstractGP,S<:Union{Float64,Vector{Float64}}}
    gp_posterior::P
    Σy::S
end

"""Fitted models accepted by `predict_surrogate` and `evaluate_surrogate`."""
const FittedSurrogate = Union{GPSurrogate,XGBoost.Booster,Flux.Chain}

struct SurrogatePrepped
    train_s::SimulationDataStandardized
    test_s::SimulationDataStandardized
    hyper_sets::Union{Vector{KernelHyperparameters},Nothing}
    known_noise_var::Union{Vector{Float64},Nothing}
end

## Fit and evaluate
"""
    fit_and_evaluate(training_data, test_data, fit_config; sobol=nothing) -> Dict

Fit the models specified by `fit_config` and score them on `test_data`. The returned
dictionary maps each GP kernel and noise model (see `gp_result_key`), `:xgboost` or
`:neuralnet` to a `SurrogateEvaluation` or `FitFailure`. Pass a `SobolConfig` to
estimate Sobol indices over the study's parameter bounds.
"""
function fit_and_evaluate end

"""
    prep_fit(training_data, test_data, hyperparameter_divs=nothing) -> SurrogatePrepped

Use the training scale for both datasets. Collect the training noise variances
and, if `hyperparameter_divs` is supplied, the GP starting values.
"""
function prep_fit(training_data::SimulationData, test_data::SimulationData, hyperparameter_divs::Union{Vector{Vector{Float64}},Nothing}=nothing)
    train_s = standardize(training_data)
    test_s = standardize(test_data, train_s.scale)
    hyper_sets = hyperparameter_divs === nothing ? nothing : build_hyperparameter_sets(train_s.X, train_s.y, hyperparameter_divs)

    return SurrogatePrepped(train_s, test_s, hyper_sets, known_noise_var(training_data.Y))
end


"""Return a kernel type or surrogate key as a symbol for the results tables."""
surrogate_name(K::Type) = nameof(K)
surrogate_name(K::Symbol) = K

## Prediction and evaluation
"""
    predict_surrogate(surrogate, xs::Vector{<:SimulationInput}, scale) -> Vector{Float64}
    predict_surrogate(surrogate, xs::Vector{<:SVector}) -> Vector{Float64}

Return predictions centred on the training mean (`y - mean_y`). Pass raw inputs
with `standardize(training_data).scale`, or supply standardized points as SVectors.
"""
function predict_surrogate(surrogate::FittedSurrogate, xs::Vector{T}, scale::Standardization) where {T<:SimulationInput}
    Xs = standardize(xs, scale)
    return predict_surrogate(surrogate, X_to_svectors(Xs))
end

## Only GPs provide the latent surface variance used for calibration (gp.jl).
predictive_var(::FittedSurrogate, xs) = nothing

"""
    evaluate_surrogate(post, test_data, test_s; converged=true, return_surrogate=false, sobol=nothing, fit_seconds=NaN)

Predict on `test_s` and score against `test_data` on the original outcome scale.
Set `return_surrogate=true` to keep the fitted model in the [`SurrogateEvaluation`](@ref).
"""
function evaluate_surrogate(
    post::FittedSurrogate,
    test_data::SimulationData,
    test_s::SimulationDataStandardized;
    converged::Bool=true,
    return_surrogate::Bool=false,
    sobol::Union{SobolConfig,Nothing}=nothing,
    fit_seconds::Float64=NaN,
)
    xs = X_to_svectors(test_s.X)
    preds = predict_surrogate(post, xs)

    truth = outcome.(test_data.Y)
    diff = (preds .+ test_s.scale.mean_y) .- truth

    # Calibration includes Monte Carlo uncertainty in the test targets as well as GP uncertainty.
    v = predictive_var(post, xs)
    pred_sd = v === nothing ? nothing : sqrt.(v .+ something.(outcome_noise_var.(test_data.Y), 0.0))

    # Centring leaves Sobol indices unchanged because they are variance ratios.
    sobol_indices, sobol_seconds = nothing, nothing
    if sobol !== nothing
        sobol_seconds = @elapsed sobol_indices = compute_sobol_indices(xs -> predict_surrogate(post, xs, test_s.scale), sobol)
    end

    return SurrogateEvaluation(diff, std(truth), pred_sd, converged, return_surrogate ? post : nothing, sobol_indices,
                               fit_seconds, sobol_seconds)
end

"""
    evaluation_or_failure(evaluate, key)

Record a `FitFailure` or failed Cholesky factorization for `key` so the job can
keep the other fits. Rethrow all other exceptions.
"""
function evaluation_or_failure(evaluate, key)
    try
        return evaluate()
    catch err
        err isa FitFailure || err isa LinearAlgebra.PosDefException || rethrow()
        failure = err isa FitFailure ? err : FitFailure(sprint(showerror, err))
        @warn "Surrogate fit failed; it counts as not converged." surrogate = surrogate_name(key) failure.message
        return failure
    end
end
