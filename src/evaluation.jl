"""
    SurrogateEvaluation(diff, sd_truth, pred_sd, converged, surrogate_obj, sobol, fit_seconds, sobol_seconds)

`diff` is prediction minus reference in test point order. `sd_truth` is the reference
SD and `pred_sd` gives the GP predictive SD at each point.

Untimed fits have `fit_seconds = NaN`. Without a Sobol analysis, `sobol` and
`sobol_seconds` are `nothing`.
"""
struct SurrogateEvaluation
    diff::Vector{Float64}
    sd_truth::Float64
    pred_sd::Union{Vector{Float64},Nothing}
    converged::Bool
    surrogate_obj::Union{FittedSurrogate,Nothing}
    sobol::Union{SobolIndices,Nothing}
    fit_seconds::Float64
    sobol_seconds::Union{Float64,Nothing}
end

"""
    FitFailure(message)

A numerical failure, such as a failed Cholesky factorization, counts as a
non-converged fit.
"""
struct FitFailure <: Exception
    message::String
end

"""
    ERROR_METRICS

Test errors in table order. `MeanDiff` is signed. `NRMSE` divides RMSE by the reference
SD, so predicting the test mean gives a value near 1.
"""
const ERROR_METRICS = (
    MSE=e -> mean(abs2, e.diff),
    RMSE=e -> sqrt(mean(abs2, e.diff)),
    NRMSE=e -> sqrt(mean(abs2, e.diff)) / e.sd_truth,
    MaxAbsError=e -> maximum(abs, e.diff),
    MeanDiff=e -> mean(e.diff),
    MAE=e -> mean(abs, e.diff),
    SDError=e -> std(e.diff),
)

"""
    CALIBRATION_METRICS

For calibrated Gaussian predictions, `Coverage95` should be near 0.95 and the mean
squared standardized error `MeanZ2` near 1. Higher `MeanZ2` suggests overconfidence.
Lower mean negative log predictive density (`NLPD`) indicates a better predictive
distribution.
"""
const CALIBRATION_METRICS = (
    Coverage95=e -> mean(abs.(e.diff ./ e.pred_sd) .<= quantile(Normal(), 0.975)),
    MeanZ2=e -> mean(abs2, e.diff ./ e.pred_sd),
    NLPD=e -> mean(@. log(2π * e.pred_sd^2) / 2 + (e.diff / e.pred_sd)^2 / 2),
)

"""
    error_metrics(evaluation) -> NamedTuple

Compute `ERROR_METRICS` and, when `pred_sd` is available, `CALIBRATION_METRICS`.
"""
function error_metrics(evaluation::SurrogateEvaluation)
    errors = map(f -> f(evaluation), ERROR_METRICS)
    evaluation.pred_sd === nothing && return errors
    return merge(errors, map(f -> f(evaluation), CALIBRATION_METRICS))
end

"""
    pointwise_errors(evaluation, test_data) -> DataFrame

Report inputs in their original units, prediction, reference (`analytical`), signed
error and optional GP predictive SD. Supply `test_data` in the original point order.
"""
function pointwise_errors(evaluation::SurrogateEvaluation, test_data::SimulationData)
    length(test_data.X) == length(evaluation.diff) || throw(ArgumentError(
        "The evaluation has $(length(evaluation.diff)) test errors, the test set $(length(test_data.X)) points."))
    X = inputs_to_matrix(test_data.X)
    analytical = outcome.(test_data.Y)
    df = DataFrame(X, [Symbol("x$i") for i in axes(X, 2)])
    df.estimated = analytical .+ evaluation.diff
    df.analytical = analytical
    df.diff = copy(evaluation.diff)
    evaluation.pred_sd === nothing || (df.pred_sd = copy(evaluation.pred_sd))
    return df
end
