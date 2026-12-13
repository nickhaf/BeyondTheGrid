# XGBoost and the neural net select the iteration count on a validation split.
# Refit for the best accepted round on all points so every surrogate uses the
# full training set. Hitting the iteration cap counts as non-convergence.

const VALIDATION_FRACTION = 0.2
const MIN_REL_DELTA = 1e-3

# Callers copy the RNG so repeated fits use the same validation split.
function validation_split(n::Int, validation_fraction::Float64, rng::Random.AbstractRNG)
    n_validation = max(1, round(Int, validation_fraction * n))
    n - n_validation >= 2 || throw(ArgumentError(
        "cannot hold out $n_validation of $n training points for validation and still fit on at least 2."))
    perm = Random.randperm(rng, n)
    return (fit=sort!(perm[n_validation+1:end]), validation=sort!(perm[1:n_validation]))
end

# Stop after `patience` rounds without a relative gain above `min_rel_delta`.
# Measuring from the last accepted loss lets small gains accumulate. XGBoost's
# `early_stopping_rounds` let runs reach the cap on RMSE gains of about 1e-12.
# https://dmlc.github.io/XGBoost.jl/dev/#Early-Stopping
mutable struct EarlyStopping
    patience::Int
    min_rel_delta::Float64
    round::Int
    best_round::Int
    best_score::Float64
end

EarlyStopping(patience::Int, min_rel_delta::Float64=0.0) = EarlyStopping(patience, min_rel_delta, 0, 0, Inf)

function keep_training!(es::EarlyStopping, score::Real)
    es.round += 1
    # Before the first finite score, Inf - δ·Inf would give NaN.
    threshold = isfinite(es.best_score) ? es.best_score - es.min_rel_delta * abs(es.best_score) : es.best_score
    if score < threshold
        es.best_score = score
        es.best_round = es.round
    end
    return es.round - es.best_round < es.patience
end

function early_stopping_summary(es::EarlyStopping, n_validation::Int)
    # A NaN loss throughout training leaves the refit budget at zero.
    es.best_round > 0 || throw(FitFailure("validation loss never improved in $(es.round) rounds; the fit diverged."))
    return (budget=es.best_round, rounds_trained=es.round, validation_loss=Float64(es.best_score), n_validation)
end
