## Gradient-boosted trees (XGBoost)

"""
    FitXGBoostConfig(; fields...)

Select up to `num_round` boosting rounds by validation RMSE (see `early_stopping.jl`).
"""
Base.@kwdef struct FitXGBoostConfig <: FitConfig
    return_surrogate::Bool = false
    num_round::Int = 10_000
    patience::Int = 20
    validation_seed::Xoshiro = Xoshiro(1234)
    # A smaller learning rate than libxgboost's default gives a smoother fit.
    # Other tree parameters retain their libxgboost defaults.
    eta::Float64 = 0.1
end

function fit_and_evaluate(training_data::SimulationData, test_data::SimulationData,
                          fit_config::FitXGBoostConfig; sobol::Union{SobolConfig,Nothing}=nothing)
    prep = prep_fit(training_data, test_data)
    evaluation = evaluation_or_failure(:xgboost) do
        fit_seconds = @elapsed fit = fit_xgboost_surrogate(prep, fit_config)
        evaluate_surrogate(fit.surrogate, test_data, prep.test_s;
            converged=fit.early_stopping.rounds_trained < fit_config.num_round,
            return_surrogate=fit_config.return_surrogate, sobol, fit_seconds)
    end
    return Dict(:xgboost => evaluation)
end

"""
    fit_xgboost_surrogate(prep, fit_config) -> (; surrogate, scale, early_stopping)

Keep `eta` fixed so the selected round count carries over to the refit.
"""
function fit_xgboost_surrogate(prep::SurrogatePrepped, fit_config::FitXGBoostConfig)
    Xmat_s, y_s = prep.train_s.X, prep.train_s.y

    split = validation_split(length(y_s), VALIDATION_FRACTION, copy(fit_config.validation_seed))
    _, early_stopping = train_xgboost(
        Xmat_s[split.fit, :], y_s[split.fit], Xmat_s[split.validation, :], y_s[split.validation],
        fit_config.num_round, fit_config.patience; fit_config.eta,
    )
    bst = train_xgboost(Xmat_s, y_s, early_stopping.budget; fit_config.eta)
    return (surrogate=bst, scale=prep.train_s.scale, early_stopping=early_stopping)
end

train_xgboost(Xmat_s, y_s, num_round::Int; eta::Float64) =
    XGBoost.xgboost((Xmat_s, y_s); num_round=num_round, watchlist=Dict(), verbosity=0, eta)

function train_xgboost(Xfit, yfit, Xval, yval, num_round::Int, patience::Int; eta::Float64)
    dfit = XGBoost.DMatrix((Xfit, yfit))
    dval = XGBoost.DMatrix(Xval)
    bst = XGBoost.Booster(dfit; verbosity=0, eta)
    es = EarlyStopping(patience, MIN_REL_DELTA)
    for round in 1:num_round
        XGBoost.updateone!(bst, dfit; round_number=round, watchlist=Dict())
        validation_rmse = sqrt(mean(abs2, XGBoost.predict(bst, dval) .- yval))
        keep_training!(es, validation_rmse) || break
    end
    es.round == num_round && @warn "XGBoost fit reached the num_round cap ($num_round) before validation rmse stalled; raise num_round."
    return bst, early_stopping_summary(es, length(yval))
end

predict_surrogate(bst::XGBoost.Booster, xs::Vector{SVector{N,Float64}}) where {N} =
    Float64.(XGBoost.predict(bst, stack(xs; dims=1)))
