using Test
using DataFrames, KernelFunctions, LinearAlgebra, ParameterHandling
using Random, SimulationStrategies, StaticArrays, Statistics
using SimulationStrategies: prep_fit, fit_xgboost_surrogate
using XGBoost

## XGBoost training data

## Analytical power isolates the model's error from Monte Carlo noise.

const XGB_LOWER = PowerTInput(0.01, 10, 0.001)
const XGB_UPPER = PowerTInput(1.0, 200, 0.1)

config = StudyConfig(
    lower_bounds=XGB_LOWER,
    upper_bounds=XGB_UPPER,
    n_per_dim=3:3,
    n_training_runs=1,
    n_emp=20,
    n_test_points=30,
    master_seed=1985,
    DOEs=[:random],
    design_tag=:xgboost_minimal,
    y_kind=:analytical,
)

y_function = power_t(:analytical)

training_data = build_training_data(config; y_function=y_function)
test_data = build_test_data(config, config.n_test_points, y_function)

fit_config = FitXGBoostConfig()

@testset "XGBoost surrogate: data setup" begin
    @test length(training_data) == 1
    key = only(keys(training_data))
    @test key == (n_per_dim=3, DOE=:random, run=1)
    @test length(training_data[key].X) == 3^3
    @test length(test_data.X) == config.n_test_points
    @test all(0 .<= outcome.(test_data.Y) .<= 1)
end

## Fitting

## Fit one job, as in a Slurm array task.
job = SimulationJob(1, 3, 1, :random, :analytical)
training_data_point = build_training_data_per_job(job, config, y_function)

fit_results = fit_and_evaluate(training_data_point, test_data, fit_config)

@testset "XGBoost surrogate: fit_and_evaluate" begin
    @test collect(keys(fit_results)) == [:xgboost]

    evaluation = fit_results[:xgboost]
    @test evaluation isa SimulationStrategies.SurrogateEvaluation
    @test isfinite(error_metrics(evaluation).RMSE)
    @test error_metrics(evaluation).RMSE > 0
    @test length(evaluation.diff) == config.n_test_points
    @test all(isfinite, evaluation.diff)
    @test evaluation.converged   # early stopping ended it, not the cap
end

@testset "XGBoost surrogate: fit_xgboost_surrogate returns the booster" begin
    prep = prep_fit(training_data_point, test_data)
    @test prep.hyper_sets === nothing

    fit = fit_xgboost_surrogate(prep, fit_config)
    @test fit.surrogate isa XGBoost.Booster

    # Predictions come back one per test point, not one per feature.
    preds = predict_surrogate(fit.surrogate, X_to_svectors(prep.test_s.X))
    @test length(preds) == config.n_test_points
end

@testset "A GP config never routes into the XGBoost fitter" begin
    gp_config = FitGPConfig(n_hyperparameter_starts=1, kernel_functions=[Matern52Kernel])
    prep = prep_fit(training_data_point, test_data)
    @test_throws MethodError fit_xgboost_surrogate(prep, gp_config)
end

## Early stopping

xgb_prep = prep_fit(training_data_point, test_data)
xgb_xs = X_to_svectors(xgb_prep.test_s.X)

@testset "XGBoost surrogate: early stopping picks the budget from the validation split" begin
    config = FitXGBoostConfig(num_round=2000, patience=10)
    fit = fit_xgboost_surrogate(xgb_prep, config)
    es = fit.early_stopping

    @test es.n_validation == round(Int, 0.2 * 3^3)
    @test 1 <= es.budget < es.rounds_trained <= config.num_round
    @test es.rounds_trained == es.budget + config.patience
    @test isfinite(es.validation_loss)

    # Compare the refit with XGBoost.jl trained on all points for the selected round count.
    @test XGBoost.getnrounds(fit.surrogate) == es.budget
    reference = XGBoost.xgboost((xgb_prep.train_s.X, xgb_prep.train_s.y); num_round=es.budget, watchlist=Dict(), verbosity=0,
        config.eta)
    @test predict_surrogate(fit.surrogate, xgb_xs) == Float64.(XGBoost.predict(reference, stack(xgb_xs; dims=1)))

    # Reuse the seeds to reproduce the stopping decision.
    @test predict_surrogate(fit_xgboost_surrogate(xgb_prep, config).surrogate, xgb_xs) == predict_surrogate(fit.surrogate, xgb_xs)
    @test fit_xgboost_surrogate(xgb_prep, config).early_stopping == es
end

@testset "XGBoost surrogate: hitting the num_round cap warns and takes the cap as budget" begin
    # The cap is below patience, so the warning is deterministic.
    config = FitXGBoostConfig(num_round=3, patience=10)
    fit = @test_logs (:warn, r"reached the num_round cap") fit_xgboost_surrogate(xgb_prep, config)
    @test fit.early_stopping.budget == 3
    @test fit.early_stopping.rounds_trained == 3
    @test isfinite(fit.early_stopping.validation_loss)
    @test XGBoost.getnrounds(fit.surrogate) == 3
    @test !(@test_logs (:warn, r"reached the num_round cap") fit_and_evaluate(training_data_point, test_data, config))[:xgboost].converged
end

@testset "XGBoost surrogate: eta reaches the booster, in both fits" begin
    # A smaller learning rate moves the best round later on these data.
    default = fit_xgboost_surrogate(xgb_prep, FitXGBoostConfig(num_round=2000, patience=20))
    slow_config = FitXGBoostConfig(num_round=2000, patience=20, eta=0.02)
    slow = fit_xgboost_surrogate(xgb_prep, slow_config)
    @test slow.early_stopping.budget > default.early_stopping.budget
    @test slow.surrogate.params[:eta] == "0.02"   # XGBoost.jl records parameters as strings
    @test default.surrogate.params[:eta] == "0.1"
    @test predict_surrogate(slow.surrogate, xgb_xs) != predict_surrogate(default.surrogate, xgb_xs)
end

@testset "XGBoost surrogate: the validation seed is load-bearing" begin
    a = fit_xgboost_surrogate(xgb_prep, FitXGBoostConfig(validation_seed=Random.Xoshiro(1)))
    b = fit_xgboost_surrogate(xgb_prep, FitXGBoostConfig(validation_seed=Random.Xoshiro(2)))
    @test a.early_stopping != b.early_stopping
end
