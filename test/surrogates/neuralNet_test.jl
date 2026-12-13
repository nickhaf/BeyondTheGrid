using Test
using DataFrames, KernelFunctions, LinearAlgebra
using Random, SimulationStrategies, StaticArrays, Statistics
using SimulationStrategies: prep_fit, fit_neural_surrogate, neural_model
using Flux

@testset "FitNeuralNetConfig stores neural network seed" begin
    seed = Random.Xoshiro(9876)
    config = FitNeuralNetConfig(
        neural_network_seed=seed,
        return_surrogate=true,
        n_epochs=17,
    )

    @test config.neural_network_seed === seed
    @test config.return_surrogate
    @test config.n_epochs == 17
end

## Neural network training data

## Match the analytical fixture in xgboost_test.jl.

const NN_LOWER = PowerTInput(0.01, 10, 0.001)
const NN_UPPER = PowerTInput(1.0, 200, 0.1)

nn_config = StudyConfig(
    lower_bounds=NN_LOWER,
    upper_bounds=NN_UPPER,
    n_per_dim=3:3,
    n_training_runs=1,
    n_emp=20,
    n_test_points=30,
    master_seed=1985,
    DOEs=[:random],
    design_tag=:neuralnet_minimal,
    y_kind=:analytical,
)

nn_y_function = power_t(:analytical)
nn_test_data = build_test_data(nn_config, nn_config.n_test_points, nn_y_function)

nn_job = SimulationJob(1, 3, 1, :random, :analytical)
nn_training_data_point = build_training_data_per_job(nn_job, nn_config, nn_y_function)

# A short fit suffices for checking input and output dimensions.
quick_nn_config(seed=1) = FitNeuralNetConfig(neural_network_seed=Random.Xoshiro(seed), n_epochs=2000, patience=100)
nn_fit_config = quick_nn_config()

## Fitting

nn_fit_results = fit_and_evaluate(nn_training_data_point, nn_test_data, nn_fit_config)

@testset "Neural surrogate: fit_and_evaluate" begin
    @test collect(keys(nn_fit_results)) == [:neuralnet]

    evaluation = nn_fit_results[:neuralnet]
    @test evaluation isa SimulationStrategies.SurrogateEvaluation
    @test isfinite(error_metrics(evaluation).RMSE)
    @test error_metrics(evaluation).RMSE > 0
    @test length(evaluation.diff) == nn_config.n_test_points
    @test all(isfinite, evaluation.diff)
end

@testset "Neural surrogate: fit_neural_surrogate returns the net" begin
    prep = prep_fit(nn_training_data_point, nn_test_data)
    @test prep.hyper_sets === nothing

    fit = fit_neural_surrogate(prep, nn_fit_config)
    @test fit.surrogate isa Flux.Chain
    @test fit.scale === prep.train_s.scale

    # Each input column is one test point.
    preds = predict_surrogate(fit.surrogate, X_to_svectors(prep.test_s.X))
    @test length(preds) == nn_config.n_test_points
    @test all(isfinite, preds)
end

@testset "Neural surrogate: the whole design contributes to the fit" begin
    # Ending the Chain with `first` would broadcast the first prediction across
    # the batch in Flux.mse. Check for the resulting near-constant surface.
    evaluation = nn_fit_results[:neuralnet]
    frame = pointwise_errors(evaluation, nn_test_data)
    estimated, analytical = frame.estimated, frame.analytical

    @test std(estimated) > 0.05
    # Compare RMSE with the error of predicting the mean at every point.
    @test error_metrics(evaluation).RMSE < sqrt(mean(abs2, analytical .- mean(analytical)))
end

@testset "Neural surrogate: fits are reproducible and independent" begin
    prep = prep_fit(nn_training_data_point, nn_test_data)
    xs = X_to_svectors(prep.test_s.X)

    first_fit = fit_neural_surrogate(prep, nn_fit_config)
    second_fit = fit_neural_surrogate(prep, nn_fit_config)

    # The network seed controls the initial weights.
    @test predict_surrogate(first_fit.surrogate, xs) == predict_surrogate(second_fit.surrogate, xs)

    # Flux updates weights in place. Each design needs a fresh Chain.
    @test first_fit.surrogate !== second_fit.surrogate

    # The weights are drawn in the fit, from the config's seed, not from the global RNG.
    Random.seed!(7); rand()
    config_a = quick_nn_config()
    Random.seed!(99); rand()
    config_b = quick_nn_config()
    @test predict_surrogate(fit_neural_surrogate(prep, config_a).surrogate, xs) ==
          predict_surrogate(fit_neural_surrogate(prep, config_b).surrogate, xs)

    # Changing the network seed should change the predictions.
    other_seed = quick_nn_config(2)
    @test predict_surrogate(fit_neural_surrogate(prep, other_seed).surrogate, xs) !=
          predict_surrogate(first_fit.surrogate, xs)
end

@testset "Neural surrogate: early stopping picks the epoch count from the validation split" begin
    prep = prep_fit(nn_training_data_point, nn_test_data)
    xs = X_to_svectors(prep.test_s.X)
    config = FitNeuralNetConfig(neural_network_seed=Random.Xoshiro(1), n_epochs=20_000, patience=50)
    fit = fit_neural_surrogate(prep, config)
    es = fit.early_stopping

    @test es.n_validation == round(Int, 0.2 * 3^3)
    @test 1 <= es.budget < es.rounds_trained <= config.n_epochs
    @test es.rounds_trained == es.budget + config.patience
    @test isfinite(es.validation_loss)

    # Vary only the validation split while holding the initial weights fixed.
    @test fit_neural_surrogate(prep, config).early_stopping == es
    other_split = FitNeuralNetConfig(neural_network_seed=Random.Xoshiro(1), n_epochs=20_000, patience=50, validation_seed=Random.Xoshiro(2))
    @test fit_neural_surrogate(prep, other_split).early_stopping != es
end

@testset "Neural surrogate: hitting the n_epochs cap warns, like the XGBoost fitter" begin
    prep = prep_fit(nn_training_data_point, nn_test_data)
    # Force the cap by allowing fewer epochs than the patience window.
    config = FitNeuralNetConfig(n_epochs=5, patience=20)
    fit = @test_logs (:warn, r"reached the n_epochs cap") fit_neural_surrogate(prep, config)
    @test fit.early_stopping.rounds_trained == 5
    @test 1 <= fit.early_stopping.budget <= 5
    @test_logs fit_neural_surrogate(prep, FitNeuralNetConfig(n_epochs=20_000, patience=20))

    evaluate(config) = fit_and_evaluate(nn_training_data_point, nn_test_data, config)[:neuralnet]
    @test !(@test_logs (:warn, r"reached the n_epochs cap") evaluate(config)).converged
    @test evaluate(FitNeuralNetConfig(n_epochs=20_000, patience=20)).converged
end

@testset "Neural surrogate: model is sized to the input dimension" begin
    @test size(neural_model(3, Random.Xoshiro(1))[1].weight, 2) == 3
    @test size(neural_model(4, Random.Xoshiro(1))[1].weight, 2) == 4
end

@testset "A GP config never routes into the neural fitter" begin
    gp_config = FitGPConfig(n_hyperparameter_starts=1, kernel_functions=[Matern52Kernel])
    prep = prep_fit(nn_training_data_point, nn_test_data)
    @test_throws MethodError fit_neural_surrogate(prep, gp_config)
end
