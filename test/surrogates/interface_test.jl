@isdefined(ttest_config) || include(joinpath(@__DIR__, "..", "test_helpers.jl"))
using SimulationStrategies: prep_fit, evaluation_or_failure, FitFailure

@testset "GP configs pass show_trace through the public fitting API" begin
    data = small_training_data()
    set_single_blas_thread!()
    @test !FitGPConfig().show_trace
    @test !FitSparseGPConfig().show_trace
    for trace in (false, true), sparse in (false, true)
        config = sparse ?
            FitSparseGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=1, n_inducing=4, maxiter=1, show_trace=trace) :
            FitGPConfig(; kernel_functions=[Matern52Kernel], n_hyperparameter_starts=1, maxiter=1, show_trace=trace)
        mktemp() do path, io
            result = redirect_stdout(io) do
                @test_logs (:warn, r"did not converge") fit_and_evaluate(data, data, config)
            end
            flush(io)
            output = read(path, String)
            @test occursin("Function value", output) == trace
            @test occursin("Gradient norm", output) == trace
            @test occursin("Convergence measures", output) == trace
            @test occursin("Work counters", output) == trace
            @test isfinite(error_metrics(only(values(result))).RMSE)
            @test !only(values(result)).converged   # maxiter=1 stops the optimizer early
        end
    end
end
@testset "evaluation_or_failure keeps a numerical failure as a FitFailure, and rethrows a bug" begin
    @test evaluation_or_failure(() -> :evaluation, :xgboost) === :evaluation
    failure = @test_logs (:warn, r"counts as not converged") evaluation_or_failure(
        () -> throw(FitFailure("no finite start")), Matern52Kernel)
    @test failure isa FitFailure && failure.message == "no finite start"
    @test (@test_logs (:warn,) evaluation_or_failure(
        () -> SimulationStrategies.LinearAlgebra.cholesky([1.0 2.0; 2.0 1.0]), :neuralnet)) isa FitFailure
    @test_throws MethodError evaluation_or_failure(() -> sqrt("not a number"), :xgboost)
end

@testset "prep_fit puts training and test data in one coordinate system" begin
    config = ttest_config(DOEs=[:grid_uneven], n_test_points=25)
    training_data = build_training_data(config; y_function=power_t(:simulated; n_reps=config.n_emp))
    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))

    divs = exact_gp_divs(42, 2)
    dat = first(values(training_data))
    prep = prep_fit(dat, test_data, divs)

    train_s_direct = standardize(dat)
    @test prep.train_s.X == train_s_direct.X
    @test prep.train_s.y == train_s_direct.y

    @test prep.test_s.scale == prep.train_s.scale
    @test size(prep.test_s.X, 1) == length(test_data.X)
    @test prep.test_s.X == standardize(test_data, prep.train_s.scale).X

    Xmat_s, y_s = prep.train_s.X, prep.train_s.y
    expected_sets = build_hyperparameter_sets(Xmat_s, y_s, divs)
    @test length(prep.hyper_sets) == length(expected_sets) == length(divs)
    for (got, expected) in zip(prep.hyper_sets, expected_sets)
        @test parameter_value(got.σ2) ≈ parameter_value(expected.σ2)
        @test parameter_value.(got.ℓ) ≈ parameter_value.(expected.ℓ)
        @test parameter_value(got.noise_var) ≈ parameter_value(expected.noise_var)
    end
end


@testset "prep_fit leaves the shared test set untouched across conditions" begin
    config = ttest_config(DOEs=[:grid_uneven, :random], n_test_points=20)
    training_data = build_training_data(config; y_function=power_t(:simulated; n_reps=config.n_emp))
    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))

    divs = exact_gp_divs(11, 1)
    X_before = copy(test_data.X)
    y_before = outcome.(test_data.Y)

    preps = [prep_fit(dat, test_data, divs) for dat in values(training_data)]

    @test test_data.X == X_before
    @test outcome.(test_data.Y) == y_before

    # Each design estimates its own training scale.
    @test length(unique(p.train_s.scale for p in preps)) == length(preps)
end


@testset "fit_and_evaluate creates one evaluation per job and kernel" begin
    set_single_blas_thread!()

    config = ttest_config(
        n_per_dim=2:2,
        n_training_runs=1,
        n_emp=20,
        n_test_points=15,
        master_seed=9012,
        DOEs=[:grid_uneven, :random, :lhs],
    )

    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))
    y_function = power_t(:simulated; n_reps=config.n_emp)

    jobs = [SimulationJob(i, 2, 1, doe, :simulated) for (i, doe) in enumerate(config.DOEs)]
    training_data = Dict(job.DOE => build_training_data_per_job(job, config, y_function) for job in jobs)

    sampled = training_data[:random].X
    @test all(x -> TTEST_LOWER.n <= x.n <= TTEST_UPPER.n, sampled)
    @test all(x -> TTEST_LOWER.d <= x.d <= TTEST_UPPER.d, sampled)

    fit_config = FitGPConfig(
        n_hyperparameter_starts=1,
        hyperparameter_seed=Random.Xoshiro(20212),
        noise_model=:homoscedastic,
        kernel_functions=[Matern52Kernel, RBFKernel],
        return_surrogate=false,
    )

    for job in jobs
        fit_results = fit_and_evaluate(training_data[job.DOE], test_data, fit_config)

        @test fit_results isa Dict
        @test Set(keys(fit_results)) == Set(fit_config.kernel_functions)
        @test all(v -> v isa SimulationStrategies.SurrogateEvaluation, values(fit_results))

        for evaluation in values(fit_results)
            @test isfinite(error_metrics(evaluation).RMSE)
            @test error_metrics(evaluation).RMSE >= 0
            @test length(evaluation.diff) == length(test_data.X)
            @test all(isfinite, evaluation.diff)
        end
    end
end


@testset "fit_and_evaluate does not advance FitGPConfig's RNG" begin
    set_single_blas_thread!()

    config = ttest_config(n_per_dim=2:2, n_training_runs=1, n_emp=20, n_test_points=12,
        master_seed=121982, DOEs=[:random])

    job = SimulationJob(1, 2, 1, :random, :simulated)
    training_data = build_training_data_per_job(job, config, power_t(:simulated; n_reps=config.n_emp))
    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))

    # Reusing a FitGPConfig should reproduce the same hyperparameter starts.
    fit_config = FitGPConfig(
        n_hyperparameter_starts=1,
        hyperparameter_seed=Random.Xoshiro(14347),
        noise_model=:homoscedastic,
        kernel_functions=[Matern52Kernel],
    )

    first_run = fit_and_evaluate(training_data, test_data, fit_config)
    second_run = fit_and_evaluate(training_data, test_data, fit_config)

    @test Set(keys(first_run)) == Set(keys(second_run))
    for key in keys(first_run)
        @test first_run[key].diff == second_run[key].diff
    end
end


## ANCOVA pipeline smoke test

using Test
using DataFrames, KernelFunctions, LinearAlgebra, ParameterHandling, Random, SimulationStrategies

const PIPELINE_LOWER = PowerAncovaInput(2, 20, 0.01, 1, 0.001)
const PIPELINE_UPPER = PowerAncovaInput(6, 600, 0.9, 10, 0.1)
pipeline_config() = StudyConfig(
    lower_bounds=PIPELINE_LOWER,
    upper_bounds=PIPELINE_UPPER,
    n_per_dim=3:3,
    n_training_runs=1,
    n_emp=10,
    n_test_points=200,
    master_seed=1883331,
    DOEs=[:random],
    design_tag=:smoke,
)

pipeline_fit_config() = FitGPConfig(
    n_hyperparameter_starts=4,
    hyperparameter_seed=Random.Xoshiro(1917),
    noise_model=:homoscedastic,
    kernel_functions=[Matern52Kernel],
    return_surrogate=false,
)

function pipeline_fit_df(job, training_data, test_data)
    fit_results = fit_and_evaluate(training_data, test_data, pipeline_fit_config())
    tables = tabulate_evaluations([(; training_data, fit_results)])
    return fit_results, innerjoin(tables.fit_results_df, tables.jobs_df; on=[:config_id, :job_id])
end

@testset "ANCOVA analytic pipeline (end-to-end smoke)" begin
    LinearAlgebra.BLAS.set_num_threads(1)

    config = pipeline_config()

    test_data = build_test_data(config, config.n_test_points, power_ancova(:analytical))

    job = SimulationJob(1, first(config.n_per_dim), 1, :random, :analytical)
    training_data = build_training_data_per_job(job, config, power_ancova(:analytical))
    @test !isempty(training_data.X)

    fit_results, fit_df = pipeline_fit_df(job, training_data, test_data)
    @test !isempty(fit_results)

    @test fit_df isa DataFrame
    @test nrow(fit_df) > 0

    @test issubset([:DOE, :kernel, :n_per_dim, :run, :metric, :value], Symbol.(names(fit_df)))

    metrics = Set(Symbol.(fit_df.metric))
    @test issubset([:MSE, :RMSE, :MAE, :MeanDiff, :SDError], metrics)

    @test all(isfinite, fit_df.value)

    nonneg = fit_df[in.(Symbol.(fit_df.metric), Ref([:MSE, :RMSE, :NRMSE, :MAE, :MaxAbsError, :SDError])), :]
    @test all(nonneg.value .>= 0)
end

@testset "homoscedastic and known-noise GP fits coexist in one merged result" begin
    set_single_blas_thread!()

    config = ttest_config(n_per_dim=3:3, n_training_runs=1, n_emp=50, n_test_points=15,
        master_seed=57231, DOEs=[:random])

    job = SimulationJob(1, 3, 1, :random, :simulated)
    training_data = build_training_data_per_job(job, config, power_t(:simulated; n_reps=config.n_emp))
    test_data = build_test_data(config, config.n_test_points, power_t(:analytical))

    gp_config(noise_model) = FitGPConfig(
        n_hyperparameter_starts=1,
        hyperparameter_seed=Random.Xoshiro(57231),
        kernel_functions=[Matern12Kernel, Matern52Kernel],
        return_surrogate=false,
        noise_model=noise_model,
    )

    homo = fit_and_evaluate(training_data, test_data, gp_config(:homoscedastic))
    het = fit_and_evaluate(training_data, test_data, gp_config(:known_plus_nugget))
    merged = merge(homo, het)

    @test Set(keys(homo)) == Set([Matern12Kernel, Matern52Kernel])
    # Matern12Kernel aliases ExponentialKernel. Both fits use the same name for table joins.
    @test Set(keys(het)) == Set([:ExponentialKernel_het, :Matern52Kernel_het])
    @test length(merged) == 4

    labels = SimulationStrategies.surrogate_name.(collect(keys(merged)))
    @test length(unique(labels)) == 4
    @test Set(labels) == Set([:ExponentialKernel, :Matern52Kernel,
        :ExponentialKernel_het, :Matern52Kernel_het])

    # Unequal Monte Carlo variances should affect predictions.
    @test het[:Matern52Kernel_het].diff != homo[Matern52Kernel].diff
    @test all(v -> all(isfinite, v.diff), values(merged))
end

@testset "gp_result_key only tags the known-noise fits" begin
    homo = FitGPConfig(kernel_functions=[Matern52Kernel], noise_model=:homoscedastic)
    het = FitGPConfig(kernel_functions=[Matern52Kernel], noise_model=:known_plus_nugget)

    @test gp_result_key(homo, Matern52Kernel) === Matern52Kernel
    @test gp_result_key(het, Matern52Kernel) === :Matern52Kernel_het
    @test gp_result_key(het, Matern12Kernel) === :ExponentialKernel_het
    @test SimulationStrategies.surrogate_name(gp_result_key(homo, Matern12Kernel)) === :ExponentialKernel
end
