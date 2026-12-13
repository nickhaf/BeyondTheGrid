## Run one section at a time. Use `?StudyConfig` in Julia for help with the design.
using SimulationStrategies
using SimulationStrategies: JLD2

## 1. Compare designs at equal training size and simulation budget
config = StudyConfig(
    lower_bounds=PowerTInput(0.01, 10, 0.001),   # (d, n, alpha)
    upper_bounds=PowerTInput(1.0, 200, 0.1),
    n_per_dim=3:3,          # 3 levels per factor: 3^3 = 27 training points per job
    n_training_runs=2,
    n_emp=20,
    n_test_points=100,
    master_seed=2026,
    DOEs=[:grid_even, :random, :lhs],
    design_tag=:walkthrough,
    y_kind=:simulated,
)
config.id
println(config_fingerprint(config))

jobs = build_job_list(config)

## 2. Reconstruct one training job
job = only(filter(j -> j.DOE == :random && j.run == 1, jobs))

rng_X, rng_y = job_rngs(job, config.master_seed)

X = build_doe(job.DOE, rng_X, config.lower_bounds, config.upper_bounds, job.dim_size)
DataFrame(inputs_to_matrix(X), [:d, :n, :alpha])

grid_job = only(filter(j -> j.DOE == :grid_even && j.run == 1, jobs))
lhs_job = only(filter(j -> j.DOE == :lhs && j.run == 1, jobs))
X_grid = build_doe(:grid_even, job_rngs(grid_job, config.master_seed)[1], config.lower_bounds, config.upper_bounds, 3)
X_lhs = build_doe(:lhs, job_rngs(lhs_job, config.master_seed)[1], config.lower_bounds, config.upper_bounds, 3)
DataFrame(inputs_to_matrix(X_grid), [:d, :n, :alpha])
DataFrame(inputs_to_matrix(X_lhs), [:d, :n, :alpha])

## Copy the stream to inspect the first power estimate without advancing `rng_y`.
y_function = power_t(:simulated; n_reps=job.n_emp)
x = X[1]
SimulationStrategies.calc_power_t_simulated(x.d, x.n, x.n, x.alpha, job.n_emp; rng=copy(rng_y))
calc_power_t(x.d, x.n, x.n, x.alpha)   # the analytical power it estimates

## Broadcasting passes the same `rng_y` to every point, drawing from it in sequence.
Y = y_function.(X; rng=rng_y)
Y[1]                                    # the estimate and its replications

training = DataFrame(inputs_to_matrix(X), [:d, :n, :alpha])
training.power_hat = outcome.(Y)
training.power_true = [calc_power_t(x.d, x.n, x.n, x.alpha) for x in X]
training

training_data = build_training_data_per_job(job, config, y_function)
outcome.(training_data.Y) == outcome.(Y)

## 3. Score a GP against analytical power, which has no Monte Carlo error
truth = power_t(:analytical)
test_data = build_test_data(config, config.n_test_points, truth; run=job.run)
DataFrame(inputs_to_matrix(test_data.X), [:d, :n, :alpha])

fit_config = FitGPConfig(n_hyperparameter_starts=2, kernel_functions=[Matern52Kernel])
fits = fit_and_evaluate(training_data, test_data, fit_config)
evaluation = fits[:Matern52Kernel_het]   # See gp_result_key for the suffix.
evaluation.diff
error_metrics(evaluation)
pointwise_errors(evaluation, test_data)

## 4. Run all jobs locally
## Ignore the printed Slurm command. Julia removes the temporary directory on exit.
root = mktempdir()
write_design(root, config)
write_job_list(root, [config]; runs=1:config.n_training_runs)

example = Example(; designs=() -> [config => truth], y_factory=power_t, fit_configs=_ -> [fit_config])
job_files = [run_job(root, i, example) for i in eachindex(jobs)]
JLD2.load(first(job_files))

summary_dir = summarize_results(root)
[relpath(joinpath(dir, f), root) for (dir, _, files) in walkdir(root) for f in files]   # every file written

## 5. Read the results
results = load_results(summary_dir)
results.designs
results.jobs
results.fits
results.local_comparison
by_design = results_by_design(results)
fit_results = by_design.fit_results["walkthrough"]
## Compare the overall RMSE ratios with the pointwise win rates.
summarize_runs(fit_results)
summarize_ratio_runs(filter(:metric => ==(:RMSE), fit_results))
SimulationStrategies.summarize_local_runs(by_design.local_results["walkthrough"])
