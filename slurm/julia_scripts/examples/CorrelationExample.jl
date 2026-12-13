using SimulationStrategies

## Sizes every design shares: 
min_training_size = 2
max_training_size = 8
n_per_dim_range = min_training_size:max_training_size
n_emp = (noisy=50, noise_free=10_000)   # Even the noise_free condition is simulated.
n_training_runs = 200
n_test_points = 10_000
## The reference MSE has no closed form, so step 0 simulates each test point.
truth_reps = 100_000

design_bounds = (
    extended=(lower=CorrelationInput(0.0, 10, 0.05, 2.1),
        upper=CorrelationInput(0.9, 200, 0.5, 30.0)),
    restricted=(lower=CorrelationInput(0.1, 30, 0.15, 2.1),
        upper=CorrelationInput(0.5, 150, 0.4, 15.0)),
)

## Standard designs
master_seeds = Dict(
    :extended_noise_free => 4711,
    :extended_noisy => 4712,
    :restricted_noise_free => 5811,
    :restricted_noisy => 5812,
)

y_variants = [
    (correlation_type=:pearson,),
    (correlation_type=:spearman, baseline=:pearson),
    (correlation_type=:kendall, baseline=:pearson),
    (correlation_type=:kendall, baseline=:spearman)
]   
## Preserve Pearson's original tags to match the saved test sets and results.
y_tag(y_kwargs) = haskey(y_kwargs, :baseline) ?
    Symbol(y_kwargs.correlation_type, :_vs_, y_kwargs.baseline, :_) : Symbol("")



function standard_design(design, version, y_kwargs)
    seed_tag = Symbol(design, :_, version)
    return StudyConfig(
        n_per_dim=n_per_dim_range,
        n_training_runs=n_training_runs,
        n_emp=n_emp[version],
        n_test_points=n_test_points,
        lower_bounds=design_bounds[design].lower,
        upper_bounds=design_bounds[design].upper,
        master_seed=master_seeds[seed_tag],
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        design_tag=Symbol(y_tag(y_kwargs), seed_tag),
        y_kind=:simulated,
        y_kwargs=y_kwargs,
    )
end

standard_designs = [standard_design(design, version, y_kwargs)
                    for design in keys(design_bounds) for version in keys(n_emp) for y_kwargs in y_variants]

## Fixed budgets
budget_n_emp_target = 1000
budget_base_n = 3
total_budgets = [max_training_size^4, budget_n_emp_target * budget_base_n^4]

budget_designs = [
    StudyConfig(
        n_per_dim=n_per_dim_range,
        n_training_runs=n_training_runs,
        n_test_points=n_test_points,
        lower_bounds=design_bounds.restricted.lower,
        upper_bounds=design_bounds.restricted.upper,
        master_seed=991,
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        design_tag=Symbol(y_tag(y_kwargs), :budget_, B),
        y_kind=:simulated,
        budget=B,
        y_kwargs=(B == total_budgets[1] ? (; y_kwargs..., known_noise=false) : y_kwargs),
    )
    for B in total_budgets for y_kwargs in y_variants
]

## Variants with the same seed share test points and simulation draws.
function truth_test_sets(named_configs)
    truth = correlation_mse_variants(NamedTuple(name => config.y_kwargs for (name, config) in named_configs);
        n_reps=truth_reps)
    return [name => PrebuiltTestSet(config; truth, settings=(n_reps=truth_reps, config.y_kwargs...))
            for (name, config) in named_configs]
end

## Both budgets use the same test set for each outcome.
budget_test_set(y_kwargs) = Symbol(y_tag(y_kwargs), :budget)
standard_test_sets = [truth_test_sets([c.design_tag => c for c in standard_designs if c.master_seed == seed])
                      for seed in unique(c.master_seed for c in standard_designs)]
budget_test_sets = truth_test_sets([budget_test_set(y_kwargs) => first(c for c in budget_designs if c.y_kwargs == y_kwargs)
                                    for y_kwargs in y_variants])
test_sets = NamedTuple(vcat(standard_test_sets..., budget_test_sets))

designs() = [
    [config => config.design_tag for config in standard_designs];
    [design => budget_test_set(design.y_kwargs) for design in budget_designs]
]

Example(;
    designs,
    y_factory=correlation_mse,
    sobol=config -> SobolConfig(config),
    sbatch=m -> m <= 6 ? "--mem=6G --time=01:00:00" : "--mem=12G --time=12:00:00",
    test_sets,
    precision=PrecisionSettings(budget_m0=budget_base_n),
)
