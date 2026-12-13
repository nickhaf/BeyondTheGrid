## Sobol's G* function (@saltelli2010variance).

using SimulationStrategies, Random

min_training_size = 3   # G*(0) = G*(1), so a grid with only the two bounds sees a constant surface
max_training_size = 5
n_per_dim_range = min_training_size:max_training_size   # the graded preset, budget designs included
n_per_dim_range_other = min_training_size:4             # the other presets, to save computing time
n_emp = 50
noise_ratio = 0.5       # See sobol_g_star_noise_sd.
n_training_runs = 200
n_test_points = 10_000

δ = sobol_g_star_shift(Random.Xoshiro(8302))
α = SOBOL_G_ALPHA

## Standard designs
presets = (:one_dominant, :graded, :four_equal, :all_equal)

master_seeds = Dict(
    :one_dominant_noise_free => 31007,
    :one_dominant_noisy => 31008,
    :graded_noise_free => 42011,
    :graded_noisy => 42012,
    :four_equal_noise_free => 53017,
    :four_equal_noisy => 53018,
    :all_equal_noise_free => 75029,
    :all_equal_noisy => 75030,
)

function standard_design(preset, version, y_kind)
    design_tag = Symbol(preset, :_, version)
    a = SOBOL_G_A_PRESETS[preset]
    return StudyConfig(
        n_per_dim=(preset === :graded ? n_per_dim_range : n_per_dim_range_other),
        n_training_runs=n_training_runs,
        n_emp=(y_kind === :simulated ? n_emp : nothing),
        n_test_points=n_test_points,
        lower_bounds=SOBOL_G_LOWER,
        upper_bounds=SOBOL_G_UPPER,
        master_seed=master_seeds[design_tag],
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        design_tag=design_tag,
        y_kind=y_kind,
        y_kwargs=y_kind === :simulated ? (a=a, δ=δ, α=α, noise_ratio=noise_ratio) : (a=a, δ=δ, α=α),
    )
end

standard_designs = [standard_design(preset, version, y_kind) for preset in presets
                    for (version, y_kind) in pairs((noise_free=:analytical, noisy=:simulated))]

## Fixed budgets
budget_n_emp_target = 1000
budget_base_n = 3
budget_preset = :graded
total_budgets = [max_training_size^7, budget_n_emp_target * budget_base_n^7]

budget_designs = [
    StudyConfig(
        n_per_dim=n_per_dim_range,
        n_training_runs=n_training_runs,
        n_test_points=n_test_points,
        lower_bounds=SOBOL_G_LOWER,
        upper_bounds=SOBOL_G_UPPER,
        master_seed=86037,
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        design_tag=Symbol("budget_", B),
        y_kind=:simulated,
        budget=B,
        y_kwargs=(; a=SOBOL_G_A_PRESETS[budget_preset], δ=δ, α=α, noise_ratio=noise_ratio,
                  (B == total_budgets[1] ? (known_noise=false,) : (;))...),
    )
    for B in total_budgets
]

truth(config) = sobol_g_star(:analytical; a=config.y_kwargs.a, δ=config.y_kwargs.δ, α=config.y_kwargs.α)

designs() = [config => truth(config) for config in [standard_designs; budget_designs]]

## The largest grid makes exact GPs impractical, so all sizes use sparse fits.
## To limit runtime we fit only the primary GP at the largest size.
function fit_configs(training_data)
    n_inducing = min(length(training_data.X) - 1, FitSparseGPConfig().n_inducing)
    training_data.job.dim_size == max_training_size && return default_fit_configs(training_data;
        gps=[FitSparseGPConfig(; n_inducing, kernel_functions=[Matern52Kernel])])
    gps = FitConfig[FitSparseGPConfig(; n_inducing)]
    SimulationStrategies.known_noise_var(training_data.Y) === nothing ||
        push!(gps, FitSparseGPConfig(; n_inducing, noise_model=:homoscedastic, kernel_functions=[Matern52Kernel]))
    return default_fit_configs(training_data; gps)
end

## Estimating the known G* indices on the same points keeps the comparison paired.
Example(;
    designs,
    y_factory=sobol_g_star,
    fit_configs,
    sobol=config -> SobolConfig(config),
    ## At the largest size, a CPU per optimizer start of the only GP.
    sbatch=m -> m == max_training_size ? "--partition=long --cpus-per-task=3 --mem=30G --time=3-00:00:00" :
                                         "--mem=12G --time=23:30:00",
    ## A shorter prefix would also match the homoscedastic fit.
    precision=PrecisionSettings(budget_m0=budget_base_n, surrogate="Matern52Kernel_sparse_het"),
)
