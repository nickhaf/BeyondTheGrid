using SimulationStrategies

n_per_dim_range = 3:8
n_training_runs = 200
n_emp = 50
n_test_points = 10_000

restricted = (lower_bounds=PowerTInput(0.01, 10, 0.001), upper_bounds=PowerTInput(1.0, 200, 0.1))

## Template: Each design overrides the template's seed and tag: 
standard = StudyConfig(;
    restricted...,
    n_per_dim=n_per_dim_range,
    n_training_runs=n_training_runs,
    n_test_points=n_test_points,
    master_seed=1985,
    DOEs=[:grid_even, :grid_uneven, :random, :lhs],
    design_tag=:restricted,
)

restricted_noise_free = StudyConfig(standard; design_tag=:restricted_noise_free, master_seed=2819)

restricted_noisy = StudyConfig(standard;
    design_tag=:restricted_noisy,
    master_seed=2911,
    y_kind=:simulated,
    n_emp=n_emp,
)

hole = StudyConfig(standard; design_tag=:hole, master_seed=1997, y_kind=:hole)
jump = StudyConfig(standard; design_tag=:jump, master_seed=2060, y_kind=:jump)

extended_noisy = StudyConfig(standard;
    lower_bounds=PowerTInput(0.0001, 4, 0.0001),
    upper_bounds=PowerTInput(2.0, 400, 0.2),
    design_tag=:extended_noisy,
    master_seed=321278,
    y_kind=:simulated,
    n_emp=n_emp,
)

## The fourth factor raises the cost to m^4 points, so we use a smaller grid.
four = StudyConfig(
    lower_bounds=PowerTInput4(0.01, 10, 0.001, 0.5),
    upper_bounds=PowerTInput4(1.0, 200, 0.1, 1.5),
    n_per_dim=3:5,
    n_training_runs=n_training_runs,
    n_test_points=n_test_points,
    master_seed=1_000_000,
    DOEs=[:grid_even, :random, :lhs],
    design_tag=:four,
    y_kind=:simulated,
    n_emp=n_emp,
)

## Fixed budgets
## Both budgets share the test set. At the reference size the larger budget
## matches the adaptive design's maximum replication count (power = 0.5).
budget_base_n = 3

budget_designs = [
    StudyConfig(standard;
        design_tag=Symbol("budget_", B),
        master_seed=92999,
        DOEs=[:grid_even, :grid_uneven, :random, :lhs],
        y_kind=:simulated,
        budget=B,
        y_kwargs=y_kwargs,
    )
    for (B, y_kwargs) in [512 => (known_noise=false,), 67_527 => (;)]
]

## Adaptive allocation
adaptive = StudyConfig(standard;
    design_tag=:adaptive_budget,
    master_seed=81111,
    DOEs=[:grid_even, :random, :lhs],
    y_kind=:adaptive,
    y_kwargs=(target_mcse=0.01, min_reps=2),
)

## Reference surfaces
designs() = [
    restricted_noise_free => power_t(:analytical),
    restricted_noisy => power_t(:analytical),
    hole => power_t(:hole),
    jump => power_t(:jump),
    extended_noisy => power_t(:analytical),
    four => power_t(:analytical),
    (design => power_t(:analytical) for design in budget_designs)...,
    adaptive => power_t(:analytical),
]

Example(;
    designs,
    y_factory=power_t,
    sobol=config -> SobolConfig(config),
    sbatch="--mem=5G --time=00:05:00",
    precision=PrecisionSettings(budget_m0=budget_base_n),
)
