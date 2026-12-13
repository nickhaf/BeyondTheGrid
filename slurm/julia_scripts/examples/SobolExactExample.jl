## Check the sparse GP against exact fits on the graded G* designs.
## Jobs are ordered by size, so dropping the largest preserves the remaining job IDs
## and draws from SobolExample.

using SimulationStrategies

checked_designs = (:graded_noise_free, :graded_noisy)
max_exact_size = 4

study = load_example(joinpath(@__DIR__, "SobolExample.jl"))

designs() = [StudyConfig(config; n_per_dim=first(config.n_per_dim):max_exact_size) => truth
             for (config, truth) in study.designs() if config.design_tag in checked_designs]

## Match the sparse GP's noise model and number of starts (preregistration, Methods).
fit_configs(training_data) = FitConfig[FitGPConfig(; kernel_functions=[Matern52Kernel],
    n_hyperparameter_starts=FitSparseGPConfig().n_hyperparameter_starts)]

Example(;
    designs,
    y_factory=study.y_factory,
    fit_configs,
    sobol=study.sobol,
    ## One GP per job, at the larger size with a CPU per optimizer start.
    sbatch=m -> m == max_exact_size ? "--partition=long --cpus-per-task=3 --mem=32G --time=1-12:00:00" :
                                      "--cpus-per-task=1 --mem=4G --time=00:30:00",
)
