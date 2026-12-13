## Each test file guards this include with `@isdefined(ttest_config)` so it can also run alone.
using Test
using DataFrames, KernelFunctions, LinearAlgebra, ParameterHandling
using Random, SimulationStrategies, StaticArrays, Statistics
using SimulationStrategies: prep_fit
import Optim

parameter_value(x) = ParameterHandling.value(x)

## Reference for the exact GP objective and gradient. Compute the negative log marginal
## likelihood with AbstractGPs and add the same SNR penalty used in fitting.
function make_gp_loss(xs, y, ::Type{K}; jitter_term=SimulationStrategies.GP_JITTER, known_noise_var=nothing) where {K<:KernelFunctions.Kernel}
    noise_offset = known_noise_var === nothing ? 0.0 : mean(known_noise_var)
    return θ -> begin
        σn2 = parameter_value(θ.noise_var) + jitter_term
        # A vector of known variances is a diagonal covariance, added to the nugget.
        fx = build_gp_prior(θ, K)(xs, known_noise_var === nothing ? σn2 : σn2 .+ known_noise_var)
        return -SimulationStrategies.logpdf(fx, y) +
               SimulationStrategies.snr_penalty(θ; jitter_term=jitter_term, noise_offset=noise_offset)
    end
end

## Exact GP posterior at fixed hyperparameters θ.
function fit_single_gp_surrogate(xs, y, θ::KernelHyperparameters, ::Type{K}; jitter_term=SimulationStrategies.GP_JITTER) where {K<:KernelFunctions.Kernel}
    Σy = parameter_value(θ.noise_var) + jitter_term
    return GPSurrogate(SimulationStrategies.posterior(build_gp_prior(θ, K)(xs, Σy), y), Σy)
end

## Multi-start divisors from the exact GP's box.
exact_gp_divs(seed, n_starts) = sample_hyperparameter_divs(Random.Xoshiro(seed), n_starts;
    SimulationStrategies.hyperparameter_div_bounds(FitGPConfig())...)

const TTEST_LOWER = PowerTInput(0.01, 10, 0.001)
const TTEST_UPPER = PowerTInput(1.0, 200, 0.1)

function set_single_blas_thread!()
    LinearAlgebra.BLAS.set_num_threads(1)
    return LinearAlgebra.BLAS.get_num_threads()
end

function ttest_config(; n_per_dim=3:3, n_training_runs=1, n_emp=20, n_test_points=30,
    master_seed=1985, DOEs=[:grid_uneven, :random], design_tag=:ttest)
    return StudyConfig(
        lower_bounds=TTEST_LOWER,
        upper_bounds=TTEST_UPPER,
        n_per_dim=n_per_dim,
        n_training_runs=n_training_runs,
        n_emp=n_emp,
        n_test_points=n_test_points,
        master_seed=master_seed,
        DOEs=DOEs,
        design_tag=design_tag,
    )
end

# Three evenly spaced columns in ascending order would coincide after standardization.
# These fixed inputs keep the design full rank so we can test each ARD lengthscale separately.
function small_training_data()
    d = [0.15, 0.55, 0.90, 0.30, 0.75, 0.45]
    n = [40, 180, 25, 120, 65, 150]
    alpha = [0.010, 0.075, 0.030, 0.095, 0.055, 0.020]

    y = sin.(d) .+ 0.2 .* (n ./ 100) .- alpha

    inputs = PowerTInput.(d, n, alpha)
    outputs = SimulationStrategies.PowerTOutput.(y, nothing)
    job = SimulationJob(1, 2, 1, :grid_uneven, :na)

    return SimulationData(inputs, outputs, job)
end

function small_standardized_training_set()
    train_s = standardize(small_training_data())
    Xmat_s, y_s = train_s.X, train_s.y
    return X_to_svectors(Xmat_s), y_s, size(Xmat_s, 2)
end

evaluation_with_diff(diff) = SurrogateEvaluation(Float64.(diff), 1.0, nothing, true, nothing, nothing, NaN, nothing)

# The synthetic MCSEs span nearly two orders of magnitude. With a constant MCSE,
# the GP could absorb the known noise into the nugget.
function small_correlation_training_data()
    true_cor = [0.10, 0.55, 0.85, 0.30, 0.70, 0.45, 0.20, 0.60]
    n = [20, 150, 45, 110, 30, 180, 75, 95]
    rel = [0.08, 0.42, 0.15, 0.35, 0.25, 0.48, 0.12, 0.30]
    df = [3.0, 25.0, 8.0, 18.0, 5.0, 28.0, 11.0, 14.0]

    mse = 0.02 .+ 0.3 .* true_cor .^ 2 .- 0.05 .* (n ./ 200)
    mcse = [0.0002, 0.0180, 0.0009, 0.0031, 0.0055, 0.0004, 0.0012, 0.0023]

    inputs = CorrelationInput.(true_cor, n, rel, df)
    outputs = CorrelationOutput.(mse, mcse)
    job = SimulationJob(1, 2, 1, :grid_uneven, :simulated)

    return SimulationData(inputs, outputs, job), mcse
end
