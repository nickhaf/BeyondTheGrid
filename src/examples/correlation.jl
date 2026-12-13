"""
    CorrelationInput(true_cor, n, rel_per_item, df)

Estimate the latent correlation `true_cor` from `n` bivariate t observations
with `df` degrees of freedom. [`spearman_brown_reliability`](@ref) converts
item reliability `rel_per_item` to test reliability under a fixed item budget.
"""
struct CorrelationInput <: SimulationInput
    true_cor::Float64
    n::Int
    rel_per_item::Float64
    df::Float64
end

"""
    CorrelationOutput(mse, mcse_mse)

Mean squared error relative to `true_cor` and its optional Monte Carlo standard error.
"""
struct CorrelationOutput <: SimulationOutput
    mse::Float64
    mcse_mse::Union{Float64,Nothing}
end

outcome(x::CorrelationOutput) = x.mse

outcome_noise_var(x::CorrelationOutput) = x.mcse_mse === nothing ? nothing : x.mcse_mse^2

"""
    CorrelationContrastOutput(delta, mcse_delta, mse_method, mse_baseline)

Negative `delta = mse_method - mse_baseline` favours the method. Pairing squared
errors within each draw accounts for their covariance in `mcse_delta`.
"""
struct CorrelationContrastOutput <: SimulationOutput
    delta::Float64
    mcse_delta::Union{Float64,Nothing}
    mse_method::Float64
    mse_baseline::Float64
end

outcome(x::CorrelationContrastOutput) = x.delta
outcome_noise_var(x::CorrelationContrastOutput) = x.mcse_delta === nothing ? nothing : x.mcse_delta^2

generate_latent(rng::AbstractRNG, n::Int, r::Float64) = (x=randn(rng, n); (x, r .* x .+ sqrt(1 - r^2) .* randn(rng, n)))

"""
    transform_gaussian_to_t(x_obs, y_obs, df, rng)

Transform the Gaussian observations to a bivariate `t(df)`. For each case,
multiply both variables by the same `c = sqrt(df / W)`, with `W ~ Chisq(df)`.
This preserves the population correlation for `df > 2`. The latent variables
from [`generate_latent`](@ref) remain Gaussian.
"""
function transform_gaussian_to_t(x_obs::Vector{Float64}, y_obs::Vector{Float64}, df::Float64, rng::AbstractRNG)
    w = rand(rng, Chisq(df), length(x_obs))
    c = sqrt.(df ./ w)
    return (c .* x_obs, c .* y_obs)
end

## Rank correlations on the Pearson scale

## This initial node count kept the error of `spearman_from_pearson` below
## about 1e-9 for df between 2.1 and 50 (see `spearman_mixture_rule`).
const SPEARMAN_MIXTURE_NODES = 64

"""
    spearman_mixture_density(v, df)

Normalised density of `Ṽ` on `(0, 1)` in [`spearman_from_pearson`](@ref).
See Heinen & Valdesogo (2020, eqs. 1 and 3) and the preregistration
("Correlation Test Case").
"""
function spearman_mixture_density(v::Float64, df::Float64)
    z = 1 - v^2
    # At large ν = df, the ₂F₁ series loses precision. Its Euler integral
    # ∫₀¹ [u(1-u)/(1-zu)]^(ν-1) / (1-zu) du has a Γ(2ν)/Γ(ν)² prefactor that
    # cancels in the density. The bracket peaks at u = 1/(1+v). Factoring out
    # (1+v)^(-2(ν-1)) prevents underflow.
    log_peak = -2 * (df - 1) * log1p(v)
    euler, _ = quadgk(0.0, 1.0; rtol=1e-10) do u
        one_minus_zu = 1 - z * u
        exp((df - 1) * (log(u) + log1p(-u) - log(one_minus_zu)) - log_peak) / one_minus_zu
    end
    log_const = log(2) + loggamma(1.5df) - 3 * loggamma(0.5df)
    return exp(log_const + (df - 1) * log(v) + (0.5df - 1) * log1p(-v^2) + log_peak + log(euler))
end

"""
    spearman_mixture_rule(df)

Nodes `v` and weights `w` for `E[h(Ṽ)] ≈ sum(w .* h.(v))`. The mixture narrows
as `1/sqrt(df)`, so we double the node count until the rule reproduces `g_df(1) = 1`.
"""
function spearman_mixture_rule(df::Float64)
    n_nodes = SPEARMAN_MIXTURE_NODES
    v, w = gauss_legendre_mixture_rule(df, n_nodes)
    while !isapprox(6 / pi * sum(w .* asin.(v)), 1.0; atol=1e-9)
        n_nodes *= 2
        n_nodes > 8192 && throw(ArgumentError(
            "the Spearman mixture at df = $df is too concentrated to discretise; use df = Inf for the Gaussian limit, which it matches to ~$(round(0.05 / df, sigdigits=1))."))
        v, w = gauss_legendre_mixture_rule(df, n_nodes)
    end
    return v, w
end

## Gauss-Legendre in `t = acos(v)`, which turns the `(1-v²)^(ν/2-1)` endpoint singularity of
## the density into `sin(t)^(ν-1)`. The renormalisation only corrects quadrature error.
function gauss_legendre_mixture_rule(df::Float64, n_nodes::Int)
    t, w_t = QuadGK.gauss(n_nodes, 0.0, pi / 2)
    v = cos.(t)
    w = w_t .* sin.(t) .* spearman_mixture_density.(v, df)
    return v, w ./ sum(w)
end

## Each node requires a quadrature, but the rule depends only on df.
const SPEARMAN_MIXTURE_RULES = Dict{Float64,Tuple{Vector{Float64},Vector{Float64}}}()
const SPEARMAN_MIXTURE_RULES_LOCK = ReentrantLock()

cached_spearman_mixture_rule(df::Float64) =
    lock(SPEARMAN_MIXTURE_RULES_LOCK) do
        get!(() -> spearman_mixture_rule(df), SPEARMAN_MIXTURE_RULES, df)
    end

"""
    spearman_from_pearson(rho, df)

Population Spearman correlation `g_df(rho) = (6/π) E[arcsin(rho Ṽ)]` for bivariate
`t(df)` data with Pearson correlation `rho`. This map is odd and increasing.
For `df = Inf` it reduces to the Gaussian formula `(6/π) arcsin(rho/2)`.
"""
function spearman_from_pearson(rho::Float64, df::Float64)
    isinf(df) && return 6 / pi * asin(rho / 2)
    return spearman_from_pearson(rho, cached_spearman_mixture_rule(df))
end

spearman_from_pearson(rho::Float64, (v, w)::NTuple{2,Vector{Float64}}) =
    6 / pi * sum(w[i] * asin(rho * v[i]) for i in eachindex(v))

"""
    transform_to_pearson_scale(type, rho_obs, df)

Score all estimators on the Pearson scale. For `:kendall`, invert
`τ = (2/π) arcsin(ρ)` (Lindskog et al. 2003). For `:spearman`, invert
[`spearman_from_pearson`](@ref) at the generating `df`. Pearson estimates,
`±1` and `NaN` pass through unchanged.
"""
function transform_to_pearson_scale(type::Symbol, rho_obs::Float64, df::Real)
    type === :pearson && return rho_obs
    type === :kendall && return sin(pi / 2 * rho_obs)
    type === :spearman && return pearson_from_spearman(rho_obs, Float64(df))
    throw(ArgumentError("type must be one of :pearson, :spearman, :kendall, got :$type."))
end

function pearson_from_spearman(rho_obs::Float64, df::Float64; rule=nothing)
    isnan(rho_obs) && return NaN
    df > 2 || throw(ArgumentError("the Pearson correlation of a bivariate t exists only for df > 2, got $df."))
    abs(rho_obs) >= 1 && return copysign(1.0, rho_obs)
    isinf(df) && return 2 * sin(pi * rho_obs / 6)

    # Quadrature can put g(1) just below 1. Use the computed endpoints ±g(1)
    # to keep the root bracket valid. A separate binding avoids boxing `rule`
    # in the closure below.
    mixture = rule === nothing ? cached_spearman_mixture_rule(df) : rule
    g_max = spearman_from_pearson(1.0, mixture)
    rho_obs >= g_max && return 1.0
    rho_obs <= -g_max && return -1.0

    return find_zero(rho -> spearman_from_pearson(rho, mixture) - rho_obs, (-1.0, 1.0), A42())
end

"""
    spearman_brown_reliability(n, total, r)

With a fixed budget, each of `n` cases gets `q = total / n` items of reliability
`r`, so test reliability falls as `n` grows. Only the implied reliability enters
the simulation. Leaving `q` unrounded avoids jumps in the response surface
(preregistration, "Correlation Test Case").
"""
function spearman_brown_reliability(n, total, r)
    q = total / n
    reliability = (q * r) / (1 + (q - 1) * r)
    return reliability
end

"""
    simulate_correlation(x, rng, correlation_type, n_reps)

Return the vector of estimates from `n_reps` samples at `x`. See
[`correlation_mse`](@ref) for the accepted values of `correlation_type`.
"""
function simulate_correlation(x::CorrelationInput, rng::AbstractRNG, correlation_type::Union{Symbol,Function}, n_reps::Int)
    reliability = spearman_brown_reliability(x.n, CORRELATION_TOTAL_ITEMS, x.rel_per_item)
    estimate = resolve_correlation_type(correlation_type, x.df)

    draw() = begin
        latent_x, latent_y = generate_latent(rng, x.n, x.true_cor)

        # Measurement error, also on the Gaussian scale
        x_obs = sqrt(reliability) .* latent_x .+ sqrt(1 - reliability) .* randn(rng, x.n)
        y_obs = sqrt(reliability) .* latent_y .+ sqrt(1 - reliability) .* randn(rng, x.n)

        estimate(transform_gaussian_to_t(x_obs, y_obs, x.df, rng)...)
    end

    return [draw() for _ in 1:n_reps]
end


function mse_with_mcse(simulated_cor::Vector{Float64}, true_cor::Float64)
    n_sim = length(simulated_cor)
    se = (simulated_cor .- true_cor) .^ 2
    mse = sum(se) / n_sim
    sample_variance_square_error = sum((se .- mse) .^ 2) / (n_sim - 1)

    return CorrelationOutput(mse, sqrt(sample_variance_square_error / n_sim))
end

function contrast_with_mcse(method::Vector{Float64}, baseline::Vector{Float64}, true_cor::Float64)
    se_method = (method .- true_cor) .^ 2
    se_baseline = (baseline .- true_cor) .^ 2
    diffs = se_method .- se_baseline
    return CorrelationContrastOutput(mean(diffs), std(diffs) / sqrt(length(diffs)),
        mean(se_method), mean(se_baseline))
end

## Correlation estimators and MSE contrasts
"""
Total item responses per latent variable.
"""
const CORRELATION_TOTAL_ITEMS = 1000

"""
Estimators supported by [`transform_to_pearson_scale`](@ref).
"""
const CORRELATION_FUNCTIONS = (pearson=cor, spearman=StatsBase.corspearman, kendall=StatsBase.corkendall)

resolve_correlation_type(f::Function, ::Float64) = f
function resolve_correlation_type(name::Symbol, df::Float64)
    corr_fn = CORRELATION_FUNCTIONS[check_correlation_type(name)]
    name === :spearman && isfinite(df) ||
        return (x_obs, y_obs) -> transform_to_pearson_scale(name, corr_fn(x_obs, y_obs), df)
    # One lookup per design point avoids locking the shared cache during inversion.
    rule = cached_spearman_mixture_rule(df)
    return (x_obs, y_obs) -> pearson_from_spearman(corr_fn(x_obs, y_obs), df; rule)
end

check_correlation_type(f::Function) = f
check_correlation_type(name::Symbol) =
    haskey(CORRELATION_FUNCTIONS, name) ? name :
    throw(ArgumentError("correlation_type must be one of $(keys(CORRELATION_FUNCTIONS)), or a function of two vectors, got :$name."))

"""
    correlation_mse(variant; n_reps, correlation_type=:pearson, baseline=nothing, known_noise=true)

Return a function that estimates MSE and its MCSE over `n_reps` samples
(`variant = :simulated` only). Named estimators in `CORRELATION_FUNCTIONS` use
[`transform_to_pearson_scale`](@ref). A custom function of two vectors is used as given.

The result is a [`CorrelationOutput`](@ref). Supplying a `baseline` gives a paired
MSE difference ([`CorrelationContrastOutput`](@ref)). Set `known_noise=false` to
omit the MCSE, which is undefined for a single replication.
"""
function correlation_mse(variant::Symbol;
    n_reps::Union{Int,Nothing}=nothing,
    correlation_type::Union{Symbol,Function}=:pearson,
    baseline::Union{Symbol,Function,Nothing}=nothing,
    known_noise::Bool=true,
)
    variant === :simulated || throw(ArgumentError("variant must be :simulated, got :$variant."))
    n_reps === nothing && throw(ArgumentError(
        "correlation_mse(:simulated) needs n_reps, e.g. correlation_mse(:simulated; n_reps=1000)."))
    n_reps >= (known_noise ? 2 : 1) || throw(ArgumentError(
        "n_reps must be at least 2 to estimate the Monte Carlo variance, got $n_reps."))
    baseline === nothing || check_correlation_type(baseline)
    y_function = correlation_mse_variants((y=(correlation_type=check_correlation_type(correlation_type), baseline),); n_reps)
    known_noise && return (x::CorrelationInput; rng::AbstractRNG) -> y_function(x; rng).y
    return (x::CorrelationInput; rng::AbstractRNG) -> drop_mcse(y_function(x; rng).y)
end

drop_mcse(x::CorrelationOutput) = CorrelationOutput(x.mse, nothing)
drop_mcse(x::CorrelationContrastOutput) = CorrelationContrastOutput(x.delta, nothing, x.mse_method, x.mse_baseline)

"""
    correlation_mse_variants(variants; n_reps)

Evaluate several variants of [`correlation_mse`](@ref) on shared draws. Each estimator
runs once per draw. Pass a NamedTuple such as `(pearson=(correlation_type=:pearson,),
kendall_vs_pearson=(correlation_type=:kendall, baseline=:pearson))` for `variants`.
The returned function produces a NamedTuple with the same keys.
"""
function correlation_mse_variants(variants::NamedTuple; n_reps::Int)
    estimators = unique(type for v in variants for type in (v.correlation_type, get(v, :baseline, nothing))
                        if type !== nothing)
    return (x::CorrelationInput; rng::AbstractRNG) -> begin
        score_draw = Tuple(resolve_correlation_type(type, x.df) for type in estimators)
        estimates = simulate_correlation(x, rng, (x_obs, y_obs) -> map(f -> f(x_obs, y_obs), score_draw), n_reps)
        estimates_of(type) = getindex.(estimates, findfirst(==(type), estimators))
        map(variants) do v
            baseline = get(v, :baseline, nothing)
            baseline === nothing ? mse_with_mcse(estimates_of(v.correlation_type), x.true_cor) :
                contrast_with_mcse(estimates_of(v.correlation_type), estimates_of(baseline), x.true_cor)
        end
    end
end
