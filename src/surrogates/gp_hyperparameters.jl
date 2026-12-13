## Hyperparameters

const PositiveFloat64 = ParameterHandling.Positive{Float64,typeof(exp),Float64}

"""
    KernelHyperparameters(σ2, ℓ, noise_var)
    KernelHyperparameters(xs, y; ℓ_div=10.0, noise_div=10.0)

The signal variance `σ2`, per-input lengthscales `ℓ` (ARD) and noise variance must
all be positive. The data-based constructor sets σ2 = var(y), ℓ = sd(x) / ℓ_div
per input and the noise standard deviation to `sqrt(σ2) / noise_div`.
"""
struct KernelHyperparameters
    σ2::PositiveFloat64
    ℓ::Vector{PositiveFloat64}
    noise_var::PositiveFloat64
end

@inline function positive_parameter(x::Float64)::PositiveFloat64
    isfinite(x) && x > 0 || throw(ArgumentError("Kernel hyperparameters must be finite and positive; got $x."))
    return ParameterHandling.positive(x, exp, 0.0)
end

function KernelHyperparameters(σ2::Float64, ℓ::Float64, noise_var::Float64)
    return KernelHyperparameters(
        positive_parameter(σ2),
        [positive_parameter(ℓ)],
        positive_parameter(noise_var),
    )
end

function KernelHyperparameters(σ2::Float64, ℓ::AbstractVector{<:Real}, noise_var::Float64)
    return KernelHyperparameters(
        positive_parameter(σ2),
        positive_parameter.(Float64.(ℓ)),
        positive_parameter(noise_var),
    )
end

function KernelHyperparameters(xs::Matrix{Float64}, y::AbstractVector{<:Real}; ℓ_div::Float64=10.0, noise_div::Float64=10.0)
    σ2f = Float64(var(y))
    σ2f > 0 || throw(ArgumentError("var(y) is zero; cannot initialize GP hyperparameters from a constant outcome."))

    v = Float64.(vec(var(xs; dims=1)))
    ℓ = sqrt.(v) ./ ℓ_div

    noise_sd = sqrt(σ2f) / noise_div
    noise_var = noise_sd^2

    return KernelHyperparameters(σ2f, ℓ, noise_var)
end

KernelHyperparameters(nt::NamedTuple) = KernelHyperparameters(nt.σ2, nt.ℓ, nt.noise_var)

## Priors
"""
    build_gp_prior(θ, K) -> GP

Zero-mean GP with kernel `σ2 * K()` and lengthscales `ℓ`. Pass `θ` as
`KernelHyperparameters` or a named tuple with the same fields.
"""
function build_gp_prior(θ::Union{NamedTuple,KernelHyperparameters}, ::Type{K}) where {K<:KernelFunctions.Kernel}
    k = ParameterHandling.value(θ.σ2) * with_lengthscale(K(), ParameterHandling.value.(θ.ℓ))
    return GP(k)
end

function format_hyperparameters(θ::KernelHyperparameters)
    return string(
        "σ2=", ParameterHandling.value(θ.σ2),
        ", ℓ=", ParameterHandling.value.(θ.ℓ),
        ", noise_var=", ParameterHandling.value(θ.noise_var),
    )
end

function log_nonconvergence(
    label,
    ::Type{K},
    start::Int,
    θ_init::KernelHyperparameters,
    θ_final::KernelHyperparameters,
    opt_result;
    gradient::Symbol,
) where {K<:KernelFunctions.Kernel}
    @warn "Surrogate fit did not converge" label = (label === nothing ? "(unlabeled)" : label) kernel = K gradient = gradient best_start = start init_θ = format_hyperparameters(θ_init) final_θ = format_hyperparameters(θ_final) opt_result = opt_result

    return nothing
end


"""
    build_hyperparameter_sets(xs, y, divs) -> Vector{KernelHyperparameters}

Build one optimizer start per `[ℓ_div, noise_div]` pair in `divs`, in order.
Use standardized training data so initial lengthscales match the scale of the fit.
"""
build_hyperparameter_sets(xs::Matrix{Float64}, y::Vector{Float64}, divs::Vector{Vector{Float64}}) =
    [KernelHyperparameters(xs, y; ℓ_div=ℓ_div, noise_div=noise_div) for (ℓ_div, noise_div) in divs]


"""
    sample_hyperparameter_divs(rng, n_hyperparameter_starts; ℓ_div_bounds, noise_div_bounds)
        -> Vector{Vector{Float64}}

Draw `[ℓ_div, noise_div]` pairs from a Latin hypercube on the log scale within
the family's `hyperparameter_div_bounds`. Multiple starts reduce sensitivity to
[local minima](https://infallible-thompson-49de36.netlify.app/#section-5.1).
"""
function sample_hyperparameter_divs(rng::Random.AbstractRNG, n_hyperparameter_starts::Integer;
    ℓ_div_bounds::Tuple{Float64,Float64}, noise_div_bounds::Tuple{Float64,Float64})
    # With one replication per point, low-noise starts can yield near-zero
    # lengthscales and a white-noise fit. The hypercube covers every noise stratum.
    lb = log.([ℓ_div_bounds[1], noise_div_bounds[1]])
    ub = log.([ℓ_div_bounds[2], noise_div_bounds[2]])
    U = QuasiMonteCarlo.sample(n_hyperparameter_starts, 2, LatinHypercubeSample(rng))
    return [exp.(lb .+ (ub .- lb) .* u) for u in eachcol(U)]
end

"""
    as_namedtuple(k::KernelHyperparameters) -> (; σ2, ℓ, noise_var)

Return the named tuple in the optimizer's parameter order.
"""
function as_namedtuple(k::KernelHyperparameters)
    return (;
        σ2=k.σ2,
        ℓ=k.ℓ,
        noise_var=k.noise_var,
    )
end
