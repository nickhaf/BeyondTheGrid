## Exact GP negative log marginal likelihood (NLML) and gradient
## GPML refers to Rasmussen & Williams (2006), *Gaussian Processes for Machine Learning*,
## https://gaussianprocess.org/gpml/.

# Use the same diagonal jitter for fitting, differentiation and prediction.
const GP_JITTER = 1e-7

## Kernel derivatives

# For unit-variance kernels, dcoef(r²) = −2·dk/d(r²) = −(1/r)·dk/dr.
# See GPML eq. 4.9 (SE) and eqs. 4.16–4.17 (Matérn, p = 3 for 7/2).
# RBFKernel and Matern12Kernel alias SqExponentialKernel and ExponentialKernel.
@inline function kernel_dcoef(::Type{SqExponentialKernel}, r2)
    isinf(r2) && return 0.0
    return exp(-0.5 * r2)
end

@inline function kernel_dcoef(::Type{ExponentialKernel}, r2)
    isinf(r2) && return 0.0
    r = sqrt(r2)
    # e^-r/r multiplies Δ_d² = 0 at r = 0, so 0 there instead of NaN.
    return r > 0.0 ? exp(-r) / r : 0.0
end

@inline function kernel_dcoef(::Type{Matern32Kernel}, r2)
    isinf(r2) && return 0.0
    r = sqrt(r2)
    s = sqrt(3.0) * r
    return 3.0 * exp(-s)
end

@inline function kernel_dcoef(::Type{Matern52Kernel}, r2)
    isinf(r2) && return 0.0
    r = sqrt(r2)
    s = sqrt(5.0) * r
    return (5.0 / 3.0) * (1.0 + s) * exp(-s)
end

@inline function kernel_dcoef(::Type{Matern72Kernel}, r2)
    isinf(r2) && return 0.0
    r = sqrt(r2)
    s = sqrt(7.0) * r
    return (7.0 / 5.0) * (1.0 + s + s^2 / 3.0) * exp(-s)
end

## Signal-to-noise penalty

# Both GP losses use the penalty and exponent from Deisenroth, Luo & van der Wilk
# (2020), *A Practical Guide to Gaussian Processes*, §6.2.2. The noise variance
# includes the nugget, the mean known variance (`noise_offset`) and jitter.
const MAX_SNR = 1e5
const SNR_PENALTY_POWER = 50

function snr_penalty(θ; jitter_term=GP_JITTER, noise_offset=0.0)
    σ2        = ParameterHandling.value(θ.σ2)
    noise_var = ParameterHandling.value(θ.noise_var)
    logsnr    = 0.5 * (log(σ2) - log(noise_var + noise_offset + jitter_term))
    return (logsnr / log(MAX_SNR))^SNR_PENALTY_POWER
end

# Derivatives on the original scale.
function snr_penalty_gradient(θ; jitter_term=GP_JITTER, noise_offset=0.0)
    σ2        = ParameterHandling.value(θ.σ2)
    noise_var = ParameterHandling.value(θ.noise_var)
    σn2       = noise_var + noise_offset + jitter_term
    logsnr    = 0.5 * (log(σ2) - log(σn2))

    log_maxSNR = log(MAX_SNR)
    dP_dlogsnr = SNR_PENALTY_POWER * (logsnr / log_maxSNR)^(SNR_PENALTY_POWER - 1) / log_maxSNR  # ∂P/∂log(σf/σn)

    return (;
        σ2        =  dP_dlogsnr / (2 * σ2),    # ∂log(σf/σn)/∂σ2        =  1/(2·σ2)
        ℓ         = zeros(length(θ.ℓ)),        # penalty does not depend on lengthscales
        noise_var = -dP_dlogsnr / (2 * σn2),   # ∂log(σf/σn)/∂noise_var = −1/(2·σn2)
    )
end

## Keep the gradient buffer finite and flag the proposal for rejection.
function sanitize_gradient!(G)
    had_nonfinite = false
    @inbounds for i in eachindex(G)
        gi = G[i]
        if !isfinite(gi)
            had_nonfinite = true
            G[i] = isinf(gi) ? copysign(1.0, gi) : 1.0
        end
    end
    return had_nonfinite
end

## NLML and gradient from one Cholesky factorization

# Reuse the n×n buffers across iterations. Kfac holds K and then its Cholesky factor.
struct GPGradCache
    Kbase::Matrix{Float64}
    Kfac::Matrix{Float64}
    A::Matrix{Float64}
    α::Vector{Float64}
end
GPGradCache(n::Int) = GPGradCache(Matrix{Float64}(undef, n, n), Matrix{Float64}(undef, n, n),
                                Matrix{Float64}(undef, n, n), Vector{Float64}(undef, n))

@inline function _gp_hyperparameters_finite_positive(σ2, ℓ, noise_var)
    return isfinite(σ2) && isfinite(noise_var) && all(isfinite, ℓ) &&
           σ2 > 0.0 && noise_var > 0.0 && all(>(0.0), ℓ)
end

# NaN marks a rejected step for `sanitize_gradient!`.
_nan_gradient(p::Int) = (; σ2 = NaN, ℓ = fill(NaN, p), noise_var = NaN)

@inline known_noise(::Nothing, ::Int) = 0.0
@inline known_noise(v::AbstractVector{Float64}, i::Int) = @inbounds v[i]

# Stochastic kriging uses σ²K_base(ℓ) + diag(v), with vᵢ = S²(xᵢ)/nᵢ
# (Ankenman, Nelson & Staum, 2010, eqs. 16–17 and 20). We add σn2·I.
function _factorize!(cache::GPGradCache, xs, σ2, σn2, ℓ, ::Type{Kern}, v=nothing) where {Kern<:KernelFunctions.Kernel}
    n = size(xs, 1)
    KernelFunctions.kernelmatrix!(cache.Kbase, with_lengthscale(Kern(), ℓ), RowVecs(xs))
    @inbounds for idx in eachindex(cache.Kfac, cache.Kbase)
        cache.Kfac[idx] = σ2 * cache.Kbase[idx]
    end
    @inbounds for i in 1:n
        cache.Kfac[i, i] += σn2 + known_noise(v, i)
    end
    try
        return LinearAlgebra.cholesky!(LinearAlgebra.Symmetric(cache.Kfac); check=true)
    catch err
        (err isa LinearAlgebra.PosDefException || err isa ArgumentError) && return nothing
        rethrow()
    end
end

# The line search can skip the gradient.
function gp_nll!(cache::GPGradCache, xs, θ, y::Vector{Float64}, ::Type{Kern}, jitter::Float64 = GP_JITTER, v=nothing) where {Kern<:KernelFunctions.Kernel}
    n = size(xs, 1)
    σ2 = ParameterHandling.value(θ.σ2); ℓ = ParameterHandling.value.(θ.ℓ)
    noise_var = ParameterHandling.value(θ.noise_var)

    _gp_hyperparameters_finite_positive(σ2, ℓ, noise_var) || return Inf

    C = _factorize!(cache, xs, σ2, noise_var + jitter, ℓ, Kern, v)
    C === nothing && return Inf
    copyto!(cache.α, y); LinearAlgebra.ldiv!(C, cache.α)        # α = K⁻¹ y
    return 0.5 * LinearAlgebra.dot(y, cache.α) + 0.5 * LinearAlgebra.logdet(C) + n / 2 * log(2π)
end

# GPML eq. 5.9 gives ∂log p(y)/∂θ = ½ tr(W·∂K/∂θ), W = ααᵀ − K⁻¹ and α = K⁻¹y.
# Symmetry turns the trace into an O(n²) inner product (GPML p. 114, fn. 5).
function gp_nll_and_grad!(cache::GPGradCache, xs, θ, y::Vector{Float64}, ::Type{Kern}, jitter::Float64 = GP_JITTER, v=nothing) where {Kern<:KernelFunctions.Kernel}
    n, p = size(xs)
    σ2 = ParameterHandling.value(θ.σ2); ℓ = ParameterHandling.value.(θ.ℓ)
    noise_var = ParameterHandling.value(θ.noise_var)

    _gp_hyperparameters_finite_positive(σ2, ℓ, noise_var) || return Inf, _nan_gradient(p)
    C = _factorize!(cache, xs, σ2, noise_var + jitter, ℓ, Kern, v)
    C === nothing && return Inf, _nan_gradient(p)

    # NLML from GPML Algorithm 2.1, eq. 5.8.
    α = cache.α
    copyto!(α, y); LinearAlgebra.ldiv!(C, α)
    nlml = 0.5 * LinearAlgebra.dot(y, α) + 0.5 * LinearAlgebra.logdet(C) + n / 2 * log(2π)

    # potri! fills one triangle of K⁻¹. Mirror it before overwriting A with W.
    A = cache.A
    copyto!(A, C.factors)
    LinearAlgebra.LAPACK.potri!(C.uplo, A)
    LinearAlgebra.copytri!(A, C.uplo)
    @inbounds for j in 1:n, i in 1:n
        A[i, j] = α[i] * α[j] - A[i, j]
    end

    # ∂K/∂σ² = K_base and ∂K/∂noise_var = I.
    g_σ2 = 0.5 * LinearAlgebra.dot(A, cache.Kbase)
    g_noise = 0.0
    @inbounds for i in 1:n; g_noise += A[i, i]; end
    g_noise *= 0.5

    # For r² = Σ_d (Δ_d/ℓ_d)² (GPML eqs. 5.1–5.2), ∂Kᵢⱼ/∂logℓ_d = σ²·dcoef(r²)·(Δ_d/ℓ_d)².
    # The diagonal vanishes and symmetry cancels the ½ for i < j.
    # At overflow the derivative tends to zero, so skip the pair to avoid 0·Inf.
    g_logℓ = zeros(p)
    @inbounds for j in 2:n, i in 1:(j-1)
        r2 = 0.0
        for d in 1:p
            z = (xs[i, d] - xs[j, d]) / ℓ[d]
            r2 += z * z
        end
        coef = σ2 * kernel_dcoef(Kern, r2)
        wij = A[i, j]
        for d in 1:p
            z2 = ((xs[i, d] - xs[j, d]) / ℓ[d])^2
            isfinite(z2) && (g_logℓ[d] += wij * coef * z2)
        end
    end

    # Negate for the NLML and convert the two variance derivatives to log scale.
    grad = (; σ2 = -g_σ2 * σ2, ℓ = -g_logℓ, noise_var = -g_noise * noise_var)
    return nlml, grad
end
