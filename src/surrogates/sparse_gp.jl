## Sparse GP regression by variational free energy (VFE)
# Titsias (2009), *Variational learning of inducing variables in sparse Gaussian
# processes*, eq. 9, in the whitened form derived in the GPflow SGPR notes.
# https://gpflow.github.io/GPflow/develop/notebooks/theory/SGPR_notes.html
# https://juliagaussianprocesses.github.io/AbstractGPs.jl/dev/concrete_features/#Construct-the-approximate-posterior-process-implied-by-the-VFE-approximation.

"""
    FitSparseGPConfig(; fields...)

Draw `n_inducing` initial locations uniformly without replacement from the training
points using `inducing_seed`. Noise models follow [`FitGPConfig`](@ref).

Zygote differentiates the bound. With `gradient=:analytic`, derivatives
of the kernel matrices are computed analytically. Differentiating through
KernelFunctions instead (`gradient=:zygote`) took about 25 times as long
as evaluating the loss and accounted for most of the memory use.
Both approaches gave the same gradients up to rounding.
"""
Base.@kwdef struct FitSparseGPConfig <: FitConfig
    n_hyperparameter_starts::Int = 3
    hyperparameter_seed::Xoshiro = Xoshiro(1234)
    kernel_functions::Vector{<:UnionAll} = [KernelFunctions.Matern12Kernel, KernelFunctions.Matern32Kernel, KernelFunctions.Matern52Kernel]
    return_surrogate::Bool = false
    maxiter::Int = 10_000
    n_inducing::Int = 512
    inducing_seed::Xoshiro = Xoshiro(4321)
    noise_model::Symbol = :known_plus_nugget
    show_trace::Bool = false
    gradient::Symbol = :analytic
end

# Use longer initial lengthscales than for exact GPs (see sparse_fit_collapsed).
hyperparameter_div_bounds(::FitSparseGPConfig) = (ℓ_div_bounds=(0.25, 1.0), noise_div_bounds=(2.0, 100.0))

gp_result_key(fit_config::FitSparseGPConfig, K::Type) =
    Symbol(surrogate_name(K), fit_config.noise_model === :known_plus_nugget ? :_sparse_het : :_sparse)

function fit_and_evaluate(training_data::SimulationData, test_data::SimulationData,
                          fit_config::FitSparseGPConfig; sobol::Union{SobolConfig,Nothing}=nothing)
    prep = prep_fit(training_data, test_data, sample_hyperparameter_divs(fit_config))
    z_init = init_inducing_points(X_to_svectors(prep.train_s.X), fit_config.n_inducing, copy(fit_config.inducing_seed))
    evaluation(K) = evaluation_or_failure(gp_result_key(fit_config, K)) do
        fit_seconds = @elapsed fit = fit_sparse_gp_surrogate(prep, K, fit_config, z_init, training_data.job)
        evaluate_surrogate(fit.surrogate, test_data, prep.test_s; fit.converged,
            return_surrogate=fit_config.return_surrogate, sobol, fit_seconds)
    end
    return Dict(gp_result_key(fit_config, K) => evaluation(K) for K in fit_config.kernel_functions)
end

# Training inputs `xs` and inducing points `z` share the training scale.
function build_finite_gps(θ::NamedTuple, ::Type{K}, xs::Vector{SVector{N,Float64}}, z::AbstractMatrix{Float64};
    jitter_term=GP_JITTER, known_noise_var=nothing,
) where {N,K<:KernelFunctions.Kernel}
    f = build_gp_prior(θ, K)
    σn2 = ParameterHandling.value(θ.noise_var) + jitter_term
    Σ = known_noise_var === nothing ? σn2 : σn2 .+ known_noise_var
    fx = f(xs, Σ)
    fz = f(X_to_svectors(z), jitter_term)
    return fx, fz
end

function init_inducing_points(xs::Vector{SVector{N,Float64}}, n_inducing::Int, rng::Random.AbstractRNG) where {N}
    idx = Random.randperm(rng, length(xs))[1:n_inducing]
    return permutedims(reduce(hcat, xs[idx]))
end

# Whitening keeps memory at O(NM) for N training points and M inducing points.
# Differentiating AbstractGPs' elbo took about 4.7·N² Float64 values per gradient.
negative_elbo(fx, fz, xs, y, v) = negative_elbo_cov(cov(fz), cov(fz, fx), var(fx.f, xs), y, v)

# Use Σ = diag(v) in place of σ²I to allow per-point Monte Carlo variances.
# `kff` contains only the diagonal of the prior covariance at the training points.
function negative_elbo_cov(Kuu_mat, Kuf, kff, y, v)
    # Returning Inf lets the line search backtrack if Kuu is not positive definite.
    Kuu = cholesky(Symmetric(Kuu_mat); check=false)
    LinearAlgebra.issuccess(Kuu) || return Inf
    V = Kuu.L \ Kuf                                    # M×N: L⁻¹ K_uf
    A = V ./ permutedims(sqrt.(v))                     # M×N: L⁻¹ K_uf Σ^(-1/2)
    LB = cholesky(Symmetric(A * A' + I))               # M×M: B = AAᵀ + I
    r = y ./ sqrt.(v)                                  # Σ^(-1/2) y for the zero-mean prior
    c = LB.L \ (A * r)
    trace_correction = sum((kff .- vec(sum(abs2, V; dims=1))) ./ v)   # tr(Σ⁻¹(K_ff − Q_ff))
    return (length(y) * log(2π) + sum(log, v) + logdet(LB) + sum(abs2, r) - sum(abs2, c) + trace_correction) / 2
end

# All kernels here have k(x, x) = 1, so the prior variance is σ² everywhere.
function negative_elbo_ard(::Type{K}, θ, z, xs, y, v; jitter_term=GP_JITTER) where {K<:KernelFunctions.Kernel}
    σ2 = ParameterHandling.value(θ.σ2)
    ℓ = ParameterHandling.value.(θ.ℓ)
    Kuu = σ2 .* ard_kernelmatrix(K, ℓ, z) + jitter_term * I
    Kuf = σ2 .* ard_kernelmatrix(K, ℓ, z, xs)
    return negative_elbo_cov(Kuu, Kuf, fill(σ2, length(xs)), y, v)
end

## Kernel matrices and their pullback

"""
    ard_kernelmatrix(K, ℓ, z) -> Matrix         # M×M, k(z_i, z_j)
    ard_kernelmatrix(K, ℓ, z, xs) -> Matrix     # M×N, k(z_m, x_n)

Rows of `z` are inducing points. The adjoints differentiate the unit-variance
kernel with respect to `ℓ` and `z`, holding the training inputs `xs` fixed.
"""
ard_kernelmatrix(::Type{K}, ℓ::AbstractVector, z::AbstractMatrix) where {K<:KernelFunctions.Kernel} =
    kernelmatrix(with_lengthscale(K(), ℓ), X_to_svectors(z))

ard_kernelmatrix(::Type{K}, ℓ::AbstractVector, z::AbstractMatrix, xs::AbstractVector) where {K<:KernelFunctions.Kernel} =
    kernelmatrix(with_lengthscale(K(), ℓ), X_to_svectors(z), xs)

Zygote.@adjoint function ard_kernelmatrix(kernel_type, ℓ, z)
    zs = X_to_svectors(z)
    Kmat = kernelmatrix(with_lengthscale(kernel_type(), ℓ), zs)
    function ard_kernelmatrix_uu_pullback(Δ)
        Δ === nothing && return nothing
        # z sits on both sides of k(z_i, z_j), so it collects both sides' gradients.
        Δℓ, Δrows, Δcols = ard_pullback(kernel_type, ℓ, zs, zs, Δ)
        return (nothing, Δℓ, svectors_to_matrix(Δrows .+ Δcols))
    end
    return Kmat, ard_kernelmatrix_uu_pullback
end

Zygote.@adjoint function ard_kernelmatrix(kernel_type, ℓ, z, xs)
    zs = X_to_svectors(z)
    Kmat = kernelmatrix(with_lengthscale(kernel_type(), ℓ), zs, xs)
    function ard_kernelmatrix_uf_pullback(Δ)
        Δ === nothing && return nothing
        Δℓ, Δrows, _ = ard_pullback(kernel_type, ℓ, zs, xs, Δ)
        return (nothing, Δℓ, svectors_to_matrix(Δrows), nothing)
    end
    return Kmat, ard_kernelmatrix_uf_pullback
end

"""
    ard_pullback(K, ℓ, as, bs, Δ) -> (Δℓ, Δas, Δbs)

Differentiate `sum(Δ .* Kmat)` with respect to `ℓ`, `as` and `bs` in one pass,
where `Kmat[i, j] = k(as[i], bs[j])`. For Δx = a_d − b_d and c = `kernel_dcoef(K, r²)`,

    ∂k/∂a_d = −c·Δx/ℓ_d²,    ∂k/∂b_d = −∂k/∂a_d,    ∂k/∂ℓ_d = c·Δx²/ℓ_d³

The derivatives follow from the chain rule applied to the ARD distance
(Rasmussen & Williams, 2006, eqs. 5.1–5.2). See Baydin et al. (2018, §3.2)
for reverse-mode differentiation.
"""
function ard_pullback(::Type{K}, ℓ::AbstractVector, as::Vector{SVector{D,Float64}},
                      bs::AbstractVector{SVector{D,Float64}}, Δ::AbstractMatrix) where {K,D}
    Δmat = Δ isa Matrix{Float64} ? Δ : Matrix{Float64}(Δ)
    size(Δmat) == (length(as), length(bs)) || throw(DimensionMismatch(
        "ard_pullback: Δ is $(size(Δmat)), the kernel matrix $(length(as))×$(length(bs))."))
    invℓ = SVector{D,Float64}(ntuple(d -> 1 / ℓ[d], D))
    invℓ2 = invℓ .* invℓ
    Δℓ = zero(SVector{D,Float64})
    Δas = zeros(SVector{D,Float64}, length(as))
    Δbs = zeros(SVector{D,Float64}, length(bs))
    @inbounds for j in eachindex(bs)
        b = bs[j]
        Δb = zero(SVector{D,Float64})
        for i in eachindex(as)
            δ = Δmat[i, j]
            iszero(δ) && continue
            ab = as[i] - b
            q = ab .* invℓ
            c = δ * kernel_dcoef(K, sum(abs2, q))
            g = c .* (ab .* invℓ2)
            Δas[i] -= g
            Δb += g
            Δℓ += c .* (q .* q .* invℓ)
        end
        Δbs[j] = Δb
    end
    return Vector{Float64}(Δℓ), Δas, Δbs
end

svectors_to_matrix(v::AbstractVector{SVector{D,Float64}}) where {D} = [v[i][d] for i in eachindex(v), d in 1:D]

function make_sparse_gp_loss(xs::Vector{SVector{N,Float64}}, y::Vector{Float64}, ::Type{K};
    jitter_term=GP_JITTER,
    known_noise_var=nothing,
    gradient::Symbol=:analytic,
) where {N,K<:KernelFunctions.Kernel}

    gradient in (:analytic, :zygote) || throw(ArgumentError(
        "gradient must be :analytic or :zygote, got :$gradient."))
    noise_offset = known_noise_var === nothing ? 0.0 : mean(known_noise_var)

    return nt -> begin
        θ = (; σ2=nt.σ2, ℓ=nt.ℓ, noise_var=nt.noise_var)

        noise = ParameterHandling.value(θ.noise_var) + jitter_term
        v = known_noise_var === nothing ? fill(noise, length(y)) : noise .+ known_noise_var
        nelbo = if gradient === :analytic
            negative_elbo_ard(K, θ, nt.z, xs, y, v; jitter_term=jitter_term)
        else
            fx, fz = build_finite_gps(θ, K, xs, nt.z; jitter_term=jitter_term, known_noise_var=known_noise_var)
            negative_elbo(fx, fz, xs, y, v)
        end

        return nelbo + snr_penalty(θ; jitter_term=jitter_term, noise_offset=noise_offset)
    end
end

# Inducing coordinates must be finite but can have either sign.
function sparse_hyperparameters_from_flat(unflatten, x::AbstractVector)
    nt = unflatten(Float64.(x))
    z = Matrix{Float64}(nt.z)
    all(isfinite, z) || throw(ArgumentError("Inducing points must be finite; got $z."))
    return (θ=KernelHyperparameters(floor_positive(nt)), z=z)
end

# A single reverse pass lets the loss and gradient share the Cholesky factors.
function zygote_fg!(loss_packed)
        # https://julianlsolvers.github.io/Optim.jl/stable/#user/tipsandtricks/#avoid-repeating-computations
    return function (F, G, x)
        if F !== nothing && G !== nothing
            val, grad = Zygote.withgradient(loss_packed, x)
            G .= only(grad)
            return val
        elseif G !== nothing
            grad = Zygote.gradient(loss_packed, x)
            G .= only(grad)
            return nothing
        elseif F !== nothing
            return loss_packed(x)
        end
    end
end

# Relative change in the bound below which the sparse GP's optimizer stops.
const SPARSE_F_RELTOL = 1e-6

# Optimize log hyperparameters and inducing coordinates in one unconstrained vector.
function optimize_sparse_loss_zygote(loss, θ_init::KernelHyperparameters, z_init::AbstractMatrix{Float64}; maxiter=10_000, show_trace::Bool=false)

    options = Optim.Options(; iterations=maxiter, show_trace, f_reltol=SPARSE_F_RELTOL)

    init = (; σ2=θ_init.σ2, ℓ=θ_init.ℓ, noise_var=θ_init.noise_var, z=Matrix{Float64}(z_init))
    θ_flat_init, unflatten = flatten_hyperparameters(init)

    result = optimize(NLSolversBase.only_fg!(zygote_fg!(loss ∘ unflatten)), θ_flat_init, gp_optimizer(), options; inplace=false)
    show_trace && println(result)

    # If the minimizer is invalid, score this run at its starting point.
    opt, chosen = first_valid_candidate(x -> sparse_hyperparameters_from_flat(unflatten, x),
        result.minimizer, θ_flat_init)
    fmin = chosen == 1 ? Optim.minimum(result) : loss(unflatten(θ_flat_init))
    return opt.θ, opt.z, result, fmin
end

function find_sparse_hyperparameters(
    xs::Vector{SVector{N,Float64}}, y::Vector{Float64},
    hyperparameter_sets::Vector{KernelHyperparameters}, ::Type{K},
    z_init::AbstractMatrix{Float64};
    label=nothing, maxiter::Int=10_000,
    show_trace::Bool=false, known_noise_var::Union{Vector{Float64},Nothing}=nothing,
    gradient::Symbol=:analytic,
) where {N,K<:KernelFunctions.Kernel}

    loss = make_sparse_gp_loss(xs, y, K; known_noise_var=known_noise_var, gradient=gradient)

    i, results = best_start(hyperparameter_sets, K) do start
        θ_opt, z_opt, opt_result, fmin = optimize_sparse_loss_zygote(loss, start, z_init; maxiter=maxiter, show_trace)
        (θ=θ_opt, z=z_opt, fmin=fmin, opt=opt_result)
    end
    best = results[i]

    if !Optim.converged(best.opt)
        log_nonconvergence(label, K, i, hyperparameter_sets[i], best.θ, best.opt; gradient=gradient)
    end

    if sparse_fit_collapsed(best.θ)
        collapsed = findall(r -> isfinite(r.fmin) && sparse_fit_collapsed(r.θ), results)
        @warn "Sparse GP fit collapsed to the noise-only solution (σ² ≪ noise_var): the surrogate predicts the training mean everywhere. Start from longer lengthscales (see hyperparameter_div_bounds) or use more inducing points." label = (label === nothing ? "(unlabeled)" : label) kernel = K best_start = i collapsed_starts = collapsed n_starts = length(results) final_θ = format_hyperparameters(best.θ)
    end

    return (θ=best.θ, z=best.z, converged=Optim.converged(best.opt) && !sparse_fit_collapsed(best.θ))
end

# Short initial lengthscales relative to the inducing-point spacing sometimes
# gave noise-only fits predicting the training mean. In preliminary fits,
# σ²/noise_var clustered near 1e-8 in these cases and around 1 or higher otherwise.
# The cutoff separates the two groups (see Deisenroth et al., 2020, §5.1 for background).
sparse_fit_collapsed(θ::KernelHyperparameters) =
    ParameterHandling.value(θ.σ2) < 1e-4 * ParameterHandling.value(θ.noise_var)

"""
    fit_sparse_gp_surrogate(prep, K, fit_config, z_init, label=nothing) -> (; surrogate, θ, z, converged, scale)

Fit a VFE posterior from `z_init`. A fit counts as converged if Optim converges
and `sparse_fit_collapsed` rules out a noise-only solution.
"""
function fit_sparse_gp_surrogate(
    prep::SurrogatePrepped,
    ::Type{K},
    fit_config::FitSparseGPConfig,
    z_init::AbstractMatrix{Float64},
    label=nothing,
) where {K<:KernelFunctions.Kernel}

    Xvec = X_to_svectors(prep.train_s.X)
    y_s = prep.train_s.y

    v = gp_noise_var(fit_config, prep)

    θ_optim, z_optim, converged = find_sparse_hyperparameters(
        Xvec, y_s, prep.hyper_sets, K, z_init;
        label=label,
        maxiter=fit_config.maxiter,
        show_trace=fit_config.show_trace,
        known_noise_var=v,
        gradient=fit_config.gradient,
    )

    θ_nt = as_namedtuple(θ_optim)
    σn2 = ParameterHandling.value(θ_optim.noise_var) + GP_JITTER
    fx, fz = build_finite_gps(θ_nt, K, Xvec, z_optim; known_noise_var=v)
    gp_post = posterior(VFE(fz), fx, y_s)

    post = GPSurrogate(gp_post, v === nothing ? σn2 : σn2 .+ v)
    return (surrogate=post, θ=θ_optim, z=z_optim, converged, scale=prep.train_s.scale)
end
