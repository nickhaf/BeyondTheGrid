## Optimization
"""
    find_hyperparameters(xs, y, hyperparameter_sets, K; label=nothing, maxiter=10_000,
                         show_trace=false, known_noise_var=nothing) -> (; θ, converged)

Minimize the penalized negative log marginal likelihood of the exact GP using
analytic gradients. Return `θ` and Optim's convergence status for the first run
attaining the lowest finite objective. For `known_noise_var`, see [`FitGPConfig`](@ref).
"""
function find_hyperparameters(xs::Vector{SVector{N,Float64}}, y::Vector{Float64}, hyperparameter_sets::Vector{KernelHyperparameters}, ::Type{K}; label=nothing, maxiter::Int=10_000, show_trace::Bool=false, known_noise_var::Union{Vector{Float64},Nothing}=nothing) where {N,K<:KernelFunctions.Kernel}

    check_gp_training_data(xs, y, known_noise_var, hyperparameter_sets)

    i, results = best_start(hyperparameter_sets, K) do start
        θ_opt, opt_result, fmin = optimize_loss_analytic(xs, y, start, K; maxiter, show_trace, known_noise_var)
        (θ=θ_opt, fmin=fmin, opt=opt_result)
    end
    best = results[i]

    converged = Optim.converged(best.opt)
    converged || log_nonconvergence(label, K, i, hyperparameter_sets[i], best.θ, best.opt; gradient=:analytic)
    return (θ=best.θ, converged)
end

# Reject invalid data before fitting so they cannot count as non-convergence.
# The length checks protect the `@inbounds` reads of v[i] and ℓ[d] in gp_gradients.jl.
function check_gp_training_data(xs::Vector{SVector{N,Float64}}, y::AbstractVector{<:Real},
                                known_noise_var::Union{Vector{Float64},Nothing},
                                hyperparameter_sets::Vector{KernelHyperparameters}) where {N}
    n = length(xs)
    length(y) == n || throw(DimensionMismatch("GP training data: $n inputs but $(length(y)) outcomes."))
    all(x -> all(isfinite, x), xs) || throw(ArgumentError("GP training inputs must be finite."))
    all(isfinite, y) || throw(ArgumentError("GP training outcomes must be finite; got $(count(!isfinite, y)) non-finite of $n."))
    if known_noise_var !== nothing
        length(known_noise_var) == n || throw(DimensionMismatch(
            "known_noise_var has $(length(known_noise_var)) entries for $n training points."))
        all(v -> isfinite(v) && v >= 0.0, known_noise_var) || throw(ArgumentError(
            "known_noise_var must be finite and non-negative; got $(count(v -> !(isfinite(v) && v >= 0.0), known_noise_var)) bad of $n."))
    end
    for θ in hyperparameter_sets
        length(θ.ℓ) == N || throw(DimensionMismatch(
            "A hyperparameter start has $(length(θ.ℓ)) lengthscales for $N input dimensions."))
    end
    return nothing
end

# Rethrow the original exception so `evaluation_or_failure` can identify numerical failures.
function best_start(fit_from, starts::Vector{KernelHyperparameters}, ::Type{K}) where {K<:KernelFunctions.Kernel}
    tasks = [Threads.@spawn(fit_from(start)) for start in starts]
    foreach(task -> wait(task; throw=false), tasks)
    failed = findfirst(istaskfailed, tasks)
    failed === nothing || throw(tasks[failed].exception)
    results = fetch.(tasks)
    finite = findall(r -> isfinite(r.fmin), results)
    isempty(finite) && throw(FitFailure("No finite GP hyperparameter optimization result found for kernel $(K)."))
    return finite[argmin([results[j].fmin for j in finite])], results
end

# exp() can underflow when the fitted noise variance falls far below the jitter.
function floor_positive(v::Float64)
    isfinite(v) || throw(ArgumentError("Kernel hyperparameters must be finite and positive; got $v."))
    return max(v, floatmin(Float64))
end
function floor_positive(θ_nt::NamedTuple)
    return (; σ2=floor_positive(θ_nt.σ2), ℓ=floor_positive.(θ_nt.ℓ), noise_var=floor_positive(θ_nt.noise_var))
end

function kernel_hyperparameters_from_flat(unflatten, x::AbstractVector)
    θ_nt = floor_positive(unflatten(Float64.(x)))
    return KernelHyperparameters(θ_nt)
end

# The index pairs the accepted parameters with their objective value.
function first_valid_candidate(from_flat, candidates::AbstractVector...)
    for (i, x) in enumerate(candidates)
        try
            return from_flat(x), i
        catch err
            err isa ArgumentError || rethrow()
        end
    end
    throw(FitFailure("Optimizer did not produce finite positive hyperparameters."))
end

# Keep the best finite proposal in case the final minimizer is invalid.
mutable struct GPOptimBestCandidate
    x::Vector{Float64}
    value::Float64
end

GPOptimBestCandidate(xinit::AbstractVector{<:Real}) = GPOptimBestCandidate(Float64.(xinit), Inf)

function record_gp_candidate!(best::GPOptimBestCandidate, x::AbstractVector, value::Real)
    if isfinite(value) && all(isfinite, x) && value < best.value
        best.x = Float64.(x)
        best.value = Float64(value)
    end

    return value
end

# Both GP families use this line search.
gp_optimizer() = LBFGS(; alphaguess=Optim.LineSearches.InitialStatic(; scaled=true), linesearch=Optim.LineSearches.BackTracking(),)

function flatten_hyperparameters(nt::NamedTuple)
    θ_flat, unflatten = ParameterHandling.value_flatten(nt)
    return Float64.(θ_flat), unflatten
end

# Return Inf before an invalid proposal gives a NaN penalty that Optim cannot order.
function analytic_penalized_nll(cache::GPGradCache, Xmat, nt, yv::Vector{Float64}, ::Type{K}, jitter_term::Float64, known_noise_var=nothing, noise_offset::Float64=0.0) where {K<:KernelFunctions.Kernel}
    nll = gp_nll!(cache, Xmat, nt, yv, K, jitter_term, known_noise_var)
    return isfinite(nll) ? nll + snr_penalty(nt; jitter_term=jitter_term, noise_offset=noise_offset) : Inf
end

known_noise_offset(known_noise_var) = known_noise_var === nothing ? 0.0 : mean(known_noise_var)

# The NLML gradient already uses log coordinates. Only the penalty derivatives
# for σ² and noise_var need the chain rule.
function analytic_objective!(G, cache::GPGradCache, Xmat, yv::Vector{Float64}, unflatten, u,
                             ::Type{K}, known_noise_var=nothing) where {K<:KernelFunctions.Kernel}
    nt = unflatten(u)
    noise_offset = known_noise_offset(known_noise_var)
    G === nothing && return analytic_penalized_nll(cache, Xmat, nt, yv, K, GP_JITTER, known_noise_var, noise_offset)

    nll, g = gp_nll_and_grad!(cache, Xmat, nt, yv, K, GP_JITTER, known_noise_var)
    G .= vcat(g.σ2, g.ℓ..., g.noise_var)
    gp = snr_penalty_gradient(nt; noise_offset=noise_offset)
    G[1] += gp.σ2 * nt.σ2
    G[end] += gp.noise_var * nt.noise_var
    bad_gradient = sanitize_gradient!(G)
    return bad_gradient ? Inf : nll + snr_penalty(nt; noise_offset=noise_offset)
end

function optimize_loss_analytic(xs::Vector{SVector{N,Float64}}, y::AbstractVector{<:Real}, θ_init::KernelHyperparameters, ::Type{K}; maxiter=10_000, show_trace::Bool=false, known_noise_var::Union{Vector{Float64},Nothing}=nothing) where {N,K<:KernelFunctions.Kernel}

    options = Optim.Options(; iterations=maxiter, show_trace)

    θ_flat_init, unflatten = flatten_hyperparameters(as_namedtuple(θ_init))

    # KernelFunctions.RowVecs expects one training point per row.
    Xmat = permutedims(reduce(hcat, xs))
    yv = Vector{Float64}(y)
    cache = GPGradCache(length(xs))
    best_candidate = GPOptimBestCandidate(θ_flat_init)

    # https://julianlsolvers.github.io/Optim.jl/stable/#user/tipsandtricks/#avoid-repeating-computations
    fg! = function (F, G, u)
        value = analytic_objective!(G, cache, Xmat, yv, unflatten, u, K, known_noise_var)
        record_gp_candidate!(best_candidate, u, value)
        return F === nothing ? nothing : value
    end

    result = optimize(NLSolversBase.only_fg!(fg!), θ_flat_init, gp_optimizer(), options)
    show_trace && println(result)

    # If no proposal was finite, the initial point receives a score of Inf.
    θ_opt, chosen = first_valid_candidate(x -> kernel_hyperparameters_from_flat(unflatten, x),
        result.minimizer, best_candidate.x, θ_flat_init)
    fmin = (Optim.minimum(result), best_candidate.value, Inf)[chosen]
    return θ_opt, result, fmin
end
