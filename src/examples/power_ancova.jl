"""
    PowerAncovaInput(G, n, δ², P, alpha)

Design point for an ANCOVA F-test at level `alpha` with `G` groups of size `n`.
The effect size `δ²` (Cohen's f²) is the variance of the adjusted group means
divided by the residual variance. Each of the `P` covariates costs one residual
degree of freedom.
"""
struct PowerAncovaInput <: SimulationInput
    G::Int
    n::Int
    δ²::Float64
    P::Int
    alpha::Float64
end

"""
    PowerAncovaOutput(power, reps)

ANCOVA power. The rules for `known_noise` and `reps` match [`PowerTOutput`](@ref).
"""
struct PowerAncovaOutput <: SimulationOutput
    power::Float64
    reps::Union{Int,Nothing}
end

outcome(x::PowerAncovaOutput) = x.power

outcome_noise_var(x::PowerAncovaOutput) =
    x.reps === nothing ? nothing : power_noise_var(x.power, x.reps)

outcome_reps(x::PowerAncovaOutput) = x.reps

"""
    power_ancova(variant; n_reps=nothing, known_noise=true)

Build an `:analytical` or `:simulated` power function for `PowerAncovaInput`.
Only `:simulated` takes `n_reps`. See [`PowerAncovaOutput`](@ref) for the result.
"""
function power_ancova(variant::Symbol; n_reps::Union{Int,Nothing}=nothing, known_noise::Bool=true)
    if variant === :simulated
        n_reps === nothing && throw(ArgumentError(
            "power_ancova(:simulated) needs n_reps, e.g. power_ancova(:simulated; n_reps=1000)."))
        return (x::PowerAncovaInput; rng::AbstractRNG) ->
            PowerAncovaOutput(calc_power_ancova_simulated(n_reps, x.G, x.n, x.δ², x.P, x.alpha; rng=rng),
                              known_noise ? n_reps : nothing)
    end

    n_reps === nothing || throw(ArgumentError(
        "n_reps only applies to power_ancova(:simulated), not :$variant."))

    variant === :analytical && return (x::PowerAncovaInput; rng::Union{AbstractRNG,Nothing}=nothing) ->
        PowerAncovaOutput(calc_power_ancova(x.G, x.n, x.δ², x.P, x.alpha), nothing)

    throw(ArgumentError(
        "variant must be :analytical or :simulated, got :$variant (:jump and :hole are t-test only)."))
end

"""
    calc_power_ancova(n_per_group::Vector{Int}, δ², n_covars, α)
    calc_power_ancova(n_groups, n_per_group::Int, δ², n_covars, α)

Power of the one-way ANCOVA F-test for the group effect (Shieh, 2020). With
`P = n_covars > 0` random covariates, average the noncentral-F power over a
`Beta((v+1)/2, P/2)` factor, where `v` is the residual degrees of freedom.
Without covariates the factor is one.
"""
function calc_power_ancova(n_per_group::Vector{Int}, δ²::Float64, n_covars::Int, α::Float64)
    power_conditional, Bdist = ancova_power_conditional(n_per_group, δ², n_covars, α)
    Bdist === nothing && return power_conditional(1.0)

    integrand(b) = power_conditional(b) * pdf(Bdist, b)
    return clamp(first(quadgk(integrand, 0.0, 1.0)), 0.0, 1.0)
end

function calc_power_ancova(n_groups::Int, n_per_group::Int, δ²::Float64, n_covars::Int, α::Float64)
    n_per_group = fill(n_per_group, n_groups)
    calc_power_ancova(n_per_group, δ², n_covars, α)
end

## Returning both terms lets the tests compare quadgk with Superpower's Simpson rule.
function ancova_power_conditional(n_per_group::Vector{Int}, δ²::Float64, n_covars::Int, α::Float64)
    P = n_covars
    G = length(n_per_group)
    N_T = sum(n_per_group)
    v = N_T - G - P

    df1 = G - 1
    df2 = v

    Fcrit = quantile(FDist(df1, df2), 1 - α)

    power_conditional(b) = ccdf(NoncentralF(df1, df2, N_T * δ² * b), Fcrit)

    Bdist = P == 0 ? nothing : Beta((v + 1) / 2, P / 2)
    return power_conditional, Bdist
end

"""
    calc_power_ancova_simulated(n_reps, G, n, δ², P, alpha; rng) -> Float64

Estimate power as the proportion of significant group tests across `n_reps` datasets.
Both models in `ancova_p_value` adjust for the covariates, so their scale and effect
on Y cancel. The error variance scales both residual sums of squares equally. We can
therefore set the covariate effects to zero and the error variance to one.
"""
function calc_power_ancova_simulated(n_reps::Int, G::Int, n::Int, δ²::Float64, P::Int, alpha::Float64; rng::AbstractRNG)
    group = repeat(1:G, inner=n)
    μ = group_means(δ², G)
    significant = count(1:n_reps) do _
        covariates = reduce(vcat, [randn(rng, n, P) for _ in 1:G])
        y = μ[group] .+ randn(rng, G * n)
        ancova_p_value(y, group, covariates) < alpha
    end
    return significant / n_reps
end

## Equally spaced group means with mean 0 and variance δ² (equal groups, unit error variance).
function group_means(δ²::Float64, G::Int)
    pattern = range(-(G - 1) / 2, (G - 1) / 2; length=G)
    return sqrt(δ² / mean(abs2, pattern)) .* pattern
end

## Compare a separate mean per group with a common mean, adjusting both for covariates.
function ancova_p_value(y::Vector{Float64}, group::Vector{Int}, covariates::Matrix{Float64})
    N, G, P = length(y), maximum(group), size(covariates, 2)
    rss(X) = sum(abs2, y - X * (X \ y))
    rss_full = rss([group .== (1:G)' covariates])
    rss_reduced = rss([ones(N) covariates])
    df_num, df_den = G - 1, N - G - P
    F = ((rss_reduced - rss_full) / df_num) / (rss_full / df_den)
    return ccdf(FDist(df_num, df_den), F)
end
