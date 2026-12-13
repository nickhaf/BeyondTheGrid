"""
    SobolGInput(x1, x2, x3, x4, x5, x6, x7)

Input to [`sobol_g_star`](@ref) in the unit cube. Seven was the largest number
of factors varied in the studies reviewed by Siepe et al. (2024)
(preregistration, "The G* Function").
"""
struct SobolGInput <: SimulationInput
    x1::Float64
    x2::Float64
    x3::Float64
    x4::Float64
    x5::Float64
    x6::Float64
    x7::Float64
end

"""Number of factors in [`SobolGInput`](@ref)."""
const SOBOL_G_DIM = fieldcount(SobolGInput)
"""Lower bounds for [`SobolGInput`](@ref)."""
const SOBOL_G_LOWER = SobolGInput(zeros(SOBOL_G_DIM)...)
"""Upper bounds for [`SobolGInput`](@ref)."""
const SOBOL_G_UPPER = SobolGInput(ones(SOBOL_G_DIM)...)

"""
    SobolGOutput(g, reps, rep_var)

Exact g* or the mean of noisy replications. Treating τ as unknown, we estimate
the variance of the mean as the sample variance `rep_var` divided by `reps`
(preregistration, "The G* Function"). Both fields are `nothing` for
`:analytical` and for `:simulated` with `known_noise=false`.
"""
struct SobolGOutput <: SimulationOutput
    g::Float64
    reps::Union{Int,Nothing}
    rep_var::Union{Float64,Nothing}
end

outcome(x::SobolGOutput) = x.g

outcome_noise_var(x::SobolGOutput) =
    x.reps === nothing ? nothing : x.rep_var / x.reps

outcome_reps(x::SobolGOutput) = x.reps

## Curvature and coefficient presets
"""
Fixing α across factors and designs isolates the effect of the coefficients `a`.
Compared with α = 1, α = 1.5 rounds the vertex and increases the share of
variance due to interactions. The kink at x = 1 − δ remains.
"""
const SOBOL_G_ALPHA = fill(1.5, SOBOL_G_DIM)

"""
Preregistered profiles range from one dominant input and near additivity to
equal influence and mostly interactions. Larger `a_i` means less influence.
Use `sobol_g_star_indices(a, SOBOL_G_ALPHA)` for the first-order shares.
"""
const SOBOL_G_A_PRESETS = (
    one_dominant=[0.0, 2.0, 9.0, 9.0, 99.0, 99.0, 99.0],
    graded=[(i - 1) / 2 for i in 1:SOBOL_G_DIM],
    four_equal=[0.0, 0.0, 0.0, 0.0, 9.0, 99.0, 99.0],
    all_equal=zeros(SOBOL_G_DIM),
)

"""
    sobol_g_star_shift(rng)

Draw one `Uniform(0, 1)` shift per input for [`sobol_g_star`](@ref) (Saltelli et al.
2010). Keep the same shift throughout the study. Without it, an evenly spaced grid
with an odd number of levels would sample every factor's vertex exactly.
"""
sobol_g_star_shift(rng::AbstractRNG) = rand(rng, SOBOL_G_DIM)

"""
    calc_sobol_g_star(x, a, δ, α)

Sobol's g* function (Saltelli et al. 2010, section 6) has mean 1 on the unit cube.
Each factor contributes a V with shift `δᵢ` and curvature `αᵢ`.
Pass a `SobolGInput` or a vector `x` of the same length as `a`, `δ` and `α`.
"""
function calc_sobol_g_star(x::AbstractVector{<:Real}, a::AbstractVector{<:Real}, δ::AbstractVector{<:Real}, α::AbstractVector{<:Real})
    d = length(x)
    length(a) == length(δ) == length(α) == d || throw(ArgumentError(
        "calc_sobol_g_star needs a, δ and α of the same length as x ($d), got $(length(a)), $(length(δ)), $(length(α))."))
    g = 1.0
    for i in 1:d
        u = x[i] + δ[i]
        u -= floor(u)
        g *= ((1 + α[i]) * abs(2u - 1)^α[i] + a[i]) / (1 + a[i])
    end
    return g
end

calc_sobol_g_star(x::SobolGInput, a, δ, α) = calc_sobol_g_star(SVector(ntuple(i -> getfield(x, i), SOBOL_G_DIM)), a, δ, α)

"""
    sobol_g_star_indices(a, α=ones(length(a)))

Exact variance `V`, first-order indices `S1` and total-order indices `ST` of
[`calc_sobol_g_star`](@ref). All three are independent of the shift `δ`.
"""
function sobol_g_star_indices(a::AbstractVector{<:Real}, α::AbstractVector{<:Real}=ones(length(a)))
    length(a) == length(α) || throw(ArgumentError("a and α must have the same length."))
    Vi = α .^ 2 ./ ((1 .+ 2α) .* (1 .+ a) .^ 2)
    V = prod(1 .+ Vi) - 1
    S1 = Vi ./ V
    ST = [Vi[i] * prod(1 + Vi[j] for j in eachindex(Vi) if j != i; init=1.0) / V for i in eachindex(Vi)]
    return (V=V, S1=S1, ST=ST)
end

"""
    sobol_g_star_noise_sd(a, noise_ratio; α=ones(length(a)))

The noise SD per replication of the `:simulated` [`sobol_g_star`](@ref),
`τ = noise_ratio * sqrt(V)`, with `V` from [`sobol_g_star_indices`](@ref). The MCSE of a
target with `reps` replications is then `noise_ratio / sqrt(reps)` SDs of g* in every preset.
"""
function sobol_g_star_noise_sd(a::AbstractVector{<:Real}, noise_ratio::Real; α::AbstractVector{<:Real}=ones(length(a)))
    noise_ratio > 0 || throw(ArgumentError("noise_ratio must be positive, got $noise_ratio."))
    return noise_ratio * sqrt(sobol_g_star_indices(a, α).V)
end

"""
    sobol_g_star(variant; a, δ=zeros(SOBOL_G_DIM), α=ones(SOBOL_G_DIM),
                 n_reps=nothing, noise_ratio=nothing, known_noise=true)

Build a function for `SobolGInput`. The `:analytical` variant evaluates
[`calc_sobol_g_star`](@ref) directly. The `:simulated` variant adds independent
Gaussian noise to each replication, with SD from [`sobol_g_star_noise_sd`](@ref).
Use at least two replications for the variance estimate in [`SobolGOutput`](@ref)
or set `known_noise=false`.
"""
function sobol_g_star(variant::Symbol; a::AbstractVector{<:Real},
    δ::AbstractVector{<:Real}=zeros(SOBOL_G_DIM), α::AbstractVector{<:Real}=ones(SOBOL_G_DIM),
    n_reps::Union{Int,Nothing}=nothing, noise_ratio::Union{Real,Nothing}=nothing, known_noise::Bool=true)
    length(a) == length(δ) == length(α) == SOBOL_G_DIM || throw(ArgumentError(
        "a, δ and α must all have length $SOBOL_G_DIM, got $(length(a)), $(length(δ)), $(length(α))."))
    all(>=(0), a) || throw(ArgumentError("a must be non-negative (a_i = 0 active, a_i large inert)."))
    all(>(0), α) || throw(ArgumentError("α must be positive."))

    # Frozen copies, so later edits to the caller's vectors cannot change the y-function.
    a_ = SVector{SOBOL_G_DIM}(Float64.(a))
    δ_ = SVector{SOBOL_G_DIM}(Float64.(δ))
    α_ = SVector{SOBOL_G_DIM}(Float64.(α))

    if variant === :simulated
        n_reps === nothing && throw(ArgumentError(
            "sobol_g_star(:simulated) needs n_reps, e.g. sobol_g_star(:simulated; a=a, n_reps=10, noise_ratio=0.5)."))
        noise_ratio === nothing && throw(ArgumentError(
            "sobol_g_star(:simulated) needs noise_ratio, the per-replication noise sd in units of sqrt(V)."))
        n_reps >= (known_noise ? 2 : 1) || throw(ArgumentError(
            "n_reps must be at least 2 to estimate the Monte Carlo variance, got $n_reps."))
        τ = sobol_g_star_noise_sd(a_, noise_ratio; α=α_)
        return (x::SobolGInput; rng::AbstractRNG) -> begin
            g = calc_sobol_g_star(x, a_, δ_, α_)
            replications = g .+ τ .* randn(rng, n_reps)
            known_noise ? SobolGOutput(mean(replications), n_reps, var(replications)) :
                          SobolGOutput(mean(replications), nothing, nothing)
        end
    end

    n_reps === nothing && noise_ratio === nothing || throw(ArgumentError(
        "n_reps and noise_ratio only apply to sobol_g_star(:simulated), not :$variant."))

    variant === :analytical && return (x::SobolGInput; rng::Union{AbstractRNG,Nothing}=nothing) ->
        SobolGOutput(calc_sobol_g_star(x, a_, δ_, α_), nothing, nothing)

    throw(ArgumentError("variant must be :analytical or :simulated, got :$variant."))
end
