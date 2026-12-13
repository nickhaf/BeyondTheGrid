"""
    PowerTInput(d, n, alpha)

One-sided two-sample t-test at level `alpha`, with effect size `d` (Cohen's d)
and `n` observations per group.
"""
struct PowerTInput <: SimulationInput
    d::Float64
    n::Int
    alpha::Float64
end

"""
    PowerTInput4(d, n, alpha, irrelevant)

`PowerTInput` with an extra predictor that has no effect on power.
"""
struct PowerTInput4 <: SimulationInput
    d::Float64
    n::Int
    alpha::Float64
    irrelevant::Float64
end

const PowerTInputs = Union{PowerTInput,PowerTInput4}

"""
    PowerTOutput(power, reps)

The replication count `reps` tracks cost and lets `power_noise_var` estimate
Monte Carlo variance. It is `nothing` for deterministic power and fixed-count
simulations with `known_noise=false`.
"""
struct PowerTOutput <: SimulationOutput
    power::Float64
    reps::Union{Int,Nothing}
end

outcome(x::PowerTOutput) = x.power

# Simulated t-test and ANCOVA powers are proportions (Siepe et al., 2024).
# Plugging p̂ = 0 or 1 into p(1-p)/R would force the GP to interpolate. We use the
# posterior mean of p(1-p) under Jeffreys' Beta(1/2, 1/2) prior. Here p̃ is the
# posterior mean of p and R counts only actual replications.
# Jeffreys (1946), doi:10.1098/rspa.1946.0056; Brown, Cai & DasGupta (2001), doi:10.1214/ss/1009213286.
function power_noise_var(power::Float64, reps::Int)
    p̃ = (power * reps + 0.5) / (reps + 1)
    return p̃ * (1 - p̃) * (reps + 1) / (reps * (reps + 2))
end

outcome_noise_var(x::PowerTOutput) =
    x.reps === nothing ? nothing : power_noise_var(x.power, x.reps)

function one_sided_t_test(sample_1::Vector{Float64}, sample_2::Vector{Float64})

    n1 = length(sample_1)
    n2 = length(sample_2)

    ν = n1 + n2 - 2

    # Student's pooled SD assumes equal population variances.
    s_p = sqrt(((n1 - 1) * var(sample_1) + (n2 - 1) * var(sample_2)) / ν)

    t = (mean(sample_1) - mean(sample_2)) / (s_p * sqrt(1 / n1 + 1 / n2))
    p = 1 - cdf(TDist(ν), t)
    return (t=t, p=p)

end

"""
    calc_power_t(d, n1, n2, alpha) -> Float64

For a one-sided two-sample test with equal variances, evaluate the upper tail
of the noncentral t distribution under H1 at the critical value under H0.
"""
function calc_power_t(d::Float64, n1::Int, n2::Int, alpha::Float64)

    ν = n1 + n2 - 2

    δ = d / sqrt((1 / n1 + 1 / n2))

    tcrit = quantile(TDist(ν), 1 - alpha)
    F = x -> cdf(NoncentralT(ν, δ), x)

    return 1 - F(tcrit)
end

"""
    calc_power_t_jump(d, n1, n2, alpha) -> Float64

Introduce a discontinuity in `calc_power_t` by replacing power with a linear
function of `d` in the low-effect, low-alpha region.
"""
function calc_power_t_jump(d::Float64, n1::Int, n2::Int, alpha::Float64)

    if d < 0.5 && alpha < 0.05
        return 0.01 * d
    end

    return calc_power_t(d, n1, n2, alpha)
end


# Gaussian weight with unit peak at (n0, d0).
@inline function hole_gaussian(n::Real, d::Real; n0=240.0, d0=0.6, wn=90.0, wd=0.18)
    rn = (n - n0) / wn
    rd = (d - d0) / wd
    return exp(-0.5 * (rn^2 + rd^2))
end

"""
    calc_power_t_hole(d, n1, n2, alpha) -> Float64

Attenuate analytical power using a Gaussian weight in `n1` and `d`. An additional
dent within a bounded region of `alpha` and `d` can cause jumps at the two
lower thresholds. Clip the result to [0, 1].
"""
function calc_power_t_hole(d::Float64, n1::Int, n2::Int, alpha::Float64)
    hole_depth = 0.4
    dent_amp = 0.3

    p0 = calc_power_t(d, n1, n2, alpha)

    h = hole_gaussian(n1, d)

    p = p0 * (1 - hole_depth * h)

    if 0.01 < alpha < 0.05 && 0.1 < d < 0.8
        w_alpha = (0.05 - alpha) / 0.04

        w_d = 1.0 - clamp((d - 0.2) / 0.6, 0.0, 1.0)

        p -= dent_amp * w_alpha * w_d
    end

    return clamp(p, 0.0, 1.0)
end

function calc_power_t_simulated(
    d::Float64,
    n1::Int,
    n2::Int,
    alpha::Float64,
    n_reps::Int;
    rng::AbstractRNG=Random.default_rng()
)::Float64

    σ = 1.0
    count_sig = 0

    for r in 1:n_reps
        sample_1 = rand(rng, Normal(0, σ), n1)
        sample_2 = rand(rng, Normal(-d * σ, σ), n2)
        p = one_sided_t_test(sample_1, sample_2).p
        count_sig += (p < alpha)
    end

    return count_sig / n_reps
end

## Adaptive replication and power functions

# Solve MCSE = sqrt(p*(1-p)/(R-1)) for R using analytical power p.
calc_power_reps(target_mcse::Float64, min_reps::Int, p::Float64) =
    max(min_reps, ceil(Int, p * (1 - p) / target_mcse^2 + 1))

deterministic_power_t(kernel) =
    (x::PowerTInputs; rng::Union{AbstractRNG,Nothing}=nothing) ->
        PowerTOutput(kernel(x.d, x.n, x.n, x.alpha), nothing)

"""
    power_t(variant; n_reps=nothing, known_noise=true, target_mcse=0.01, min_reps=2)

Build a power function for `PowerTInput` or `PowerTInput4`. The deterministic
variants are `:analytical`, `:jump` and `:hole`.

`:simulated` uses a fixed `n_reps` (see `PowerTOutput` for `known_noise`).
`:adaptive` uses each point's analytical power to choose at least `min_reps`
replications for `target_mcse` and always records the count.
"""
function power_t(variant::Symbol; n_reps::Union{Int,Nothing}=nothing, known_noise::Bool=true,
                 target_mcse::Float64=0.01, min_reps::Int=2)
    if variant === :simulated
        n_reps === nothing && throw(ArgumentError(
            "power_t(:simulated) needs n_reps, e.g. power_t(:simulated; n_reps=1000)."))
        return (x::PowerTInputs; rng::AbstractRNG) ->
            PowerTOutput(calc_power_t_simulated(x.d, x.n, x.n, x.alpha, n_reps; rng=rng),
                         known_noise ? n_reps : nothing)
    end

    n_reps === nothing || throw(ArgumentError(
        "n_reps only applies to power_t(:simulated), not :$variant."))

    variant === :analytical && return deterministic_power_t(calc_power_t)
    variant === :jump && return deterministic_power_t(calc_power_t_jump)
    variant === :hole && return deterministic_power_t(calc_power_t_hole)

    if variant === :adaptive
        return (x::PowerTInputs; rng::AbstractRNG) -> begin
            p = calc_power_t(x.d, x.n, x.n, x.alpha)
            reps = calc_power_reps(target_mcse, min_reps, p)
            PowerTOutput(calc_power_t_simulated(x.d, x.n, x.n, x.alpha, reps; rng=rng), reps)
        end
    end

    throw(ArgumentError("variant must be one of (:analytical, :simulated, :jump, :hole, :adaptive), got :$variant."))
end

outcome_reps(x::PowerTOutput) = x.reps
