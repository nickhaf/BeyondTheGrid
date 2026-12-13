using Test
using Random, Distributions
using SimulationStrategies
using SimulationStrategies: known_noise_var, power_noise_var, calc_power_ancova_simulated, group_means, ancova_p_value, PowerTOutput

## Convert Superpower's group means, outcome variance and covariate R² to the ANCOVA effect size.
function calc_δ²(
    n_per_group::Vector{Int},
    μ_groups::Vector{Float64},
    σ²_Y::Float64,
    r2::Float64
)
    N_T = sum(n_per_group)

    σ²_error = σ²_Y * (1 - r2)

    q_vec = n_per_group ./ N_T

    # Group means are already adjusted for the covariates.
    μ_tilde = sum(q_vec .* μ_groups)

    # Weight the between-group variance by group size.
    σ²_delta = sum(q_vec .* (μ_groups .- μ_tilde) .^ 2)

    return σ²_delta / σ²_error
end

## Superpower's fixed grid for the R comparisons.
function integrate_simpson(integrand; numint=2000, dd=1e-5)
    iseven(numint) || throw(ArgumentError("numint must be even for Simpson integration"))
    0.0 <= dd < 0.5 || throw(ArgumentError("dd must be in [0, 0.5)"))

    h = (1 - 2dd) / numint
    bvec = dd .+ h .* (0:numint)

    weights = ones(numint + 1)
    weights[2:2:end-1] .= 4
    weights[3:2:end-2] .= 2

    return sum((h / 3) .* weights .* integrand.(bvec))
end

function integrate_simpson_beta_endpoint_singularity(power_conditional, shape1; numint=2000)
    # For one covariate, Beta(shape1, 1/2) is singular at b=1.
    # Substitute b = 1 - t^2 so Simpson sees a finite transformed density.
    transformed_dist = Beta(0.5, shape1)
    endpoint_t = sqrt(floatmin(Float64))
    endpoint_log_weight = logpdf(transformed_dist, floatmin(Float64)) + log(2 * endpoint_t)

    transformed_weight(t) = begin
        if t == 0.0
            return exp(endpoint_log_weight)
        end

        exp(logpdf(transformed_dist, t^2) + log(2 * t))
    end

    transformed_integrand(t) = power_conditional(1 - t^2) * transformed_weight(t)

    return integrate_simpson(transformed_integrand; numint=numint, dd=0.0)
end

function calc_power_ancova_simpson(n_per_group::Vector{Int}, δ²::Float64, n_covars::Int, α::Float64)
    power_conditional, Bdist = SimulationStrategies.ancova_power_conditional(n_per_group, δ², n_covars, α)
    Bdist === nothing && return power_conditional(1.0)
    power = if n_covars == 1
        integrate_simpson_beta_endpoint_singularity(power_conditional, Bdist.α)
    else
        integrate_simpson(b -> power_conditional(b) * pdf(Bdist, b))
    end
    return clamp(power, 0.0, 1.0)
end

calc_power_ancova_simpson(n_groups::Int, n_per_group::Int, δ²::Float64, n_covars::Int, α::Float64) =
    calc_power_ancova_simpson(fill(n_per_group, n_groups), δ², n_covars, α)

@testset "Compare Power to Superpower in R" begin
    ## Reference values from test/examples/ancova_power.R.
    @test round(calc_power_ancova_simpson([21, 21, 21], calc_δ²([21, 21, 21], [400.0, 450.0, 500.0], 10000.0, 0.4), 3, 0.05), digits=7) * 100 == 95.33794
    @test round(calc_power_ancova_simpson([34, 24, 24], calc_δ²([34, 24, 24], [400.0, 450.0, 500.0], 9900.0, 0.00000001), 10, 0.05), digits=7) * 100 == 88.19157
    ρ = 0.5
    σ²_Y = 10000.0
    σ² = (1 - ρ^2) * σ²_Y
    @test round(calc_power_ancova_simpson([18, 18, 18], calc_δ²([18, 18, 18], [400.0, 450.0, 500.0], σ², 0.000000001), 5, 0.05), digits=7) * 100 == 82.0086
    @test round(calc_power_ancova_simpson([10, 10, 10], calc_δ²([10, 10, 10], [410.0, 450.0, 490.0], 10000.0, 0.9^2), 7, 0.05), digits=7) * 100 == 83.75169

    ## For the first case, refining Simpson's grid from 2000 to 2e6 points raises power
    ## from 95.337944% to 95.346602%. QuadGK agrees on the same interval [1e-5, 1-1e-5].
    ## Including the right tail adds about 0.00036 percentage points.
    ## The tolerance of 1e-5 percentage points exceeds QuadGK's estimated error (6.8e-7)
    ## but would still detect the 0.009-point error of the coarse grid.
    @test isapprox(calc_power_ancova([21, 21, 21], calc_δ²([21, 21, 21], [400.0, 450.0, 500.0], 10000.0, 0.4), 3, 0.05) * 100, 95.3469646; atol=1e-5)
    @test isapprox(calc_power_ancova([34, 24, 24], calc_δ²([34, 24, 24], [400.0, 450.0, 500.0], 9900.0, 0.00000001), 10, 0.05) * 100, 88.1915684; atol=1e-5)

    ## The beta density is narrower for P = 3. At P = 10, the two estimates
    ## differ by less than 2e-6 percentage points.
    @test isapprox(calc_power_ancova([21, 21, 21], calc_δ²([21, 21, 21], [400.0, 450.0, 500.0], 10000.0, 0.4), 3, 0.05) * 100, 95.33794; atol=2e-2)
    @test isapprox(calc_power_ancova([34, 24, 24], calc_δ²([34, 24, 24], [400.0, 450.0, 500.0], 9900.0, 0.00000001), 10, 0.05) * 100, 88.19157; atol=1e-5)

end

@testset "Reproduce the exact ANCOVA power of Shieh (2020), Tables 1-6" begin
    ## The "Exact ANCOVA" columns: G = 3 balanced groups, σ²_Y = 10000, α = 0.05, P = 1, ..., 10
    ## covariates, and the total sample size N_T each P needs for a power of 0.80. The tables
    ## were computed with a fixed-grid quadrature like Superpower's: the Simpson port reproduces
    ## them to 1e-4, while quadgk is up to 0.0004 higher where the Beta weight is narrow (P <= 4).
    tables = [
        (table=1, μ=[400.0, 450.0, 500.0], ρ=0.1, N_T=[63, 63, 66, 66, 66, 69, 69, 69, 72, 72],
         power=[0.8115, 0.8038, 0.8176, 0.8104, 0.8029, 0.8166, 0.8093, 0.8018, 0.8156, 0.8083]),
        (table=2, μ=[400.0, 450.0, 500.0], ρ=0.5, N_T=[48, 51, 51, 51, 54, 54, 54, 57, 57, 60],
         power=[0.8042, 0.8217, 0.8122, 0.8022, 0.8201, 0.8104, 0.8004, 0.8185, 0.8088, 0.8263]),
        (table=3, μ=[400.0, 450.0, 500.0], ρ=0.9, N_T=[18, 18, 18, 21, 21, 24, 24, 24, 27, 27],
         power=[0.8751, 0.8409, 0.8007, 0.8614, 0.8272, 0.8807, 0.8516, 0.8173, 0.8735, 0.8442]),
        (table=4, μ=[410.0, 450.0, 490.0], ρ=0.1, N_T=[96, 96, 96, 99, 99, 99, 102, 102, 102, 105],
         power=[0.8114, 0.8063, 0.8017, 0.8109, 0.8062, 0.8014, 0.8104, 0.8057, 0.8009, 0.8099]),
        (table=5, μ=[410.0, 450.0, 490.0], ρ=0.5, N_T=[72, 75, 75, 78, 78, 78, 81, 81, 81, 84],
         power=[0.8007, 0.8122, 0.8062, 0.8177, 0.8117, 0.8054, 0.8170, 0.8109, 0.8047, 0.8163]),
        (table=6, μ=[410.0, 450.0, 490.0], ρ=0.9, N_T=[24, 24, 24, 27, 27, 30, 30, 30, 33, 33],
         power=[0.8516, 0.8281, 0.8022, 0.8437, 0.8203, 0.8586, 0.8375, 0.8141, 0.8537, 0.8325]),
    ]

    P = 2
    t = tables[1]
    for t in tables, P in 1:10
        n_per_group = fill(t.N_T[P] ÷ 3, 3)
        δ² = calc_δ²(n_per_group, t.μ, 10000.0, t.ρ^2)
        @test isapprox(calc_power_ancova_simpson(n_per_group, δ², P, 0.05), t.power[P]; atol=1e-4)
        @test isapprox(calc_power_ancova(n_per_group, δ², P, 0.05), t.power[P]; atol=4e-4)
    end
end

@testset "Check delta calculation" begin

    δ² = calc_δ²([10, 10, 10], [410.0, 450.0, 490.0], 10000.0, 0.9^2)

    @test round(δ², digits=4) == 0.5614
    @test round(calc_power_ancova([10, 10, 10], δ², 7, 0.05), digits=7) * 100 == 83.75169
    @test round(calc_power_ancova(3, 10, δ², 7, 0.05), digits=7) * 100 == 83.75169

end

@testset "delta calculation edge cases" begin
    @test calc_δ²([10, 20], [5.0, 5.0], 100.0, 0.2) == 0.0

    balanced = calc_δ²([10, 10], [0.0, 1.0], 1.0, 0.0)
    unbalanced = calc_δ²([5, 15], [0.0, 1.0], 1.0, 0.0)

    @test balanced != unbalanced
    @test balanced > 0
    @test unbalanced > 0
end

@testset "calc_δ² analytic value" begin
    # Balanced two groups, means [0, d], r2=0:
    # μ_tilde = d/2, σ²_delta = (d/2)² = d²/4, σ²_error = σ²_Y → δ² = d²/(4σ²_Y)
    d = 1.0
    σ²_Y = 4.0
    @test isapprox(calc_δ²([10, 10], [0.0, d], σ²_Y, 0.0), d^2 / 4 / σ²_Y; atol=1e-12)

    # Higher r2 reduces σ²_error → larger δ²
    low_r2 = calc_δ²([10, 10, 10], [0.0, 1.0, 2.0], 10.0, 0.1)
    high_r2 = calc_δ²([10, 10, 10], [0.0, 1.0, 2.0], 10.0, 0.9)
    @test high_r2 > low_r2
end

@testset "ANCOVA power at null effect equals alpha" begin
    for α in [0.01, 0.05, 0.10]
        p = calc_power_ancova([20, 20, 20], 0.0, 2, α)
        @test isapprox(p, α; atol=1e-4)
    end
end

@testset "ANCOVA power supports zero covariates" begin
    n_per_group = [20, 20, 20]
    δ² = 0.2
    α = 0.05
    N_T = sum(n_per_group)
    df1 = length(n_per_group) - 1
    df2 = N_T - length(n_per_group)
    Fcrit = quantile(FDist(df1, df2), 1 - α)
    expected = 1 - cdf(NoncentralF(df1, df2, N_T * δ²), Fcrit)

    @test isapprox(calc_power_ancova(n_per_group, δ², 0, α), expected; atol=1e-12)
    @test isapprox(calc_power_ancova(n_per_group, 0.0, 0, α), α; atol=1e-12)
end

@testset "ANCOVA power monotonicity" begin
    @test calc_power_ancova([30, 30, 30], 0.2, 2, 0.05) >
          calc_power_ancova([15, 15, 15], 0.2, 2, 0.05)
    @test calc_power_ancova([20, 20, 20], 0.4, 2, 0.05) >
          calc_power_ancova([20, 20, 20], 0.1, 2, 0.05)
    @test calc_power_ancova([20, 20, 20], 0.2, 2, 0.10) >
          calc_power_ancova([20, 20, 20], 0.2, 2, 0.01)
    # At fixed δ², each additional covariate costs one degree of freedom.
    @test calc_power_ancova([20, 20, 20], 0.2, 1, 0.05) >
          calc_power_ancova([20, 20, 20], 0.2, 5, 0.05)
end

@testset "ANCOVA integration methods agree" begin
    p_simpson = calc_power_ancova_simpson([20, 20, 20], 0.1, 2, 0.05)
    p_quadgk = calc_power_ancova([20, 20, 20], 0.1, 2, 0.05)

    @test isapprox(p_simpson, p_quadgk; rtol=5e-4)

    ## As v = N_T - G - P grows, the Beta((v+1)/2, P/2) weight concentrates near b = 1.
    ## At n = 600 its SD is about 1e-3, only twice the grid spacing of 5e-4.
    ## Both Simpson implementations lose accuracy for P = 2 or 3 within the study's
    ## parameter range. P = 1 uses an endpoint substitution and larger P gives a
    ## broader density. Adaptive quadrature resolves the narrow peak.
    ns = (100, 200, 400, 600)
    simpson_by_n = [calc_power_ancova_simpson(4, n, 0.05, 3, 0.05) for n in ns]
    quadgk_by_n = [calc_power_ancova(4, n, 0.05, 3, 0.05) for n in ns]

    # Power increases with n. The fixed grid gives the surrogate a spurious decline
    # from 0.9950 at n = 200 to 0.9850 at n = 400 and 0.9704 at n = 600.
    @test issorted(quadgk_by_n)
    @test !issorted(simpson_by_n)

    @test isapprox(quadgk_by_n[end], 1.0; atol=1e-6)
    @test 0.02 < abs(simpson_by_n[end] - quadgk_by_n[end]) < 0.05

    # The fixed grid misses mass near b = 1, so its error is one-sided.
    @test all(simpson_by_n .<= quadgk_by_n .+ 1e-8)
end

@testset "ANCOVA Simpson handles one-covariate endpoint singularity" begin
    p_simpson = calc_power_ancova_simpson(2, 10, 100.0, 1, 1e-8)
    p_quadgk = calc_power_ancova(2, 10, 100.0, 1, 1e-8)

    @test 0.0 <= p_simpson <= 1.0
    @test isapprox(p_simpson, p_quadgk; atol=1e-7)
    @test isapprox(
        calc_power_ancova_simpson([2, 2], 0.0, 1, 0.05),
        0.05;
        atol=1e-10
    )

    @test isapprox(
        calc_power_ancova_simpson([500, 500, 500], calc_δ²([500, 500, 500], [410.0, 450.0, 490.0], 10000.0, 0.81), 7, 0.05),
        calc_power_ancova([500, 500, 500], calc_δ²([500, 500, 500], [410.0, 450.0, 490.0], 10000.0, 0.81), 7, 0.05),
        atol=1e-4)

end

@testset "group_means has mean 0 and variance δ²" begin
    for G in 2:8, δ² in (0.0, 0.005, 0.2)
        μ = group_means(δ², G)
        @test isapprox(mean(μ), 0.0; atol=1e-12)
        @test isapprox(mean(abs2, μ), δ²; atol=1e-12)
    end
    @test group_means(0.25, 2) ≈ [-0.5, 0.5]
end

@testset "ancova_p_value reproduces R's ANCOVA" begin
    # Match the draw order in ancova_simulated_data.csv, used by ancova_power.R.
    rng = Random.Xoshiro(1234)
    group = repeat(1:3, inner=20)
    covariates = zeros(60, 2)
    for g in 1:3, p in 1:2
        covariates[(g - 1) * 20 .+ (1:20), p] = rand(rng, Normal(0.0, 1.3), 20)
    end
    y = [0.0, 0.5, 1.0][group] .+ covariates * [0.5, 0.3] .+ rand(rng, Normal(0.0, 1.0), 60)
    @test round(ancova_p_value(y, group, covariates), digits=5) == 0.01779
end

@testset "ancova_p_value ignores the covariates' effect and the scale" begin
    rng = Random.Xoshiro(7)
    group = repeat(1:4, inner=15)
    covariates = randn(rng, 60, 3)
    y = [0.0, 0.2, 0.4, 0.6][group] .+ randn(rng, 60)
    p = ancova_p_value(y, group, covariates)
    @test ancova_p_value(y .+ covariates * [0.5, -1.0, 2.0], group, covariates) ≈ p rtol = 1e-8
    @test ancova_p_value(3.0 .* y, group, 1.3 .* covariates) ≈ p rtol = 1e-8
end

@testset "calc_power_ancova_simulated matches the analytical power" begin
    # Within 4 Monte Carlo SEs of the analytical power (the SE at p = 0.5 bounds it).
    n_reps = 100_000
    power = calc_power_ancova_simulated(n_reps, 3, 20, 0.1, 2, 0.05; rng=Random.Xoshiro(1234))
    @test isapprox(power, calc_power_ancova([20, 20, 20], 0.1, 2, 0.05); atol=4 * sqrt(0.25 / n_reps))
end

@testset "Deterministic power_ancova y-function matches its scalar kernel" begin
    X_ancova = [3.0 20.0 0.1 2.0 0.05; 3.0 31.0 0.2 3.0 0.01]
    X_ancova_vec = [
        PowerAncovaInput(Int(X_ancova[i, 1]), Int(X_ancova[i, 2]), X_ancova[i, 3], Int(X_ancova[i, 4]), X_ancova[i, 5])
        for i in 1:size(X_ancova, 1)
    ]

    @test outcome.(power_ancova(:analytical).(X_ancova_vec)) ==
          calc_power_ancova.([3, 3], [20, 31], X_ancova[:, 3], [2, 3], X_ancova[:, 5])

    analytical = power_ancova(:analytical).(X_ancova_vec)
    @test all(o -> o.reps === nothing, analytical)
    @test known_noise_var(analytical) === nothing
end

@testset "power_ancova(:simulated) records the reps behind each estimate" begin
    X_ancova_vec = [
        PowerAncovaInput(3, 20, 0.1, 2, 0.05),
        PowerAncovaInput(3, 31, 0.2, 3, 0.01),
    ]
    n_reps = 200
    outputs = power_ancova(:simulated; n_reps=n_reps).(X_ancova_vec; rng=Random.Xoshiro(3))

    @test all(o -> o.reps == n_reps, outputs)
    @test known_noise_var(outputs) == power_noise_var.(outcome.(outputs), n_reps)

    unreported = power_ancova(:simulated; n_reps=n_reps, known_noise=false).(X_ancova_vec; rng=Random.Xoshiro(3))
    @test outcome.(unreported) == outcome.(outputs)
    @test known_noise_var(unreported) === nothing
end

@testset "power_ancova factory rejects bad variants and misplaced n_reps" begin
    @test_throws ArgumentError power_ancova(:nonsense)
    # :jump/:hole are t-test only
    @test_throws ArgumentError power_ancova(:jump)
    @test_throws ArgumentError power_ancova(:simulated)
    @test_throws ArgumentError power_ancova(:analytical; n_reps=100)
end

@testset "power_ancova(:simulated) matches the scalar implementation" begin
    X = [3 20 0.1 2 0.05; 3 31 0.2 3 0.01]
    n_reps = 200
    f = power_ancova(:simulated; n_reps=n_reps)

    X_vec = [
        PowerAncovaInput(Int(X[i, 1]), Int(X[i, 2]), X[i, 3], Int(X[i, 4]), X[i, 5])
        for i in 1:size(X, 1)
    ]
    result = outcome.(f.(X_vec; rng=Random.Xoshiro(42)))

    @test length(result) == 2
    @test all(0.0 .<= result .<= 1.0)

    expected = calc_power_ancova_simulated.(
        n_reps, [3, 3], [20, 31], X[:, 3], [2, 3], X[:, 5];
        rng=Random.Xoshiro(42),
    )
    @test result == expected
end
