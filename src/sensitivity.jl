"""
    SobolIndices

Store first-order (`S1`) and total (`ST`) indices in factor order. The upper triangle of
`S2` contains pairwise interactions. `n_samples` counts points per Sobol matrix for
[`compute_sobol_indices`](@ref) or grid cells for [`anova_sobol_indices`](@ref).
"""
struct SobolIndices
    factors::Vector{Symbol}
    S1::Vector{Float64}
    ST::Vector{Float64}
    S2::Matrix{Float64}
    n_samples::Int
end

"""
    DEFAULT_SOBOL_SAMPLES

Default number of points per Sobol matrix.
"""
const DEFAULT_SOBOL_SAMPLES = 2^14

"""
    SobolConfig(config::StudyConfig; n_samples=DEFAULT_SOBOL_SAMPLES)

Each call to `compute_sobol_indices` copies the design's Sobol seed. Using the same
points for surrogates and reference reduces quasi-Monte Carlo error in their
differences. The study reports no separate uncertainty estimate for each index.
"""
struct SobolConfig
    lower_bounds::SimulationInput
    upper_bounds::SimulationInput
    n_samples::Int
    seed::Xoshiro
end

SobolConfig(config::StudyConfig; n_samples::Int=DEFAULT_SOBOL_SAMPLES) =
    SobolConfig(config.lower_bounds, config.upper_bounds, n_samples, rng_purpose(config.master_seed, 4))

"""
    compute_sobol_indices(f, config::StudyConfig, n_sobol_samples, rng) -> SobolIndices
    compute_sobol_indices(f, lower_bounds, upper_bounds, n_sobol_samples, rng)
    compute_sobol_indices(f, sobol::SobolConfig)

Estimate indices for a reference function or surrogate `f` that maps a vector of inputs to a
`Vector{Float64}`. For `p` factors, the Owen-scrambled Sobol design evaluates
`n_sobol_samples * (2p + 2)` points. Use a power of two for `n_sobol_samples`.
See `inputs_from_unit_cube` in doe.jl for the treatment of integer factors.

The estimators are Saltelli's (b) for `S1`, Jansen's for `ST` (preregistration, "Performance
Measures") and Saltelli's (2002) for `S2`.
"""
compute_sobol_indices(f, config::StudyConfig, n_sobol_samples::Int, rng::AbstractRNG) =
    compute_sobol_indices(f, config.lower_bounds, config.upper_bounds, n_sobol_samples, rng)

compute_sobol_indices(f, sobol::SobolConfig) =
    compute_sobol_indices(f, sobol.lower_bounds, sobol.upper_bounds, sobol.n_samples, copy(sobol.seed))

function compute_sobol_indices(f, lower_bounds::SimulationInput, upper_bounds::SimulationInput,
                               n_sobol_samples::Int, rng::AbstractRNG)
    T = typeof(lower_bounds)
    p = fieldcount(T)

    # A single scrambled draw in 2p dimensions supplies matrices A and B.
    sampler = SobolSample(R=OwenScramble(base=2, pad=32, rng=rng))
    AB = QuasiMonteCarlo.sample(n_sobol_samples, 2p, sampler)
    A, B = AB[1:p, :], AB[(p + 1):end, :]

    # `gsa` passes points in columns. `inputs_from_unit_cube` expects rows.
    g(U::AbstractMatrix) = f(inputs_from_unit_cube(permutedims(U), lower_bounds, upper_bounds))
    g(u::AbstractVector) = only(g(reshape(u, :, 1)))

    sobol_method = Sobol(order=[0, 1, 2])
    res = gsa(g, sobol_method, A, B; Ei_estimator=:Jansen1999, batch=true)

    return SobolIndices(
        collect(fieldnames(T)),
        vec(res.S1), vec(res.ST), Matrix{Float64}(res.S2),
        n_sobol_samples,
    )
end

"""
    anova_sobol_indices(inputs, y) -> SobolIndices

Compute exact Sobol indices for the discrete uniform distribution on a balanced factorial
grid. ANOVA η² gives the main effects (`S1`) and two-way interactions (`S2`). A factor's
total effect (`ST`) is one minus the R² of the model containing all terms that omit it.
Incomplete or unbalanced grids raise an `ArgumentError`.
"""
function anova_sobol_indices(inputs::AbstractVector{<:SimulationInput}, y::AbstractVector{<:Real})
    isempty(inputs) && throw(ArgumentError("inputs is empty"))
    T = typeof(first(inputs))   # the vector's eltype may be the abstract SimulationInput
    factors = collect(fieldnames(T))
    df = DataFrame(:y => Float64.(y))
    for f in factors
        df[!, f] = getfield.(inputs, f)
    end
    n_levels = [length(unique(df[!, f])) for f in factors]
    prod(n_levels) == nrow(df) == nrow(unique(df, factors)) || throw(ArgumentError(
        "inputs are not a balanced full grid (levels per factor: $n_levels, rows: $(nrow(df)))"))

    p = length(factors)
    S1 = [_grid_r2(df, [f]) for f in factors]
    ST = [1 - _grid_r2(df, setdiff(factors, [f])) for f in factors]
    S2 = zeros(p, p)
    for i in 1:p, j in (i + 1):p
        S2[i, j] = _grid_r2(df, [factors[i], factors[j]]) - S1[i] - S1[j]
    end
    return SobolIndices(factors, S1, ST, S2, nrow(df))
end

# On a balanced grid the fitted values are cell means, so their variance divided by
# total variance gives R². Equal cell weights make the choice of sums of squares immaterial.
function _grid_r2(df::DataFrame, factors::AbstractVector{Symbol})
    isempty(factors) && return 0.0
    cell_means = combine(groupby(df, factors), :y => mean => :m).m
    return var(cell_means; corrected=false) / var(df.y; corrected=false)
end
