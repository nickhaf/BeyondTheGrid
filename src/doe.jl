"""
Sampling designs accepted by `StudyConfig`.
"""
const DOE_TYPES = (:grid_even, :grid_uneven, :random, :lhs)

"""
    build_doe(DOE_type, rng, lower_bounds, upper_bounds, n_per_dim) -> Vector{T}

Generate `n_per_dim^p` points for any design in `DOE_TYPES`, where `p` is the number
of fields in `T`. This matches training sizes across designs.
"""
function build_doe(DOE_type::Symbol, rng::Random.AbstractRNG, lower_bounds::T, upper_bounds::T, n_per_dim::Int) where T<:SimulationInput
    if DOE_type == :grid_even
        return build_grid_doe(rng, lower_bounds, upper_bounds, n_per_dim; even_spacing=true)
    elseif DOE_type == :grid_uneven
        return build_grid_doe(rng, lower_bounds, upper_bounds, n_per_dim; even_spacing=false)
    elseif DOE_type == :random
        return build_random_doe(rng, lower_bounds, upper_bounds, n_per_dim^fieldcount(T))
    else   # :lhs, the last of DOE_TYPES: StudyConfig rejects any other name
        return build_lhs_doe(rng, lower_bounds, upper_bounds, n_per_dim^fieldcount(T))
    end
end

function box(lower_bounds::T, upper_bounds::T) where {T<:SimulationInput}
    lb = [float(getfield(lower_bounds, i)) for i in 1:fieldcount(T)]
    ub = [float(getfield(upper_bounds, i)) for i in 1:fieldcount(T)]
    return lb, ub
end

integer_fields(::Type{T}) where {T<:SimulationInput} = findall(i -> fieldtype(T, i) <: Integer, 1:fieldcount(T))


convert_field(::Type{F}, v) where {F<:Integer} = round(F, v)
convert_field(::Type{F}, v) where {F}          = convert(F, v)

to_input(::Type{T}, values) where {T<:SimulationInput} =
    T(map(convert_field, fieldtypes(T), Tuple(values))...)

inputs_from_matrix(::Type{T}, X::AbstractMatrix) where {T<:SimulationInput} =
    [to_input(T, row) for row in eachrow(X)]


function _integer_grid_levels(rng::Random.AbstractRNG, lo::Integer, up::Integer, n_per_dim::Int)
    interior = (lo + 1):(up - 1)
    picked = interior[randperm(rng, length(interior))[1:(n_per_dim - 2)]]
    return [lo; sort(picked); up]
end

"""
    build_grid_doe(rng, lower_bounds, upper_bounds, n_per_dim; even_spacing=true) -> Vector{T}

Build a full factorial grid with `n_per_dim` levels per factor, including both
endpoints. The default (`:grid_even`) spaces levels evenly before rounding integer
factors. With `even_spacing=false` (`:grid_uneven`), draw interior levels uniformly,
without replacement for integer factors to avoid duplicate grid points.
"""
function build_grid_doe(rng::Random.AbstractRNG, lower_bounds::T, upper_bounds::T, n_per_dim::Int; even_spacing::Bool=true) where T<:SimulationInput
    p = fieldcount(T)

    lb, ub = box(lower_bounds, upper_bounds)
    coords = Vector{Vector{Float64}}(undef, p)

    for i in 1:p
        lo, up = lb[i], ub[i]

        if even_spacing
            coords[i] = collect(range(lo, up; length = n_per_dim))
        elseif fieldtype(T, i) <: Integer
            coords[i] = Float64.(_integer_grid_levels(rng, Int(lo), Int(up), n_per_dim))
        else
            interior = lo .+ (up - lo) .* rand(rng, n_per_dim - 2)
            coords[i] = [lo; sort(interior); up]
        end
    end

    # Rounding cannot merge even levels because `check_design` keeps them at least one unit apart.
    return vec([to_input(T, point) for point in Iterators.product(coords...)])
end

"""
    build_random_doe(rng, lower_bounds, upper_bounds, n_total) -> Vector{T}

Draw `n_total` independent uniform points within the bounds.
"""
function build_random_doe(rng::Random.AbstractRNG, lower_bounds::T, upper_bounds::T, n_total::Int) where T<:SimulationInput
    U = rand(rng, n_total, fieldcount(T))
    return inputs_from_unit_cube(U, lower_bounds, upper_bounds)
end

"""
    build_lhs_doe(rng, lower_bounds, upper_bounds, n_total) -> Vector{T}

Generate a Latin hypercube with `QuasiMonteCarlo.LatinHypercubeSample`.
Each column permutes the `n_total` stratum midpoints without jitter.
"""
function build_lhs_doe(rng::Random.AbstractRNG, lower_bounds::T, upper_bounds::T, n_total::Int) where T<:SimulationInput
    U = permutedims(QuasiMonteCarlo.sample(n_total, fieldcount(T), LatinHypercubeSample(rng)))
    return inputs_from_unit_cube(U, lower_bounds, upper_bounds)
end

# Random, Latin hypercube and Sobol samples use the same mapping from the unit cube.
# Equal-width bins give integer endpoints the same weight as interior levels.
# Rounding continuous coordinates would halve the endpoints' weight.

function inputs_from_unit_cube(U::AbstractMatrix, lower_bounds::T, upper_bounds::T) where T<:SimulationInput
    lb, ub = box(lower_bounds, upper_bounds)
    X = (ub .- lb)' .* U .+ lb' ## Linear scaling for continuous factors.

    for j in integer_fields(T)
        m = ub[j] - lb[j] + 1 ## Include both endpoints.
        X[:, j] .= lb[j] .+ min.(floor.(m .* U[:, j]), m - 1) ## Include u = 1 in the last bin.
    end
    return inputs_from_matrix(T, X)
end
