using SimulationStrategies

length(ARGS) in (1, 2) || error("Usage: julia next_batch.jl <Example> [max_running]")
example_name = ARGS[1]
example = load_example(joinpath(@__DIR__, "examples", "$example_name.jl"))
kwargs = length(ARGS) == 2 ? (; max_running=parse(Int, ARGS[2])) : (;)
next_batch(datadir(example_name), example; kwargs...)
