using SimulationStrategies

length(ARGS) == 2 || (length(ARGS) == 3 && ARGS[3] == "sobol") ||
    error("Usage: julia build_test_sets.jl <Example> <array_task_id> [sobol]")
example_name = ARGS[1]
example = load_example(joinpath(@__DIR__, "examples", "$example_name.jl"))
build = length(ARGS) == 3 ? build_sobol_reference : build_prebuilt_test_set
build(datadir(example_name), example, parse(Int, ARGS[2]))
