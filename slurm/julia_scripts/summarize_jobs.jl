using SimulationStrategies

length(ARGS) == 1 || error("Usage: julia summarize_jobs.jl <Example>")
summarize_results(datadir(ARGS[1]))
