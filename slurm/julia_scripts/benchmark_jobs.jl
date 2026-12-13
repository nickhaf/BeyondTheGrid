using SimulationStrategies

length(ARGS) == 1 || error("Usage: sacct ... | julia benchmark_jobs.jl <Example>")
summarize_benchmark(datadir(ARGS[1]), stdin)
