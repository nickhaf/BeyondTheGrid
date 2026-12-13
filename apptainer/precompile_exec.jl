## During the image build, precompile each example's fits for each combination
## of input type and y_kind. This saves jobs the initial Zygote and Flux
## compilation cost. test/precompile_exec_test.jl checks the workload.

using SimulationStrategies

examples_dir = joinpath(pkgdir(SimulationStrategies), "slurm", "julia_scripts", "examples")
examples = load_example.(readdir(examples_dir; join=true))

## Load the examples before entering the loop so Julia can call their new methods.
for example in examples
    designs = unique(((config, _),) -> (typeof(config.lower_bounds), config.y_kind), example.designs())
    for (design, truth) in designs
        config = StudyConfig(design; n_per_dim=2:2, n_training_runs=1, n_test_points=2)
        test_truth = truth isa Symbol ? ((x; rng) -> example.test_sets[truth].truth(x; rng)[truth]) : truth
        test_data = build_test_data(config, config.n_test_points, test_truth)
        for job in build_job_list(config)   # one per DOE
            training_data = build_training_data_per_job(job, config, job_y_function(example.y_factory, job, config))
            job.DOE === :random || continue
            ## Eight random points exercise the fit without the cost of the full
            ## Sobol grid. Its first eight points would leave some factors constant.
            tiny_data = SimulationData(training_data.X[1:8], training_data.Y[1:8], job)
            for fit_config in example.fit_configs(tiny_data)
                fit_and_evaluate(tiny_data, test_data, fit_config; sobol=SobolConfig(config; n_samples=2^4))
            end
        end
    end
end
