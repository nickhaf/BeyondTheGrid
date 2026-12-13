# Apptainer builds this sysimage during %post. Include the packages used by
# run_single_job.jl, the example files and the smoke test.

using Pkg, PackageCompiler

project = "/opt/project"
packages = [
    # Loading the package from the sysimage avoids rebuilding CPU-specific
    # caches on a read-only filesystem.
    :SimulationStrategies,
    :JLD2, :KernelFunctions, :Random,                            # the example files and the smoke test
    :Reexport, :LinearAlgebra, :Statistics, :DataFrames,          # SimulationStrategies.jl
    :Distributions,
    :ParameterHandling, :AbstractGPs,
    :Optim, :Zygote, :StaticArrays, :QuadGK, :Distributed,
    :StatsBase,                                                         # src/examples/correlation.jl
]

@info "Building sysimage for: $(join(packages, ", "))"

create_sysimage(
    packages;
    sysimage_path              = "/usr/local/share/julia/sys.so",
    precompile_execution_file  = "/precompile_exec.jl",   # copied to / by the sysimage .def
    project                    = project,
    cpu_target                 = "generic",   # maximise portability across cluster nodes
    # The build ran out of memory on a 16 GB WSL2 VM during incremental
    # compilation. The heap hint triggers earlier garbage collection.
    sysimage_build_args        = `--heap-size-hint=10G`,
)

@info "Sysimage written to /usr/local/share/julia/sys.so"
