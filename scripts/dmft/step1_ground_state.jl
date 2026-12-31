# scripts/dmft/step1_ground_state.jl
#
# Usage: julia --project=. scripts/dmft/step1_ground_state.jl --config configs/dmft_config_example.toml --iteration 1

using TOML

function parse_args()
    config_path = ""
    iteration = 0
    i = 1
    while i <= length(ARGS)
        if ARGS[i] == "--config"
            config_path = ARGS[i+1]
            i += 2
        elseif ARGS[i] == "--iteration"
            iteration = parse(Int, ARGS[i+1])
            i += 2
        else
            i += 1
        end
    end
    @assert !isempty(config_path) "Must specify --config"
    @assert iteration > 0 "Must specify --iteration > 0"
    return config_path, iteration
end

config_path, iteration = parse_args()
config = TOML.parsefile(config_path)

# Load modules
using FTNCDMFT.ForkTensorNetworks
using FTNCDMFT.AndersonImpurityModel
using FTNCDMFT.Bath

using LinearAlgebra

# Try loading MKL (silently falls back to OpenBLAS if not installed)
try using MKL; println("[Step 1] Using MKL BLAS") catch; end

# Block sparse threading (set ITENSORS_THREADED_BLOCKSPARSE=1 to enable)
if get(ENV, "ITENSORS_THREADED_BLOCKSPARSE", "") == "1"
    using ITensors
    BLAS.set_num_threads(1)
    try ITensors.Strided.disable_threads() catch end
    try NDTensors.Strided.disable_threads() catch end
    ITensors.enable_threaded_blocksparse()
    println("[Step 1] Threaded block sparse enabled ($(Threads.nthreads()) threads, BLAS=1)")
end

using FTNCDMFT.ComplexTimeSolver

println("[Step 1] Ground state — iteration $iteration")
E₀, filling = run_step1(config, iteration, ForkTensorNetworks, AndersonImpurityModel, Bath)
println("[Step 1] Done. E₀ = $E₀")
