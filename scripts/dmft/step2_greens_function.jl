# scripts/dmft/step2_greens_function.jl
#
# Usage: julia --project=. scripts/dmft/step2_greens_function.jl --config configs/dmft_config_example.toml --iteration 1 --site 1 --type greater

using TOML

function parse_args()
    config_path = ""
    iteration = 0
    site = 0
    gf_type = ""
    i = 1
    while i <= length(ARGS)
        if ARGS[i] == "--config"
            config_path = ARGS[i+1]
            i += 2
        elseif ARGS[i] == "--iteration"
            iteration = parse(Int, ARGS[i+1])
            i += 2
        elseif ARGS[i] == "--site"
            site = parse(Int, ARGS[i+1])
            i += 2
        elseif ARGS[i] == "--type"
            gf_type = ARGS[i+1]
            i += 2
        else
            i += 1
        end
    end
    @assert !isempty(config_path) "Must specify --config"
    @assert iteration > 0 "Must specify --iteration > 0"
    @assert site > 0 "Must specify --site > 0"
    @assert gf_type in ("greater", "lesser") "Must specify --type greater|lesser"
    return config_path, iteration, site, gf_type
end

config_path, iteration, site, gf_type = parse_args()
config = TOML.parsefile(config_path)

using FTNCDMFT.ForkTensorNetworks
using FTNCDMFT.GreensFunction
using FTNCDMFT.ComplexTimeSolver

using LinearAlgebra

# Try loading MKL (silently falls back to OpenBLAS if not installed)
try using MKL; println("[Step 2] Using MKL BLAS") catch; end

# Block sparse threading (set ITENSORS_THREADED_BLOCKSPARSE=1 to enable)
if get(ENV, "ITENSORS_THREADED_BLOCKSPARSE", "") == "1"
    using ITensors
    BLAS.set_num_threads(1)
    try ITensors.Strided.disable_threads() catch end
    try NDTensors.Strided.disable_threads() catch end
    ITensors.enable_threaded_blocksparse()
    println("[Step 2] Threaded block sparse enabled ($(Threads.nthreads()) threads, BLAS=1)")
end

println("[Step 2] G^$(gf_type) site=$site — iteration $iteration")
run_step2(config, iteration, site, gf_type, ForkTensorNetworks, GreensFunction)
println("[Step 2] Done.")
