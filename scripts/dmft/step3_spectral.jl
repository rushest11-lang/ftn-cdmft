# scripts/dmft/step3_spectral.jl
#
# Usage: julia --project=. scripts/dmft/step3_spectral.jl --config configs/dmft_config_example.toml --iteration 1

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

using FTNCDMFT.GreensFunction
using FTNCDMFT.Bath
using FTNCDMFT.ComplexTimeSolver


println("[Step 3] Spectral + bath update — iteration $iteration")
converged, δ = run_step3(config, iteration, GreensFunction, Bath)
println("[Step 3] Done. converged=$converged, δ=$δ")

# Plotting (optional)
plot_cfg = get(config, "plotting", Dict())
if get(plot_cfg, "enabled", false)
    println("[Step 3] Generating plots...")
    using FTNCDMFT.DMFTPlots
    DMFTPlots.plot_iteration(config, iteration)
end
