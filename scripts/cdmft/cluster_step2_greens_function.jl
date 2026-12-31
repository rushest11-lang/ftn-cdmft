# scripts/cdmft/cluster_step2_greens_function.jl
#
# Matrix Green's function for 2-orbital 2-site cluster AIM.
# Each run computes one column j of G_{ij}(t) of one arm, for the greater or the lesser function.
#
# Usage:
#   julia --project=. scripts/cdmft/cluster_step2_greens_function.jl --config configs/cdmft_config_example.toml --iteration 1 --arm 1 --site_j 1 --type greater
#   julia --project=. scripts/cdmft/cluster_step2_greens_function.jl --config configs/cdmft_config_example.toml --iteration 1 --all

using TOML, Printf

function parse_args()
    config_path = ""
    iteration = 0
    arm_x = 0
    site_j = 0
    gf_type = ""
    run_all = false
    i = 1
    while i <= length(ARGS)
        if ARGS[i] == "--config"
            config_path = ARGS[i+1]
            i += 2
        elseif ARGS[i] == "--iteration"
            iteration = parse(Int, ARGS[i+1])
            i += 2
        elseif ARGS[i] == "--arm"
            arm_x = parse(Int, ARGS[i+1])
            i += 2
        elseif ARGS[i] == "--site_j"
            site_j = parse(Int, ARGS[i+1])
            i += 2
        elseif ARGS[i] == "--type"
            gf_type = ARGS[i+1]
            i += 2
        elseif ARGS[i] == "--all"
            run_all = true
            i += 1
        else
            i += 1
        end
    end
    @assert !isempty(config_path) "Must specify --config"
    @assert iteration > 0 "Must specify --iteration > 0"
    if !run_all
        @assert arm_x > 0 "Must specify --arm or --all"
        @assert site_j in (1, 2) "Must specify --site_j 1|2"
        @assert gf_type in ("greater", "lesser") "Must specify --type greater|lesser"
    end
    return config_path, iteration, arm_x, site_j, gf_type, run_all
end

config_path, iteration, arm_x, site_j, gf_type, run_all = parse_args()
config = TOML.parsefile(config_path)

# Load modules
using FTNCDMFT.ForkTensorNetworks
using FTNCDMFT.ClusterAndersonImpurityModel
using FTNCDMFT.GreensFunction

using LinearAlgebra

# Try loading MKL
try using MKL; println("[Cluster Step 2] Using MKL BLAS") catch; end

# Block sparse threading
if get(ENV, "ITENSORS_THREADED_BLOCKSPARSE", "") == "1"
    using ITensors
    BLAS.set_num_threads(1)
    try ITensors.Strided.disable_threads() catch end
    try NDTensors.Strided.disable_threads() catch end
    ITensors.enable_threaded_blocksparse()
    println("[Cluster Step 2] Threaded block sparse enabled ($(Threads.nthreads()) threads, BLAS=1)")
end

# ── Build run list ──

function build_run_list(config)
    model = config["model"]
    solver_cfg = config["solver"]
    N_orb = model["N_orb"]
    ph_symmetric = get(solver_cfg, "ph_symmetric", false)
    spin_symmetric = get(solver_cfg, "spin_symmetric", false)
    orbital_symmetric = get(solver_cfg, "orbital_symmetric", false)

    runs = NamedTuple{(:arm_x, :site_j, :direction), Tuple{Int, Int, String}}[]
    orb_range = orbital_symmetric ? [1] : 1:N_orb
    spin_range = spin_symmetric ? [1] : [1, 2]

    for orb in orb_range
        for spin_idx in spin_range
            arm_x = 2 * (orb - 1) + spin_idx
            for sj in [1, 2]
                push!(runs, (arm_x=arm_x, site_j=sj, direction="greater"))
                if !ph_symmetric
                    push!(runs, (arm_x=arm_x, site_j=sj, direction="lesser"))
                end
            end
        end
    end
    return runs
end

# ── Single run ──

function run_single(config, iteration, arm_x, site_j, direction)
    work_dir = config["paths"]["work_dir"]
    iter_dir = joinpath(work_dir, "iter$(iteration)")

    # Load ground state
    h5file = joinpath(iter_dir, "ground_state.h5")
    ψ_gs = load_ftns(h5file)
    H = load_ftno(h5file)
    E₀ = parse(Float64, readline(joinpath(iter_dir, "energy.dat")))

    solver_cfg = config["solver"]
    tdvp_cfg = config["tdvp"]
    α = get(solver_cfg, "theta", 0.2)
    δt = tdvp_cfg["dt"]
    max_step = tdvp_cfg["max_step"]

    ftn = (
        TDVP=TDVP,
        TDVPParams=TDVPParams,
        (run_tdvp!)=run_tdvp!,
        overlap=overlap_ftn,
        (apply_ops!)=applying_local_operators!,
        norm=norm_ftn,
        (normalize!)=normalize_ftn!,
    )

    tdvp_params = TDVPParams(;
        χˣ=tdvp_cfg["chi_x"], χʸ=tdvp_cfg["chi_y"],
        method=Symbol(get(tdvp_cfg, "method", "hybrid")),
        δt=δt, Ncut=get(tdvp_cfg, "Ncut", 10),
        subspace_expansion=Symbol(get(tdvp_cfg, "subspace_expansion", "none")),
        δ=get(tdvp_cfg, "delta", 0.1),
        verb_level=get(tdvp_cfg, "verb_level", 1),
        energy_shift=E₀
    )

    site_coord = (arm_x, 1)
    op_cr = (site_j == 1) ? "d1†" : "D2†"
    op_an = (site_j == 1) ? "d1" : "D2"
    overlap_ops_cr = ["d1†", "D2†"]
    overlap_ops_an = ["d1", "D2"]

    orb = (arm_x + 1) ÷ 2
    spin = isodd(arm_x) ? "↑" : "↓"
    @printf("[Cluster Step 2] G^%s orb=%d %s site_j=%d (arm=%d)\n",
        direction, orb, spin, site_j, arm_x)

    if direction == "greater"
        t_grid, G_mat, S_hist, χx_hist, χy_hist = compute_greater(
            ftn, H, ψ_gs, E₀, site_coord, tdvp_params;
            α=α, max_step=max_step,
            op_create=op_cr, overlap_ops=overlap_ops_cr)
    else
        t_grid, G_mat, S_hist, χx_hist, χy_hist = compute_lesser(
            ftn, H, ψ_gs, E₀, site_coord, tdvp_params;
            α=α, max_step=max_step,
            op_annihilate=op_an, overlap_ops=overlap_ops_an)
    end

    @printf("    max S: %.4f, max χˣ: %d, max χʸ: %d\n",
        maximum(S_hist), maximum(χx_hist), maximum(χy_hist))

    # Save — G_mat is (2, N_steps): rows = overlap site i, columns = time
    outfile = joinpath(iter_dir, "G_$(direction)_arm$(arm_x)_site$(site_j).dat")
    open(outfile, "w") do f
        @printf(f, "# t  Re[G_1j]  Im[G_1j]  Re[G_2j]  Im[G_2j]  max_S  χˣ  χʸ\n")
        for k in eachindex(t_grid)
            @printf(f, "%.12f  %.15e  %.15e  %.15e  %.15e  %.4f  %d  %d\n",
                t_grid[k], real(G_mat[1,k]), imag(G_mat[1,k]),
                real(G_mat[2,k]), imag(G_mat[2,k]),
                S_hist[k], χx_hist[k], χy_hist[k])
        end
    end
    println("    Saved: $outfile")
end

# ── Main ──

println("[Cluster Step 2] Matrix Green's function — iteration $iteration")

if run_all
    runs = build_run_list(config)
    println("  Total runs: $(length(runs))")
    for (idx, r) in enumerate(runs)
        println("\n--- Run $idx / $(length(runs)) ---")
        run_single(config, iteration, r.arm_x, r.site_j, r.direction)
    end
else
    run_single(config, iteration, arm_x, site_j, gf_type)
end

println("[Cluster Step 2] Done.")
