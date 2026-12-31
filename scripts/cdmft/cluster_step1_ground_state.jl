# scripts/cdmft/cluster_step1_ground_state.jl
#
# Ground state calculation for 2-orbital 2-site cluster AIM.
# Usage: julia --project=. scripts/cdmft/cluster_step1_ground_state.jl --config configs/cdmft_config_example.toml --iteration 1

using TOML, Printf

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
using FTNCDMFT.ClusterAndersonImpurityModel
using FTNCDMFT.Bath

using LinearAlgebra

# Try loading MKL
try using MKL; println("[Cluster Step 1] Using MKL BLAS") catch; end

# Block sparse threading
if get(ENV, "ITENSORS_THREADED_BLOCKSPARSE", "") == "1"
    using ITensors
    BLAS.set_num_threads(1)
    try ITensors.Strided.disable_threads() catch end
    try NDTensors.Strided.disable_threads() catch end
    ITensors.enable_threaded_blocksparse()
    println("[Cluster Step 1] Threaded block sparse enabled ($(Threads.nthreads()) threads, BLAS=1)")
end

println("[Cluster Step 1] Ground state — iteration $iteration")

# ── Setup ──
work_dir = config["paths"]["work_dir"]
iter_dir = joinpath(work_dir, "iter$(iteration)")
mkpath(iter_dir)

model = config["model"]
N_orb = model["N_orb"]
N_bath = model["N_bath"]
U = model["U"]
J_val = get(model, "J", 0.0)
U′ = get(model, "U_prime", U - 2 * J_val)
t_hop = model["t_cluster"]
D = model["half_bandwidth"]

# ── Bath parameters ──
# εₖ/Vₖ: (4, N_bath+2) — cols 1,2 = impurity sites, 3+ = bath
Lx = 2 * N_orb
bath_file = if iteration == 1
    joinpath(work_dir, "initial_bath.dat")
else
    joinpath(work_dir, "iter$(iteration - 1)", "bath_params.dat")
end

if isfile(bath_file)
    εₖ, Vₖ = load_cluster_bath_params(bath_file, Lx)
else
    # Generate initial bath from Bethe lattice
    Γ = bethe_hybridization(D)
    dmft_cfg = get(config, "dmft", Dict())
    adaptive = get(dmft_cfg, "adaptive_discretization", true)
    ω_range_raw = get(dmft_cfg, "omega_grid_range", 6.0)
    ω_npoints = get(dmft_cfg, "omega_grid_points", 2000)
    # omega_grid_range is an absolute energy; it is not multiplied by D.
    if ω_range_raw isa AbstractVector
        ω_min, ω_max = Float64(ω_range_raw[1]), Float64(ω_range_raw[2])
    else
        ω_min, ω_max = -Float64(ω_range_raw), Float64(ω_range_raw)
    end
    ε_d = get(model, "epsilon_d", -(3U - 5J_val)/2)
    bath_seed = get(model, "bath_seed", "diagonal")
    εₖ, Vₖ = initial_cluster_bath(Γ, ω_min, ω_max;
        N_bath=N_bath, N_orb=N_orb, ε_d=ε_d,
        adaptive=adaptive, ω_npoints=ω_npoints,
        seed_kind=bath_seed)
end

# ── Build cluster AIM ──
ρ_raw = get(model, "rho", 0.5)
ρ = ρ_raw isa AbstractString ? (m = match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", ρ_raw);
    m !== nothing ? parse(Int, m[1]) / parse(Int, m[2]) : parse(Float64, ρ_raw)) : Float64(ρ_raw)

# Bath filling sector for ClusterAndersonImpurityModel: (N_bath_tot, Sz_bath_tot)
# replaces ρ for the bath occupation, while ρ is still forwarded because the
# imp_init="afm" impurity seed is derived from it.
#   N_bath_tot  — total bath electrons over the four arms (x=1 c↑, 2 c↓, 3 d↑, 4 d↓)
#   Sz_bath_tot — total bath magnetization in ħ (half-integer when N_bath_tot is odd)
# If N_bath_tot is not given, the ρ-based filling (4 arms × round(ρ·N_bath)) is used;
# Sz_bath_tot defaults to 0.
Sz_raw = get(model, "Sz_bath_tot", 0.0)
Sz_bath_tot = Sz_raw isa AbstractString ?
    (m = match(r"^\s*([+-]?\d+)\s*/\s*(\d+)\s*$", Sz_raw);
     m !== nothing ? parse(Int, m[1]) / parse(Int, m[2]) : parse(Float64, Sz_raw)) :
    Float64(Sz_raw)
N_bath_tot = get(model, "N_bath_tot", 4 * clamp(round(Int, ρ * N_bath), 0, N_bath))
@printf("    Bath sector: N_bath_tot = %d, Sz_bath_tot = %+.1f\n",
    N_bath_tot, Sz_bath_tot)

model_params = Dict{String,Any}(
    "N_bath" => N_bath,
    "U" => U, "U′" => U′, "J" => J_val, "t" => t_hop,
    "εₖ" => εₖ, "Vₖ" => Vₖ,
    "conserve_qns" => get(model, "conserve_qns", true),
)

Ws, phys_idx, aux_x_idx, aux_y_idx = ftno_cluster_aim_model(model_params)
H = ForkTensorNetworkOperator(Ws, phys_idx, aux_x_idx, aux_y_idx)

imp_init = get(model, "imp_init", "afm")
# Aufbau placement is the default here.
# Set bath_init = "pair_symmetric" (or "sequential") in a config to get the even split.
bath_init = get(model, "bath_init", "aufbau")
Ts, state_aux_x, state_aux_y = ftns_cluster_initial_state(
    phys_idx, N_bath_tot, Sz_bath_tot, ρ;
    conserve_qns=get(model, "conserve_qns", true),
    imp_init=imp_init, bath_init=bath_init)

dmrg_cfg = config["dmrg"]
χˣ = dmrg_cfg["chi_x"]
χʸ = dmrg_cfg["chi_y"]
skip_dmrg = get(dmrg_cfg, "skip", false)

ψ = ForkTensorNetworkState(Ts, phys_idx, state_aux_x, state_aux_y; χˣ=χˣ, χʸ=χʸ)

# ── DMRG ──
if skip_dmrg
    normalize_ftn!(ψ)
    ψ_gs = ψ
    E₀ = real(expectation_value_ftn(ψ_gs, H))
    println("    Skipping DMRG and using the initial state directly.")
else
    dmrg_params = DMRGParams(;
        χˣ=χˣ, χʸ=χʸ,
        χˣ_schedule=[5 => 10, 10 => 20, 15 => 30],
        χʸ_schedule=[5 => 10, 10 => 20, 15 => 30],
        max_iter=get(dmrg_cfg, "max_iter", 80),
        convergence_tol=get(dmrg_cfg, "convergence_tol", 1e-13),
        method=Symbol(get(dmrg_cfg, "method", "hybrid")),
        subspace_expansion=Symbol(get(dmrg_cfg, "subspace_expansion", "cbe_3s")),
        δ=get(dmrg_cfg, "delta", 0.1),
        α=get(dmrg_cfg, "alpha", 0.5),
        α_decay=get(dmrg_cfg, "alpha_decay", 1.0),
        max_3s_sweeps=get(dmrg_cfg, "max_3s_sweeps", 15),
        verbose=get(dmrg_cfg, "verbose", true),
    )
    dmrg = DMRG(dmrg_params)
    E₀, ψ_gs = run_dmrg!(dmrg, H, ψ)
end
@printf("    E₀ = %.10f\n", E₀)

# ── Measure filling ──
println("    Impurity occupation:")
filling = zeros(Float64, Lx, 2)  # (arm, site)
for x in 1:Lx
    n1 = real(expectation_value_ftn(ψ_gs, [(x, 1, "N1")]))
    n2 = real(expectation_value_ftn(ψ_gs, [(x, 1, "N2")]))
    filling[x, 1] = n1
    filling[x, 2] = n2
    orb = (x + 1) ÷ 2
    spin = isodd(x) ? "↑" : "↓"
    @printf("      orb %d %s: ⟨n₁⟩ = %.6f, ⟨n₂⟩ = %.6f, ⟨n_tot⟩ = %.6f\n",
        orb, spin, n1, n2, n1 + n2)
end

# Measure the total quantum-number sector by summing ⟨N⟩ over all bath sites.
# Arm convention: odd x = up (1 c↑, 3 d↑), even x = down (2 c↓, 4 d↓); Sz = ½(Σ_up − Σ_dn).
N_imp_arm = [filling[x, 1] + filling[x, 2] for x in 1:Lx]
N_bath_arm = [sum(real(expectation_value_ftn(ψ_gs, [(x, j, "N")])) for j in 2:ψ_gs.Ly) for x in 1:Lx]
N_imp_tot = sum(N_imp_arm)
N_bath_tot_meas = sum(N_bath_arm)
N_tot_meas = N_imp_tot + N_bath_tot_meas
Sz_imp_meas = 0.5 * sum((isodd(x) ? 1 : -1) * N_imp_arm[x] for x in 1:Lx)
Sz_bath_meas = 0.5 * sum((isodd(x) ? 1 : -1) * N_bath_arm[x] for x in 1:Lx)
Sz_tot_meas = Sz_imp_meas + Sz_bath_meas
println("    Sector measurement:")
@printf("      N_imp  = %.6f, N_bath  = %.6f, N_tot  = %.6f\n",
    N_imp_tot, N_bath_tot_meas, N_tot_meas)
@printf("      Sz_imp = %+.6f, Sz_bath = %+.6f, Sz_tot = %+.6f\n",
    Sz_imp_meas, Sz_bath_meas, Sz_tot_meas)

# ── Save ──
h5file = joinpath(iter_dir, "ground_state.h5")
isfile(h5file) && rm(h5file)
save_ftns(h5file, ψ_gs)
save_ftno(h5file, H)

open(joinpath(iter_dir, "energy.dat"), "w") do f
    @printf(f, "%.15f\n", E₀)
end

open(joinpath(iter_dir, "filling.dat"), "w") do f
    @printf(f, "# backbone  orb  spin  n1  n2  n_tot\n")
    for x in 1:Lx
        orb = (x + 1) ÷ 2
        spin = isodd(x) ? "up" : "dn"
        @printf(f, "%d  %d  %s  %.15f  %.15f  %.15f\n",
            x, orb, spin, filling[x, 1], filling[x, 2], filling[x, 1] + filling[x, 2])
    end
    @printf(f, "# bath_N")
    for x in 1:Lx
        @printf(f, "  %.15f", N_bath_arm[x])
    end
    @printf(f, "\n")
    @printf(f, "# sector  N_imp_tot  N_bath_tot  N_tot  Sz_imp  Sz_bath  Sz_tot\n")
    @printf(f, "# sector_values  %.15f  %.15f  %.15f  %.15f  %.15f  %.15f\n",
        N_imp_tot, N_bath_tot_meas, N_tot_meas, Sz_imp_meas, Sz_bath_meas, Sz_tot_meas)
end

save_cluster_bath_params(joinpath(iter_dir, "bath_params.dat"), εₖ, Vₖ)

println("[Cluster Step 1] Done. E₀ = $E₀")
