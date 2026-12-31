# scripts/cdmft/cluster_step3_spectral.jl
#
# Spectral function + CDMFT bath update for the 2-orbital 2-site cluster AIM.
# Loads matrix G_{ij}(t) from step2, applies matrix-valued ESPRIT, runs the
# CDMFT outer loop (Σ, W_inv, μ), and discretizes the new bath.
#
# Usage: julia --project=. scripts/cdmft/cluster_step3_spectral.jl --config configs/cdmft_config_example.toml --iteration 1
#
# With afm = true:
#   - The spectral functions of G_imp and G_loc are projected to positive semidefinite
#     (PSD) matrices, and G is rebuilt from them with a Hilbert transform.
#   - All arms share one μ, and the hybridization uses the opposite spin (spin swap):
#     Δ_σ = t_b² G_loc,-σ.
#   - Mixing and bath discretization are done for each arm. The weak magnetic field is
#     applied up to iteration afm_h_iters.

using TOML, Printf, LinearAlgebra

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
using FTNCDMFT.GreensFunction
using FTNCDMFT.Bath
using FTNCDMFT.GreensFunction.ESPRIT
using FTNCDMFT.ClusterOuterLoop

println("[Cluster Step 3] matrix ESPRIT + CDMFT outer loop — iteration $iteration")

# ── config ──
work_dir = config["paths"]["work_dir"]
iter_dir = joinpath(work_dir, "iter$(iteration)")
mkpath(iter_dir)

model = config["model"]
solver_cfg = get(config, "solver", Dict())
esprit_cfg = get(config, "esprit", Dict())
dmft_cfg = get(config, "dmft", Dict())

# Model parameters and symmetry flags
N_orb = model["N_orb"]
N_bath = model["N_bath"]
D = model["half_bandwidth"]
U = model["U"]
J_val = get(model, "J", 0.0)
U_prime = get(model, "U_prime", U - 2 * J_val)
mu_model = get(model, "mu", 0.0)
# t_cluster: one value per arm (c↑, c↓, d↑, d↓); a single number is used for all arms.
t_cluster_raw = model["t_cluster"]
t_cluster = t_cluster_raw isa AbstractVector ? Float64.(t_cluster_raw) :
            fill(Float64(t_cluster_raw), 2 * N_orb)
length(t_cluster) == 2 * N_orb ||
    error("t_cluster length $(length(t_cluster)) must equal Lx = 2*N_orb = $(2 * N_orb)")
# Impurity level at half filling. The level of the new bath is half_filling - outer.mu
# (outer.mu has the opposite sign to mu in the config).
half_filling = -U / 2.0 - (N_orb - 1) * (2U_prime - J_val) / 2.0

theta = get(solver_cfg, "theta", 0.2)
ph_symmetric = get(solver_cfg, "ph_symmetric", false)
spin_symmetric = get(solver_cfg, "spin_symmetric", false)
orbital_symmetric = get(solver_cfg, "orbital_symmetric", false)

# Tolerance ε on the relative singular values (σ_i / σ_max < epsilon): one number for all arms, or one per arm.
epsilon_raw = esprit_cfg["epsilon"]
epsilon_arms = epsilon_raw isa AbstractVector ? Float64.(epsilon_raw) :
               fill(Float64(epsilon_raw), 2 * N_orb)
length(epsilon_arms) == 2 * N_orb ||
    error("epsilon length $(length(epsilon_arms)) must equal 2*N_orb = $(2 * N_orb)")
# Keep poles with |Re ξ| ≤ pole_window, an absolute energy (not multiplied by D).
# With Inf (default) only causality is applied.
pole_window = get(esprit_cfg, "pole_window", Inf)
# The ESPRIT poles are always saved both before and after filtering.
save_unfiltered = true
save_filtered = true

mixing_gamma = get(dmft_cfg, "mixing_gamma", 0.3)
conv_tol = get(dmft_cfg, "convergence_tol", 1e-4)
adaptive_disc = get(dmft_cfg, "adaptive_discretization", true)
eta = get(dmft_cfg, "eta", 1e-2)                 # broadening η
psd_tol = get(dmft_cfg, "psd_tol", 1e-10)
target_N = get(dmft_cfg, "target_N", 1.0)
# The starting μ of the outer loop is set below (mu_seed), not in the config.
alpha_mu = get(dmft_cfg, "alpha_mu", 0.1)
outer_tol = get(dmft_cfg, "outer_tol", 1e-5)
outer_max_iter = get(dmft_cfg, "outer_max_iter", 10000)
inner_tol = get(dmft_cfg, "inner_tol", 1e-5)
inner_max_iter = get(dmft_cfg, "inner_max_iter", 10000)
verbose_outer = get(dmft_cfg, "verbose_outer", false)

# AFM: a weak magnetic field is applied during the first afm_h_iters iterations.
#   h_eff(n): field strength in iteration n (zero for n > afm_h_iters)
#   The two places below use different iterations:
#     - T_LOC in the outer loop:         h_eff(iteration), the field of the bath that gave G(t)
#     - impurity levels of the new bath: h_eff(iteration + 1), used by step 1 of the next iteration
afm = get(dmft_cfg, "afm", false)
afm_h = get(model, "afm_h", 0.0)
afm_h_iters = get(dmft_cfg, "afm_h_iters", 5)
h_eff(n::Int) = (afm && n <= afm_h_iters) ? Float64(afm_h) : 0.0
# Field on arm a = h_eff(n) * afm_h_pattern[a], uniform over the two cluster sites.
afm_h_pattern = afm ? Bath.afm_field_pattern(model) : zeros(2 * N_orb)

plotting_enabled = get(get(config, "plotting", Dict()), "enabled", false)

# ── ω-grid ──
omega_range_raw = get(dmft_cfg, "omega_grid_range", 6.0)
omega_npoints = get(dmft_cfg, "omega_grid_points", 2000)
# omega_grid_range is an absolute energy (not multiplied by D).
if omega_range_raw isa AbstractVector
    omega_min, omega_max = Float64(omega_range_raw[1]), Float64(omega_range_raw[2])
else
    omega_min, omega_max = -Float64(omega_range_raw), Float64(omega_range_raw)
end
omega_grid = collect(range(omega_min, omega_max, length=omega_npoints))

t_b = D / 2
# T_LOC of arm a with the magnetic field: -t_cluster[a]·[0 1; 1 0] + afm_h_pattern[a]·h·I
T_LOC_arm(a::Int, h::Float64) = ComplexF64.(-t_cluster[a] .* [0.0 1.0; 1.0 0.0] .+
                                            Diagonal(fill(afm_h_pattern[a] * h, 2)))

# ── Reading and writing data files ──
function load_gf_column(filepath)
    lines = filter(l -> !startswith(l, "#") && !isempty(strip(l)), readlines(filepath))
    N = length(lines)
    t_grid = zeros(Float64, N)
    G1 = zeros(ComplexF64, N)
    G2 = zeros(ComplexF64, N)
    for (k, line) in enumerate(lines)
        parts = split(strip(line))
        t_grid[k] = parse(Float64, parts[1])
        G1[k] = parse(Float64, parts[2]) + im * parse(Float64, parts[3])
        G2[k] = parse(Float64, parts[4]) + im * parse(Float64, parts[5])
    end
    return t_grid, G1, G2
end

function save_matrix_grid(filepath, ω_grid, M)
    open(filepath, "w") do f
        @printf(f, "# omega  Re11 Im11  Re12 Im12  Re21 Im21  Re22 Im22\n")
        for i in eachindex(ω_grid)
            @printf(f, "%.15e  %.15e %.15e  %.15e %.15e  %.15e %.15e  %.15e %.15e\n",
                ω_grid[i],
                real(M[1, 1, i]), imag(M[1, 1, i]),
                real(M[1, 2, i]), imag(M[1, 2, i]),
                real(M[2, 1, i]), imag(M[2, 1, i]),
                real(M[2, 2, i]), imag(M[2, 2, i]))
        end
    end
end

function load_matrix_grid(filepath)
    lines = filter(l -> !startswith(l, "#") && !isempty(strip(l)), readlines(filepath))
    N = length(lines)
    ω = zeros(Float64, N)
    M = zeros(ComplexF64, 2, 2, N)
    for (i, line) in enumerate(lines)
        parts = split(strip(line))
        ω[i] = parse(Float64, parts[1])
        M[1, 1, i] = parse(Float64, parts[2]) + im * parse(Float64, parts[3])
        M[1, 2, i] = parse(Float64, parts[4]) + im * parse(Float64, parts[5])
        M[2, 1, i] = parse(Float64, parts[6]) + im * parse(Float64, parts[7])
        M[2, 2, i] = parse(Float64, parts[8]) + im * parse(Float64, parts[9])
    end
    return ω, M
end

# With a symmetry flag, only one of the equivalent arms is computed.
Lx = 2 * N_orb
orb_range = orbital_symmetric ? [1] : 1:N_orb
spin_range = spin_symmetric ? [1] : [1, 2]

# Computed arms and their spin-swap partners (for the AFM outer loop)
#   included_arms: arms computed in Loop 1, in the order of the blocks
#   swap_idx: block of the opposite-spin arm, or the same block if that arm is not included
#   N_target_eff: part of target_N that belongs to the included arms
included_arms = Int[]
for orb in orb_range, spin_idx in spin_range
    push!(included_arms, 2 * (orb - 1) + spin_idx)
end
arm_pos = Dict(a => i for (i, a) in enumerate(included_arms))
swap_idx = zeros(Int, 2 * length(included_arms))
for (i, a) in enumerate(included_arms)
    partner = isodd(a) ? a + 1 : a - 1
    j = get(arm_pos, partner, i)     # the arm itself if the partner is not included
    swap_idx[2i-1] = 2j - 1
    swap_idx[2i] = 2j
end
# Position in included_arms of the arm whose G_loc gives Δ of arm i
swap_partner_pos = [swap_idx[2i-1+1] ÷ 2 for i in 1:length(included_arms)]  # = j
N_target_eff = target_N / (spin_symmetric ? 2 : 1) / (orbital_symmetric ? N_orb : 1)
arm_orb(a::Int) = (a + 1) ÷ 2
arm_spin_label(a::Int) = isodd(a) ? "up" : "dn"
# Computed arm that is equivalent to arm a (its bath is copied to a)
function source_arm(a::Int)
    orb = arm_orb(a)
    sp = isodd(a) ? 1 : 2
    return 2 * ((orbital_symmetric ? 1 : orb) - 1) + (spin_symmetric ? 1 : sp)
end
if afm && spin_symmetric
    @warn "afm=true with spin_symmetric=true: swap is identity -> paramagnetic reduction (no AFM order)."
end
# Trapezoidal integral, used for sum-rule checks
trapz_ω(v::AbstractVector{<:Real}) =
    sum((v[2:end] .+ v[1:end-1]) ./ 2 .* diff(omega_grid))

# Non-interacting (Σ = 0) seed: converge the outer loop with spin swap and a common μ
# to get the local Green's function (2×2×Nω for each arm) at the target occupation N_target.
# The returned mu0 is only recorded; it is not the μ of the interacting problem.
# Same function as in ClusterDMFTLoop.jl; keep the two in sync.
function sigma0_gloc_seed(ω_grid_s::AbstractVector{<:Real};
    D::Real, t_cluster::AbstractVector{<:Real}, h_arms::AbstractVector{<:Real}, eta::Real,
    N_target::Real, alpha_mu::Real=0.1,
    outer_tol::Real=1e-5, outer_max_iter::Int=500,
    inner_tol::Real=1e-5, inner_max_iter::Int=10000)
    length(t_cluster) == 4 ||
        throw(ArgumentError("sigma0_gloc_seed expects 4 arms (2-orb 2-spin); got $(length(t_cluster))"))
    Nw_s = length(ω_grid_s)
    t_b_s = D / 2

    # Analytic starting point for each arm (without the magnetic field)
    G_init = [Bath.noninteracting_cluster_gloc_seed(ω_grid_s; D=D, t_loc=t_cluster[a]) for a in 1:4]

    # 8×8 block-diagonal G, Σ = 0, and T_LOC with the magnetic field
    GF_s = zeros(ComplexF64, 8, 8, Nw_s)
    SF_s = zeros(ComplexF64, 8, 8, Nw_s)      # Σ = 0
    T_LOC_s = zeros(ComplexF64, 8, 8)
    for a in 1:4
        r = (2a - 1):(2a)
        GF_s[r, r, :] .= G_init[a]
        hd = [h_arms[a], h_arms[a]]
        T_LOC_s[r, r] .= ComplexF64.(-t_cluster[a] .* [0.0 1.0; 1.0 0.0] .+ Diagonal(hd))
    end

    outer_s = outer_mu_converge(GF_s, SF_s, ω_grid_s;
        mu_init=0.0,      # the Σ = 0 band lies within |ω| ≲ t + D, so start inside it
        eta=eta, T_LOC=T_LOC_s, t_b=t_b_s,
        N_target=N_target, alpha_mu=alpha_mu,
        outer_tol=outer_tol, outer_max_iter=outer_max_iter,
        inner_tol=inner_tol, inner_max_iter=inner_max_iter,
        verbose=false, swap_idx=[3, 4, 1, 2, 7, 8, 5, 6])
    outer_s.converged ||
        @warn "sigma0_gloc_seed: Σ=0 outer loop not converged; using last iterate" mu = outer_s.mu N = outer_s.N

    G0_arms = [Array(outer_s.G_loc[(2a - 1):(2a), (2a - 1):(2a), :]) for a in 1:4]
    return outer_s.mu, G0_arms
end

# ── Loop 1: matrix Green's function of each computed arm ──
for orb in orb_range
    for spin_idx in spin_range
        arm_x = 2 * (orb - 1) + spin_idx
        spin_label = (spin_idx == 1) ? "up" : "dn"

        # Load the two columns of G> (site_j = 1, 2)
        gt_file1 = joinpath(iter_dir, "G_greater_arm$(arm_x)_site1.dat")
        gt_file2 = joinpath(iter_dir, "G_greater_arm$(arm_x)_site2.dat")
        t_grid, G_gt_11, G_gt_21 = load_gf_column(gt_file1)  # column j=1: G_11, G_21
        _, G_gt_12, G_gt_22 = load_gf_column(gt_file2)        # column j=2: G_12, G_22

        Nt = length(t_grid)
        G_gt = zeros(ComplexF64, 2, 2, Nt)
        G_gt[1, 1, :] .= G_gt_11
        G_gt[2, 1, :] .= G_gt_21
        G_gt[1, 2, :] .= G_gt_12
        G_gt[2, 2, :] .= G_gt_22

        if ph_symmetric
            # G< from G>: conj on the diagonal, -conj off the diagonal
            G_lt = zeros(ComplexF64, 2, 2, Nt)
            G_lt[1, 1, :] .= conj.(G_gt_11)
            G_lt[2, 2, :] .= conj.(G_gt_22)
            G_lt[1, 2, :] .= -conj.(G_gt_12)
            G_lt[2, 1, :] .= -conj.(G_gt_21)
        else
            _, G_lt_11, G_lt_21 = load_gf_column(joinpath(iter_dir, "G_lesser_arm$(arm_x)_site1.dat"))
            _, G_lt_12, G_lt_22 = load_gf_column(joinpath(iter_dir, "G_lesser_arm$(arm_x)_site2.dat"))
            G_lt = zeros(ComplexF64, 2, 2, Nt)
            G_lt[1, 1, :] .= G_lt_11
            G_lt[2, 1, :] .= G_lt_21
            G_lt[1, 2, :] .= G_lt_12
            G_lt[2, 2, :] .= G_lt_22
        end

        result = retarded_matrix_esprit(G_gt, G_lt, t_grid;
            alpha=theta, epsilon=epsilon_arms[arm_x],
            pole_window=pole_window, eta=eta, omega_grid=omega_grid)
        G_imp = result.G_imp_omega
        G_imp === nothing && error("matrix ESPRIT did not return G_imp_omega (arm $arm_x)")

        save_retarded_matrix_esprit_poles(
            joinpath(iter_dir, "matrix_esprit_arm$(arm_x)_orb$(orb)_$(spin_label)"),
            result; alpha=theta, save_unfiltered=save_unfiltered, save_filtered=save_filtered)

        # spectral matrix A(ω) = matrix_spectral_density(G_imp(ω)).
        #   It uses the anti-Hermitian part (M-M')/(2i), not the imaginary part of each element.
        A_spec = zeros(ComplexF64, 2, 2, length(omega_grid))
        for k in eachindex(omega_grid)
            A_spec[:, :, k] .= Bath.matrix_spectral_density(@view G_imp[:, :, k])
        end
        for (label, i, j) in (("11", 1, 1), ("12", 1, 2), ("21", 2, 1), ("22", 2, 2))
            open(joinpath(iter_dir, "spectral_orb$(orb)_$(spin_label)_A$(label).dat"), "w") do f
                @printf(f, "# omega  A_%s(omega)\n", label)
                for (k, ω) in enumerate(omega_grid)
                    @printf(f, "%.8f  %.12e\n", ω, real(A_spec[i, j, k]))
                end
            end
        end

        # Save the retarded G_imp(ω). The outer loop below reads this file if afm = false.
        save_matrix_grid(joinpath(iter_dir, "GR_matrix_orb$(orb)_$(spin_label).dat"), omega_grid, G_imp)

        # AFM: project A_imp(ω) to a PSD matrix at each ω (negative eigenvalues set to zero) and
        #   rebuild G_imp with a Hilbert transform. This keeps the non-causal part out of Σ.
        if afm
            Nw = length(omega_grid)
            A_psd = zeros(ComplexF64, 2, 2, Nw)
            lam_min_before = Inf
            neg_wt = 0.0
            dw_psd = omega_grid[2] - omega_grid[1]
            for k in 1:Nw
                lam = eigvals(Hermitian(ComplexF64.((A_spec[:, :, k] .+ A_spec[:, :, k]') ./ 2)))
                lam_min_before = min(lam_min_before, minimum(lam))
                neg_wt += sum(max.(.-lam, 0.0)) * dw_psd
                A_psd[:, :, k] .= Bath._project_psd(ComplexF64.(A_spec[:, :, k]); tol=0.0)
            end
            G_imp_psd = Bath.greens_from_spectral(omega_grid, A_psd)

            # Check: smallest eigenvalue, removed negative weight, and sum rules before and after
            s11_b = trapz_ω(real.(A_spec[1, 1, :]));  s11_a = trapz_ω(real.(A_psd[1, 1, :]))
            s22_b = trapz_ω(real.(A_spec[2, 2, :]));  s22_a = trapz_ω(real.(A_psd[2, 2, :]))
            @printf("    [arm %d PSD] min λ = %+.3e, neg wt = %.3e, ∫A11 %.6f -> %.6f, ∫A22 %.6f -> %.6f\n",
                arm_x, lam_min_before, neg_wt, s11_b, s11_a, s22_b, s22_a)

            save_matrix_grid(joinpath(iter_dir, "GR_matrix_psd_orb$(orb)_$(spin_label).dat"),
                omega_grid, G_imp_psd)
            for (label, i, j) in (("11", 1, 1), ("12", 1, 2), ("21", 2, 1), ("22", 2, 2))
                open(joinpath(iter_dir, "spectral_psd_orb$(orb)_$(spin_label)_A$(label).dat"), "w") do f
                    @printf(f, "# omega  A_%s(omega) [PSD-projected]\n", label)
                    for (k, ω) in enumerate(omega_grid)
                        @printf(f, "%.8f  %.12e\n", ω, real(A_psd[i, j, k]))
                    end
                end
            end
        end
    end
end

# ── Copy results for symmetric channels ──
if spin_symmetric
    for orb in orb_range
        for ext in readdir(iter_dir)
            if contains(ext, "orb$(orb)_up")
                dst = replace(ext, "up" => "dn")
                cp(joinpath(iter_dir, ext), joinpath(iter_dir, dst); force=true)
            end
        end
    end
end
if orbital_symmetric && N_orb > 1
    for spin_label in (spin_symmetric ? ["up"] : ["up", "dn"])
        for ext in readdir(iter_dir)
            if contains(ext, "orb1_$(spin_label)")
                for orb in 2:N_orb
                    dst = replace(ext, "orb1" => "orb$(orb)")
                    cp(joinpath(iter_dir, ext), joinpath(iter_dir, dst); force=true)
                end
            end
        end
    end
end


# Starting μ: -mu_model in iteration 1, then the converged μ of the previous iteration.
if iteration == 1
    mu_seed = -mu_model
else
    mu_seed = -mu_model  # used if the previous μ cannot be read
    prev_conv = joinpath(work_dir, "iter$(iteration - 1)", "convergence.dat")
    if isfile(prev_conv)
        for line in eachline(prev_conv)
            parts = split(strip(line))
            if length(parts) >= 2 && parts[1] == "mu"
                # `global` is needed: without it, this loop would create a new local variable.
                global mu_seed = parse(Float64, parts[2])
            end
        end
    end
end

if afm
# ── AFM: outer loop with spin swap and a common μ ──
n_inc = length(included_arms)

# Put the 2×2 matrices of the arms into one block-diagonal matrix.
function blockdiag_arms(mats::Vector{Array{ComplexF64,3}})
    nw = size(mats[1], 3)
    n = 2 * length(mats)
    out = zeros(ComplexF64, n, n, nw)
    for (i, M) in enumerate(mats)
        r = (2i-1):(2i)
        out[r, r, :] .= M
    end
    return out
end

# Load the PSD-projected G_imp of each arm (saved in Loop 1).
G_imp_psd_arms = Vector{Array{ComplexF64,3}}(undef, n_inc)
for (i, a) in enumerate(included_arms)
    _, g = load_matrix_grid(joinpath(iter_dir,
        "GR_matrix_psd_orb$(arm_orb(a))_$(arm_spin_label(a)).dat"))
    G_imp_psd_arms[i] = g
end
GR_full = blockdiag_arms(G_imp_psd_arms)

# Previous W_inv and Δ: from the Σ = 0 seed in iteration 1, then from the previous iteration.
W_inv_arms = Vector{Array{ComplexF64,3}}(undef, n_inc)
Delta_prev_arms = Vector{Array{ComplexF64,3}}(undef, n_inc)
if iteration == 1
    # Same seed as in initialize_cluster_bath (ClusterDMFTLoop.jl):
    #   Δ0_a = t_b²·G0_{swap(a)},  W_inv_prev_a = (ω+iη+μ_seed)I − T_LOC_a(h_eff(1)) − Δ0_a.
    mu0_seed, G0_arms = sigma0_gloc_seed(omega_grid;
        D=D, t_cluster=t_cluster, h_arms=h_eff(1) .* afm_h_pattern, eta=eta,
        N_target=target_N, alpha_mu=alpha_mu,
        outer_tol=outer_tol, outer_max_iter=min(outer_max_iter, 500),
        inner_tol=inner_tol, inner_max_iter=inner_max_iter)
    @printf("    [sigma0 seed] mu0 = %.6f  (recorded only; not used for the impurity levels)\n", mu0_seed)
    seed_swap(a) = isodd(a) ? a + 1 : a - 1
    eye2_seed = Matrix{ComplexF64}(I, 2, 2)
    for (i, a) in enumerate(included_arms)
        Δ0 = (t_b^2) .* G0_arms[seed_swap(a)]   # G_loc of the opposite spin
        Delta_prev_arms[i] = Δ0
        W = zeros(ComplexF64, 2, 2, length(omega_grid))
        TL = T_LOC_arm(a, h_eff(1))
        for (k, w) in enumerate(omega_grid)
            W[:, :, k] .= (w + im * eta + mu_seed) .* eye2_seed .- TL .- Δ0[:, :, k]
        end
        W_inv_arms[i] = W
    end
else
    prev_dir = joinpath(work_dir, "iter$(iteration - 1)")
    for (i, a) in enumerate(included_arms)
        _, W_inv_arms[i] = load_matrix_grid(joinpath(prev_dir, "W_inv_new_matrix_arm$(a).dat"))
        _, Delta_prev_arms[i] = load_matrix_grid(joinpath(prev_dir, "Delta_grid_matrix_arm$(a).dat"))
    end
end
W_inv_full = blockdiag_arms(W_inv_arms)

# Self-energy (self_energy includes the causal projection), saved for each arm
Sigma_full = self_energy(W_inv_full, GR_full)
for (i, a) in enumerate(included_arms)
    r = (2i-1):(2i)
    save_matrix_grid(joinpath(iter_dir, "Sigma_matrix_arm$(a).dat"),
        omega_grid, Array(Sigma_full[r, r, :]))
end

# Outer loop for the common μ. T_LOC has the magnetic field of this iteration.
T_LOC_full = zeros(ComplexF64, 2 * n_inc, 2 * n_inc)
for (i, a) in enumerate(included_arms)
    r = (2i-1):(2i)
    T_LOC_full[r, r] .= T_LOC_arm(a, h_eff(iteration))
end
@printf("    [AFM] arms = %s, swap_idx = %s, N_target_eff = %.4f, h_eff(%d) = %.4f, h_eff(%d) = %.4f\n",
    string(included_arms), string(swap_idx), N_target_eff,
    iteration, h_eff(iteration), iteration + 1, h_eff(iteration + 1))

outer = outer_mu_converge(GR_full, Sigma_full, omega_grid;
    mu_init=mu_seed, eta=eta, T_LOC=T_LOC_full, t_b=t_b,
    N_target=N_target_eff, alpha_mu=alpha_mu,
    outer_tol=outer_tol, outer_max_iter=outer_max_iter,
    inner_tol=inner_tol, inner_max_iter=inner_max_iter, verbose=verbose_outer,
    swap_idx=swap_idx)

# For each arm: project A_loc to a PSD matrix and rebuild G_loc with a Hilbert transform.
G_loc_psd_arms = Vector{Array{ComplexF64,3}}(undef, n_inc)
partial_N = zeros(Float64, n_inc)
Nw = length(omega_grid)
for (i, a) in enumerate(included_arms)
    r = (2i-1):(2i)
    G_loc_a = Array(outer.G_loc[r, r, :])
    partial_N[i] = ClusterOuterLoop.occupation(G_loc_a, omega_grid)
    A_loc_psd = zeros(ComplexF64, 2, 2, Nw)
    lam_min_loc = Inf
    for k in 1:Nw
        A_k = Bath.matrix_spectral_density(@view G_loc_a[:, :, k])
        lam_min_loc = min(lam_min_loc, minimum(eigvals(Hermitian(A_k))))
        A_loc_psd[:, :, k] .= Bath._project_psd(A_k; tol=0.0)
    end
    G_loc_psd_arms[i] = Bath.greens_from_spectral(omega_grid, A_loc_psd)
    @printf("    [arm %d G_loc] partial N = %.6f, A_loc min λ = %+.3e (expected close to 0)\n",
        a, partial_N[i], lam_min_loc)
    save_matrix_grid(joinpath(iter_dir, "G_loc_matrix_arm$(a).dat"), omega_grid, G_loc_a)
    save_matrix_grid(joinpath(iter_dir, "G_loc_psd_matrix_arm$(a).dat"), omega_grid, G_loc_psd_arms[i])
end

# For each arm: Δ_σ = t_b² G_loc_psd,-σ (spin swap), mixing, W_inv, and bath discretization
delta_arms = zeros(Float64, n_inc)
eps_levels_arms = Vector{Vector{Float64}}(undef, n_inc)
V_levels_arms = Vector{Matrix{ComplexF64}}(undef, n_inc)
for (i, a) in enumerate(included_arms)
    j = swap_partner_pos[i]     # position of the opposite-spin arm (i if it is not included)
    # The suffix _a avoids a name clash with the variables of the afm = false branch.
    Delta_new_a = (t_b^2) .* G_loc_psd_arms[j]
    Delta_grid_a = mixing_gamma .* Delta_new_a .+ (1 - mixing_gamma) .* Delta_prev_arms[i]

    # Spectral function of the mixed Δ, for plots: A_mix = spectral(Δ_grid / t_b²)
    A_mix_a = zeros(ComplexF64, 2, 2, Nw)
    for k in 1:Nw
        A_mix_a[:, :, k] .= Bath._project_psd(
            Bath.matrix_spectral_density(@view Delta_grid_a[:, :, k]) ./ (t_b^2); tol=0.0)
    end

    # W_inv from the mixed Δ (Δ_grid / t_b² takes the place of G_loc)
    W_inv_new_a = weiss_inv(Delta_grid_a ./ (t_b^2), omega_grid;
        eta=eta, mu=outer.mu, T_LOC=T_LOC_arm(a, h_eff(iteration)), t_b=t_b)

    delta_arms[i] = Bath.check_matrix_convergence(Delta_new_a, Delta_prev_arms[i];
        ω_grid=omega_grid, ω_range=(omega_min, omega_max))

    save_matrix_grid(joinpath(iter_dir, "Delta_new_matrix_arm$(a).dat"), omega_grid, Delta_new_a)
    save_matrix_grid(joinpath(iter_dir, "Delta_grid_matrix_arm$(a).dat"), omega_grid, Delta_grid_a)
    save_matrix_grid(joinpath(iter_dir, "W_inv_new_matrix_arm$(a).dat"), omega_grid, W_inv_new_a)
    save_matrix_grid(joinpath(iter_dir, "A_loc_mix_arm$(a).dat"), omega_grid, A_mix_a)
    if plotting_enabled
        save_matrix_grid(joinpath(iter_dir, "hybridization_matrix_arm$(a).dat"), omega_grid, Delta_grid_a)
    end

    # Discretize the mixed Δ of this arm.
    eps_levels_arms[i], V_levels_arms[i] = Bath.discretize_hybridization_matrix(
        omega_grid, Delta_grid_a; N_bath=N_bath, adaptive=adaptive_disc, psd_tol=psd_tol)
end
delta_Delta = maximum(delta_arms)
converged = isfinite(delta_Delta) && delta_Delta < conv_tol

# ── New bath for all arms (arms not computed are copied from the equivalent arm) ──
# Impurity level: half_filling - μ + afm_h_pattern[a]·h_eff(iteration+1)
#   (h_eff(iteration + 1), because step 1 of the next iteration uses this bath)
εₖ_new = zeros(Float64, Lx, N_bath + 2)
Vₖ_new = zeros(ComplexF64, Lx, N_bath + 2, 2)
h_next = h_eff(iteration + 1)
for a in 1:Lx
    src = arm_pos[source_arm(a)]
    εₖ_new[a, 1] = half_filling - outer.mu + afm_h_pattern[a] * h_next
    εₖ_new[a, 2] = half_filling - outer.mu + afm_h_pattern[a] * h_next
    εₖ_new[a, 3:end] = eps_levels_arms[src]
    for (level, col) in enumerate(3:(N_bath + 2))
        Vₖ_new[a, col, 1] = V_levels_arms[src][1, level]
        Vₖ_new[a, col, 2] = V_levels_arms[src][2, level]
    end
end
save_cluster_bath_params(joinpath(iter_dir, "bath_params.dat"), εₖ_new, Vₖ_new)

# ── Summary / convergence / history ──
E₀_file = joinpath(iter_dir, "energy.dat")
E₀_val = isfile(E₀_file) ? parse(Float64, readline(E₀_file)) : NaN

open(joinpath(iter_dir, "convergence.dat"), "w") do f
    @printf(f, "iteration  %d\n", iteration)
    @printf(f, "delta_Delta  %.15e\n", delta_Delta)
    @printf(f, "converged  %s\n", converged)
    @printf(f, "outer_converged  %s\n", outer.converged)
    @printf(f, "mu  %.15e\n", outer.mu)
    @printf(f, "N  %.15e\n", outer.N)
    for (i, a) in enumerate(included_arms)
        @printf(f, "partial_N_arm%d  %.15e\n", a, partial_N[i])
    end
    @printf(f, "h_eff  %.15e\n", h_eff(iteration))
    @printf(f, "h_next  %.15e\n", h_next)
end

history_file = joinpath(work_dir, "dmft_history.dat")
write_header = !isfile(history_file)
open(history_file, "a") do f
    write_header && @printf(f, "# iter  E0  delta_Delta  converged  outer_converged  mu  N  h_eff\n")
    @printf(f, "%d  %.10f  %.6e  %s  %s  %.6e  %.6e  %.4f\n",
        iteration, E₀_val, delta_Delta, converged, outer.converged, outer.mu, outer.N,
        h_eff(iteration))
end

@printf("\n    Iter %d (AFM): mu=%.6e  N=%.6e  outer_converged=%s  delta_Delta=%.4e  converged=%s\n",
    iteration, outer.mu, outer.N, outer.converged, delta_Delta, converged)
println("[Cluster Step 3] Done (AFM). delta_Delta=$delta_Delta, converged=$converged")

else
# ── afm = false: outer loop for a single arm ──
# Only the first arm is used, and its bath is copied to all arms.
# Here target_N is the occupation of this one arm.
src_orb = first(orb_range)
src_spin_idx = first(spin_range)
src_label = (src_spin_idx == 1) ? "up" : "dn"
# Load G_imp of this arm (saved in Loop 1).
_, G_imp = load_matrix_grid(joinpath(iter_dir, "GR_matrix_orb$(src_orb)_$(src_label).dat"))

# T_LOC without the magnetic field
src_arm = 2 * (src_orb - 1) + src_spin_idx
T_LOC = T_LOC_arm(src_arm, 0.0)

# Previous W_inv and Δ: from the non-interacting seed in iteration 1, then from the previous iteration.
if iteration == 1
    seed = Bath.initial_cluster_bath_from_gloc_seed(omega_grid;
        D=D, t_cluster=t_cluster, N_bath=N_bath, N_orb=N_orb,
        ε_d=half_filling - mu_seed, η=eta, μ_seed=mu_seed,
        afm=false, afm_h=0.0,
        adaptive=adaptive_disc, psd_tol=psd_tol)
    W_inv_prev = seed.W_inv_prev[src_arm]
    Delta_prev = seed.Δ0[src_arm]
else
    prev_dir = joinpath(work_dir, "iter$(iteration - 1)")
    _, W_inv_prev = load_matrix_grid(joinpath(prev_dir, "W_inv_new_matrix.dat"))
    _, Delta_prev = load_matrix_grid(joinpath(prev_dir, "Delta_grid_matrix.dat"))
end

Sigma = self_energy(W_inv_prev, G_imp)
outer = outer_mu_converge(G_imp, Sigma, omega_grid;
    mu_init=mu_seed, eta=eta, T_LOC=T_LOC, t_b=t_b,
    N_target=target_N, alpha_mu=alpha_mu,
    outer_tol=outer_tol, outer_max_iter=outer_max_iter,
    inner_tol=inner_tol, inner_max_iter=inner_max_iter, verbose=verbose_outer)

Delta_new = (t_b^2) .* outer.G_loc
Delta_grid = mixing_gamma .* Delta_new .+ (1 - mixing_gamma) .* Delta_prev
# W_inv from the mixed Δ (Δ_grid / t_b² takes the place of G_loc)
W_inv_new = weiss_inv(Delta_grid ./ (t_b^2), omega_grid; eta=eta, mu=outer.mu, T_LOC=T_LOC, t_b=t_b)

# Convergence measure over the full ω range
delta_Delta = Bath.check_matrix_convergence(Delta_new, Delta_prev;
    ω_grid=omega_grid, ω_range=(omega_min, omega_max))
converged = isfinite(delta_Delta) && delta_Delta < conv_tol

# Save the matrices on the ω grid.
save_matrix_grid(joinpath(iter_dir, "Sigma_matrix.dat"), omega_grid, Sigma)
save_matrix_grid(joinpath(iter_dir, "G_loc_matrix.dat"), omega_grid, outer.G_loc)
save_matrix_grid(joinpath(iter_dir, "Delta_new_matrix.dat"), omega_grid, Delta_new)
save_matrix_grid(joinpath(iter_dir, "Delta_grid_matrix.dat"), omega_grid, Delta_grid)
save_matrix_grid(joinpath(iter_dir, "W_inv_new_matrix.dat"), omega_grid, W_inv_new)

# Discretize the mixed Δ.
ε_levels, V_levels = Bath.discretize_hybridization_matrix(omega_grid, Delta_grid;
    N_bath=N_bath, adaptive=adaptive_disc, psd_tol=psd_tol)

# ── New bath, the same for all arms ──
εₖ_new = zeros(Float64, Lx, N_bath + 2)
Vₖ_new = zeros(ComplexF64, Lx, N_bath + 2, 2)
for arm_x in 1:Lx
    # Impurity level: half_filling - outer.mu
    εₖ_new[arm_x, 1] = half_filling - outer.mu
    εₖ_new[arm_x, 2] = half_filling - outer.mu
    εₖ_new[arm_x, 3:end] = ε_levels
    for (level, col) in enumerate(3:(N_bath + 2))
        Vₖ_new[arm_x, col, 1] = V_levels[1, level]
        Vₖ_new[arm_x, col, 2] = V_levels[2, level]
    end
end

save_cluster_bath_params(joinpath(iter_dir, "bath_params.dat"), εₖ_new, Vₖ_new)

# Same data as Delta_grid_matrix.dat, saved under the file name used for plots.
if plotting_enabled
    src_arm_plot = 2 * (src_orb - 1) + src_spin_idx
    save_matrix_grid(joinpath(iter_dir, "hybridization_matrix_arm$(src_arm_plot).dat"), omega_grid, Delta_grid)
end

# ── Summary / convergence / history ──
E₀_file = joinpath(iter_dir, "energy.dat")
E₀_val = isfile(E₀_file) ? parse(Float64, readline(E₀_file)) : NaN

open(joinpath(iter_dir, "convergence.dat"), "w") do f
    @printf(f, "iteration  %d\n", iteration)
    @printf(f, "delta_Delta  %.15e\n", delta_Delta)
    @printf(f, "converged  %s\n", converged)
    @printf(f, "outer_converged  %s\n", outer.converged)
    @printf(f, "mu  %.15e\n", outer.mu)
    @printf(f, "N  %.15e\n", outer.N)
end

history_file = joinpath(work_dir, "dmft_history.dat")
write_header = !isfile(history_file)
open(history_file, "a") do f
    write_header && @printf(f, "# iter  E0  delta_Delta  converged  outer_converged  mu  N\n")
    @printf(f, "%d  %.10f  %.6e  %s  %s  %.6e  %.6e\n",
        iteration, E₀_val, delta_Delta, converged, outer.converged, outer.mu, outer.N)
end

@printf("\n    Iter %d: mu=%.6e  N=%.6e  outer_converged=%s  delta_Delta=%.4e  converged=%s\n",
    iteration, outer.mu, outer.N, outer.converged, delta_Delta, converged)
println("[Cluster Step 3] Done. delta_Delta=$delta_Delta, converged=$converged")

end

