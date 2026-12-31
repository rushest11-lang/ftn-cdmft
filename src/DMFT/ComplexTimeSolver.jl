# src/DMFT/ComplexTimeSolver.jl
module ComplexTimeSolver

using Printf, QuadGK

export run_step1, run_step2, run_step3

# ── Utility functions ──

function save_bath_params(filepath, εₖ, Vₖ)
    Lx = size(εₖ, 1)
    open(filepath, "w") do f
        header = "# k"
        for m in 1:Lx
            header *= "  εₖ[$m]  Vₖ[$m]"
        end
        @printf(f, "%s\n", header)
        for k in axes(εₖ, 2)
            @printf(f, "%d", k)
            for m in 1:Lx
                @printf(f, "  %.15f  %.15f", εₖ[m, k], Vₖ[m, k])
            end
            @printf(f, "\n")
        end
    end
end

function load_bath_params(filepath, N_orb, N_bath)
    Lx = 2 * N_orb
    εₖ = zeros(Float64, Lx, N_bath + 1)
    Vₖ = zeros(Float64, Lx, N_bath + 1)
    k_idx = 0
    for line in eachline(filepath)
        startswith(line, "#") && continue
        isempty(strip(line)) && continue
        parts = split(strip(line))
        k_idx += 1
        if length(parts) == 3
            # Three-column format: k εₖ Vₖ (same for all orbitals)
            ε_val = parse(Float64, parts[2])
            V_val = parse(Float64, parts[3])
            for m in 1:Lx
                εₖ[m, k_idx] = ε_val
                Vₖ[m, k_idx] = V_val
            end
        else
            # Per-orbital format: k εₖ[1] Vₖ[1] εₖ[2] Vₖ[2] ...
            for m in 1:Lx
                εₖ[m, k_idx] = parse(Float64, parts[2m])
                Vₖ[m, k_idx] = parse(Float64, parts[2m + 1])
            end
        end
    end
    return εₖ, Vₖ
end

function load_gf_data(filepath)
    lines = filter(l -> !startswith(l, "#") && !isempty(strip(l)), readlines(filepath))
    N = length(lines)
    ncols = length(split(strip(lines[1])))
    data = zeros(Float64, N, ncols)
    for (i, line) in enumerate(lines)
        parts = split(strip(line))
        for j in 1:ncols
            data[i, j] = parse(Float64, parts[j])
        end
    end
    return data
end

function _double_chain_counts_from_bath(εₖ)
    bath_energies = vec(εₖ[1, 2:end])
    N_occ = count(ε -> ε <= 0.0, bath_energies)
    return N_occ, length(bath_energies) - N_occ
end

# ── Step 1: Ground State ──

"""
    run_step1(config, iteration, ftn_mod, aim_mod, bath_mod)

Build AIM from bath params → DMRG → save ground state to HDF5.
"""
function run_step1(config, iteration::Int, ftn_mod, aim_mod, bath_mod)
    work_dir = config["paths"]["work_dir"]
    iter_dir = joinpath(work_dir, "iter$(iteration)")
    mkpath(iter_dir)

    model = config["model"]
    N_orb = model["N_orb"]
    N_bath = model["N_bath"]
    U = model["U"]
    D = model["half_bandwidth"]

    # Load bath params
    bath_file = if iteration == 1
        joinpath(work_dir, "initial_bath.dat")
    else
        joinpath(work_dir, "iter$(iteration - 1)", "bath_params.dat")
    end
    εₖ, Vₖ = load_bath_params(bath_file, N_orb, N_bath)

    ρ_raw = get(model, "rho", 0.5)
    ρ = ρ_raw isa AbstractString ? (m = match(r"^\s*(\d+)\s*/\s*(\d+)\s*$", ρ_raw);
        m !== nothing ? parse(Int, m[1]) / parse(Int, m[2]) : parse(Float64, ρ_raw)) : Float64(ρ_raw)
    geometry = get(model, "geometry", "star")
    dc_N_occ, dc_N_emp = geometry == "double chain" ?
        _double_chain_counts_from_bath(εₖ) : (nothing, nothing)
    if geometry == "double chain"
        @printf("    Double-chain bath split: N_occ = %d, N_emp = %d\n", dc_N_occ, dc_N_emp)
    end

    # Build AIM
    model_params = Dict{String,Any}(
        "model" => "Anderson Impurity Model",
        "N_orb" => N_orb, "N_bath" => N_bath,
        "U" => U, "U′" => get(model, "U_prime", U - 2 * get(model, "J", 0.0)), "J" => get(model, "J", 0.0),
        "εₖ" => εₖ, "Vₖ" => Vₖ,
        "conserve_qns" => get(model, "conserve_qns", true),
        "Geometry" => get(model, "geometry", "star"),
        "rho" => ρ,
    )
    if geometry == "double chain"
        model_params["N_occ"] = dc_N_occ
        model_params["N_emp"] = dc_N_emp
    end

    Ws, phys_idx, aux_x_idx, aux_y_idx = aim_mod.ftno_aim_model(model_params)
    H = ftn_mod.ForkTensorNetworkOperator(Ws, phys_idx, aux_x_idx, aux_y_idx)

    # Bethe lattice + star: iter1 uses ρ=0.5 (matches initial semicircular bath),
    # iter2+ uses config ρ (matches updated bath filling)
    ρ_init = (geometry == "star" && iteration == 1) ? 0.5 : ρ
    if geometry == "double chain"
        @printf("    Double-chain seed count: n_occ = %d\n", dc_N_occ + 1)
    end
    Ts, state_aux_x, state_aux_y, _ = aim_mod.ftns_initial_state(
        phys_idx, ρ_init;
        conserve_qns=get(model, "conserve_qns", true),
        geometry=geometry, N_occ=dc_N_occ, N_emp=dc_N_emp)

    dmrg_cfg = config["dmrg"]
    χˣ = dmrg_cfg["chi_x"]
    χʸ = dmrg_cfg["chi_y"]

    ψ = ftn_mod.ForkTensorNetworkState(Ts, phys_idx, state_aux_x, state_aux_y; χˣ=χˣ, χʸ=χʸ)

    # DMRG
    dmrg_params = ftn_mod.DMRGParams(;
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
    dmrg = ftn_mod.DMRG(dmrg_params)
    E₀, ψ_gs = ftn_mod.run_dmrg!(dmrg, H, ψ)
    @printf("    E₀ = %.10f\n", E₀)

    # Measure filling
    Lx = 2 * N_orb
    filling = zeros(Float64, Lx)
    println("    Impurity occupation:")
    for x in 1:Lx
        filling[x] = real(ftn_mod.expectation_value_ftn(ψ_gs, [(x, 1, "N")]))
        orb = (x + 1) ÷ 2
        spin = isodd(x) ? "↑" : "↓"
        @printf("      ⟨n⟩[orb %d %s] = %.6f\n", orb, spin, filling[x])
    end

    # Save ground state (remove old file to avoid HDF5 group conflict)
    h5file = joinpath(iter_dir, "ground_state.h5")
    isfile(h5file) && rm(h5file)
    ftn_mod.save_ftns(h5file, ψ_gs)
    ftn_mod.save_ftno(h5file, H)

    # Save E₀ (needed by step2)
    open(joinpath(iter_dir, "energy.dat"), "w") do f
        @printf(f, "%.15f\n", E₀)
    end

    # Save filling (needed by step3 for dmft_history.dat)
    open(joinpath(iter_dir, "filling.dat"), "w") do f
        @printf(f, "# site  orb  spin  n\n")
        for x in 1:Lx
            orb = (x + 1) ÷ 2
            spin = isodd(x) ? "up" : "dn"
            @printf(f, "%d  %d  %s  %.15f\n", x, orb, spin, filling[x])
        end
    end

    # Save bath params for this iteration
    save_bath_params(joinpath(iter_dir, "bath_params_input.dat"), εₖ, Vₖ)

    return E₀, filling
end

# ── Step 2: Green's Function ──

"""
    run_step2(config, iteration, site, gf_type, ftn_mod, gf_mod)

Load ground state, compute G^> or G^< for one site, save to text file.
"""
function run_step2(config, iteration::Int, site::Int, gf_type::String,
    ftn_mod, gf_mod)
    work_dir = config["paths"]["work_dir"]
    iter_dir = joinpath(work_dir, "iter$(iteration)")

    # Load ground state
    h5file = joinpath(iter_dir, "ground_state.h5")
    ψ_gs = ftn_mod.load_ftns(h5file)
    H = ftn_mod.load_ftno(h5file)
    E₀ = parse(Float64, readline(joinpath(iter_dir, "energy.dat")))

    solver_cfg = config["solver"]
    tdvp_cfg = config["tdvp"]

    α = get(solver_cfg, "theta", 0.2)
    δt = tdvp_cfg["dt"]
    max_step = tdvp_cfg["max_step"]

    # FTN function bundle
    ftn = (
        TDVP=ftn_mod.TDVP,
        TDVPParams=ftn_mod.TDVPParams,
        (run_tdvp!)=ftn_mod.run_tdvp!,
        overlap=ftn_mod.overlap_ftn,
        (apply_ops!)=ftn_mod.applying_local_operators!,
        norm=ftn_mod.norm_ftn,
        (normalize!)=ftn_mod.normalize_ftn!,
    )

    tdvp_params = ftn_mod.TDVPParams(;
        χˣ=tdvp_cfg["chi_x"], χʸ=tdvp_cfg["chi_y"],
        method=Symbol(get(tdvp_cfg, "method", "hybrid")),
        δt=δt,
        Ncut=get(tdvp_cfg, "Ncut", 10),
        subspace_expansion=Symbol(get(tdvp_cfg, "subspace_expansion", "none")),
        δ=get(tdvp_cfg, "delta", 0.1),
        verb_level=get(tdvp_cfg, "verb_level", 1),
        energy_shift=E₀
    )

    site_coord = (site, 1)  # (spin-orbital, impurity y=1)

    if gf_type == "greater"
        t_grid, G, S_hist, χˣ_hist, χʸ_hist = gf_mod.compute_greater(ftn, H, ψ_gs, E₀, site_coord, tdvp_params;
            α=α, max_step=max_step)
    elseif gf_type == "lesser"
        t_grid, G, S_hist, χˣ_hist, χʸ_hist = gf_mod.compute_lesser(ftn, H, ψ_gs, E₀, site_coord, tdvp_params;
            α=α, max_step=max_step)
    else
        error("Unknown gf_type: $gf_type. Use \"greater\" or \"lesser\".")
    end
    @printf("    max entanglement entropy: %.4f, max χˣ: %d, max χʸ: %d\n",
        maximum(S_hist), maximum(χˣ_hist), maximum(χʸ_hist))

    # Save
    outfile = joinpath(iter_dir, "G_$(gf_type)_site$(site).dat")
    open(outfile, "w") do f
        @printf(f, "# t  Re[G]  Im[G]  max_S  χˣ  χʸ\n")
        for i in eachindex(t_grid)
            @printf(f, "%.12f  %.15e  %.15e  %.4f  %d  %d\n",
                t_grid[i], real(G[i]), imag(G[i]), S_hist[i], χˣ_hist[i], χʸ_hist[i])
        end
    end

    return t_grid, G
end

# ── Step 3: Spectral + Bath Update ──

"""
    run_step3(config, iteration, gf_mod, bath_update_mod)

Load all G^≷, ESPRIT → G^R(ω), bath update, convergence check.
"""
function run_step3(config, iteration::Int, gf_mod, bath_update_mod)
    work_dir = config["paths"]["work_dir"]
    iter_dir = joinpath(work_dir, "iter$(iteration)")

    model = config["model"]
    solver_cfg = config["solver"]
    dmft_cfg = config["dmft"]
    esprit_cfg = config["esprit"]
    N_orb = model["N_orb"]
    D = model["half_bandwidth"]
    α = get(solver_cfg, "theta", 0.2)
    ph_symmetric = get(solver_cfg, "ph_symmetric", false)
    mixing_α = get(dmft_cfg, "mixing_gamma", 0.3)
    tol = get(dmft_cfg, "convergence_tol", 1e-4)
    ε_esprit = get(esprit_cfg, "epsilon", 1e-6)
    N_bath = model["N_bath"]
    tdvp_cfg = config["tdvp"]
    pole_filter_mode = get(esprit_cfg, "pole_filter_mode", "adaptive")
    Dt_max = D * tdvp_cfg["dt"] * tdvp_cfg["max_step"]
    pole_filter = get(esprit_cfg, "pole_filter_bound", -1.0 / Dt_max)

    spin_symmetric = get(solver_cfg, "spin_symmetric", true)
    orbital_symmetric = get(solver_cfg, "orbital_symmetric", true)
    adaptive_disc = get(dmft_cfg, "adaptive_discretization", true)
    N_sites = 2 * N_orb

    ω_range_raw = get(dmft_cfg, "omega_grid_range", 6.0)
    ω_npoints = get(dmft_cfg, "omega_grid_points", 2000)
    if ω_range_raw isa AbstractVector
        ω_min, ω_max = ω_range_raw[1] * D, ω_range_raw[2] * D
    else
        ω_min, ω_max = -ω_range_raw * D, ω_range_raw * D
    end
    ω_grid = collect(range(ω_min, ω_max, length=ω_npoints))
    conv_ω = get(dmft_cfg, "convergence_omega_range", [ω_min, ω_max])

    # Process each site
    all_gf = Vector{Any}(undef, N_sites)
    for site in 1:N_sites
        # orbital_symmetric: orbitals > 1 copy from orbital 1 (site 1 or 2)
        if orbital_symmetric && site > 2
            src_site = isodd(site) ? 1 : 2
            all_gf[site] = all_gf[src_site]
            cp(joinpath(iter_dir, "spectral_site$(src_site).dat"),
                joinpath(iter_dir, "spectral_site$(site).dat"); force=true)
            continue
        end
        # spin_symmetric: ↓ site (even) copies from ↑ site (odd)
        if spin_symmetric && iseven(site)
            all_gf[site] = all_gf[site-1]
            cp(joinpath(iter_dir, "spectral_site$(site - 1).dat"),
                joinpath(iter_dir, "spectral_site$(site).dat"); force=true)
            continue
        end

        G_gt_data = load_gf_data(joinpath(iter_dir, "G_greater_site$(site).dat"))
        t_grid = G_gt_data[:, 1]
        G_greater = G_gt_data[:, 2] .+ im .* G_gt_data[:, 3]

        if ph_symmetric
            G_lesser = conj.(G_greater)
        else
            G_lt_data = load_gf_data(joinpath(iter_dir, "G_lesser_site$(site).dat"))
            G_lesser = G_lt_data[:, 2] .+ im .* G_lt_data[:, 3]
        end

        δt = t_grid[2] - t_grid[1]

        gf, filtered_poles = gf_mod.complex_time_to_spectral(G_greater, G_lesser, δt, α; ε=ε_esprit,
            pole_filter_bound=pole_filter, pole_filter_mode=pole_filter_mode)
        @printf("    Site %d: pole_filter_mode = %s\n", site, pole_filter_mode)
        all_gf[site] = gf

        # Save ESPRIT poles/residues (retained)
        if hasproperty(gf, :ξ) && hasproperty(gf, :A)
            open(joinpath(iter_dir, "esprit_site$(site).dat"), "w") do f
                @printf(f, "# k  Re[ξ]  Im[ξ]  Re[A]  Im[A]  |A|\n")
                for k in eachindex(gf.ξ)
                    @printf(f, "%d  %.12e  %.12e  %.12e  %.12e  %.12e\n",
                        k, real(gf.ξ[k]), imag(gf.ξ[k]), real(gf.A[k]), imag(gf.A[k]), abs(gf.A[k]))
                end
            end
            @printf("    Site %d: %d ESPRIT poles retained\n", site, length(gf.ξ))
        end

        # Save filtered (discarded) poles
        if !isempty(filtered_poles.ξ)
            open(joinpath(iter_dir, "esprit_filtered_site$(site).dat"), "w") do f
                @printf(f, "# Poles removed by pole_filter_mode = %s\n", pole_filter_mode)
                @printf(f, "# k  Re[ξ]  Im[ξ]  Re[A]  Im[A]  |A|\n")
                for k in eachindex(filtered_poles.ξ)
                    @printf(f, "%d  %.12e  %.12e  %.12e  %.12e  %.12e\n",
                        k, real(filtered_poles.ξ[k]), imag(filtered_poles.ξ[k]),
                        real(filtered_poles.A[k]), imag(filtered_poles.A[k]), abs(filtered_poles.A[k]))
                end
            end
            @printf("    Site %d: %d poles filtered out\n", site, length(filtered_poles.ξ))
        end

        # Save spectral function per site
        A_ω = [gf_mod.spectral_function(gf, ω) for ω in ω_grid]
        open(joinpath(iter_dir, "spectral_site$(site).dat"), "w") do f
            @printf(f, "# ω  A(ω)\n")
            for (ω, A) in zip(ω_grid, A_ω)
                @printf(f, "%.8f  %.12e\n", ω, A)
            end
        end
    end

    # Bath update — per-site when symmetries are off, representative when on
    U = model["U"]
    J = get(model, "J", 0.0)
    U′ = get(model, "U_prime", U - 2J)
    μ = get(model, "mu", 0.0)
    ε_d = -U / 2.0 - (N_orb - 1) * (2U′ - J) / 2.0 + μ
    geometry = get(model, "geometry", "star")
    Lx = N_sites

    εₖ = zeros(Float64, Lx, N_bath + 1)
    Vₖ = zeros(Float64, Lx, N_bath + 1)
    δ = Inf
    δ_sum = 0.0
    δ_count = 0

    for site in 1:N_sites
        # Determine which site's GF to use
        src_site = site
        if orbital_symmetric && site > 2
            src_site = isodd(site) ? 1 : 2
        end
        if spin_symmetric && iseven(src_site)
            src_site = src_site - 1
        end

        gf_site = all_gf[src_site]

        # Bethe self-consistency: Δ(ω) = D²/4 · G(ω), as pole form
        Δ_coeff = D^2 / 4.0
        Δ_new_poles = gf_mod.scale_poles(gf_site, Δ_coeff)

        # Load old Δ pole form for this site
        Δ_old_poles_file = if iteration > 1
            joinpath(work_dir, "iter$(iteration - 1)", "hybridization_poles_site$(site).dat")
        else
            nothing
        end

        if Δ_old_poles_file !== nothing && isfile(Δ_old_poles_file)
            Δ_old_poles = gf_mod.load_pole_gf(Δ_old_poles_file)
            # Convergence check on grid (for compatibility)
            Δ_new_ω = [Δ_new_poles(ω) for ω in ω_grid]
            Δ_old_ω = [Δ_old_poles(ω) for ω in ω_grid]
            δ_site = bath_update_mod.check_convergence(Δ_new_ω, Δ_old_ω; ω_grid=ω_grid, ω_range=(conv_ω[1], conv_ω[2]))
            δ_sum += δ_site
            δ_count += 1
            # Mix in pole form — no grid information loss
            Δ_mixed_poles = gf_mod.mix_poles(Δ_new_poles, Δ_old_poles, mixing_α)
        else
            # Fallback: load the previous Δ from its ω-grid file
            Δ_old_file = if iteration > 1
                f = joinpath(work_dir, "iter$(iteration - 1)", "hybridization_site$(site).dat")
                isfile(f) ? f : nothing
            else
                nothing
            end
            if Δ_old_file !== nothing
                Δ_old_data = load_gf_data(Δ_old_file)
                Δ_old = Δ_old_data[:, 2] .+ im .* Δ_old_data[:, 3]
                Δ_new_ω = [Δ_new_poles(ω) for ω in ω_grid]
                δ_site = bath_update_mod.check_convergence(Δ_new_ω, Δ_old; ω_grid=ω_grid, ω_range=(conv_ω[1], conv_ω[2]))
                δ_sum += δ_site
                δ_count += 1
            end
            Δ_mixed_poles = Δ_new_poles
        end

        # Save Δ as pole form for next iteration
        gf_mod.save_pole_gf(joinpath(iter_dir, "hybridization_poles_site$(site).dat"), Δ_mixed_poles)

        # Save per-site hybridization on grid (for output/plotting)
        open(joinpath(iter_dir, "hybridization_site$(site).dat"), "w") do f
            @printf(f, "# ω  Re[Δ]  Im[Δ]\n")
            for ω in ω_grid
                Δ_val = Δ_mixed_poles(ω)
                @printf(f, "%.8f  %.15e  %.15e\n", ω, real(Δ_val), imag(Δ_val))
            end
        end

        # Self-energy: Σ(ω) = ω - ε_d - Δ(ω) - 1/G(ω)
        # Both Δ and G evaluated analytically from pole form
        open(joinpath(iter_dir, "selfenergy_site$(site).dat"), "w") do f
            @printf(f, "# ω  Re[Σ]  Im[Σ]\n")
            for ω in ω_grid
                Σ = ω - ε_d - Δ_coeff * gf_site(ω) - 1.0 / gf_site(ω)
                @printf(f, "%.8f  %.15e  %.15e\n", ω, real(Σ), imag(Σ))
            end
        end

        # Discretize bath using analytical Γ(ω) from mixed pole form
        Γ_analytical = ω -> max(-imag(Δ_mixed_poles(ω)) / π, 0.0)
        ω_min_disc = ω_min
        ω_max_disc = ω_max
        εₖ_site, Vₖ_site = bath_update_mod.discretize(Γ_analytical, ω_min_disc, ω_max_disc;
            N_bath=N_bath, N_orb=1, ε_d=ε_d, geometry=geometry, adaptive=adaptive_disc)
        if geometry == "double chain"
            N_occ_site, N_emp_site = _double_chain_counts_from_bath(εₖ_site)
            @printf("      site %d double-chain split: N_occ = %d, N_emp = %d\n",
                site, N_occ_site, N_emp_site)
        end
        # Extract single-orbital result (row 1) into per-site bath params
        εₖ[site, :] .= εₖ_site[1, :]
        Vₖ[site, :] .= Vₖ_site[1, :]
    end

    δ = δ_count > 0 ? δ_sum / δ_count : Inf

    save_bath_params(joinpath(iter_dir, "bath_params.dat"), εₖ, Vₖ)

    # Convergence log
    converged = δ < tol
    A_func = ω -> gf_mod.spectral_function(all_gf[1], ω)
    sum_rule, _ = quadgk(A_func, ω_min, ω_max; atol=1e-10, rtol=1e-8)

    open(joinpath(iter_dir, "convergence.dat"), "w") do f
        @printf(f, "iteration  %d\n", iteration)
        @printf(f, "delta      %.6e\n", δ)
        @printf(f, "converged  %s\n", converged)
        @printf(f, "sum_rule   %.8f\n", sum_rule)
    end

    # Load filling from step1
    filling_file = joinpath(iter_dir, "filling.dat")
    E₀_file = joinpath(iter_dir, "energy.dat")

    open(joinpath(iter_dir, "iteration_summary.dat"), "w") do f
        @printf(f, "# DMFT Iteration %d Summary\n", iteration)
        @printf(f, "# ─────────────────────────\n")

        # Energy
        if isfile(E₀_file)
            E₀ = parse(Float64, readline(E₀_file))
            @printf(f, "E0             %.15f\n", E₀)
        end

        # Filling
        if isfile(filling_file)
            @printf(f, "\n# Filling\n")
            for line in eachline(filling_file)
                startswith(line, "#") && continue
                @printf(f, "filling  %s\n", strip(line))
            end
        end

        # ESPRIT poles count per site
        @printf(f, "\n# ESPRIT\n")
        for site in 1:N_sites
            esprit_file = joinpath(iter_dir, "esprit_site$(site).dat")
            if isfile(esprit_file)
                n_poles = count(l -> !startswith(l, "#") && !isempty(strip(l)),
                    readlines(esprit_file))
                @printf(f, "esprit_poles  site=%d  n=%d\n", site, n_poles)
            end
        end

        # Convergence
        @printf(f, "\n# Convergence\n")
        @printf(f, "delta          %.6e\n", δ)
        @printf(f, "sum_rule       %.8f\n", sum_rule)
        @printf(f, "converged      %s\n", converged)
    end

    @printf("    Iter %d: δ = %.4e, sum_rule = %.6f, converged = %s\n",
        iteration, δ, sum_rule, converged)

    # Append to dmft_history.dat
    history_file = joinpath(work_dir, "dmft_history.dat")
    E₀_val = isfile(E₀_file) ? parse(Float64, readline(E₀_file)) : NaN
    filling_vals = Float64[]
    if isfile(filling_file)
        for line in eachline(filling_file)
            startswith(line, "#") && continue
            isempty(strip(line)) && continue
            parts = split(strip(line))
            push!(filling_vals, parse(Float64, parts[4]))
        end
    end

    write_header = !isfile(history_file)
    open(history_file, "a") do f
        if write_header
            fill_headers = join(["n_orb$(div(s+1,2))_$(isodd(s) ? "up" : "dn")" for s in 1:N_sites], "  ")
            @printf(f, "# iter  E0  %s  delta  sum_rule  converged\n", fill_headers)
        end
        @printf(f, "%d  %.10f", iteration, E₀_val)
        for n in filling_vals
            @printf(f, "  %.6f", n)
        end
        @printf(f, "  %.6e  %.6f  %s\n", δ, sum_rule, converged)
    end

    return converged, δ
end

end # module
