# scripts/cdmft/ClusterDMFTLoop.jl
#
# CDMFT loop orchestrator for 2-orbital 2-site cluster AIM.
# Usage: julia --project=. scripts/cdmft/ClusterDMFTLoop.jl configs/cdmft_config_example.toml
#
# Weak magnetic field on the arms (c↑, c↓, d↑, d↓): afm_h .* afm_h_pattern.
# If afm_h_pattern is not in the config, it follows from imp_init:
#   MO: [-1, -1, -1, 0]   spin-independent shift on c, magnetic moment seeded on d only
#   DE: [-1, 1, -1, 1]    opposite shifts for spin up and down on both orbitals
# The hybridization uses the opposite spin (spin swap): Δ_σ = t_b² G_{-σ}.

using TOML, Printf

const _PROJECT_ROOT = joinpath(@__DIR__, "..", "..")

function _julia_cmd(script, julia_threads, blas_threads, threaded_blocksparse, args...)
    jl = julia_threads > 1 ? `julia --project=$_PROJECT_ROOT -t $julia_threads` : `julia --project=$_PROJECT_ROOT`
    cmd = `$jl $script $(collect(args))`
    env = Dict("OPENBLAS_NUM_THREADS" => string(blas_threads),
               "MKL_NUM_THREADS" => string(blas_threads))
    if threaded_blocksparse
        env["ITENSORS_THREADED_BLOCKSPARSE"] = "1"
    end
    return addenv(cmd, env...)
end

using FTNCDMFT.Bath
using LinearAlgebra

using FTNCDMFT.ClusterOuterLoop

function run_cluster_dmft(config_path::String)
    config = TOML.parsefile(config_path)
    work_dir = config["paths"]["work_dir"]
    mkpath(work_dir)

    cp(config_path, joinpath(work_dir, "dmft_config.toml"); force=true)
    config_path = joinpath(work_dir, "dmft_config.toml")

    model = config["model"]
    solver_cfg = config["solver"]
    par_cfg = config["parallel"]

    N_orb = model["N_orb"]
    N_bath = model["N_bath"]
    ph_symmetric = get(solver_cfg, "ph_symmetric", false)
    spin_symmetric = get(solver_cfg, "spin_symmetric", true)
    orbital_symmetric = get(solver_cfg, "orbital_symmetric", true)
    max_concurrent = get(par_cfg, "max_concurrent", 4)
    nodes = get(par_cfg, "nodes", String[])
    threaded_blocksparse = get(par_cfg, "threaded_blocksparse", false)

    step1_cfg = get(par_cfg, "step1", Dict())
    step2_cfg = get(par_cfg, "step2", Dict())
    s1_blas = get(step1_cfg, "blas_threads", 16)
    s1_jt = get(step1_cfg, "julia_threads", 1)
    s2_blas = get(step2_cfg, "blas_threads", 4)
    s2_jt = get(step2_cfg, "julia_threads", 1)

    scripts_dir = @__DIR__

    # Initialize bath (cluster format)
    initialize_cluster_bath(config, work_dir)

    U_val = model["U"]
    J_val = get(model, "J", 0.0)
    U′_val = get(model, "U_prime", U_val - 2J_val)
    t_val = model["t_cluster"]

    println()
    println("╔══════════════════════════════════════════════════════════════╗")
    println("║  Cluster DMFT Loop — Fork Tensor Network Solver  ")
    # t_cluster can be a single number or one value per arm.
    t_disp = t_val isa Number ? string(round(t_val; digits=2)) :
             string(round.(Float64.(t_val); digits=2))
    @printf("║  U = %.2f, U' = %.2f, J = %.2f, t = %s\n", U_val, U′_val, J_val, t_disp)
    @printf("║  N_orb = %d, N_bath = %d, N_cluster_sites = 2\n", N_orb, N_bath)
    @printf("║  method = %s, θ = %.2f\n",
        solver_cfg["method"], get(solver_cfg, "theta", 0.0))
    @printf("║  ph_sym = %s, spin_sym = %s, orb_sym = %s\n",
        ph_symmetric, spin_symmetric, orbital_symmetric)
    dmft_cfg_banner = get(config, "dmft", Dict())
    if get(dmft_cfg_banner, "afm", false)
        @printf("║  AFM: h = %.4f (on through iter %d), pattern = %s, spin-swap self-consistency\n",
            get(model, "afm_h", 0.0), get(dmft_cfg_banner, "afm_h_iters", 5),
            string(Bath.afm_field_pattern(model)))
    end
    println("╚══════════════════════════════════════════════════════════════╝")
    println()

    max_iterations = get(get(config, "dmft", Dict()), "max_iterations", 1)

    converged_flag = false
    for iter in 1:max_iterations
        iter_dir = joinpath(work_dir, "iter$(iter)")
        mkpath(iter_dir)
        iter_t0 = time()

        # ── Step 1: Ground state ──
        println("\n--- Step 1: Ground State ---")
        t1 = @elapsed begin
            cmd1 = _julia_cmd(joinpath(scripts_dir, "cluster_step1_ground_state.jl"),
                s1_jt, s1_blas, threaded_blocksparse,
                "--config", config_path, "--iteration", string(iter))
            log1 = joinpath(iter_dir, "step1.log")
            run(pipeline(pipeline(cmd1, stderr=stdout), `tee $log1`))
        end
        @printf("    Step 1 time: %.1f s\n", t1)

        # ── Step 2: Green's functions ──
        println("\n--- Step 2: Matrix Green's Functions ---")
        t2 = @elapsed begin
            tasks = build_cluster_task_list(N_orb, ph_symmetric, spin_symmetric, orbital_symmetric)
            run_cluster_parallel_tasks(tasks, config_path, iter, scripts_dir,
                max_concurrent, nodes, s2_jt, s2_blas, threaded_blocksparse)
        end
        @printf("    Step 2 time: %.1f s (%d tasks)\n", t2, length(tasks))


        println("\n--- Step 3: Matrix ESPRIT + CDMFT update ---")
        t3 = @elapsed begin
            cmd3 = _julia_cmd(joinpath(scripts_dir, "cluster_step3_spectral.jl"),
                s1_jt, s1_blas, threaded_blocksparse,
                "--config", config_path, "--iteration", string(iter))
            log3 = joinpath(iter_dir, "step3.log")
            run(pipeline(pipeline(cmd3, stderr=stdout), `tee $log3`))
        end
        @printf("    Step 3 time: %.1f s\n", t3)

        iter_time = time() - iter_t0
        @printf("    Total: %.1f s (Step1: %.1f, Step2: %.1f, Step3: %.1f)\n", iter_time, t1, t2, t3)

        open(joinpath(iter_dir, "timing.dat"), "w") do f
            @printf(f, "# step  time_s\n")
            @printf(f, "step1_dmrg   %.1f\n", t1)
            @printf(f, "step2_tdvp   %.1f\n", t2)
            @printf(f, "step3_esprit %.1f\n", t3)
            @printf(f, "total        %.1f\n", iter_time)
        end

        conv = read_convergence(iter_dir)
        @printf("    iter %d: delta_Delta = %.4e, converged = %s\n", iter, conv.delta, conv.converged)
        if conv.converged
            converged_flag = true
            println("\n[Cluster DMFT] Converged at iteration $iter (delta_Delta=$(conv.delta)).")
            break
        end
    end

    converged_flag ||
        println("\n[Cluster DMFT] Reached max iterations ($max_iterations) without convergence.")
    return converged_flag
end


function read_convergence(iter_dir::AbstractString)
    path = joinpath(iter_dir, "convergence.dat")
    isfile(path) || throw(ArgumentError("missing convergence file: $path"))
    delta = Inf
    converged = false
    for line in eachline(path)
        parts = split(strip(line))
        length(parts) >= 2 || continue
        if parts[1] == "delta_Delta"
            delta = parse(Float64, parts[2])
        elseif parts[1] == "converged"
            converged = lowercase(parts[2]) == "true"
        end
    end
    return (delta=delta, converged=converged)
end


function build_cluster_task_list(N_orb, ph_symmetric, spin_symmetric, orbital_symmetric)
    tasks = NamedTuple{(:arm_x, :site_j, :direction), Tuple{Int, Int, String}}[]
    orb_range = orbital_symmetric ? [1] : 1:N_orb
    spin_range = spin_symmetric ? [1] : [1, 2]

    for orb in orb_range
        for spin_idx in spin_range
            arm_x = 2 * (orb - 1) + spin_idx
            for sj in [1, 2]
                push!(tasks, (arm_x=arm_x, site_j=sj, direction="greater"))
                if !ph_symmetric
                    push!(tasks, (arm_x=arm_x, site_j=sj, direction="lesser"))
                end
            end
        end
    end
    return tasks
end


function run_cluster_parallel_tasks(tasks, config_path, iteration, scripts_dir,
    max_concurrent, nodes, julia_threads, blas_threads, threaded_blocksparse)
    work_dir = dirname(config_path)
    iter_dir = joinpath(work_dir, "iter$(iteration)")
    script = joinpath(scripts_dir, "cluster_step2_greens_function.jl")

    for batch_start in 1:max_concurrent:length(tasks)
        batch_end = min(batch_start + max_concurrent - 1, length(tasks))
        batch = tasks[batch_start:batch_end]

        procs = Base.Process[]
        log_files = String[]
        for (i, task) in enumerate(batch)
            cmd = _julia_cmd(script, julia_threads, blas_threads, threaded_blocksparse,
                "--config", config_path, "--iteration", string(iteration),
                "--arm", string(task.arm_x), "--site_j", string(task.site_j),
                "--type", task.direction)

            if !isempty(nodes)
                node = nodes[mod1(i, length(nodes))]
                cmd = `ssh $node $(cmd)`
            end
            log_file = joinpath(iter_dir, "step2_arm$(task.arm_x)_site$(task.site_j)_$(task.direction).log")
            push!(log_files, log_file)
            p = run(pipeline(cmd, stdout=log_file, stderr=log_file); wait=false)
            push!(procs, p)
            println("    Launched: arm=$(task.arm_x) site_j=$(task.site_j) type=$(task.direction)")
        end

        for (j, p) in enumerate(procs)
            wait(p)
            if p.exitcode != 0
                println("    *** Log from failed task: $(log_files[j]) ***")
                try println(read(log_files[j], String)) catch end
                error("Step 2 subprocess failed with exit code $(p.exitcode)")
            end
            try
                lines = readlines(log_files[j])
                for l in lines[max(1, end-2):end]
                    println("    ", l)
                end
            catch end
        end
        println("    Batch $(batch_start):$(batch_end) complete.")
    end
end


# Non-interacting (Σ = 0) seed: converge the outer loop with spin swap and a common μ
# to get the local Green's function (2×2×Nω for each arm) at the target occupation N_target.
# The returned mu0 is only recorded; it is not the μ of the interacting problem.
function sigma0_gloc_seed(ω_grid::AbstractVector{<:Real};
    D::Real, t_cluster::AbstractVector{<:Real},
    h_arms::AbstractVector{<:Real},   # magnetic field on each arm (afm_h .* afm_h_pattern)
    eta::Real,
    N_target::Real, alpha_mu::Real=0.1,
    outer_tol::Real=1e-5, outer_max_iter::Int=500,
    inner_tol::Real=1e-5, inner_max_iter::Int=10000)
    length(t_cluster) == 4 ||
        throw(ArgumentError("sigma0_gloc_seed expects 4 arms (2-orb 2-spin); got $(length(t_cluster))"))
    length(h_arms) == 4 ||
        throw(ArgumentError("h_arms must have 4 arm entries; got $(length(h_arms))"))
    Nw = length(ω_grid)
    t_b = D / 2

    # Analytic starting point for each arm (without the magnetic field)
    G_init = [Bath.noninteracting_cluster_gloc_seed(ω_grid; D=D, t_loc=t_cluster[a]) for a in 1:4]

    # 8×8 block-diagonal G, Σ = 0, and T_LOC with the magnetic field
    GF = zeros(ComplexF64, 8, 8, Nw)
    SF = zeros(ComplexF64, 8, 8, Nw)          # Σ = 0
    T_LOC = zeros(ComplexF64, 8, 8)
    for a in 1:4
        r = (2a - 1):(2a)
        GF[r, r, :] .= G_init[a]
        hd = [h_arms[a], h_arms[a]]       # same field on both cluster sites
        T_LOC[r, r] .= ComplexF64.(-t_cluster[a] .* [0.0 1.0; 1.0 0.0] .+ Diagonal(hd))
    end

    outer = outer_mu_converge(GF, SF, ω_grid;
        mu_init=0.0,      # the Σ = 0 band lies within |ω| ≲ t + D, so start inside it
        eta=eta, T_LOC=T_LOC, t_b=t_b,
        N_target=N_target, alpha_mu=alpha_mu,
        outer_tol=outer_tol, outer_max_iter=outer_max_iter,
        inner_tol=inner_tol, inner_max_iter=inner_max_iter,
        verbose=false, swap_idx=[3, 4, 1, 2, 7, 8, 5, 6])
    outer.converged ||
        @warn "sigma0_gloc_seed: Σ=0 outer loop not converged; using last iterate" mu = outer.mu N = outer.N

    G0_arms = [Array(outer.G_loc[(2a - 1):(2a), (2a - 1):(2a), :]) for a in 1:4]
    return outer.mu, G0_arms
end

function initialize_cluster_bath(config, work_dir)
    model = config["model"]
    D = model["half_bandwidth"]
    N_orb = model["N_orb"]
    N_bath = model["N_bath"]
    U = model["U"]
    J = get(model, "J", 0.0)
    U′ = get(model, "U_prime", U - 2J)
    μ = get(model, "mu", 0.0)
    ε_d = -U / 2.0 - (N_orb - 1) * (2U′ - J) / 2.0 + μ

    dmft_cfg = get(config, "dmft", Dict())
    adaptive = get(dmft_cfg, "adaptive_discretization", true)
    psd_tol = get(dmft_cfg, "psd_tol", 1e-10)
    ω_range_raw = get(dmft_cfg, "omega_grid_range", 6.0)
    ω_npoints = get(dmft_cfg, "omega_grid_points", 2000)
    # omega_grid_range is an absolute energy (not multiplied by D).
    if ω_range_raw isa AbstractVector
        ω_min, ω_max = Float64(ω_range_raw[1]), Float64(ω_range_raw[2])
    else
        ω_min, ω_max = -Float64(ω_range_raw), Float64(ω_range_raw)
    end
    ω_grid = collect(range(ω_min, ω_max, length=ω_npoints))
    # t_cluster: one value per arm (c↑, c↓, d↑, d↓); a single number is used for all arms.
    t_cluster = model["t_cluster"]
    if !(t_cluster isa AbstractVector)
        t_cluster = fill(Float64(t_cluster), 2 * N_orb)
    end
    eta = get(dmft_cfg, "eta", 1e-2)
    # The outer-loop μ has the opposite sign to mu in the config.
    mu_seed = -μ

    # AFM: the initial bath is used in iteration 1, so it includes the magnetic field
    # unless afm_h_iters = 0.
    afm = get(dmft_cfg, "afm", false)
    afm_h = get(model, "afm_h", 0.0)
    afm_h_iters = get(dmft_cfg, "afm_h_iters", 5)
    h_seed = (afm && 1 <= afm_h_iters) ? afm_h : 0.0
    # Explicit afm_h_pattern, or the default pattern of imp_init.
    afm_h_pattern = afm ? Bath.afm_field_pattern(model) : zeros(2 * N_orb)
    h_arms_seed = h_seed .* afm_h_pattern

    # Outer-loop parameters for the Σ = 0 seed (same keys as in step 3)
    target_N = get(dmft_cfg, "target_N", 1.0)
    alpha_mu = get(dmft_cfg, "alpha_mu", 0.1)
    outer_tol = get(dmft_cfg, "outer_tol", 1e-5)
    outer_max_iter = get(dmft_cfg, "outer_max_iter", 500)
    inner_tol = get(dmft_cfg, "inner_tol", 1e-5)
    inner_max_iter = get(dmft_cfg, "inner_max_iter", 10000)

    # afm = true:  Σ = 0 seed at the target occupation. Δ0 of each arm uses G_loc of the opposite
    #              spin and is discretized separately; the magnetic field shifts the impurity levels.
    # afm = false: analytic non-interacting seed.
    if afm
        mu0, G0_arms = sigma0_gloc_seed(ω_grid;
            D=D, t_cluster=Float64.(t_cluster), h_arms=h_arms_seed, eta=eta,
            N_target=target_N, alpha_mu=alpha_mu,
            outer_tol=outer_tol, outer_max_iter=outer_max_iter,
            inner_tol=inner_tol, inner_max_iter=inner_max_iter)

        t_b = D / 2
        Lx = 2 * N_orb
        Lx == 4 || error("sigma0 seed path expects Lx = 4 arms; got $Lx")
        seed_swap(a) = isodd(a) ? a + 1 : a - 1
        ε_arms = Vector{Vector{Float64}}(undef, Lx)
        V_arms = Vector{Matrix{ComplexF64}}(undef, Lx)
        for a in 1:Lx
            Δ0 = (t_b^2) .* G0_arms[seed_swap(a)]   # G_loc of the opposite spin
            ε_l, V_l = Bath.discretize_hybridization_matrix(ω_grid, Δ0;
                N_bath=N_bath, adaptive=adaptive, psd_tol=psd_tol)
            ε_arms[a] = Float64.(ε_l)
            V_arms[a] = Matrix{ComplexF64}(V_l)
        end
        h_diags = [[h_arms_seed[a], h_arms_seed[a]] for a in 1:Lx]
        εₖ, Vₖ = Bath.cluster_bath_from_levels(ε_arms, V_arms;
            N_orb=N_orb, ε_d=ε_d, h_diags=h_diags)

        # Record mu0 and the seed occupation of each arm.
        open(joinpath(work_dir, "sigma0_seed.dat"), "w") do f
            @printf(f, "mu0  %.15e\n", mu0)
            for a in 1:Lx
                @printf(f, "seed_N_arm%d  %.15e\n", a,
                    ClusterOuterLoop.occupation(G0_arms[a], ω_grid))
            end
        end
        @printf("    [sigma0 seed] mu0 = %.6f  (recorded only; not used for the impurity levels)\n", mu0)
    else
        seed = Bath.initial_cluster_bath_from_gloc_seed(ω_grid;
            D=D, t_cluster=Float64.(t_cluster), N_bath=N_bath, N_orb=N_orb,
            ε_d=ε_d, η=eta, μ_seed=mu_seed,
            afm=false, afm_h=0.0,
            adaptive=adaptive, psd_tol=psd_tol)
        εₖ, Vₖ = seed.εₖ, seed.Vₖ
    end

    save_cluster_bath_params(joinpath(work_dir, "initial_bath.dat"), εₖ, Vₖ)
    if afm
        println("    Initial cluster bath parameters saved (Σ=0 doped G_loc⁰ seed, AFM: spin-swap Δ0, h_arms = $h_arms_seed).")
    else
        println("    Initial cluster bath parameters saved (non-interacting G_loc seed).")
    end
end


# ── Main ──
if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 1
        println("Usage: julia --project=. scripts/cdmft/ClusterDMFTLoop.jl configs/cdmft_config_example.toml")
        exit(1)
    end
    run_cluster_dmft(ARGS[1])
end
