# scripts/dmft/DMFTLoop.jl
#
# DMFT loop orchestrator.
# Usage: julia --project=. scripts/dmft/DMFTLoop.jl configs/dmft_config_example.toml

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

# Load BathDiscretization for initial bath setup
using FTNCDMFT.Bath

function _double_chain_counts_from_bath(εₖ)
    bath_energies = vec(εₖ[1, 2:end])
    N_occ = count(ε -> ε <= 0.0, bath_energies)
    return N_occ, length(bath_energies) - N_occ
end

function run_dmft(config_path::String)
    config = TOML.parsefile(config_path)
    work_dir = config["paths"]["work_dir"]
    mkpath(work_dir)

    # Copy config to work dir and use the copy from here on
    cp(config_path, joinpath(work_dir, "dmft_config.toml"); force=true)
    config_path = joinpath(work_dir, "dmft_config.toml")

    model = config["model"]
    solver_cfg = config["solver"]
    dmft_cfg = config["dmft"]
    par_cfg = config["parallel"]

    N_orb = model["N_orb"]
    N_sites = 2 * N_orb
    max_iter = get(dmft_cfg, "max_iterations", 20)
    ph_symmetric = get(solver_cfg, "ph_symmetric", false)
    spin_symmetric = get(solver_cfg, "spin_symmetric", true)
    orbital_symmetric = get(solver_cfg, "orbital_symmetric", true)
    max_concurrent = get(par_cfg, "max_concurrent", 4)
    nodes = get(par_cfg, "nodes", String[])
    threaded_blocksparse = get(par_cfg, "threaded_blocksparse", false)

    # Step-specific threading
    step1_cfg = get(par_cfg, "step1", Dict())
    step2_cfg = get(par_cfg, "step2", Dict())
    s1_blas = get(step1_cfg, "blas_threads", 16)
    s1_jt = get(step1_cfg, "julia_threads", 1)
    s2_blas = get(step2_cfg, "blas_threads", 4)
    s2_jt = get(step2_cfg, "julia_threads", 1)

    scripts_dir = @__DIR__

    # Initialize bath
    initialize_bath(config, work_dir)

    U_val = model["U"]
    J_val = get(model, "J", 0.0)
    U′_val = get(model, "U_prime", U_val - 2J_val)

    println()
    println("╔══════════════════════════════════════════════════════════════╗")
    println("║  DMFT Loop — Fork Tensor Network Solver                     ")
    @printf("║  U = %.2fD, U' = %.2fD, J = %.2fD, N_orb = %d, N_bath = %d\n",
        model["U"] / model["half_bandwidth"], U′_val / model["half_bandwidth"], J_val / model["half_bandwidth"], N_orb, model["N_bath"])
    @printf("║  method = %s, θ = %.2f, geometry = %s\n",
        solver_cfg["method"], get(solver_cfg, "theta", 0.0), get(model, "geometry", "star"))
    @printf("║  ph_sym = %s, spin_sym = %s, orb_sym = %s\n",
        ph_symmetric, spin_symmetric, orbital_symmetric)
    println("╚══════════════════════════════════════════════════════════════╝")
    println()

    for iter in 1:max_iter
        println("\n" * "="^60)
        @printf("  DMFT Iteration %d / %d\n", iter, max_iter)
        println("="^60)

        iter_t0 = time()
        iter_dir = joinpath(work_dir, "iter$(iter)")
        mkpath(iter_dir)

        # ── Step 1: Ground state ──
        println("\n--- Step 1: Ground State ---")
        t1 = @elapsed begin
            cmd1 = _julia_cmd(joinpath(scripts_dir, "step1_ground_state.jl"),
                s1_jt, s1_blas, threaded_blocksparse,
                "--config", config_path, "--iteration", string(iter))
            log1 = joinpath(iter_dir, "step1.log")
            run(pipeline(pipeline(cmd1, stderr=stdout), `tee $log1`))
        end
        @printf("    Step 1 time: %.1f s\n", t1)

        # ── Step 2: Green's functions (parallel) ──
        println("\n--- Step 2: Green's Functions (parallel) ---")
        t2 = @elapsed begin
            tasks = build_task_list(N_sites, ph_symmetric, spin_symmetric, orbital_symmetric)
            run_parallel_tasks(tasks, config_path, iter, scripts_dir,
                max_concurrent, nodes, s2_jt, s2_blas, threaded_blocksparse)
        end
        @printf("    Step 2 time: %.1f s (%d tasks)\n", t2, length(tasks))

        # ── Step 3: Spectral + bath update ──
        println("\n--- Step 3: Spectral + Bath Update ---")
        t3 = @elapsed begin
            cmd3 = _julia_cmd(joinpath(scripts_dir, "step3_spectral.jl"),
                s1_jt, s1_blas, threaded_blocksparse,
                "--config", config_path, "--iteration", string(iter))
            log3 = joinpath(iter_dir, "step3.log")
            run(pipeline(pipeline(cmd3, stderr=stdout), `tee $log3`))
        end
        @printf("    Step 3 time: %.1f s\n", t3)

        # Clean up ground state HDF5 after step3 completes (keeps energy.dat, bath_params.dat)
        if !get(solver_cfg, "save_ground_state", true)
            h5file = joinpath(iter_dir, "ground_state.h5")
            isfile(h5file) && rm(h5file)
            println("    Removed ground_state.h5 (save_ground_state = false)")
        end

        iter_time = time() - iter_t0
        @printf("    Iteration %d total: %.1f s (Step1: %.1f, Step2: %.1f, Step3: %.1f)\n",
            iter, iter_time, t1, t2, t3)

        # Append timing to iteration summary
        open(joinpath(work_dir, "iter$(iter)", "timing.dat"), "w") do f
            @printf(f, "# step  time_s\n")
            @printf(f, "step1_dmrg   %.1f\n", t1)
            @printf(f, "step2_tdvp   %.1f\n", t2)
            @printf(f, "step3_spec   %.1f\n", t3)
            @printf(f, "total        %.1f\n", iter_time)
        end

        # Check convergence
        conv_file = joinpath(work_dir, "iter$(iter)", "convergence.dat")
        if isfile(conv_file)
            for line in eachline(conv_file)
                if startswith(line, "converged") && contains(line, "true")
                    println("\n*** DMFT converged at iteration $iter ***")
                    return iter
                end
            end
        end
    end

    println("\n*** DMFT did NOT converge after $max_iter iterations ***")
    return max_iter
end

function build_task_list(N_sites, ph_symmetric, spin_symmetric, orbital_symmetric)
    tasks = Tuple{Int,String}[]
    for site in 1:N_sites
        # spin_symmetric: skip even sites (↓), only compute odd sites (↑)
        if spin_symmetric && iseven(site)
            continue
        end
        # orbital_symmetric: skip all but first orbital (site 1)
        if orbital_symmetric && site > 2
            continue
        end
        push!(tasks, (site, "greater"))
        if !ph_symmetric
            push!(tasks, (site, "lesser"))
        end
    end
    return tasks
end

function run_parallel_tasks(tasks, config_path, iteration, scripts_dir,
    max_concurrent, nodes, julia_threads, blas_threads, threaded_blocksparse)
    work_dir = dirname(config_path)
    iter_dir = joinpath(work_dir, "iter$(iteration)")
    script = joinpath(scripts_dir, "step2_greens_function.jl")
    for batch_start in 1:max_concurrent:length(tasks)
        batch_end = min(batch_start + max_concurrent - 1, length(tasks))
        batch = tasks[batch_start:batch_end]

        procs = Base.Process[]
        log_files = String[]
        for (i, (site, gf_type)) in enumerate(batch)
            cmd = _julia_cmd(script, julia_threads, blas_threads, threaded_blocksparse,
                "--config", config_path, "--iteration", string(iteration),
                "--site", string(site), "--type", gf_type)

            if !isempty(nodes)
                node = nodes[mod1(i, length(nodes))]
                cmd = `ssh $node $(cmd)`
            end
            log_file = joinpath(iter_dir, "step2_site$(site)_$(gf_type).log")
            push!(log_files, log_file)
            p = run(pipeline(cmd, stdout=log_file, stderr=log_file); wait=false)
            push!(procs, p)
            println("    Launched: site=$site type=$gf_type (log: $log_file)")
        end

        # Wait for batch
        for (j, p) in enumerate(procs)
            wait(p)
            if p.exitcode != 0
                println("    *** Log from failed task: $(log_files[j]) ***")
                try println(read(log_files[j], String)) catch end
                error("Step 2 subprocess failed with exit code $(p.exitcode)")
            end
            # Print last few lines as summary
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

function initialize_bath(config, work_dir)
    model = config["model"]
    D = model["half_bandwidth"]
    N_orb = model["N_orb"]
    N_bath = model["N_bath"]
    U = model["U"]
    J = get(model, "J", 0.0)
    U′ = get(model, "U_prime", U - 2J)
    μ = get(model, "mu", 0.0)
    ε_d = -U / 2.0 - (N_orb - 1) * (2U′ - J) / 2.0 + μ

    Γ = bethe_hybridization(D)
    geometry = get(model, "geometry", "star")
    dmft_cfg = config["dmft"]
    adaptive = get(dmft_cfg, "adaptive_discretization", true)
    εₖ, Vₖ = discretize(Γ, -D, D; N_bath=N_bath, N_orb=N_orb, ε_d=ε_d, geometry=geometry,
        adaptive=adaptive)
    if geometry == "double chain"
        N_occ, N_emp = _double_chain_counts_from_bath(εₖ)
        @printf("    Initial double-chain split: N_occ = %d, N_emp = %d\n", N_occ, N_emp)
    end

    open(joinpath(work_dir, "initial_bath.dat"), "w") do f
        @printf(f, "# k  εₖ  Vₖ\n")
        for k in axes(εₖ, 2)
            @printf(f, "%d  %.15f  %.15f\n", k, εₖ[1, k], Vₖ[1, k])
        end
    end
    println("    Initial bath parameters saved.")
end

# ── Main ──
if abspath(PROGRAM_FILE) == @__FILE__
    if length(ARGS) < 1
        println("Usage: julia --project=. scripts/dmft/DMFTLoop.jl configs/dmft_config_example.toml")
        exit(1)
    end
    run_dmft(ARGS[1])
end
