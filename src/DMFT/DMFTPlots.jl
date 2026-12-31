# src/DMFT/DMFTPlots.jl
#
# Diagnostic plots for DMFT iterations.

module DMFTPlots

using Printf, Plots, LaTeXStrings
gr()

export plot_iteration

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

"""
    plot_iteration(config, iteration)

Generate diagnostic plots for a DMFT iteration:
  (a) G^>(t), G^<(t)  (b) πA(ω)D with Bethe DOS  (c) Δ(ω)
Saves PNG and PDF to the iteration directory.
"""
function plot_iteration(config, iteration::Int)
    work_dir = config["paths"]["work_dir"]
    iter_dir = joinpath(work_dir, "iter$(iteration)")

    model = config["model"]
    solver_cfg = config["solver"]
    N_orb = model["N_orb"]
    D = model["half_bandwidth"]
    U = model["U"]
    J = get(model, "J", 0.0)
    U′ = get(model, "U_prime", U - 2J)
    α = get(solver_cfg, "theta", 0.0)
    ph_symmetric = get(solver_cfg, "ph_symmetric", false)
    spin_symmetric = get(solver_cfg, "spin_symmetric", true)
    orbital_symmetric = get(solver_cfg, "orbital_symmetric", true)
    N_sites = 2 * N_orb

    # ω plot range from config (units of D)
    dmft_cfg = config["dmft"]
    ω_range_raw = get(dmft_cfg, "omega_grid_range", 6.0)
    if ω_range_raw isa AbstractVector
        ω_xlims = (ω_range_raw[1], ω_range_raw[2])
    else
        ω_xlims = (-ω_range_raw, ω_range_raw)
    end

    # Determine which sites to plot (only computed sites)
    plot_sites = collect(1:N_sites)
    if spin_symmetric
        plot_sites = filter(isodd, plot_sites)
    end
    if orbital_symmetric
        plot_sites = filter(s -> s <= 2, plot_sites)
    end

    for site in plot_sites
        orb = (site + 1) ÷ 2

        # Load G^>(t)
        G_gt_data = load_gf_data(joinpath(iter_dir, "G_greater_site$(site).dat"))
        t_grid = G_gt_data[:, 1]
        G_greater = G_gt_data[:, 2] .+ im .* G_gt_data[:, 3]

        # Load or compute G^<(t)
        if ph_symmetric
            G_lesser = conj.(G_greater)
        else
            G_lt_data = load_gf_data(joinpath(iter_dir, "G_lesser_site$(site).dat"))
            G_lesser = G_lt_data[:, 2] .+ im .* G_lt_data[:, 3]
        end

        # (a) G^>(t), G^<(t)
        Dt = D .* t_grid
        p1 = plot(Dt, real.(G_greater); label=L"\mathrm{Re}[G^>]", lw=1.5)
        plot!(p1, Dt, imag.(G_greater); label=L"\mathrm{Im}[G^>]", lw=1.5, ls=:dash)
        plot!(p1, Dt, real.(G_lesser); label=L"\mathrm{Re}[G^<]", lw=1.5, color=3)
        plot!(p1, Dt, imag.(G_lesser); label=L"\mathrm{Im}[G^<]", lw=1.5, ls=:dash, color=4)
        hline!(p1, [0.0]; color=:black, lw=0.3, label=false)
        plot!(p1; xlabel=L"Dt", ylabel=L"G(t;\alpha)",
            title=latexstring(@sprintf("(a)\\ G^{\\gtrless}(t;\\alpha=%.1f),\\ \\mathrm{orb\\ %d}", α, orb)))

        # (b) Spectral function A(ω)
        spec_data = load_gf_data(joinpath(iter_dir, "spectral_site$(site).dat"))
        ω_grid = spec_data[:, 1]
        A_ω = spec_data[:, 2]
        piAD = π .* A_ω .* D

        # Bethe DOS reference: πD · A₀(ω) = 2·sqrt(1 - (ω/D)²)
        ω_dos = range(-1.0, 1.0, length=500)
        piDA0 = 2.0 .* sqrt.(max.(1.0 .- ω_dos .^ 2, 0.0))

        p2 = plot(ω_grid ./ D, piAD; label=L"\pi A(\omega)D", lw=2, color=2)
        plot!(p2, collect(ω_dos), piDA0;
            label="Bethe DOS", ls=:dash, lw=1, color=:gray, fillrange=0, fillalpha=0.1, fillcolor=:gray)
        hline!(p2, [2.0]; color=:gray, lw=0.8, ls=:dot, label="Friedel")
        vline!(p2, [0.0]; color=:black, lw=0.3, ls=:dot, label=false)

        # Sum rule & Friedel check
        Δω = ω_grid[2] - ω_grid[1]
        sr = sum(A_ω) * Δω
        i0 = argmin(abs.(ω_grid))
        piAD0 = piAD[i0]
        plot!(p2; xlabel=L"\omega/D", ylabel=L"\pi A(\omega) D",
            title=latexstring(@sprintf("(b)\\ \\pi A(\\omega)D,\\ \\mathrm{orb\\ %d}", orb)),
            xlims=ω_xlims, ylims=(0, Inf))
        annotate!(p2, [(3.5, maximum(piAD) * 0.9,
            Plots.text(@sprintf("πA(0)D=%.3f\n∫Adω=%.3f", piAD0, sr), 7, :right))])

        # (c) Hybridization Δ(ω)
        hyb_file = joinpath(iter_dir, "hybridization_site$(site).dat")
        if !isfile(hyb_file)
            hyb_file = joinpath(iter_dir, "hybridization.dat")  # fallback: file name without the site index
        end
        if isfile(hyb_file)
            hyb_data = load_gf_data(hyb_file)
            ω_hyb = hyb_data[:, 1]
            Δ_re = hyb_data[:, 2]
            Δ_im = hyb_data[:, 3]

            p3 = plot(ω_hyb ./ D, Δ_re; label=L"\mathrm{Re}[\Delta(\omega)]", lw=1.5, color=1)
            plot!(p3, ω_hyb ./ D, Δ_im; label=L"\mathrm{Im}[\Delta(\omega)]", lw=1.5, color=2)
            hline!(p3, [0.0]; color=:black, lw=0.3, label=false)
            vline!(p3, [0.0]; color=:black, lw=0.3, ls=:dot, label=false)
            plot!(p3; xlabel=L"\omega/D", ylabel=L"\Delta(\omega)",
                title=L"(c)\ \Delta(\omega)", xlims=ω_xlims)

            # (d) Self-energy Σ(ω)
            se_file = joinpath(iter_dir, "selfenergy_site$(site).dat")
            if isfile(se_file)
                se_data = load_gf_data(se_file)
                ω_se = se_data[:, 1]
                Σ_re = se_data[:, 2]
                Σ_im = se_data[:, 3]

                p4 = plot(ω_se ./ D, Σ_re; label=L"\mathrm{Re}[\Sigma(\omega)]", lw=1.5, color=1)
                plot!(p4, ω_se ./ D, Σ_im; label=L"\mathrm{Im}[\Sigma(\omega)]", lw=1.5, color=2)
                hline!(p4, [0.0]; color=:black, lw=0.3, label=false)
                vline!(p4, [0.0]; color=:black, lw=0.3, ls=:dot, label=false)
                plot!(p4; xlabel=L"\omega/D", ylabel=L"\Sigma(\omega)",
                    title=L"(d)\ \Sigma(\omega)", xlims=ω_xlims)

                p = plot(p1, p2, p3, p4; layout=(2, 2), size=(1200, 800),
                    margin=5Plots.mm,
                    plot_title=latexstring(@sprintf("\\mathrm{iter\\ %d,\\ U=%.2fD,\\ U'=%.2fD,\\ J=%.2fD,\\ orb\\ %d}", iteration, U / D, U′ / D, J / D, orb)),
                    plot_titlefontsize=10)
            else
                p = plot(p1, p2, p3; layout=(1, 3), size=(1500, 400),
                    margin=5Plots.mm,
                    plot_title=latexstring(@sprintf("\\mathrm{iter\\ %d,\\ U=%.2fD,\\ U'=%.2fD,\\ J=%.2fD,\\ orb\\ %d}", iteration, U / D, U′ / D, J / D, orb)),
                    plot_titlefontsize=10)
            end
        else
            p = plot(p1, p2; layout=(1, 2), size=(1000, 400),
                margin=5Plots.mm,
                plot_title=latexstring(@sprintf("\\mathrm{iter\\ %d,\\ U=%.2fD,\\ U'=%.2fD,\\ J=%.2fD,\\ orb\\ %d}", iteration, U / D, U′ / D, J / D, orb)),
                plot_titlefontsize=10)
        end

        savefig(p, joinpath(iter_dir, @sprintf("dmft_iter%d_orb%d.png", iteration, orb)))
    end

    println("    Plots saved to $iter_dir")
end

end # module
