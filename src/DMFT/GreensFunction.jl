# src/DMFT/GreensFunction.jl
module GreensFunction

using LinearAlgebra, Printf, ITensors

export SpectralRepresentation, ComplexPoleGF, GridGF
export spectral_function

abstract type SpectralRepresentation end

spectral_function(g::SpectralRepresentation, ω::Real) = -imag(g(ω)) / π

struct ComplexPoleGF <: SpectralRepresentation
    A::Vector{ComplexF64}
    ξ::Vector{ComplexF64}
    η::Float64
end

function (g::ComplexPoleGF)(ω::Real)
    return sum(g.A ./ (ω + im * g.η .- g.ξ))
end

"""
    mix_poles(gf_new, gf_old, γ; weight_tol=1e-10) -> ComplexPoleGF

Mix two ComplexPoleGF: Δ_mixed = γ·gf_new + (1-γ)·gf_old.
Poles are concatenated with scaled weights, then pruned by |A| < weight_tol.
"""
function mix_poles(gf_new::ComplexPoleGF, gf_old::ComplexPoleGF, γ::Real;
    weight_tol::Float64=1e-10)
    A_mixed = vcat(γ .* gf_new.A, (1 - γ) .* gf_old.A)
    ξ_mixed = vcat(gf_new.ξ, gf_old.ξ)

    # Prune negligible poles
    keep = abs.(A_mixed) .>= weight_tol
    return ComplexPoleGF(A_mixed[keep], ξ_mixed[keep], gf_new.η)
end

"""
    scale_poles(gf, c) -> ComplexPoleGF

Return a new ComplexPoleGF with weights scaled by c: c·gf(ω).
"""
function scale_poles(gf::ComplexPoleGF, c::Number)
    return ComplexPoleGF(c .* gf.A, copy(gf.ξ), gf.η)
end

export mix_poles, scale_poles

struct GridGF <: SpectralRepresentation
    ω_grid::Vector{Float64}
    G_ω::Vector{ComplexF64}
end

function (g::GridGF)(ω::Real)
    grid = g.ω_grid
    vals = g.G_ω
    if ω <= grid[1]
        return vals[1]
    elseif ω >= grid[end]
        return vals[end]
    end
    idx = searchsortedlast(grid, ω)
    idx = clamp(idx, 1, length(grid) - 1)
    t = (ω - grid[idx]) / (grid[idx+1] - grid[idx])
    return (1 - t) * vals[idx] + t * vals[idx+1]
end

include("ESPRIT.jl")
using .ESPRIT
import .ESPRIT: _find_gap_cutoff

export analytic_continuation_esprit
export complex_time_to_spectral

"""
    analytic_continuation_esprit(G_R_t, Δt; ε=1e-6, η=1e-10,
        pole_filter_bound=0.0, pole_filter_mode="adaptive") -> ComplexPoleGF

Apply ESPRIT to retarded Green's function G^R(t) to extract complex pole representation.
This is Pass 2 of the 2-pass pipeline.

G^R(t) ≈ -iθ(t) ∑ Aₗ exp(-iξₗ t)  →  G^R(ω) = ∑ Aₗ / (ω + iη - ξₗ)

Pole filtering modes:
- "adaptive": causality filter, then the adaptive filter (unresolved and tiny-weight poles)
- "fixed": single pole_filter_bound on Im[ξ]
"""
function analytic_continuation_esprit(G_R_t::AbstractVector{<:Number}, Δt::Real;
    ε::Real=1e-6, η::Float64=1e-10,
    pole_filter_bound::Float64=0.0,
    pole_filter_mode::String="adaptive")
    result = esprit(ComplexF64.(G_R_t), Δt; ε=ε)

    ξ_all = im .* result.s
    A_all = im .* solve_vandermonde(ComplexF64.(G_R_t), result.s, Δt)

    if pole_filter_mode == "adaptive"
        # Causality: keep only lower half plane poles
        causality_tol = 1e-8
        keep = imag.(ξ_all) .<= causality_tol

        # Adaptive filter: unresolved + tiny weight
        if count(keep) >= 2
            ξ_causal = ξ_all[keep]
            A_causal = A_all[keep]
            r = abs.(A_causal) ./ maximum(abs.(A_causal))
            t_max = (length(G_R_t) - 1) * Δt
            u = (-imag.(ξ_causal)) .* t_max

            c_w = _find_gap_cutoff(r)
            c_γ = _find_gap_cutoff(u)

            # Both gaps must be found for the adaptive filter to apply
            if isinf(c_w) || isinf(c_γ)
                adaptive_keep = trues(length(r))
            else
                adaptive_keep = .!((r .< c_w) .& (u .< c_γ))
            end

            # Map back to full index
            causal_indices = findall(keep)
            for (i, ci) in enumerate(causal_indices)
                if !adaptive_keep[i]
                    keep[ci] = false
                end
            end
        end
    else
        # Fixed mode
        keep = imag.(ξ_all) .<= pole_filter_bound
    end

    if !any(keep)
        @warn "All poles filtered out! Returning empty ComplexPoleGF."
        return ComplexPoleGF(ComplexF64[], ComplexF64[], η), (ξ=ξ_all, A=A_all)
    end

    # Vandermonde refit with kept poles
    ξ_kept = ξ_all[keep]
    s_kept = -im .* ξ_kept
    A_kept = im .* solve_vandermonde(ComplexF64.(G_R_t), s_kept, Δt)

    filtered = .!keep
    ξ_filtered = ξ_all[filtered]
    A_filtered = A_all[filtered]

    return ComplexPoleGF(A_kept, ξ_kept, η), (ξ=ξ_filtered, A=A_filtered)
end

"""
    complex_time_to_spectral(G_greater_ct, G_lesser_ct, Δt, α;
                             ε=1e-6, η=1e-10, pole_filter_bound=0.0,
                             pole_filter_mode="adaptive") -> ComplexPoleGF

Full ESPRIT 2-pass pipeline: complex-time G^≷(t;α) → real-frequency G^R(ω).
`α` is the contour angle θ of the paper (`theta` in the config).

Pass 1: Fit G^>(t;α), G^<(t;α) with ESPRIT, filter divergent modes,
        reconstruct real-time G^>(t), G^<(t).
Pass 2: Form G^R(t), apply ESPRIT again → complex pole representation.

Reference: Yu et al. 2025, Section II.C
"""
function complex_time_to_spectral(G_greater_ct::AbstractVector{<:Number},
    G_lesser_ct::AbstractVector{<:Number},
    Δt::Real, α::Real;
    ε::Real=1e-6, η::Float64=1e-10,
    pole_filter_bound::Float64=0.0,
    pole_filter_mode::String="adaptive")
    N = length(G_greater_ct)
    t_grid = collect(0:N-1) .* Δt

    # ── Pass 1: ESPRIT on complex-time data ──
    res_greater = esprit(ComplexF64.(G_greater_ct), Δt; ε=ε)
    res_lesser = esprit(ComplexF64.(G_lesser_ct), Δt; ε=ε)

    # Filter: remove modes that diverge on real-time axis
    # G^> contour: z₁ = e^{-iα}t → s_real = s_ct · e^{+iα}
    # G^< contour: z₂ = e^{+iα}t → s_real = s_ct · e^{-iα}
    rotation_gt = exp(im * α)
    rotation_lt = exp(-im * α)

    keep_gt = abs.(exp.(res_greater.s .* rotation_gt .* Δt)) .<= 1.0 + 1e-10
    filtered_gt = filter_and_refit(ComplexF64.(G_greater_ct), res_greater.s, Δt, keep_gt)

    keep_lt = abs.(exp.(res_lesser.s .* rotation_lt .* Δt)) .<= 1.0 + 1e-10
    filtered_lt = filter_and_refit(ComplexF64.(G_lesser_ct), res_lesser.s, Δt, keep_lt)

    # Reconstruct real-time Green's functions (Eq. 10)
    G_greater_rt = zeros(ComplexF64, N)
    for l in eachindex(filtered_gt.s)
        G_greater_rt .+= filtered_gt.R[l] .* exp.(filtered_gt.s[l] .* rotation_gt .* t_grid)
    end

    G_lesser_rt = zeros(ComplexF64, N)
    for l in eachindex(filtered_lt.s)
        G_lesser_rt .+= filtered_lt.R[l] .* exp.(filtered_lt.s[l] .* rotation_lt .* t_grid)
    end

    # Form G^R(t) = θ(t)[G^>(t) - G^<(t)], θ(t)=1 since t≥0
    G_R_t = G_greater_rt .- G_lesser_rt

    # ── Pass 2: ESPRIT on G^R(t) → ComplexPoleGF ──
    return analytic_continuation_esprit(G_R_t, Δt; ε=ε, η=η,
        pole_filter_bound=pole_filter_bound,
        pole_filter_mode=pole_filter_mode)
end

export compute_greater, compute_lesser

"""
    compute_greater(ftn, H, ψ₀, E₀, site, tdvp_params; α=0.0, max_step=100,
                    op_create="Cdag", overlap_ops=nothing)

Compute G^>(t) = -i⟨c(t)c†(0)⟩ via complex-time TDVP.

If `overlap_ops` is provided (e.g. ["d1†", "d2†"]), measures overlap with each
operator applied to ψ₀, returning a matrix G where G[i,:] = G^>_{i,j}(t).
Otherwise returns the diagonal G^>_{j,j}(t) as before.

Returns: (t_grid, G_greater, S_history, χˣ_history, χʸ_history)
"""
function compute_greater(ftn, H, ψ₀, E₀::Real, site::Tuple{Int,Int}, tdvp_params;
    α::Real=0.0, max_step::Int=100,
    op_create::String="Cdag", overlap_ops::Union{Nothing,Vector{String}}=nothing)

    site_x, site_y = site
    δt = real(tdvp_params.δt)
    t_grid = collect(0:max_step) .* δt
    E₀_residual = E₀ - tdvp_params.energy_shift

    # Particle excitation: op_create|ψ₀⟩
    ψ_plus = deepcopy(ψ₀)
    ftn.apply_ops!(ψ_plus, [(site_x, site_y, op_create)])
    n_plus = ftn.norm(ψ_plus)
    ftn.normalize!(ψ_plus)

    # Overlap states
    if overlap_ops === nothing
        # Single diagonal: overlap with same excitation
        ψ_ovlp = [(state=deepcopy(ψ_plus), norm=n_plus)]
    else
        ψ_ovlp = map(overlap_ops) do op_o
            ψ_tmp = deepcopy(ψ₀)
            ftn.apply_ops!(ψ_tmp, [(site_x, site_y, op_o)])
            n_o = ftn.norm(ψ_tmp)
            ftn.normalize!(ψ_tmp)
            (state=ψ_tmp, norm=n_o)
        end
    end
    N_ovlp = length(ψ_ovlp)

    # Complex time step
    δt_ct = ComplexF64(δt * exp(-im * α))

    # Setup TDVP
    p = tdvp_params
    tdvp = ftn.TDVP(ftn.TDVPParams(;
        χˣ=p.χˣ, χʸ=p.χʸ, method=p.method, δt=δt_ct,
        Ncut=p.Ncut, subspace_expansion=p.subspace_expansion,
        δ=p.δ, verb_level=0, energy_shift=p.energy_shift))

    G_greater = Matrix{ComplexF64}(undef, N_ovlp, max_step + 1)
    for i in 1:N_ovlp
        ovlp_0 = ftn.overlap(ψ_ovlp[i].state, ψ_plus)
        G_greater[i, 1] = -im * ψ_ovlp[i].norm * n_plus * ovlp_0
    end
    S_history = Vector{Float64}(undef, max_step + 1)
    χˣ_history = Vector{Int}(undef, max_step + 1)
    χʸ_history = Vector{Int}(undef, max_step + 1)
    S_history[1] = 0.0
    χˣ_history[1] = maximum(dim(ψ_plus.aux_x_idx[x]) for x in 1:ψ_plus.Lx-1)
    χʸ_history[1] = maximum(dim(ψ_plus.aux_y_idx[x,y]) for x in 1:ψ_plus.Lx for y in 1:ψ_plus.Ly-1)

    log_norm = 0.0 + 0.0im
    for step in 1:max_step
        ψ_plus.max_S = 0.0
        ftn.run_tdvp!(tdvp, H, ψ_plus, 1)

        nrm = ftn.norm(ψ_plus)
        ftn.normalize!(ψ_plus)
        log_norm += log(complex(nrm))

        t = step * δt
        z1 = exp(-im * α) * t
        E₀_phase = im * E₀_residual * z1

        for i in 1:N_ovlp
            ovlp = ftn.overlap(ψ_ovlp[i].state, ψ_plus)
            G_greater[i, step+1] = -im * exp(E₀_phase + log_norm) * ψ_ovlp[i].norm * n_plus * ovlp
        end
        S_history[step+1] = ψ_plus.max_S
        χˣ_history[step+1] = maximum(dim(ψ_plus.aux_x_idx[x]) for x in 1:ψ_plus.Lx-1)
        χʸ_history[step+1] = maximum(dim(ψ_plus.aux_y_idx[x,y]) for x in 1:ψ_plus.Lx for y in 1:ψ_plus.Ly-1)
        @printf("*  step %d/%d, t=%.2f%+.2fi, max_S=%.4f, χˣ=%d, χʸ=%d\n",
            step, max_step, real(z1), imag(z1), S_history[step+1], χˣ_history[step+1], χʸ_history[step+1])
        flush(stdout)
    end

    # Backward compatible: return vector if single overlap
    if N_ovlp == 1
        return t_grid, vec(G_greater), S_history, χˣ_history, χʸ_history
    end
    return t_grid, G_greater, S_history, χˣ_history, χʸ_history
end

"""
    compute_lesser(ftn, H, ψ₀, E₀, site, tdvp_params; α=0.0, max_step=100,
                   op_annihilate="C", overlap_ops=nothing)

Compute G^<(t) = i⟨c†(0)c(t)⟩ via complex-time TDVP.
Evolves along z₁ = e^{-iα}t, then uses conj(overlap) to reconstruct G^< on z₂ = e^{+iα}t.

If `overlap_ops` is provided, measures overlap with each operator applied to ψ₀,
returning a matrix G. Otherwise returns diagonal G^<_{j,j}(t).

Returns: (t_grid, G_lesser, S_history, χˣ_history, χʸ_history)
"""
function compute_lesser(ftn, H, ψ₀, E₀::Real, site::Tuple{Int,Int}, tdvp_params;
    α::Real=0.0, max_step::Int=100,
    op_annihilate::String="C", overlap_ops::Union{Nothing,Vector{String}}=nothing)

    site_x, site_y = site
    δt = real(tdvp_params.δt)
    t_grid = collect(0:max_step) .* δt
    E₀_residual = E₀ - tdvp_params.energy_shift

    # Hole excitation: op_annihilate|ψ₀⟩
    ψ_minus = deepcopy(ψ₀)
    ftn.apply_ops!(ψ_minus, [(site_x, site_y, op_annihilate)])
    n_minus = ftn.norm(ψ_minus)
    ftn.normalize!(ψ_minus)

    # Overlap states
    if overlap_ops === nothing
        ψ_ovlp = [(state=deepcopy(ψ_minus), norm=n_minus)]
    else
        ψ_ovlp = map(overlap_ops) do op_o
            ψ_tmp = deepcopy(ψ₀)
            ftn.apply_ops!(ψ_tmp, [(site_x, site_y, op_o)])
            n_o = ftn.norm(ψ_tmp)
            ftn.normalize!(ψ_tmp)
            (state=ψ_tmp, norm=n_o)
        end
    end
    N_ovlp = length(ψ_ovlp)

    # Complex time step: evolve along z₂* = e^{-iα}t, then conj → z₂
    δt_ct = ComplexF64(δt * exp(-im * α))

    # Setup TDVP
    p = tdvp_params
    tdvp = ftn.TDVP(ftn.TDVPParams(;
        χˣ=p.χˣ, χʸ=p.χʸ, method=p.method, δt=δt_ct,
        Ncut=p.Ncut, subspace_expansion=p.subspace_expansion,
        δ=p.δ, verb_level=0, energy_shift=p.energy_shift))

    G_lesser = Matrix{ComplexF64}(undef, N_ovlp, max_step + 1)
    for i in 1:N_ovlp
        ovlp_0 = ftn.overlap(ψ_ovlp[i].state, ψ_minus)
        G_lesser[i, 1] = im * ψ_ovlp[i].norm * n_minus * ovlp_0
    end
    S_history = Vector{Float64}(undef, max_step + 1)
    χˣ_history = Vector{Int}(undef, max_step + 1)
    χʸ_history = Vector{Int}(undef, max_step + 1)
    S_history[1] = 0.0
    χˣ_history[1] = maximum(dim(ψ_minus.aux_x_idx[x]) for x in 1:ψ_minus.Lx-1)
    χʸ_history[1] = maximum(dim(ψ_minus.aux_y_idx[x,y]) for x in 1:ψ_minus.Lx for y in 1:ψ_minus.Ly-1)

    log_norm = 0.0 + 0.0im
    for step in 1:max_step
        ψ_minus.max_S = 0.0
        ftn.run_tdvp!(tdvp, H, ψ_minus, 1)

        nrm = ftn.norm(ψ_minus)
        ftn.normalize!(ψ_minus)
        log_norm += log(complex(nrm))

        t = step * δt
        z2 = exp(im * α) * t
        E₀_phase = -im * E₀_residual * z2

        for i in 1:N_ovlp
            ovlp = ftn.overlap(ψ_ovlp[i].state, ψ_minus)
            G_lesser[i, step+1] = im * exp(E₀_phase + log_norm) * ψ_ovlp[i].norm * n_minus * conj(ovlp)
        end
        S_history[step+1] = ψ_minus.max_S
        χˣ_history[step+1] = maximum(dim(ψ_minus.aux_x_idx[x]) for x in 1:ψ_minus.Lx-1)
        χʸ_history[step+1] = maximum(dim(ψ_minus.aux_y_idx[x,y]) for x in 1:ψ_minus.Lx for y in 1:ψ_minus.Ly-1)
        @printf("*  step %d/%d, t=%.2f%+.2fi, max_S=%.4f, χˣ=%d, χʸ=%d\n",
            step, max_step, real(z2), imag(z2), S_history[step+1], χˣ_history[step+1], χʸ_history[step+1])
        flush(stdout)
    end

    # Backward compatible: return vector if single overlap
    if N_ovlp == 1
        return t_grid, vec(G_lesser), S_history, χˣ_history, χʸ_history
    end
    return t_grid, G_lesser, S_history, χˣ_history, χʸ_history
end


"""
    save_pole_gf(filename, gf::ComplexPoleGF)

Save ComplexPoleGF to file (poles + residues).
"""
function save_pole_gf(filename::String, gf::ComplexPoleGF)
    open(filename, "w") do f
        @printf(f, "# eta = %.15e\n", gf.η)
        @printf(f, "# k  Re[ξ]  Im[ξ]  Re[A]  Im[A]\n")
        for k in eachindex(gf.ξ)
            @printf(f, "%d  %.15e  %.15e  %.15e  %.15e\n",
                k, real(gf.ξ[k]), imag(gf.ξ[k]), real(gf.A[k]), imag(gf.A[k]))
        end
    end
end

"""
    load_pole_gf(filename) -> ComplexPoleGF

Load ComplexPoleGF from file.
"""
function load_pole_gf(filename::String)
    η = 1e-10
    ξ = ComplexF64[]
    A = ComplexF64[]
    for line in readlines(filename)
        if startswith(line, "# eta")
            η = parse(Float64, split(line, "=")[2])
        elseif startswith(line, "#") || isempty(strip(line))
            continue
        else
            parts = split(line)
            push!(ξ, parse(Float64, parts[2]) + im * parse(Float64, parts[3]))
            push!(A, parse(Float64, parts[4]) + im * parse(Float64, parts[5]))
        end
    end
    return ComplexPoleGF(A, ξ, η)
end

export save_pole_gf, load_pole_gf

end # module
