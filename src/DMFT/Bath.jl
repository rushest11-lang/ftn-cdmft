# src/DMFT/Bath.jl
"""
    Bath

Bath parameters for DMFT and cluster DMFT.

Single-site DMFT:
  - Bethe lattice hybridization Γ(ω)
  - Discretization of a continuous Γ(ω), star or double-chain geometry
  - Convergence check of the scalar hybridization

Cluster DMFT:
  - Non-interacting seed and initial bath, with the magnetic-field patterns for AFM
  - Discretization of a matrix-valued hybridization given on a frequency grid
  - Hilbert transform that rebuilds G(ω) from its spectral function
  - Convergence check of the matrix-valued hybridization
  - Reading and writing of cluster bath files
"""
module Bath

using QuadGK
using LinearAlgebra
using Printf

export bethe_hybridization, discretize, star_to_double_chain
export check_convergence, check_matrix_convergence
export discretize_hybridization_matrix, discretize_diagonal_cluster_seed,
    discretize_common_cluster_seed, initial_cluster_bath
export save_cluster_bath_params, load_cluster_bath_params

# Magnetic-field pattern on the arms (c↑, c↓, d↑, d↓) for each impurity seed.
const AFM_H_PATTERNS = Dict(
    "DE" => [-1.0, 1.0, -1.0, 1.0],
    "MO" => [-1.0, -1.0, -1.0, 0.0],
)

"""
    afm_field_pattern(model) -> Vector{Float64}

Arm-resolved magnetic-field pattern. An explicit `afm_h_pattern` in the config
takes precedence; otherwise the pattern follows from `imp_init` ("MO" or "DE").
"""
function afm_field_pattern(model::AbstractDict)
    if haskey(model, "afm_h_pattern")
        pattern = Float64.(model["afm_h_pattern"])
    else
        seed = get(model, "imp_init", "")
        haskey(AFM_H_PATTERNS, seed) ||
            error("no default afm_h_pattern for imp_init=\"$seed\"; set afm_h_pattern in the config")
        pattern = copy(AFM_H_PATTERNS[seed])
    end
    length(pattern) == 2 * model["N_orb"] ||
        error("afm_h_pattern must have 2*N_orb = $(2 * model["N_orb"]) entries; got $(length(pattern))")
    return pattern
end

# ── Initial discretization ──

"""
    bethe_hybridization(D) -> Function

Hybridization spectral density for Bethe lattice with half-bandwidth D:
    Γ(ω) = (1/2π) √(D² - ω²)
"""
function bethe_hybridization(D::Float64)
    return ω -> abs(ω) < D ? (1.0 / (2π)) * sqrt(D^2 - ω^2) : 0.0
end


function _double_chain_bath_sequence(N_occ::Int, N_emp::Int)
    seq = Symbol[]
    N_common = min(N_occ, N_emp)

    for _ in 1:N_common
        push!(seq, :occ)
        push!(seq, :emp)
    end

    if N_occ > N_common
        append!(seq, fill(:occ, N_occ - N_common))
    elseif N_emp > N_common
        append!(seq, fill(:emp, N_emp - N_common))
    end

    return seq
end

"""
    discretize(Γ, ω_min, ω_max; N_bath, N_orb, ε_d=0.0)

Discretize continuous hybridization Γ(ω) into bath parameters {εₖ, Vₖ}.
Returns (εₖ, Vₖ) matrices of size (2*N_orb, N_bath+1).
Column 1 is the impurity site (εₖ = ε_d, Vₖ = 0).
"""
function discretize(Γ, ω_min::Real, ω_max::Real;
    N_bath::Int, N_orb::Int, ε_d::Float64=0.0,
    atol::Float64=1e-14, rtol::Float64=1e-10,
    geometry::String="star",
    adaptive::Bool=false)
    geometry in ("star", "double chain") || error("Unknown geometry=\"$geometry\"; expected \"star\" or \"double chain\"")

    if adaptive
        ω_edges = _equal_weight_edges(Γ, ω_min, ω_max, N_bath; atol=atol, rtol=rtol)
    else
        ω_edges = collect(range(ω_min, ω_max, length=N_bath + 1))
    end

    V_list = zeros(Float64, N_bath)
    ε_list = zeros(Float64, N_bath)

    for k in 1:N_bath
        a, b = ω_edges[k], ω_edges[k+1]
        V2, _ = quadgk(Γ, a, b; atol=atol, rtol=rtol)
        if V2 > 1e-16
            ωΓ, _ = quadgk(ω -> ω * Γ(ω), a, b; atol=atol, rtol=rtol)
            ε_list[k] = ωΓ / V2
        else
            ε_list[k] = (a + b) / 2.0
        end
        V_list[k] = sqrt(max(V2, 0.0))
    end

    if geometry == "double chain"
        dc = star_to_double_chain(ε_list, V_list)
        return _build_bath_matrices_dc(dc, N_orb, N_bath, ε_d)
    end
    return _build_bath_matrices(ε_list, V_list, N_orb, N_bath, ε_d)
end

"""
    _equal_weight_edges(Γ, ω_min, ω_max, N_bath) -> Vector{Float64}

Compute bin edges such that each bin carries equal spectral weight:
    ∫_{ω_k}^{ω_{k+1}} Γ(ω) dω = W_total / N_bath
"""
function _equal_weight_edges(Γ, ω_min::Real, ω_max::Real, N_bath::Int;
    atol::Float64=1e-14, rtol::Float64=1e-10)
    W_total, _ = quadgk(Γ, ω_min, ω_max; atol=atol, rtol=rtol)
    W_target = W_total / N_bath

    edges = zeros(Float64, N_bath + 1)
    edges[1] = ω_min
    edges[end] = ω_max

    for k in 1:N_bath-1
        lo, hi = edges[k], ω_max
        target = W_target
        # Bisection to find ω where ∫_{edges[k]}^{ω} Γ = W_target
        for _ in 1:200
            mid = (lo + hi) / 2.0
            W, _ = quadgk(Γ, edges[k], mid; atol=atol, rtol=rtol)
            if W < target
                lo = mid
            else
                hi = mid
            end
            (hi - lo) < 1e-12 && break
        end
        edges[k+1] = (lo + hi) / 2.0
    end

    return edges
end


"""
    _lanczos_tridiag(ε, V) -> (E, J)

Lanczos tridiagonalization of diagonal bath Hamiltonian H = diag(ε)
with initial vector proportional to V.
Returns on-site energies E[n] and hoppings J[n], n=0 from impurity.
Ref: Kohn & Santoro, PRB 104, 014303 (2021), Eq.(9)
"""
function _lanczos_tridiag(ε::Vector{Float64}, V::Vector{Float64})
    N = length(ε)
    N == 0 && return (Float64[], Float64[])

    H = diagm(ε)

    J₀ = sqrt(sum(abs2, V))
    q_curr = V ./ J₀

    E = [dot(q_curr, H * q_curr)]
    J = [J₀]
    Q = [copy(q_curr)]

    q_prev = zeros(Float64, N)
    r_prev = 0.0

    for n in 1:(N-1)
        w = H * q_curr .- E[end] .* q_curr .- r_prev .* q_prev

        for q in Q
            w .-= dot(q, w) .* q
        end

        r = sqrt(dot(w, w))
        if r < 1e-14
            break
        end

        q_next = w ./ r
        push!(J, r)
        push!(E, dot(q_next, H * q_next))
        push!(Q, copy(q_next))

        q_prev = q_curr
        q_curr = q_next
        r_prev = r
    end

    return (E, J)
end

"""
    star_to_double_chain(εₖ, Vₖ) -> NamedTuple

Star geometry bath → double chain mapping via Lanczos tridiagonalization.
Splits bath into occupied (ε ≤ 0) and empty (ε > 0) parts, then
tridiagonalizes each independently.

Returns (E_emp, J_emp, E_occ, J_occ) in Lanczos natural order
(n=0 closest to impurity).

Ref: Kohn & Santoro, PRB 104, 014303 (2021), Eq.(9)
  i=1: empty chain (εₖ > 0), i=2: occupied chain (εₖ ≤ 0)
"""
function star_to_double_chain(εₖ::Vector{Float64}, Vₖ::Vector{Float64})
    N = length(εₖ)
    occ_mask = εₖ .≤ 0
    N_occ = sum(occ_mask)
    N_emp = N - N_occ

    if N_occ + N_emp != N
        error("star_to_double_chain: occ ($N_occ) + emp ($N_emp) ≠ N ($N)")
    end
    if isodd(N)
        @warn "star_to_double_chain: odd N_bath=$N — occupied chain will have $(N_occ) sites, empty chain $(N_emp) sites"
    end

    E_occ, J_occ = _lanczos_tridiag(εₖ[occ_mask], Vₖ[occ_mask])
    E_emp, J_emp = _lanczos_tridiag(εₖ[.!occ_mask], Vₖ[.!occ_mask])
    return (E_emp=E_emp, J_emp=J_emp, E_occ=E_occ, J_occ=J_occ)
end

function _build_bath_matrices(ε_list, V_list, N_orb, N_bath, ε_d)
    Lx = 2 * N_orb
    Vₖ = zeros(Float64, Lx, N_bath + 1)
    εₖ = zeros(Float64, Lx, N_bath + 1)
    for m in 1:Lx
        εₖ[m, 1] = ε_d
        for n in 1:N_bath
            Vₖ[m, n+1] = V_list[n]
            εₖ[m, n+1] = ε_list[n]
        end
    end
    return εₖ, Vₖ
end

"""
Build εₖ/Vₖ matrices for double chain geometry using the star-derived
occupied/empty split from `star_to_double_chain`, laid out in a compact
sequence with no zero-padded dead sites.
"""
function _build_bath_matrices_dc(dc, N_orb, N_bath, ε_d)
    Lx = 2 * N_orb
    εₖ = zeros(Float64, Lx, N_bath + 1)
    Vₖ = zeros(Float64, Lx, N_bath + 1)

    for m in 1:Lx
        εₖ[m, 1] = ε_d
    end

    N_occ = length(dc.E_occ)
    N_emp = length(dc.E_emp)
    seq = _double_chain_bath_sequence(N_occ, N_emp)
    length(seq) == N_bath || error("Compact double-chain layout has $(length(seq)) sites, expected $N_bath")

    occ_idx = 1
    emp_idx = 1
    for (col_offset, chain) in enumerate(seq)
        col = col_offset + 1
        if chain == :occ
            ε_val = dc.E_occ[occ_idx]
            V_val = dc.J_occ[occ_idx]
            occ_idx += 1
        else
            ε_val = dc.E_emp[emp_idx]
            V_val = dc.J_emp[emp_idx]
            emp_idx += 1
        end

        for m in 1:Lx
            εₖ[m, col] = ε_val
            Vₖ[m, col] = V_val
        end
    end
    return εₖ, Vₖ
end


"""
    check_convergence(Δ_new, Δ_old; ω_grid=nothing, ω_range=nothing) -> Float64

Relative L2 norm: δ = Σ|Δ_new - Δ_old|² / Σ|Δ_old|²
If ω_grid and ω_range are provided, only points within ω_range = (ω_min, ω_max) are used.
"""
function check_convergence(Δ_new::AbstractVector{<:Number},
    Δ_old::AbstractVector{<:Number};
    ω_grid::Union{AbstractVector{<:Real},Nothing}=nothing,
    ω_range::Union{Tuple{Real,Real},Nothing}=nothing)
    if ω_grid !== nothing && ω_range !== nothing
        mask = ω_range[1] .<= ω_grid .<= ω_range[2]
        Δ_new = Δ_new[mask]
        Δ_old = Δ_old[mask]
    end
    diff_norm = sum(abs2, Δ_new .- Δ_old)
    old_norm = sum(abs2, Δ_old)
    return old_norm > 0 ? diff_norm / old_norm : Inf
end

"""
    check_matrix_convergence(Δ_new, Δ_old; ω_grid=nothing, ω_range=nothing) -> Float64

Relative Frobenius-norm convergence for matrix-valued hybridization data stored as
`(Nα, Nβ, Nω)` arrays.
"""
function check_matrix_convergence(Δ_new::Array{<:Number,3},
    Δ_old::Array{<:Number,3};
    ω_grid::Union{AbstractVector{<:Real},Nothing}=nothing,
    ω_range::Union{Tuple{Real,Real},Nothing}=nothing)
    size(Δ_new) == size(Δ_old) ||
        throw(ArgumentError("matrix convergence check requires matching array sizes"))

    if ω_grid !== nothing && ω_range !== nothing
        mask = ω_range[1] .<= ω_grid .<= ω_range[2]
        Δ_new = Δ_new[:, :, mask]
        Δ_old = Δ_old[:, :, mask]
    end

    diff_norm = sum(abs2, Δ_new .- Δ_old)
    old_norm = sum(abs2, Δ_old)
    return old_norm > 0 ? diff_norm / old_norm : Inf
end

function _cumulative_trapezoid(x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    n = length(x)
    n == length(y) || throw(ArgumentError("x/y length mismatch"))
    n >= 2 || throw(ArgumentError("need at least two grid points"))

    out = zeros(Float64, n)
    for i in 1:(n - 1)
        out[i + 1] = out[i] + 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i])
    end
    return out
end

function _matrix_shell_bounds(ω_grid::AbstractVector{<:Real},
    weights::AbstractVector{<:Real}, N_shells::Int; adaptive::Bool=false)
    Nω = length(ω_grid)
    N_shells <= Nω - 1 ||
        throw(ArgumentError("need at least one grid cell per shell; got Nω=$Nω, N_shells=$N_shells"))

    bounds = Vector{Int}(undef, N_shells + 1)
    bounds[1] = 1
    bounds[end] = Nω

    if adaptive
        cumulative = _cumulative_trapezoid(ω_grid, max.(weights, 0.0))
        total = cumulative[end]
        if total > 0
            for s in 2:N_shells
                target = total * (s - 1) / N_shells
                idx = searchsortedfirst(cumulative, target)
                min_allowed = bounds[s - 1] + 1
                max_allowed = Nω - (N_shells - s + 1)
                bounds[s] = clamp(idx, min_allowed, max_allowed)
            end
            return bounds
        end
    end

    for s in 2:N_shells
        idx = round(Int, 1 + (Nω - 1) * (s - 1) / N_shells)
        min_allowed = bounds[s - 1] + 1
        max_allowed = Nω - (N_shells - s + 1)
        bounds[s] = clamp(idx, min_allowed, max_allowed)
    end
    return bounds
end

function _integrate_matrix_shell(ω_shell::AbstractVector{<:Real},
    Δ̃_shell::Array{ComplexF64,3})
    nα, nβ, Nω = size(Δ̃_shell)
    nα == nβ || throw(ArgumentError("hybridization matrix must be square"))
    length(ω_shell) == Nω || throw(ArgumentError("ω/grid length mismatch"))
    Nω >= 2 || throw(ArgumentError("need at least two points in a shell"))

    W0 = zeros(ComplexF64, nα, nα)
    W1 = zeros(ComplexF64, nα, nα)

    for i in 1:(Nω - 1)
        dω = ω_shell[i + 1] - ω_shell[i]
        M1 = @view Δ̃_shell[:, :, i]
        M2 = @view Δ̃_shell[:, :, i + 1]
        W0 .+= 0.5 * (M1 .+ M2) .* dω
        W1 .+= 0.5 * (ω_shell[i] .* M1 .+ ω_shell[i + 1] .* M2) .* dω
    end

    return W0, W1
end

function _project_psd(M::AbstractMatrix{<:Complex}; tol::Float64=1e-10)
    H = Hermitian(0.5 .* (M .+ M'))
    F = eigen(H)
    λ = map(v -> v > tol ? v : 0.0, real.(F.values))
    return ComplexF64.(F.vectors * Diagonal(λ) * F.vectors')
end

"""
    discretize_hybridization_matrix(ω_grid, Δ_grid; N_bath, adaptive=false, psd_tol=1e-10)

Discretization of a matrix-valued hybridization function given on a real-frequency grid.
`Δ_grid` has shape `(Nα, Nα, Nω)`. The frequency axis is divided into intervals; each interval
gives a set of up to `Nα` bath sites with a common energy, and their hybridization amplitudes
follow from the eigendecomposition of the weight matrix of the interval.
"""
function discretize_hybridization_matrix(ω_grid::AbstractVector{<:Real},
    Δ_grid::Array{<:Complex,3};
    N_bath::Int, adaptive::Bool=false,
    psd_tol::Float64=1e-10)
    Nα, Nβ, Nω = size(Δ_grid)
    Nα == Nβ || throw(ArgumentError("hybridization matrix must be square"))
    length(ω_grid) == Nω || throw(ArgumentError("ω/grid length mismatch"))
    N_bath > 0 || throw(ArgumentError("N_bath must be positive"))

    Δ̃_grid = Array{ComplexF64}(undef, Nα, Nα, Nω)
    weights = zeros(Float64, Nω)
    for i in 1:Nω
        M = matrix_spectral_density(@view Δ_grid[:, :, i])  # = -((Δ-Δ')/(2im))/π
        M = _project_psd(M; tol=psd_tol)
        Δ̃_grid[:, :, i] = M
        weights[i] = real(tr(M))
    end

    N_shells = cld(N_bath, Nα)
    bounds = _matrix_shell_bounds(ω_grid, weights, N_shells; adaptive=adaptive)

    ε_levels = zeros(Float64, N_bath)
    V_levels = zeros(ComplexF64, Nα, N_bath)

    level = 1
    for s in 1:N_shells
        i0 = bounds[s]
        i1 = bounds[s + 1]
        ω_shell = ω_grid[i0:i1]
        Δ̃_shell = Δ̃_grid[:, :, i0:i1]

        W0_raw, W1 = _integrate_matrix_shell(ω_shell, Δ̃_shell)
        W0 = _project_psd(W0_raw; tol=psd_tol)

        denom = sum(abs2, W0)
        ε_shell = denom > 0 ? real(sum(W1 .* conj.(W0)) / denom) : sum(ω_shell) / length(ω_shell)

        F = eigen(Hermitian(0.5 .* (W0 .+ W0')))
        order = sortperm(real.(F.values); rev=true)
        shell_channels = min(Nα, N_bath - level + 1)

        for idx in order[1:shell_channels]
            λ = max(real(F.values[idx]), 0.0)
            ε_levels[level] = ε_shell
            V_levels[:, level] .= sqrt(λ) .* F.vectors[:, idx]
            level += 1
        end
    end

    return ε_levels, V_levels
end

"""
    discretize_diagonal_cluster_seed(Γ, ω_min, ω_max; N_bath, N_channels=2,
                                     adaptive=false, ω_npoints=2000)

Build an initial cluster bath from a diagonal matrix-valued hybridization seed

    Δ_seed(ω) = -i π Γ(ω) I

so the resulting finite bath starts with pairwise-degenerate energies and
site-resolved channels instead of a shared common bath.
"""
function discretize_diagonal_cluster_seed(Γ, ω_min::Real, ω_max::Real;
    N_bath::Int, N_channels::Int=2,
    adaptive::Bool=false, ω_npoints::Int=2000)
    N_channels > 0 || throw(ArgumentError("N_channels must be positive"))
    ω_npoints >= 2 || throw(ArgumentError("ω_npoints must be at least 2"))

    ω_grid = collect(range(ω_min, ω_max, length=ω_npoints))
    Δ_grid = zeros(ComplexF64, N_channels, N_channels, ω_npoints)

    for (i, ω) in enumerate(ω_grid)
        Δ_diag = -im * π * Γ(ω)
        for α in 1:N_channels
            Δ_grid[α, α, i] = Δ_diag
        end
    end

    return discretize_hybridization_matrix(ω_grid, Δ_grid;
        N_bath=N_bath, adaptive=adaptive)
end

"""
    discretize_common_cluster_seed(Γ, ω_min, ω_max; N_bath, N_channels=2,
                                   adaptive=false, ω_npoints=2000)

Build an initial cluster bath from a rank-1 common-bath matrix-valued hybridization seed

    Δ_seed(ω) = -i π Γ(ω) 1 1^T

so the resulting finite bath starts from a shared bath channel for the two
cluster sites rather than a diagonal site-resolved seed.
"""
function discretize_common_cluster_seed(Γ, ω_min::Real, ω_max::Real;
    N_bath::Int, N_channels::Int=2,
    adaptive::Bool=false, ω_npoints::Int=2000)
    N_channels > 0 || throw(ArgumentError("N_channels must be positive"))
    ω_npoints >= 2 || throw(ArgumentError("ω_npoints must be at least 2"))

    ω_grid = collect(range(ω_min, ω_max, length=ω_npoints))
    Δ_grid = zeros(ComplexF64, N_channels, N_channels, ω_npoints)

    for (i, ω) in enumerate(ω_grid)
        Δ_common = -im * π * Γ(ω)
        Δ_grid[:, :, i] .= Δ_common
    end

    return discretize_hybridization_matrix(ω_grid, Δ_grid;
        N_bath=N_bath, adaptive=adaptive)
end

"""
    initial_cluster_bath(Γ, ω_min, ω_max; N_bath, N_orb, ε_d=0.0,
                         adaptive=false, ω_npoints=2000, seed_kind="diagonal")

Build `(εₖ, Vₖ)` in the 2-site cluster format `(2*N_orb, N_bath+2)` used by the
cluster DMFT scripts. `seed_kind="diagonal"` creates site-resolved initial bath
channels, while `"common"` uses a shared rank-1 seed.
"""
function initial_cluster_bath(Γ, ω_min::Real, ω_max::Real;
    N_bath::Int, N_orb::Int, ε_d::Real=0.0,
    adaptive::Bool=false, ω_npoints::Int=2000,
    seed_kind::String="diagonal")
    seed_kind in ("diagonal", "common") ||
        throw(ArgumentError("unknown seed_kind=$seed_kind"))

    ε_levels, V_levels = if seed_kind == "diagonal"
        discretize_diagonal_cluster_seed(Γ, ω_min, ω_max;
            N_bath=N_bath, N_channels=2,
            adaptive=adaptive, ω_npoints=ω_npoints)
    else
        discretize_common_cluster_seed(Γ, ω_min, ω_max;
            N_bath=N_bath, N_channels=2,
            adaptive=adaptive, ω_npoints=ω_npoints)
    end

    Lx = 2 * N_orb
    εₖ = zeros(Float64, Lx, N_bath + 2)
    Vₖ = zeros(ComplexF64, Lx, N_bath + 2, 2)

    for m in 1:Lx
        εₖ[m, 1] = Float64(ε_d)
        εₖ[m, 2] = Float64(ε_d)
        εₖ[m, 3:end] = ε_levels
        for (level, col) in enumerate(3:(N_bath + 2))
            Vₖ[m, col, 1] = V_levels[1, level]
            Vₖ[m, col, 2] = V_levels[2, level]
        end
    end

    return εₖ, Vₖ
end

"""
    save_cluster_bath_params(filepath, εₖ, Vₖ)

Save cluster bath parameters in a format that supports site-resolved complex hybridizations
`Vₖ[:, :, 1:2]`. The scalar-bath format is also readable through `load_cluster_bath_params`.
"""
function save_cluster_bath_params(filepath::String,
    εₖ::AbstractMatrix{<:Real},
    Vₖ::Array{<:Complex,3})
    size(εₖ, 1) == size(Vₖ, 1) && size(εₖ, 2) == size(Vₖ, 2) ||
        throw(ArgumentError("εₖ/Vₖ shape mismatch"))
    size(Vₖ, 3) == 2 || throw(ArgumentError("cluster bath expects two site couplings per level"))

    open(filepath, "w") do f
        @printf(f, "# format: cluster_bath_v2\n")
        header = "# k"
        for m in axes(εₖ, 1)
            header *= "  εₖ[$m]  ReV₁[$m]  ImV₁[$m]  ReV₂[$m]  ImV₂[$m]"
        end
        @printf(f, "%s\n", header)

        for k in axes(εₖ, 2)
            @printf(f, "%d", k)
            for m in axes(εₖ, 1)
                @printf(f, "  %.15f  %.15f  %.15f  %.15f  %.15f",
                    Float64(εₖ[m, k]),
                    real(Vₖ[m, k, 1]), imag(Vₖ[m, k, 1]),
                    real(Vₖ[m, k, 2]), imag(Vₖ[m, k, 2]))
            end
            @printf(f, "\n")
        end
    end
end

"""
    load_cluster_bath_params(filepath, Lx) -> (εₖ, Vₖ)

Load cluster bath parameters. Supports both the site-resolved complex format and the
scalar format, in which a single real hybridization is used for both impurity sites.
"""
function load_cluster_bath_params(filepath::String, Lx::Int)
    lines = open(filepath) do f
        filter(l -> !startswith(l, "#") && !isempty(strip(l)), readlines(f))
    end
    isempty(lines) && throw(ArgumentError("no bath data found in $filepath"))

    nrows = length(lines)
    ncols = length(split(strip(lines[1])))
    εₖ = zeros(Float64, Lx, nrows)
    Vₖ = zeros(ComplexF64, Lx, nrows, 2)

    if ncols == 1 + 5 * Lx
        for (k, line) in enumerate(lines)
            parts = split(strip(line))
            for m in 1:Lx
                off = 2 + 5 * (m - 1)
                εₖ[m, k] = parse(Float64, parts[off])
                Vₖ[m, k, 1] = parse(Float64, parts[off + 1]) + im * parse(Float64, parts[off + 2])
                Vₖ[m, k, 2] = parse(Float64, parts[off + 3]) + im * parse(Float64, parts[off + 4])
            end
        end
    elseif ncols == 1 + 2 * Lx
        for (k, line) in enumerate(lines)
            parts = split(strip(line))
            for m in 1:Lx
                off = 2 + 2 * (m - 1)
                εₖ[m, k] = parse(Float64, parts[off])
                V = parse(Float64, parts[off + 1]) + 0im
                Vₖ[m, k, 1] = V
                Vₖ[m, k, 2] = V
            end
        end
    else
        throw(ArgumentError("unrecognized cluster bath format in $filepath (ncols=$ncols, Lx=$Lx)"))
    end

    return εₖ, Vₖ
end


# ── Non-interacting cluster seed and Hilbert transform ──

export matrix_spectral_density, noninteracting_cluster_gloc_seed
export cluster_bath_from_levels, save_sdr_levels
export initial_cluster_bath_from_gloc_seed
export pv_hilbert, greens_from_spectral

"""
    matrix_spectral_density(M) -> Matrix{ComplexF64}

Spectral density of a matrix-valued response: `-Im_matrix(M)/π`, where the
anti-Hermitian imaginary part is `Im_matrix(M) = (M - M') / (2im)`.
"""
function matrix_spectral_density(M::AbstractMatrix{<:Number})
    Mc = ComplexF64.(M)
    return ComplexF64.(-((Mc .- Mc') ./ (2im)) ./ π)
end

# Square root for the shifted semicircle DOS; zero for negative arguments (outside the band).
positive_sqrt_arg(x::Real) = x > 0 ? sqrt(x) : 0.0


"""
    target_imag_gloc(ω_grid, i, j; D, t_loc) -> Vector{Float64}

Im part of the non-interacting cluster `G_loc^0[ij](ω)` seed (shifted
semicircle, 2-site cluster). Uses two semicircle DOS shifted by ±t_loc:

    ρ±(ω) = (1/D²) √(D² - (ω ± t_loc)²)

    Im G_loc^0[ii] = -(ρ+ + ρ-)        (diagonal)
    Im G_loc^0[ij] = -(ρ+ - ρ-)  (i≠j) (off-diagonal)
"""
function target_imag_gloc(ω_grid::AbstractVector{<:Real}, i::Int, j::Int;
    D::Real, t_loc::Real)
    i in (1, 2) && j in (1, 2) ||
        throw(ArgumentError("target_imag_gloc expects i,j in 1:2; got ($i,$j)"))

    ρ_plus = @. (1 / D^2) * positive_sqrt_arg(D^2 - (ω_grid + t_loc)^2)
    ρ_minus = @. (1 / D^2) * positive_sqrt_arg(D^2 - (ω_grid - t_loc)^2)
    return i == j ? -(ρ_plus + ρ_minus) : -(ρ_plus - ρ_minus)
end


"""
    pv_hilbert(ω_grid, A) -> Vector{Float64}

Principal-value Hilbert transform `H[A](ω) = P∫ A(e)/(ω - e) de` on a uniform
grid, via the subtraction/trapz method: the singular point `e = ω` is replaced
by the numerical derivative of `A`, and the boundary log term
`A(ω)·log|(ω-a)/(ω-b)|` is zeroed at the two edge points (log divergence there).
"""
function pv_hilbert(ω_grid::AbstractVector{<:Real}, A::AbstractVector{<:Real})
    N = length(ω_grid)
    N >= 2 || throw(ArgumentError("ω_grid must have at least two points"))
    length(A) == N ||
        throw(ArgumentError("A length $(length(A)) does not match ω_grid length $N"))
    dω = ω_grid[2] - ω_grid[1]
    maximum(abs.(diff(collect(ω_grid)) .- dω)) <= 1e-9 * max(abs(dω), 1.0) ||
        throw(ArgumentError("pv_hilbert requires a uniform ω_grid"))
    a, b = ω_grid[1], ω_grid[end]

    out = zeros(Float64, N)
    for (ω_idx, ω) in enumerate(ω_grid)
        Aω = A[ω_idx]
        s = 0.0
        for (ε_idx, ε) in enumerate(ω_grid)
            if ε_idx == ω_idx
                # Singular point ε = ω: use the derivative of A instead (subtraction method).
                deriv = if ε_idx == 1
                    (A[2] - A[1]) / dω
                elseif ε_idx == N
                    (A[N] - A[N - 1]) / dω
                else
                    (A[ε_idx + 1] - A[ε_idx - 1]) / (2dω)
                end
                s += -deriv * dω
            else
                s += (A[ε_idx] - Aω) / (ω - ε) * dω
            end
        end
        # Boundary log term; set to zero at the two end points, where the log diverges.
        logterm = (ω_idx == 1 || ω_idx == N || Aω == 0.0) ? 0.0 :
                  Aω * log(abs((ω - a) / (ω - b)))
        out[ω_idx] = s + logterm
    end
    return out
end


"""
    greens_from_spectral(ω_grid, A) -> Array{ComplexF64,3}

Reconstruct a retarded Green's function from a spectral matrix `A(ω)` of shape
`(n, n, Nω)`:

    G_ij(ω) = H[A_ij](ω) - iπ A_ij(ω),

with the principal-value Hilbert transform `H = pv_hilbert` applied linearly to
the Re/Im parts of each (possibly complex, off-diagonal) component `A_ij`.
Roundtrip identity: `matrix_spectral_density(greens_from_spectral(A))` equals
the Hermitized `A` at every ω.
"""
function greens_from_spectral(ω_grid::AbstractVector{<:Real},
    A::AbstractArray{<:Number,3})
    n1, n2, Nω = size(A)
    n1 == n2 ||
        throw(ArgumentError("spectral matrix must be square in its first two dimensions"))
    length(ω_grid) == Nω ||
        throw(ArgumentError("ω_grid has $(length(ω_grid)) points but A has $Nω frequency points"))

    G = zeros(ComplexF64, n1, n1, Nω)
    for i in 1:n1, j in 1:n1
        A_re = real.(@view A[i, j, :])
        A_im = imag.(@view A[i, j, :])
        H_re = pv_hilbert(ω_grid, A_re)
        H_im = all(iszero, A_im) ? zeros(Float64, Nω) : pv_hilbert(ω_grid, A_im)
        @. G[i, j, :] = (H_re + im * H_im) - im * π * (A_re + im * A_im)
    end
    return G
end


"""
    target_real_gloc(ω_grid, i, j; D, t_loc) -> Vector{Float64}

Re part of the non-interacting seed via the principal-value Hilbert transform of
`A(ω) = -Im G_loc^0(ω)/π` (delegates to `pv_hilbert`).
"""
function target_real_gloc(ω_grid::AbstractVector{<:Real}, i::Int, j::Int;
    D::Real, t_loc::Real)
    A = -target_imag_gloc(ω_grid, i, j; D=D, t_loc=t_loc) ./ π # A=-Im[G]/π
    return pv_hilbert(ω_grid, A) # Re[G] = pv_hilbert(A)
end

"""
    noninteracting_cluster_gloc_seed(ω_grid; D, t_loc) -> Array{ComplexF64,3}

Half-filled non-interacting cluster local Green's function seed `(2, 2, Nω)`
used to initialize the DMFT self-consistency (real + im parts above).
"""
function noninteracting_cluster_gloc_seed(ω_grid::AbstractVector{<:Real};
    D::Real, t_loc::Real)
    Nω = length(ω_grid)
    G_loc_seed = zeros(ComplexF64, 2, 2, Nω)
    for i in 1:2, j in 1:2
        re = target_real_gloc(ω_grid, i, j; D=D, t_loc=t_loc)
        im_part = target_imag_gloc(ω_grid, i, j; D=D, t_loc=t_loc)
        @. G_loc_seed[i, j, :] = re + im * im_part
    end
    return G_loc_seed
end


"""
    cluster_bath_from_levels(ε_levels_arms, V_levels_arms; N_orb, ε_d=0.0,
        h_diags=nothing) -> (εₖ, Vₖ)

Convert per-arm discretized bath levels (`ε_levels_arms::Vector{Vector}`,
`V_levels_arms::Vector{2×N_bath Matrix}`, one entry per arm) into the cluster
bath arrays read by step1: `εₖ::(Lx, N_bath+2)`, `Vₖ::(Lx, N_bath+2, 2)` with
`Lx = 2*N_orb`. Columns 1–2 are the impurity sites: `εₖ[a, 1:2] = ε_d .+
h_diags[a]` (magnetic field shift; zero when `h_diags === nothing`).
"""
function cluster_bath_from_levels(ε_levels_arms::AbstractVector{<:AbstractVector{<:Real}},
    V_levels_arms::AbstractVector{<:AbstractMatrix{<:Number}};
    N_orb::Int, ε_d::Real=0.0,
    h_diags::Union{Nothing,AbstractVector}=nothing)
    Lx = 2 * N_orb
    length(ε_levels_arms) == Lx ||
        throw(ArgumentError("ε_levels_arms length $(length(ε_levels_arms)) must equal Lx = $Lx"))
    length(V_levels_arms) == Lx ||
        throw(ArgumentError("V_levels_arms length $(length(V_levels_arms)) must equal Lx = $Lx"))
    h_diags === nothing || length(h_diags) == Lx ||
        throw(ArgumentError("h_diags length $(length(h_diags)) must equal Lx = $Lx"))

    N_channels, N_bath = size(V_levels_arms[1])
    N_channels == 2 ||
        throw(ArgumentError("cluster bath conversion expects two site channels; got $N_channels"))

    εₖ = zeros(Float64, Lx, N_bath + 2)
    Vₖ = zeros(ComplexF64, Lx, N_bath + 2, 2)
    for m in 1:Lx
        size(V_levels_arms[m]) == (2, N_bath) ||
            throw(ArgumentError("V_levels_arms[$m] size $(size(V_levels_arms[m])) must be (2, $N_bath)"))
        length(ε_levels_arms[m]) == N_bath ||
            throw(ArgumentError("ε_levels_arms[$m] length $(length(ε_levels_arms[m])) does not match N_bath = $N_bath"))

        h1, h2 = h_diags === nothing ? (0.0, 0.0) :
            (Float64(h_diags[m][1]), Float64(h_diags[m][2]))
        εₖ[m, 1] = Float64(ε_d) + h1
        εₖ[m, 2] = Float64(ε_d) + h2
        εₖ[m, 3:end] .= Float64.(ε_levels_arms[m])
        for level in 1:N_bath
            Vₖ[m, level + 2, 1] = V_levels_arms[m][1, level]
            Vₖ[m, level + 2, 2] = V_levels_arms[m][2, level]
        end
    end
    return εₖ, Vₖ
end


"""
    save_sdr_levels(filepath, ε_levels_arms, V_levels_arms)

Write per-arm discretized bath levels for validation:
`arm  k  ε  ReV₁ ImV₁  ReV₂ ImV₂` (one block per arm).
"""
function save_sdr_levels(filepath::AbstractString,
    ε_levels_arms::AbstractVector{<:AbstractVector{<:Real}},
    V_levels_arms::AbstractVector{<:AbstractMatrix{<:Number}})
    length(ε_levels_arms) == length(V_levels_arms) ||
        throw(ArgumentError("ε_levels_arms and V_levels_arms must have the same number of arms"))

    open(filepath, "w") do io
        @printf(io, "# arm  k  epsilon  ReV1 ImV1  ReV2 ImV2\n")
        for (a, (ε_levels, V_levels)) in enumerate(zip(ε_levels_arms, V_levels_arms))
            N_channels, N_bath = size(V_levels)
            N_channels == 2 ||
                throw(ArgumentError("save_sdr_levels expects two site channels; got $N_channels (arm $a)"))
            length(ε_levels) == N_bath ||
                throw(ArgumentError("ε_levels length $(length(ε_levels)) does not match V_levels columns $N_bath (arm $a)"))
            for k in 1:N_bath
                @printf(io, "%d  %d  %.15e  %.15e  %.15e  %.15e  %.15e\n",
                    a, k, Float64(ε_levels[k]),
                    real(V_levels[1, k]), imag(V_levels[1, k]),
                    real(V_levels[2, k]), imag(V_levels[2, k]))
            end
        end
    end
    return nothing
end


"""
    initial_cluster_bath_from_gloc_seed(ω_grid; D, t_cluster, N_bath, N_orb,
        ε_d=0.0, η=1e-7, μ_seed=0.0, afm=false, afm_h=0.0,
        afm_h_pattern=[-1, 1, -1, 1],
        adaptive=false, psd_tol=1e-10) -> NamedTuple

Full non-interacting initial path, arm-resolved (arm a = 1..Lx = 2*N_orb,
`t_cluster::Vector` = [t1↑, t1↓, t2↑, t2↓, ...]):

    G_loc_seed_a  (shifted semicircle with t_cluster[a]; no T_LOC/h inside),
    Δ0_a = t_b² G_loc_seed_{src(a)},   src(a) = spin-swapped arm if afm else a,
    T_LOC_a = -t_cluster[a] [0 1; 1 0] + Diagonal(h_diag_a),
    W_inv_prev_a = (ω + iη + μ_seed) I - T_LOC_a - Δ0_a,
    discretize(Δ0_a) -> cluster bath rows (impurity levels ε_d + h_diag_a).

`afm=true` uses the opposite-spin arm in the hybridization (`Δ0`) and the
weak magnetic field `h_diag_a` = [afm_h * afm_h_pattern[a]] * ones(2): one value per
arm, the same on both cluster sites. Two patterns are defined in `AFM_H_PATTERNS`
for the arms (c↑, c↓, d↑, d↓):
  - "DE": [-1, +1, -1, +1], a magnetic field on c and d (default of this function)
  - "MO": [-1, -1, -1, 0], a spin-independent shift on c and a field that polarizes d

If all `t_cluster` entries are equal, the discretization runs once and is copied to all
arms; otherwise each arm is discretized separately. All per-arm fields in the
returned NamedTuple are `Vector`s indexed by arm.
"""
function initial_cluster_bath_from_gloc_seed(ω_grid::AbstractVector{<:Real};
    D::Real, t_cluster::AbstractVector{<:Real}, N_bath::Int, N_orb::Int,
    ε_d::Real=0.0, η::Real=1e-7, μ_seed::Real=0.0,
    afm::Bool=false, afm_h::Real=0.0,
    afm_h_pattern::AbstractVector{<:Real}=[-1.0, 1.0, -1.0, 1.0],
    adaptive::Bool=false, psd_tol::Float64=1e-10)
    Lx = 2 * N_orb
    length(t_cluster) == Lx ||
        throw(ArgumentError("t_cluster length $(length(t_cluster)) must equal Lx = 2*N_orb = $Lx"))

    t_b = D / 2
    Nω = length(ω_grid)
    eye = Matrix{ComplexF64}(I, 2, 2)
    # Arm with the opposite spin in the same orbital (1↔2, 3↔4, ...).
    swap(a) = isodd(a) ? a + 1 : a - 1

    # Non-interacting G_loc seed of each arm, built from semicircles shifted by ±t_cluster[a];
    # the magnetic field is not included.
    G_loc_seeds = [noninteracting_cluster_gloc_seed(ω_grid; D=D, t_loc=t_cluster[a])
                   for a in 1:Lx]

    # Magnetic field on the diagonal (zero if afm=false). It is the same on both cluster sites
    # because the AFM order is between dimers, not within a dimer.
    length(afm_h_pattern) == Lx ||
        throw(ArgumentError("afm_h_pattern length $(length(afm_h_pattern)) must equal Lx = $Lx"))
    h_diags = [afm ? fill(afm_h * Float64(afm_h_pattern[a]), 2) : [0.0, 0.0]
               for a in 1:Lx]

    Δ0s = Vector{Array{ComplexF64,3}}(undef, Lx)
    T_LOCs = Vector{Matrix{ComplexF64}}(undef, Lx)
    W_inv_prevs = Vector{Array{ComplexF64,3}}(undef, Lx)
    for a in 1:Lx
        # With afm=true the hybridization uses the opposite-spin arm: Δ_σ = t_b² G_{-σ}.
        src = afm ? swap(a) : a
        Δ0s[a] = (t_b^2) .* G_loc_seeds[src]
        T_LOCs[a] = ComplexF64.(-t_cluster[a] .* [0.0 1.0; 1.0 0.0] .+
                                Diagonal(Float64.(h_diags[a])))
        W = zeros(ComplexF64, 2, 2, Nω)
        for (k, ω) in enumerate(ω_grid)
            W[:, :, k] .= (ω + im * η + μ_seed) .* eye .- T_LOCs[a] .- Δ0s[a][:, :, k]
        end
        W_inv_prevs[a] = W
    end

    # If all t_cluster entries are equal, discretize once and copy the result to every arm;
    # otherwise discretize each arm separately.
    ε_levels_arms = Vector{Vector{Float64}}(undef, Lx)
    V_levels_arms = Vector{Matrix{ComplexF64}}(undef, Lx)
    if all(t -> t == t_cluster[1], t_cluster)
        ε_l, V_l = discretize_hybridization_matrix(ω_grid, Δ0s[1];
            N_bath=N_bath, adaptive=adaptive, psd_tol=psd_tol)
        for a in 1:Lx
            ε_levels_arms[a] = copy(Float64.(ε_l))
            V_levels_arms[a] = copy(Matrix{ComplexF64}(V_l))
        end
    else
        for a in 1:Lx
            ε_l, V_l = discretize_hybridization_matrix(ω_grid, Δ0s[a];
                N_bath=N_bath, adaptive=adaptive, psd_tol=psd_tol)
            ε_levels_arms[a] = Float64.(ε_l)
            V_levels_arms[a] = Matrix{ComplexF64}(V_l)
        end
    end

    εₖ, Vₖ = cluster_bath_from_levels(ε_levels_arms, V_levels_arms;
        N_orb=N_orb, ε_d=ε_d, h_diags=h_diags)

    return (
        ω_grid=Float64.(ω_grid),
        μ_seed=Float64(μ_seed),
        G_loc_seed=G_loc_seeds,
        W_inv_prev=W_inv_prevs,
        Δ0=Δ0s,
        T_LOC=T_LOCs,
        h_diags=h_diags,
        ε_levels=ε_levels_arms,
        V_levels=V_levels_arms,
        εₖ=εₖ,
        Vₖ=Vₖ,
    )
end

end # module
