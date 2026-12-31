# src/DMFT/ESPRIT.jl
#
# ESPRIT fits a time series by a sum of complex exponentials.
#   - esprit: scalar-valued ESPRIT, used in single-site DMFT
#   - matrix_esprit: matrix-valued ESPRIT with one set of poles shared by all matrix elements,
#     used in cluster DMFT
# The tolerance ε is defined differently in the two: esprit drops singular values with
# σ_i < ε (absolute), while matrix_esprit drops those with σ_i/σ_max < ε (relative).
# The residues R and A are the weights of the paper.
module ESPRIT

using LinearAlgebra

export ESPRITResult, esprit, solve_vandermonde, filter_and_refit

struct ESPRITResult
    R::Vector{ComplexF64}   # weights
    s::Vector{ComplexF64}   # exponents
end

function build_hankel(f::AbstractVector{<:Number}, L::Int)
    N = length(f)
    rows = N - L
    H = Matrix{ComplexF64}(undef, rows, L + 1)
    for j in 1:(L+1), i in 1:rows
        H[i, j] = f[i+j-1]
    end
    return H
end

function esprit(f::AbstractVector{<:Number}, Δt::Real; ε::Real=1e-6)
    N = length(f)
    L = round(Int, 2N / 5)

    # Build Hankel matrix (Yu et al. Eq. 13)
    H = build_hankel(f, L)

    # SVD
    F_svd = svd(H)
    σ = F_svd.S

    # Determine M — smallest index where σ_M < ε (absolute threshold)
    # Ref: Erpenbeck et al. (2025), Sec. II.B; Yu et al. (2025), Sec. II.C
    M = findfirst(s -> s < ε, σ)
    if M === nothing
        M = length(σ)
    else
        M = M - 1
    end
    M = max(M, 1)

    # Extract exponents via shift-invariance
    W = Matrix(transpose(F_svd.Vt)[:, 1:M])  # (L+1) × M
    W₀ = W[1:end-1, :]
    W₁ = W[2:end, :]
    F_mat = pinv(W₀) * W₁
    z = eigvals(F_mat)
    s = log.(z) ./ Δt

    # Solve Vandermonde system for weights (Eq. 14)
    R = solve_vandermonde(f, s, Δt)

    return ESPRITResult(R, s)
end

function solve_vandermonde(f::AbstractVector{<:Number}, s::AbstractVector{<:Number}, Δt::Real)
    N = length(f)
    M = length(s)
    x = exp.(s .* Δt)

    V = Matrix{ComplexF64}(undef, N, M)
    for l in 1:M, i in 1:N
        V[i, l] = x[l]^(i - 1)
    end

    R = V \ ComplexF64.(f)
    return R
end

"""
    filter_and_refit(f, s_all, Δt, keep_mask) -> ESPRITResult

Keep only modes where keep_mask[l] == true, then refit weights
by solving the Vandermonde system with the remaining exponents.
"""
function filter_and_refit(f::AbstractVector{<:Number}, s_all::AbstractVector{<:Number},
    Δt::Real, keep_mask::AbstractVector{Bool})
    s_kept = s_all[keep_mask]
    if isempty(s_kept)
        return ESPRITResult(ComplexF64[], ComplexF64[])
    end
    R_kept = solve_vandermonde(f, s_kept, Δt)
    return ESPRITResult(R_kept, s_kept)
end

# ── Matrix-valued ESPRIT with shared poles (cluster DMFT) ──

using Printf

export MatrixESPRITResult, build_matrix_hankel, solve_matrix_vandermonde
export matrix_esprit, filter_and_refit_matrix
export reconstruct_matrix_time, reconstruct_matrix_freq
export matrix_frequency_poles, save_matrix_poles_residues
export pass1_growth_keep, adaptive_keep_matrix, retarded_matrix_esprit
export save_retarded_matrix_esprit_poles
export DEFAULT_GROWTH_CAP, DEFAULT_CAUSALITY_TOL, DEFAULT_TIER3_FILTER

# Filter settings of the matrix-valued ESPRIT; these are not read from the config.
const DEFAULT_GROWTH_CAP = 1.0 + 1e-10     # largest growth factor per time step on the real-time axis
const DEFAULT_CAUSALITY_TOL = 1e-8         # retarded poles must satisfy Im ξ ≤ this value
const DEFAULT_TIER3_FILTER = true          # drop poles with both a small weight and a slow decay

# Result of the matrix-valued ESPRIT: G(t) = Σ_l R[:, :, l] exp(s[l] t).
struct MatrixESPRITResult
    R::Array{ComplexF64,3}   # residue matrices  R[:, :, l]
    s::Vector{ComplexF64}    # continuous-time exponents s_l
end

# Check that the matrix time series has at least three time points.
function _check_matrix_time_series(G::AbstractArray{<:Number,3})
    nrow, ncol, N = size(G)
    N >= 3 || throw(ArgumentError("matrix ESPRIT needs at least three time points; got $N"))
    return nrow, ncol, N
end

# Default Hankel window length, L ≈ 2N/5.
function Ldefault(N::Integer)
    N >= 3 || throw(ArgumentError("ESPRIT needs at least three time points; got $N"))
    return clamp(round(Int, 2N / 5), 1, N - 1)
end


"""
    build_matrix_hankel(G, L) -> Matrix{ComplexF64}

Block-Hankel matrix: each time sample `G[:, :, k]` is vectorized into a block row
so all matrix entries share one pole set.
"""
function build_matrix_hankel(G::AbstractArray{<:Number,3}, L::Int)
    nrow, ncol, N = _check_matrix_time_series(G)
    1 <= L < N || throw(ArgumentError("Hankel window L must satisfy 1 <= L < N; got L=$L, N=$N"))

    rows = N - L
    block = nrow * ncol
    H = Matrix{ComplexF64}(undef, block * rows, L + 1)
    for j in 1:(L + 1), i in 1:rows
        k = i + j - 1
        H[(i - 1) * block + 1:i * block, j] .= vec(ComplexF64.(G[:, :, k]))
    end
    return H
end


"""
    solve_matrix_vandermonde(G, s, Δt) -> Array{ComplexF64,3}

Least-squares refit of matrix residues `R[:, :, l]` for a fixed shared pole set `s`.
"""
function solve_matrix_vandermonde(G::AbstractArray{<:Number,3},
    s::AbstractVector{<:Number}, Δt::Real)
    nrow, ncol, N = _check_matrix_time_series(G)
    M = length(s)
    M == 0 && return Array{ComplexF64}(undef, nrow, ncol, 0)

    z = exp.(s .* Δt)
    V = Matrix{ComplexF64}(undef, N, M)
    for l in 1:M, k in 1:N
        V[k, l] = z[l]^(k - 1)
    end

    Y = Matrix{ComplexF64}(undef, N, nrow * ncol)
    for k in 1:N
        Y[k, :] .= vec(ComplexF64.(G[:, :, k]))
    end

    C = V \ Y
    R = Array{ComplexF64}(undef, nrow, ncol, M)
    for l in 1:M
        R[:, :, l] .= reshape(C[l, :], nrow, ncol)
    end
    return R
end


"""
    matrix_esprit(G, Δt; epsilon=1e-3, L=Ldefault(size(G,3))) -> MatrixESPRITResult

Shared-pole ESPRIT for a matrix-valued time series `G[:, :, k]`: SVD of the block
Hankel matrix, shift-invariance for exponents `s`, then a residue refit.

`epsilon` is the tolerance on the **relative** singular values: modes are kept while
`σ_i / σ_max >= epsilon`, i.e. each Hankel is normalized by its own largest
singular value before truncation.
"""
function matrix_esprit(G::AbstractArray{<:Number,3}, Δt::Real;
    epsilon::Real=1e-3, L::Int=Ldefault(size(G, 3)))
    H = build_matrix_hankel(G, L)
    F = svd(H)
    σ = F.S

    # Cut where σ_i/σ_max < epsilon.
    σmax = σ[1]
    M = findfirst(x -> x < epsilon * σmax, σ)
    M = M === nothing ? length(σ) : M - 1
    M = max(M, 1)

    W = Matrix(transpose(F.Vt)[:, 1:M])
    W0 = W[1:end - 1, :]
    W1 = W[2:end, :]
    z = eigvals(W0 \ W1)
    s = log.(z) ./ Δt
    R = solve_matrix_vandermonde(G, s, Δt)
    return MatrixESPRITResult(R, s)
end


"""
    filter_and_refit_matrix(G, s_all, Δt, keep_mask) -> MatrixESPRITResult

Keep the selected shared poles and refit matrix residues.
"""
function filter_and_refit_matrix(G::AbstractArray{<:Number,3},
    s_all::AbstractVector{<:Number}, Δt::Real,
    keep_mask::AbstractVector{Bool})
    length(s_all) == length(keep_mask) ||
        throw(ArgumentError("keep_mask length $(length(keep_mask)) does not match pole count $(length(s_all))"))

    nrow, ncol, _ = _check_matrix_time_series(G)
    s_kept = ComplexF64.(s_all[keep_mask])
    if isempty(s_kept)
        return MatrixESPRITResult(Array{ComplexF64}(undef, nrow, ncol, 0), ComplexF64[])
    end

    R = solve_matrix_vandermonde(G, s_kept, Δt)
    return MatrixESPRITResult(R, s_kept)
end


"""
    reconstruct_matrix_time(result, t_grid; rotation=1+0im)

`G(t) = Σ_l R_l exp(s_l · rotation · t)`.
"""
function reconstruct_matrix_time(result::MatrixESPRITResult,
    t_grid::AbstractVector{<:Real}; rotation::Number=1.0 + 0im)
    nrow, ncol, M = size(result.R)
    G = zeros(ComplexF64, nrow, ncol, length(t_grid))
    for l in 1:M
        phase = exp.(result.s[l] .* rotation .* t_grid)
        for k in eachindex(t_grid)
            G[:, :, k] .+= result.R[:, :, l] .* phase[k]
        end
    end
    return G
end

# exponent/residue -> frequency pole ξ, residue A convention.
#   λ = s·rotation,  ξ = i λ,  A = i R.
function matrix_frequency_poles(result::MatrixESPRITResult; rotation::Number=1.0 + 0im)
    λ = result.s .* rotation
    ξ = im .* λ
    A = im .* result.R
    return ξ, A
end


"""
    reconstruct_matrix_freq(result, ω_grid; rotation=1+0im, eta=1e-5)

`G(ω) = Σ_l A_l / (ω + iη - ξ_l)`.
"""
function reconstruct_matrix_freq(result::MatrixESPRITResult,
    ω_grid::AbstractVector{<:Real};
    rotation::Number=1.0 + 0im, eta::Real=1e-5)
    ξ, A = matrix_frequency_poles(result; rotation=rotation)
    nrow, ncol, M = size(A)
    G = zeros(ComplexF64, nrow, ncol, length(ω_grid))
    for (k, ω) in enumerate(ω_grid), l in 1:M
        G[:, :, k] .+= A[:, :, l] ./ (ω + im * eta - ξ[l])
    end
    return G
end

# Pass 1 filter: remove poles that grow on the real-time axis.
function pass1_growth_keep(s::AbstractVector{<:Number}, Δt::Real;
    rotation::Number, growth_cap::Real=DEFAULT_GROWTH_CAP)
    return abs.(exp.(s .* rotation .* Δt)) .<= growth_cap
end

# Cutoff for the Tier 3 filter: sort the values, find the largest ratio between neighbors,
# and cut in the middle of that gap. Returns Inf (no cutoff) if the ratio is below 3.
function _find_gap_cutoff(vals::AbstractVector{<:Real})
    length(vals) < 2 && return Inf
    sorted = sort(vals[vals .> 0])
    length(sorted) < 2 && return Inf

    max_ratio = 1.0
    max_idx = 0
    for i in 1:(length(sorted) - 1)
        ratio = sorted[i + 1] / sorted[i]
        if ratio > max_ratio
            max_ratio = ratio
            max_idx = i
        end
    end
    max_ratio < 3.0 && return Inf
    return sqrt(sorted[max_idx] * sorted[max_idx + 1])
end


"""
    adaptive_keep_matrix(s, R, Δt, N; causality_tol, tier3_filter, pole_window=Inf)

Pass-2 retarded matrix-pole filter: causality (poles in lower half-plane),
the window filter `|Re ξ| ≤ pole_window` (absolute energy, no D scaling;
`Inf` means causality-only), and an optional Tier 3 weight/timescale gap filter.
"""
function adaptive_keep_matrix(s::AbstractVector{<:Number},
    R::Array{<:Number,3}, Δt::Real, N::Int;
    causality_tol::Real=DEFAULT_CAUSALITY_TOL,
    tier3_filter::Bool=DEFAULT_TIER3_FILTER,
    pole_window::Real=Inf)
    ξ = im .* s
    # Keep poles with Im ξ ≤ causality_tol (causality) and |Re ξ| ≤ pole_window.
    # pole_window is an energy set in the config; with Inf (default) only causality is applied.
    keep = (imag.(ξ) .<= causality_tol) .& (abs.(real.(ξ)) .<= pole_window)

    if tier3_filter && count(keep) >= 2
        idxc = findall(keep)
        weights = [norm(R[:, :, l]) for l in idxc]
        max_weight = maximum(weights)
        if max_weight > 0
            r = weights ./ max_weight
            t_max = (N - 1) * Δt
            u = [(-imag(ξ[l])) * t_max for l in idxc]
            c_w = _find_gap_cutoff(r)
            c_gamma = _find_gap_cutoff(u)

            if !(isinf(c_w) || isinf(c_gamma))
                for (i, ci) in enumerate(idxc)
                    if (r[i] < c_w) && (u[i] < c_gamma)
                        keep[ci] = false
                    end
                end
            end
        end
    end
    return keep
end


# complex-time greater/lesser matrix -> retarded matrix Green's function.
"""
    retarded_matrix_esprit(G_greater_ct, G_lesser_ct, t_grid; alpha, ...)

Two-pass matrix-valued ESPRIT pipeline:
- Pass 1: fit complex-time G^> and G^< (growth-cap filter), reconstruct on the
  real-time grid, form `G^R(t) = G^>(t) - G^<(t)`.
- Pass 2: fit `G^R(t)` with causality/window/Tier3 filter; if `omega_grid` is
  given, reconstruct `G_imp(ω)`. The window filter keeps `|Re ξ| ≤ pole_window`
  (absolute energy, no D scaling; `Inf` means causality-only).
The sample spacing `Δt = t_grid[2] - t_grid[1]` is derived from the (uniform)
`t_grid`. Returns a NamedTuple with unfiltered/filtered results, masks, and
reconstructions.
"""
function retarded_matrix_esprit(G_greater_ct::AbstractArray{<:Number,3},
    G_lesser_ct::AbstractArray{<:Number,3},
    t_grid::AbstractVector{<:Real};
    alpha::Real, epsilon::Real=1e-3,   # tolerance on the relative singular values σ_i/σ_max (see matrix_esprit)
    eta::Real=1e-5,
    omega_grid::Union{Nothing,AbstractVector{<:Real}}=nothing,
    pole_window::Real=Inf)
    size(G_greater_ct) == size(G_lesser_ct) ||
        throw(ArgumentError("greater/lesser matrix time series must have matching shapes"))
    size(G_greater_ct, 3) == length(t_grid) ||
        throw(ArgumentError("t_grid length $(length(t_grid)) does not match time dimension $(size(G_greater_ct, 3))"))
    length(t_grid) >= 2 ||
        throw(ArgumentError("retarded_matrix_esprit needs at least two time points"))
    Δt = t_grid[2] - t_grid[1]
    # ESPRIT assumes uniform sampling, so t_grid must be uniform.
    maximum(abs.(diff(collect(t_grid)) .- Δt)) <= 1e-9 * max(abs(Δt), 1.0) ||
        throw(ArgumentError("retarded_matrix_esprit requires a uniform t_grid"))

    rotation_greater = exp(im * alpha)
    rotation_lesser = exp(-im * alpha)

    # Pass 1: fit the complex-time data with the growth filter only.
    greater_raw = matrix_esprit(G_greater_ct, Δt; epsilon=epsilon)
    keep_greater = pass1_growth_keep(greater_raw.s, Δt;
        rotation=rotation_greater, growth_cap=DEFAULT_GROWTH_CAP)
    greater_filtered = filter_and_refit_matrix(G_greater_ct, greater_raw.s, Δt, keep_greater)
    G_greater_real = reconstruct_matrix_time(greater_filtered, t_grid; rotation=rotation_greater)

    lesser_raw = matrix_esprit(G_lesser_ct, Δt; epsilon=epsilon)
    keep_lesser = pass1_growth_keep(lesser_raw.s, Δt;
        rotation=rotation_lesser, growth_cap=DEFAULT_GROWTH_CAP)
    lesser_filtered = filter_and_refit_matrix(G_lesser_ct, lesser_raw.s, Δt, keep_lesser)
    G_lesser_real = reconstruct_matrix_time(lesser_filtered, t_grid; rotation=rotation_lesser)

    G_R_t = G_greater_real .- G_lesser_real

    # Pass 2: fit G^R(t) with the causality, window, and Tier 3 filters.
    retarded_raw = matrix_esprit(G_R_t, Δt; epsilon=epsilon)
    keep_retarded = adaptive_keep_matrix(retarded_raw.s, retarded_raw.R, Δt, size(G_R_t, 3);
        causality_tol=DEFAULT_CAUSALITY_TOL,
        tier3_filter=DEFAULT_TIER3_FILTER,
        pole_window=pole_window)
    retarded_filtered = filter_and_refit_matrix(G_R_t, retarded_raw.s, Δt, keep_retarded)

    G_imp_omega = omega_grid === nothing ? nothing :
        reconstruct_matrix_freq(retarded_filtered, omega_grid; rotation=1.0 + 0im, eta=eta)

    return (
        greater_unfiltered=greater_raw,
        greater_filtered=greater_filtered,
        lesser_unfiltered=lesser_raw,
        lesser_filtered=lesser_filtered,
        retarded_unfiltered=retarded_raw,
        retarded_filtered=retarded_filtered,
        keep_greater=keep_greater,
        keep_lesser=keep_lesser,
        keep_retarded=keep_retarded,
        G_greater_real=G_greater_real,
        G_lesser_real=G_lesser_real,
        G_R_t=G_R_t,
        G_imp_omega=G_imp_omega,
    )
end


"""
    save_matrix_poles_residues(filepath, result; rotation=1+0im, label="")

Save frequency poles `ξ` and residue matrices `A` in one text file.
"""
function save_matrix_poles_residues(filepath::AbstractString,
    result::MatrixESPRITResult; rotation::Number=1.0 + 0im,
    label::AbstractString="")
    ξ, A = matrix_frequency_poles(result; rotation=rotation)
    nrow, ncol, M = size(A)

    open(filepath, "w") do io
        isempty(label) || @printf(io, "# label = %s\n", label)
        @printf(io, "# rotation = %.15e %.15e\n", real(rotation), imag(rotation))
        header = "# k  Re_xi Im_xi  Re_s Im_s"
        for i in 1:nrow, j in 1:ncol
            header *= "  ReA$(i)$(j) ImA$(i)$(j)"
        end
        @printf(io, "%s\n", header)

        for l in 1:M
            @printf(io, "%d  %.15e  %.15e  %.15e  %.15e",
                l, real(ξ[l]), imag(ξ[l]), real(result.s[l]), imag(result.s[l]))
            for i in 1:nrow, j in 1:ncol
                @printf(io, "  %.15e  %.15e", real(A[i, j, l]), imag(A[i, j, l]))
            end
            @printf(io, "\n")
        end
    end
    return nothing
end


"""
    save_retarded_matrix_esprit_poles(prefix, result; alpha, save_unfiltered=true, save_filtered=true)

Save pre/post-filter pole and residue files for greater/lesser/retarded stages.
"""
function save_retarded_matrix_esprit_poles(prefix::AbstractString, result;
    alpha::Real, save_unfiltered::Bool=true, save_filtered::Bool=true)
    rotation_greater = exp(im * alpha)
    rotation_lesser = exp(-im * alpha)

    if save_unfiltered
        save_matrix_poles_residues("$(prefix)_greater_unfiltered.dat",
            result.greater_unfiltered; rotation=rotation_greater, label="greater_unfiltered")
        save_matrix_poles_residues("$(prefix)_lesser_unfiltered.dat",
            result.lesser_unfiltered; rotation=rotation_lesser, label="lesser_unfiltered")
        save_matrix_poles_residues("$(prefix)_retarded_unfiltered.dat",
            result.retarded_unfiltered; rotation=1.0 + 0im, label="retarded_unfiltered")
    end

    if save_filtered
        save_matrix_poles_residues("$(prefix)_greater_filtered.dat",
            result.greater_filtered; rotation=rotation_greater, label="greater_filtered")
        save_matrix_poles_residues("$(prefix)_lesser_filtered.dat",
            result.lesser_filtered; rotation=rotation_lesser, label="lesser_filtered")
        save_matrix_poles_residues("$(prefix)_retarded_filtered.dat",
            result.retarded_filtered; rotation=1.0 + 0im, label="retarded_filtered")
    end
    return nothing
end

end # module
