# src/DMFT/ClusterOuterLoop.jl
#
# Self-energy Σ, inverse Weiss field W_inv, inner fixed-point loop for the lattice local
# Green's function, occupation N, and outer loop for the chemical potential μ.
# All grids are matrix-valued frequency grids of size (n, n, Nω), where n is the number
# of cluster sites (n = 2 for the two-site cluster). In the AFM calculation the four arms
# are combined into one block-diagonal matrix of size 8 × 8 (4 arms × 2 cluster sites).
module ClusterOuterLoop

using LinearAlgebra
using Printf

export DEFAULT_OCCUPATION_UPPER
export self_energy, weiss_inv, inner_loop_base, inner_loop_update
export inner_loop_converge_light, occupation, outer_mu_step, outer_mu_converge

# Upper limit of the occupation integral: the Fermi level, ω = 0.
const DEFAULT_OCCUPATION_UPPER = 0.0
# Condition number above which a matrix inverse is reported as ill-conditioned.
const DEFAULT_CONDITION_LIMIT = inv(sqrt(eps(Float64)))
# Lower condition number threshold for an early warning; the inverse is still accurate here.
const DEFAULT_SOFT_CONDITION_LIMIT = 1e6

# Check that an (n, n, Nω) frequency grid is square in its first two dimensions.
function _check_square_frequency_grid(A::AbstractArray{<:Number,3}, name::AbstractString)
    n1, n2, nω = size(A)
    n1 == n2 || throw(ArgumentError("$name must be square in its first two dimensions"))
    return n1, nω
end

# Same check, and also that the length of omega_grid matches Nω.
function _check_square_frequency_grid(A::AbstractArray{<:Number,3},
    omega_grid::AbstractVector{<:Real}, name::AbstractString)
    n1, nω = _check_square_frequency_grid(A, name)
    length(omega_grid) == nω ||
        throw(ArgumentError("$name has $nω frequency points but omega_grid has $(length(omega_grid))"))
    return n1, nω
end

# Check the size of the local hopping matrix T_LOC.
function _check_local_matrix(T_LOC::AbstractMatrix, n::Int)
    size(T_LOC) == (n, n) ||
        throw(ArgumentError("T_LOC size $(size(T_LOC)) does not match matrix dimension $n"))
    return nothing
end

# Matrix inverse that throws an error if M is singular and warns if it is ill-conditioned.
function _checked_inv(M::AbstractMatrix{<:Number};
    context::AbstractString="matrix inverse",
    condition_limit::Real=DEFAULT_CONDITION_LIMIT,
    soft_condition_limit::Real=DEFAULT_SOFT_CONDITION_LIMIT)
    c = cond(Matrix{ComplexF64}(M))
    isfinite(c) ||
        throw(ArgumentError("$context is singular or numerically singular: cond=$c"))
    if c > condition_limit
        @warn "$context is ill-conditioned; continuing with inv(M)" cond = c condition_limit = condition_limit
    elseif c > soft_condition_limit
        @warn "$context has elevated condition number" cond = c soft_condition_limit = soft_condition_limit maxlog = 20
    end
    return inv(M)
end


"""
    self_energy(W_inv_prev, G_imp_omega; condition_limit=DEFAULT_CONDITION_LIMIT)

`Σ(ω) = W_inv_prev(ω) - inv(G_imp(ω))`, evaluated frequency by frequency.
Positive eigenvalues of `(Σ - Σ')/(2i)` are then set to zero to keep Σ causal.
`W_inv_prev` is the inverse Weiss field of the impurity problem that gave `G_imp`.
"""
function self_energy(W_inv_prev::AbstractArray{<:Number,3},
    G_imp_omega::AbstractArray{<:Number,3};
    condition_limit::Real=DEFAULT_CONDITION_LIMIT)
    size(W_inv_prev) == size(G_imp_omega) ||
        throw(ArgumentError("W_inv_prev and G_imp_omega shape mismatch"))
    n, nω = _check_square_frequency_grid(G_imp_omega, "G_imp_omega")
    Sigma = zeros(ComplexF64, n, n, nω)

    for k in 1:nω
        invG = _checked_inv(@view(G_imp_omega[:, :, k]);
            context="G_imp_omega inverse at frequency index $k",
            condition_limit=condition_limit)
        Sigma[:, :, k] .= W_inv_prev[:, :, k] .- invG

        # Causality: A = (Σ - Σ')/(2i) of a retarded Σ must be negative semidefinite,
        # so its positive eigenvalues are set to zero.
        S = @view Sigma[:, :, k]
        H = 0.5 .* (S .+ S')                # Hermitian part (unchanged)
        A = (S .- S') ./ (2im)              # matrix imaginary part (itself Hermitian)
        F = eigen(Hermitian(A))
        λ = min.(F.values, 0.0)            # remove positive eigenvalues
        Sigma[:, :, k] .= H .+ im .* (F.vectors * Diagonal(λ) * F.vectors')
    end

    return Sigma
end


"""
    weiss_inv(G_loc, omega_grid; eta, mu, T_LOC, t_b)

`W^{-1}(ω) = (ω + iη + μ) I - T_LOC - t_b² G_loc(ω)`.
"""
function weiss_inv(G_loc::AbstractArray{<:Number,3},
    omega_grid::AbstractVector{<:Real};
    eta::Real, mu::Real, T_LOC::AbstractMatrix, t_b::Real)
    n, nω = _check_square_frequency_grid(G_loc, omega_grid, "G_loc")
    _check_local_matrix(T_LOC, n)

    W_inv = zeros(ComplexF64, n, n, nω)
    eye = Matrix{ComplexF64}(I, n, n)

    for (k, omega) in enumerate(omega_grid)
        W_inv[:, :, k] .= (omega + im * eta + mu) .* eye .-
            ComplexF64.(T_LOC) .- (t_b^2) .* G_loc[:, :, k]
    end

    return W_inv
end


"""
    inner_loop_base(Sigma, omega_grid; eta, mu, T_LOC)

`base(ω) = (ω + iη + μ) I - T_LOC - Σ(ω)` — the μ-fixed part reused each
inner-loop update.
"""
function inner_loop_base(Sigma::AbstractArray{<:Number,3},
    omega_grid::AbstractVector{<:Real};
    eta::Real, mu::Real, T_LOC::AbstractMatrix)
    n, nω = _check_square_frequency_grid(Sigma, omega_grid, "Sigma")
    _check_local_matrix(T_LOC, n)

    base = zeros(ComplexF64, n, n, nω)
    eye = Matrix{ComplexF64}(I, n, n)

    for (k, omega) in enumerate(omega_grid)
        base[:, :, k] .= (omega + im * eta + mu) .* eye .-
            ComplexF64.(T_LOC) .- Sigma[:, :, k]
    end

    return base
end


"""
    inner_loop_update(G_loc, base, t_b; condition_limit, update_mask, context_label,
        swap_idx=nothing)

One fixed-point step: `G_new(ω) = inv(base(ω) - t_b² G_hyb(ω))` where
`G_hyb = G_loc[swap_idx, swap_idx, :]` if `swap_idx` is given (AFM spin-swap:
the hybridization refers to the opposite-spin block), else `G_loc`.
If `update_mask` is given, only `true` frequencies are updated.
"""
function inner_loop_update(G_loc::AbstractArray{<:Number,3},
    base::AbstractArray{<:Number,3},
    t_b::Real;
    condition_limit::Real=DEFAULT_CONDITION_LIMIT,
    update_mask::Union{Nothing,AbstractVector{Bool}}=nothing,
    context_label::AbstractString="inner-loop matrix inverse",
    swap_idx::Union{Nothing,AbstractVector{Int}}=nothing)
    size(G_loc) == size(base) || throw(ArgumentError("G_loc/base shape mismatch"))

    n, nω = _check_square_frequency_grid(G_loc, "G_loc")
    if update_mask !== nothing
        length(update_mask) == nω ||
            throw(ArgumentError("update_mask length $(length(update_mask)) does not match frequency count $nω"))
    end
    # swap_idx must be a permutation of 1:n.
    if swap_idx !== nothing
        length(swap_idx) == n ||
            throw(ArgumentError("swap_idx length $(length(swap_idx)) does not match matrix dimension $n"))
        isperm(swap_idx) ||
            throw(ArgumentError("swap_idx must be a permutation of 1:$n"))
    end
    # G used in the hybridization term: the opposite-spin block if swap_idx is given.
    G_hyb = swap_idx === nothing ? G_loc : @view G_loc[swap_idx, swap_idx, :]

    G_new = update_mask === nothing ? zeros(ComplexF64, n, n, nω) : ComplexF64.(copy(G_loc))

    for k in 1:nω
        update_mask !== nothing && !update_mask[k] && continue
        M = base[:, :, k] .- (t_b^2) .* G_hyb[:, :, k]
        G_new[:, :, k] .= _checked_inv(M;
            context="$context_label at frequency index $k",
            condition_limit=condition_limit)
    end

    return G_new
end


"""
    inner_loop_converge_light(G_loc_init, Sigma, omega_grid; eta, mu, T_LOC, t_b,
        tol=1e-5, max_iter=10000, condition_limit, swap_idx=nothing)
        -> (G_loc, converged_iter)

Memory-light fixed-point solver for the lattice local Green's function;
per-frequency convergence tracked in `converged_iter`. `swap_idx` is passed to
`inner_loop_update` (AFM spin-swap hybridization).
"""
function inner_loop_converge_light(G_loc_init::AbstractArray{<:Number,3},
    Sigma::AbstractArray{<:Number,3},
    omega_grid::AbstractVector{<:Real};
    eta::Real, mu::Real, T_LOC::AbstractMatrix, t_b::Real,
    tol::Real=1e-5, max_iter::Int=10000,
    condition_limit::Real=DEFAULT_CONDITION_LIMIT,
    swap_idx::Union{Nothing,AbstractVector{Int}}=nothing)
    size(G_loc_init) == size(Sigma) ||
        throw(ArgumentError("G_loc_init and Sigma shape mismatch"))
    _, nω = _check_square_frequency_grid(G_loc_init, omega_grid, "G_loc_init")

    base = inner_loop_base(Sigma, omega_grid; eta=eta, mu=mu, T_LOC=T_LOC)
    G_loc = ComplexF64.(copy(G_loc_init))
    converged_iter = zeros(Int, nω)

    for iter in 1:max_iter
        update_mask = iszero.(converged_iter)
        G_next_grid = inner_loop_update(G_loc, base, t_b;
            condition_limit=condition_limit, update_mask=update_mask,
            context_label="inner-loop matrix inverse at iteration $iter",
            swap_idx=swap_idx)

        for k in 1:nω
            update_mask[k] || continue

            G_next = @view G_next_grid[:, :, k]
            denom = sum(abs2, @view G_loc[:, :, k]) + eps(Float64)
            delta = sum(abs2, G_next .- G_loc[:, :, k]) / denom
            isfinite(delta) ||
                throw(ArgumentError("non-finite inner-loop delta at frequency index $k, iteration $iter"))

            G_loc[:, :, k] .= G_next
            if delta < tol
                converged_iter[k] = iter
            end
        end

        all(!iszero, converged_iter) && return (G_loc=G_loc, converged_iter=converged_iter)
    end

    return (G_loc=G_loc, converged_iter=converged_iter)
end


"""
    occupation(G_loc, omega_grid; upper=0.0)

`N = -(1/π) ∫_{-∞}^{upper} Tr Im G_loc(ω) dω` via uniform-grid left Riemann sum.
"""
function occupation(G_loc::AbstractArray{<:Number,3},
    omega_grid::AbstractVector{<:Real};
    upper::Real=DEFAULT_OCCUPATION_UPPER)
    _, nω = _check_square_frequency_grid(G_loc, omega_grid, "G_loc")
    nω >= 2 || throw(ArgumentError("occupation requires at least two omega points"))

    dω = omega_grid[2] - omega_grid[1]
    total = 0.0

    for (k, omega) in enumerate(omega_grid)
        omega <= upper || return -total / π
        tr_im = imag(tr(@view G_loc[:, :, k]))
        total += tr_im * dω
    end

    return -total / π
end


"""
    outer_mu_step(G_loc_init, Sigma, omega_grid; mu, eta, T_LOC, t_b, N_target,
        alpha_mu=0.3, ...) -> (mu_new, delta_mu, N, delta_N, G_loc, inner_converged_iter)

One outer step: converge the inner loop at fixed μ, measure N, then update
`μ_new = μ + alpha_mu (N_target - N)`. `swap_idx` enables the AFM spin-swap
hybridization in the inner loop.
"""
function outer_mu_step(G_loc_init::AbstractArray{<:Number,3},
    Sigma::AbstractArray{<:Number,3},
    omega_grid::AbstractVector{<:Real};
    mu::Real, eta::Real, T_LOC::AbstractMatrix, t_b::Real,
    N_target::Real, alpha_mu::Real=0.3,
    occupation_upper::Real=DEFAULT_OCCUPATION_UPPER,
    inner_tol::Real=1e-5, inner_max_iter::Int=10000,
    condition_limit::Real=DEFAULT_CONDITION_LIMIT,
    swap_idx::Union{Nothing,AbstractVector{Int}}=nothing)
    mu_current = Float64(mu)
    inner = inner_loop_converge_light(G_loc_init, Sigma, omega_grid;
        eta=eta, mu=mu_current, T_LOC=T_LOC, t_b=t_b,
        tol=inner_tol, max_iter=inner_max_iter,
        condition_limit=condition_limit,
        swap_idx=swap_idx)

    N = occupation(inner.G_loc, omega_grid; upper=occupation_upper)
    delta_N = N_target - N
    mu_new = Float64(mu_current + alpha_mu * delta_N)
    delta_mu = abs(mu_new - mu_current) / max(abs(mu_new), eps(Float64))

    return (
        mu_new=mu_new,
        delta_mu=delta_mu,
        N=N,
        delta_N=delta_N,
        G_loc=inner.G_loc,
        inner_converged_iter=inner.converged_iter,
    )
end


"""
    outer_mu_converge(G_loc_init, Sigma, omega_grid; mu_init, eta, T_LOC, t_b,
        N_target, alpha_mu=0.3, outer_tol=1e-5, ...) -> NamedTuple

Iterate `outer_mu_step` until `delta_mu < outer_tol` (or `outer_max_iter`).
Returns `(mu, N, G_loc, history, converged, n_outer)`. `swap_idx` enables the
AFM spin-swap hybridization in the inner loop.
"""
function outer_mu_converge(G_loc_init::AbstractArray{<:Number,3},
    Sigma::AbstractArray{<:Number,3},
    omega_grid::AbstractVector{<:Real};
    mu_init::Real, eta::Real, T_LOC::AbstractMatrix, t_b::Real,
    N_target::Real, alpha_mu::Real=0.3,
    outer_tol::Real=1e-5, outer_max_iter::Int=10000,
    occupation_upper::Real=DEFAULT_OCCUPATION_UPPER,
    inner_tol::Real=1e-5, inner_max_iter::Int=10000,
    verbose::Bool=false,
    condition_limit::Real=DEFAULT_CONDITION_LIMIT,
    swap_idx::Union{Nothing,AbstractVector{Int}}=nothing)
    G_seed = ComplexF64.(copy(G_loc_init))
    mu = Float64(mu_init)
    history = NamedTuple[]
    final_step = nothing

    for outer_iter in 1:outer_max_iter
        step = outer_mu_step(G_seed, Sigma, omega_grid;
            mu=mu, eta=eta, T_LOC=T_LOC, t_b=t_b,
            N_target=N_target, alpha_mu=alpha_mu,
            occupation_upper=occupation_upper,
            inner_tol=inner_tol, inner_max_iter=inner_max_iter,
            condition_limit=condition_limit,
            swap_idx=swap_idx)

        entry = (
            outer_iter=outer_iter,
            mu=mu,
            mu_new=step.mu_new,
            delta_mu=step.delta_mu,
            N=step.N,
            delta_N=step.delta_N,
            inner_max_iter_used=all(!iszero, step.inner_converged_iter) ?
                maximum(step.inner_converged_iter) : inner_max_iter,
            inner_all_converged=all(!iszero, step.inner_converged_iter),
            inner_converged_count=count(>(0), step.inner_converged_iter),
            inner_frequency_count=length(step.inner_converged_iter),
        )
        push!(history, entry)

        if verbose
            @printf("outer=%d  mu=%+.8e -> mu_new=%+.8e  delta_mu=%.3e  N=%.10f  delta_N=%+.3e  inner_iter=%d/%d  inner_conv=%d/%d\n",
                outer_iter, entry.mu, step.mu_new, step.delta_mu, step.N, step.delta_N,
                entry.inner_max_iter_used, inner_max_iter,
                entry.inner_converged_count, entry.inner_frequency_count)
        end

        final_step = step
        if step.delta_mu < outer_tol
            return (
                mu=step.mu_new,
                N=step.N,
                G_loc=step.G_loc,
                history=history,
                converged=true,
                n_outer=outer_iter,
            )
        end

        mu = step.mu_new
        G_seed = step.G_loc
    end

    return (
        mu=final_step === nothing ? mu : final_step.mu_new,
        N=final_step === nothing ? NaN : final_step.N,
        G_loc=final_step === nothing ? G_seed : final_step.G_loc,
        history=history,
        converged=false,
        n_outer=length(history),
    )
end

end # module
