module ClusterAndersonImpurityModel
using ITensors, ITensorMPS

include("TwoSiteFermion.jl")

export ftno_cluster_aim_model, ftns_cluster_initial_state

# Orbital labels in this file: A is the c orbital and B is the d orbital of the paper
# (not the antibonding/bonding labels A/B used there for the spectral functions).

# Bath on-site energies of the most recently built FTNO, cached as a 4 × n_bath matrix so
# that `ftns_cluster_initial_state` can seed the Aufbau bath filling (bath_init="aufbau")
# without the caller having to forward εₖ. `ftno_cluster_aim_model` writes it; the initial
# state reads it through the default value of its `eps_bath` keyword.
#
# The cache makes the initial state depend on the model having been built first, which is
# the order every step1 driver uses. Callers outside that flow either
# build the model first or pass `eps_bath` explicitly; requesting bath_init="aufbau" with
# neither in place raises an error instead of silently falling back. One model at a time
# per process is assumed — the DMFT drivers parallelize over processes, not threads.
const _LAST_CLUSTER_BATH_EPS = Ref{Union{Nothing,Matrix{Float64}}}(nothing)


# ─── Bath tensors (star geometry, V_jmk extension) ───
# Bath sites use "Fermion" sitetype (dim=2, spinless)
# Spin-up arm: aux dim=7, entries: εn, I, p, V₁c, V₁*c†, V₂c, V₂*c†
# Spin-down arm: aux dim=6, entries: εn, I, V₁c, V₁*c†, V₂c, V₂*c†
# Site-dependent hybridization V_jmk

function W_cluster_bath_spin_up(s::Index, l::Index, r::Union{Index,Nothing},
    ε::Float64, V1::ComplexF64, V2::ComplexF64; edge::Bool=false)

    if edge
        # Edge (first) bath tensor — column vector (dim 7)
        W = onehot(l => 1) * op("N", s) * ε
        W += onehot(l => 2) * op("I", s)
        W += onehot(l => 3) * op("F", s)
        W += onehot(l => 4) * op("c", s) * V1
        W += onehot(l => 5) * op("c†", s) * conj(V1)
        W += onehot(l => 6) * op("c", s) * V2
        W += onehot(l => 7) * op("c†", s) * conj(V2)
    else
        # Bulk bath tensor — 7×7 matrix
        W = onehot(l => 1, r => 1) * op("I", s)
        W += onehot(l => 2, r => 2) * op("I", s)
        W += onehot(l => 3, r => 3) * op("F", s)
        W += onehot(l => 4, r => 4) * op("F", s)
        W += onehot(l => 5, r => 5) * op("F", s)
        W += onehot(l => 6, r => 6) * op("F", s)
        W += onehot(l => 7, r => 7) * op("F", s)
        W += onehot(l => 1, r => 2) * op("N", s) * ε
        W += onehot(l => 4, r => 2) * op("c", s) * V1
        W += onehot(l => 5, r => 2) * op("c†", s) * conj(V1)
        W += onehot(l => 6, r => 2) * op("c", s) * V2
        W += onehot(l => 7, r => 2) * op("c†", s) * conj(V2)
    end

    return W
end


function W_cluster_bath_spin_down(s::Index, l::Index, r::Union{Index,Nothing},
    ε::Float64, V1::ComplexF64, V2::ComplexF64; edge::Bool=false)

    if edge
        # Edge (first) bath tensor — column vector (dim 6)
        W = onehot(l => 1) * op("N", s) * ε
        W += onehot(l => 2) * op("I", s)
        W += onehot(l => 3) * op("c", s) * V1
        W += onehot(l => 4) * op("c†", s) * conj(V1)
        W += onehot(l => 5) * op("c", s) * V2
        W += onehot(l => 6) * op("c†", s) * conj(V2)
    else
        # Bulk bath tensor — 6×6 matrix
        W = onehot(l => 1, r => 1) * op("I", s)
        W += onehot(l => 2, r => 2) * op("I", s)
        W += onehot(l => 3, r => 3) * op("F", s)
        W += onehot(l => 4, r => 4) * op("F", s)
        W += onehot(l => 5, r => 5) * op("F", s)
        W += onehot(l => 6, r => 6) * op("F", s)
        W += onehot(l => 1, r => 2) * op("N", s) * ε
        W += onehot(l => 3, r => 2) * op("c", s) * V1
        W += onehot(l => 4, r => 2) * op("c†", s) * conj(V1)
        W += onehot(l => 5, r => 2) * op("c", s) * V2
        W += onehot(l => 6, r => 2) * op("c†", s) * conj(V2)
    end

    return W
end


# ─── Helper: operator product with correct prime structure ───
oprod(A::String, B::String, s::Index) = swapprime(op(A, s)' * op(B, s), 2 => 1)


# ─── Impurity tensors (star geometry, 2-orbital 2-site cluster, V_jmk) ───
# Physical index s uses "2SiteFermion" sitetype

# W^imp_{A↑} — first orbital, spin-up
# backbone d: dim=8, arm r: dim=7 (spin-up bath, V_jmk)
function W_cluster_imp_A_up(s::Index, d::Index, r::Index,
    ε₁::Float64, ε₂::Float64, t::Float64)

    # Row 1: H^IB_{A↑} — connects to bath entries 1,2,4,5,6,7
    W = onehot(d => 1, r => 1) * op("I", s)
    hop = oprod("d1†", "d2", s) + oprod("d2†", "d1", s)
    W += onehot(d => 1, r => 2) * (op("N1", s) * ε₁ + op("N2", s) * ε₂ - t * hop)
    W += onehot(d => 1, r => 4) * oprod("d1†", "F2", s)     # site 1: V₁*c† channel
    W += onehot(d => 1, r => 5) * oprod("d1", "F2", s)      # site 1: V₁c channel
    W += onehot(d => 1, r => 6) * op("d2†", s)               # site 2: V₂*c† channel
    W += onehot(d => 1, r => 7) * op("d2", s)                # site 2: V₂c channel

    # Rows 2-4: identity and number operators → bath index 2
    W += onehot(d => 2, r => 2) * op("I", s)
    W += onehot(d => 3, r => 2) * op("N1", s)
    W += onehot(d => 4, r => 2) * op("N2", s)

    # Rows 5-8: creation/annihilation with Fermi strings → bath index 3
    W += onehot(d => 5, r => 3) * oprod("d1†", "F1F2", s)
    W += onehot(d => 6, r => 3) * oprod("d1", "F1F2", s)
    W += onehot(d => 7, r => 3) * oprod("d2†", "F2", s)
    W += onehot(d => 8, r => 3) * oprod("d2", "F2", s)

    return W
end


# W^imp_{A↓} — first orbital, spin-down
# u: dim=8 (from A↑), d: dim=14, r: dim=6 (spin-down bath, V_jmk)
function W_cluster_imp_A_down(s::Index, d::Index, u::Index, r::Index,
    ε₁::Float64, ε₂::Float64, t::Float64, U::Float64)

    # Row 1: H^IB_{A↓} + Coulomb
    W = onehot(d => 1, u => 1, r => 2) * op("I", s)

    hop = oprod("d1†", "d2", s) + oprod("d2†", "d1", s)
    W += onehot(d => 1, u => 2, r => 1) * op("I", s)
    W += onehot(d => 1, u => 2, r => 2) * (op("N1", s) * ε₁ + op("N2", s) * ε₂ - t * hop)
    W += onehot(d => 1, u => 2, r => 3) * oprod("d1†", "F2", s)     # site 1: V₁*c† channel
    W += onehot(d => 1, u => 2, r => 4) * oprod("d1", "F2", s)      # site 1: V₁c channel
    W += onehot(d => 1, u => 2, r => 5) * op("d2†", s)               # site 2: V₂*c† channel
    W += onehot(d => 1, u => 2, r => 6) * op("d2", s)                # site 2: V₂c channel

    W += onehot(d => 1, u => 3, r => 2) * op("N1", s) * U
    W += onehot(d => 1, u => 4, r => 2) * op("N2", s) * U

    # Row 2: identity pass-through
    W += onehot(d => 2, u => 2, r => 2) * op("I", s)

    # Row 3: n₁A↑ pass-through
    W += onehot(d => 3, u => 3, r => 2) * op("I", s)

    # Row 4: n₁A↓ new
    W += onehot(d => 4, u => 2, r => 2) * op("N1", s)

    # Row 5: n₂A↑ pass-through
    W += onehot(d => 5, u => 4, r => 2) * op("I", s)

    # Row 6: n₂A↓ new
    W += onehot(d => 6, u => 2, r => 2) * op("N2", s)

    # Rows 7-8: spin-flip from u=5 (d₁A↑† p₁p₂)
    W += onehot(d => 7, u => 5, r => 2) * op("d1", s)
    W += onehot(d => 8, u => 5, r => 2) * op("d1†", s)

    # Rows 9-10: pair-hopping from u=6 (d₁A↑ p₁p₂)
    W += onehot(d => 9, u => 6, r => 2) * op("d1†", s)
    W += onehot(d => 10, u => 6, r => 2) * op("d1", s)

    # Rows 11-12: spin-flip from u=7 (d₂A↑† p₂)
    W += onehot(d => 11, u => 7, r => 2) * oprod("F1", "d2", s)
    W += onehot(d => 12, u => 7, r => 2) * oprod("F1", "d2†", s)

    # Rows 13-14: pair-hopping from u=8 (d₂A↑ p₂)
    W += onehot(d => 13, u => 8, r => 2) * oprod("F1", "d2†", s)
    W += onehot(d => 14, u => 8, r => 2) * oprod("F1", "d2", s)

    return W
end


# W^imp_{B↑} — second orbital, spin-up
# u: dim=14 (from A↓), d: dim=12, r: dim=7 (spin-up bath, V_jmk)
function W_cluster_imp_B_up(s::Index, d::Index, u::Index, r::Index,
    ε₁::Float64, ε₂::Float64, t::Float64, U′::Float64, J::Float64)

    # Row 1: H^IB_{B↑} + inter-orbital Coulomb
    W = onehot(d => 1, u => 1, r => 2) * op("I", s)

    hop = oprod("d1†", "d2", s) + oprod("d2†", "d1", s)
    W += onehot(d => 1, u => 2, r => 1) * op("I", s)
    W += onehot(d => 1, u => 2, r => 2) * (op("N1", s) * ε₁ + op("N2", s) * ε₂ - t * hop)
    W += onehot(d => 1, u => 2, r => 4) * oprod("d1†", "F2", s)     # site 1: V₁*c† channel
    W += onehot(d => 1, u => 2, r => 5) * oprod("d1", "F2", s)      # site 1: V₁c channel
    W += onehot(d => 1, u => 2, r => 6) * op("d2†", s)               # site 2: V₂*c† channel
    W += onehot(d => 1, u => 2, r => 7) * op("d2", s)                # site 2: V₂c channel

    # Inter-orbital Coulomb: (U'-J) same-spin, U' diff-spin
    W += onehot(d => 1, u => 3, r => 2) * op("N1", s) * (U′ - J)
    W += onehot(d => 1, u => 4, r => 2) * op("N1", s) * U′
    W += onehot(d => 1, u => 5, r => 2) * op("N2", s) * (U′ - J)
    W += onehot(d => 1, u => 6, r => 2) * op("N2", s) * U′

    # Rows 2-8: identity pass-through and new n, interleaved per site
    W += onehot(d => 2, u => 2, r => 2) * op("I", s)
    W += onehot(d => 3, u => 3, r => 2) * op("I", s)       # n₁A↑ pass
    W += onehot(d => 4, u => 4, r => 2) * op("I", s)       # n₁A↓ pass
    W += onehot(d => 5, u => 2, r => 2) * op("N1", s)      # n₁B↑ new
    W += onehot(d => 6, u => 5, r => 2) * op("I", s)       # n₂A↑ pass
    W += onehot(d => 7, u => 6, r => 2) * op("I", s)       # n₂A↓ pass
    W += onehot(d => 8, u => 2, r => 2) * op("N2", s)      # n₂B↑ new

    # Rows 9-12: SF/PH operators × d_{B↑} with Fermi string → bath index 3
    # Site 1: d=9 completed at B↓ with Jd₁†, d=10 with Jd₁
    W += onehot(d => 9, u => 7, r => 3) * oprod("d1", "F1F2", s)            # SF1: d₁B↑ F₁F₂
    W += onehot(d => 9, u => 10, r => 3) * (-1) * oprod("d1†", "F1F2", s)   # PH4: -d₁B↑† F₁F₂
    W += onehot(d => 10, u => 8, r => 3) * (-1) * oprod("d1", "F1F2", s)    # PH3: -d₁B↑ F₁F₂
    W += onehot(d => 10, u => 9, r => 3) * oprod("d1†", "F1F2", s)          # SF2: d₁B↑† F₁F₂

    # Site 2: d=11 completed at B↓ with Jp₁d₂†, d=12 with Jp₁d₂
    W += onehot(d => 11, u => 11, r => 3) * oprod("d2", "F2", s)            # SF1: d₂B↑ F₂
    W += onehot(d => 11, u => 14, r => 3) * (-1) * oprod("d2†", "F2", s)    # PH4: -d₂B↑† F₂
    W += onehot(d => 12, u => 12, r => 3) * (-1) * oprod("d2", "F2", s)     # PH3: -d₂B↑ F₂
    W += onehot(d => 12, u => 13, r => 3) * oprod("d2†", "F2", s)           # SF2: d₂B↑† F₂

    return W
end


# W^imp_{B↓} — second orbital, spin-down (last tensor, row vector)
# u: dim=12 (from B↑), no d index, r: dim=6 (spin-down bath, V_jmk)
function W_cluster_imp_B_down(s::Index, u::Index, r::Index,
    ε₁::Float64, ε₂::Float64, t::Float64,
    U::Float64, U′::Float64, J::Float64)

    hop = oprod("d1†", "d2", s) + oprod("d2†", "d1", s)
    H_IB = op("N1", s) * ε₁ + op("N2", s) * ε₂ - t * hop

    W = onehot(u => 1, r => 2) * op("I", s)

    W += onehot(u => 2, r => 1) * op("I", s)
    W += onehot(u => 2, r => 2) * H_IB
    W += onehot(u => 2, r => 3) * oprod("d1†", "F2", s)     # site 1: V₁*c† channel
    W += onehot(u => 2, r => 4) * oprod("d1", "F2", s)      # site 1: V₁c channel
    W += onehot(u => 2, r => 5) * op("d2†", s)               # site 2: V₂*c† channel
    W += onehot(u => 2, r => 6) * op("d2", s)                # site 2: V₂c channel

    # Coulomb — matching the downstream order
    W += onehot(u => 3, r => 2) * op("N1", s) * U′           # n₁A↑ × U'n₁B↓
    W += onehot(u => 4, r => 2) * op("N1", s) * (U′ - J)     # n₁A↓ × (U'-J)n₁B↓
    W += onehot(u => 5, r => 2) * op("N1", s) * U             # n₁B↑ × Un₁B↓
    W += onehot(u => 6, r => 2) * op("N2", s) * U′           # n₂A↑ × U'n₂B↓
    W += onehot(u => 7, r => 2) * op("N2", s) * (U′ - J)     # n₂A↓ × (U'-J)n₂B↓
    W += onehot(u => 8, r => 2) * op("N2", s) * U             # n₂B↑ × Un₂B↓

    # SF/PH completion with J
    W += onehot(u => 9, r => 2) * op("d1†", s) * J
    W += onehot(u => 10, r => 2) * op("d1", s) * J
    W += onehot(u => 11, r => 2) * oprod("F1", "d2†", s) * J
    W += onehot(u => 12, r => 2) * oprod("F1", "d2", s) * J

    return W
end


# ─── Index construction for 2-orbital 2-site cluster AIM ───

function ftno_cluster_indices(N_bath::Int; conserve_qns=true)

    Lx = 4   # A↑, A↓, B↑, B↓
    Ly = N_bath + 1

    phys_idx = Matrix{Index}(undef, Lx, Ly)
    aux_x_idx = Vector{Index}(undef, Lx - 1)
    aux_y_idx = Matrix{Index}(undef, Lx, Ly - 1)

    for x = 1:Lx
        # y=1: impurity site (2SiteFermion), y>1: bath site (Fermion)
        if x % 2 == 1 && conserve_qns
            imp_site = siteind("2SiteFermion"; conserve_qns=true, conserve_sz="Up")
            bath_sites = siteinds("Fermion", Ly - 1; conserve_qns=true, conserve_sz="Up")
        elseif x % 2 == 0 && conserve_qns
            imp_site = siteind("2SiteFermion"; conserve_qns=true, conserve_sz="Dn")
            bath_sites = siteinds("Fermion", Ly - 1; conserve_qns=true, conserve_sz="Dn")
        else
            imp_site = siteind("2SiteFermion"; conserve_qns=false)
            bath_sites = siteinds("Fermion", Ly - 1; conserve_qns=false)
        end

        imp_site = addtags(imp_site, "x=$(x),y=1")
        phys_idx[x, 1] = imp_site
        for y = 2:Ly
            phys_idx[x, y] = replacetags(bath_sites[y-1], "n=$(y-1)" => "x=$(x),y=$(y)")
        end

        # Arm auxiliary indices for V_jmk
        for y = 1:(Ly-1)
            if x % 2 == 1
                # Spin-up arm: dim=7 [εn, 𝟙, p, V₁c, V₁*c†, V₂c, V₂*c†]
                aux_y_idx[x, y] = Index([
                    QN(("Nf", 0, -1), ("Sz", 0)) => 3,
                    QN(("Nf", -1, -1), ("Sz", -1)) => 1,
                    QN(("Nf", +1, -1), ("Sz", +1)) => 1,
                    QN(("Nf", -1, -1), ("Sz", -1)) => 1,
                    QN(("Nf", +1, -1), ("Sz", +1)) => 1
                ], "FTNO,Arm,x=$(x),y=($(y)-$(y+1))"; dir=ITensors.Out)
            else
                # Spin-down arm: dim=6 [εn, 𝟙, V₁c, V₁*c†, V₂c, V₂*c†]
                aux_y_idx[x, y] = Index([
                    QN(("Nf", 0, -1), ("Sz", 0)) => 2,
                    QN(("Nf", -1, -1), ("Sz", +1)) => 1,
                    QN(("Nf", +1, -1), ("Sz", -1)) => 1,
                    QN(("Nf", -1, -1), ("Sz", +1)) => 1,
                    QN(("Nf", +1, -1), ("Sz", -1)) => 1
                ], "FTNO,Arm,x=$(x),y=($(y)-$(y+1))"; dir=ITensors.Out)
            end
        end
    end

    # Backbone auxiliary indices — QN blocks match entry order (not merged)
    # aux_x_idx[1]: A↑ → A↓, dim=8
    # 1-4: (0,0), 5: d₁†(-1,-1), 6: d₁(+1,+1), 7: d₂†(-1,-1), 8: d₂(+1,+1)
    aux_x_idx[1] = Index([
        QN(("Nf", 0, -1), ("Sz", 0)) => 4,
        QN(("Nf", -1, -1), ("Sz", -1)) => 1,
        QN(("Nf", 1, -1), ("Sz", 1)) => 1,
        QN(("Nf", -1, -1), ("Sz", -1)) => 1,
        QN(("Nf", 1, -1), ("Sz", 1)) => 1
    ], "FTNO,Backbone,x=(1-2),y=1"; dir=ITensors.Out)

    # aux_x_idx[2]: A↓ → B↑, dim=14
    # 1-6: (0,0)
    # 7: d₁↓(0,-2), 8: d₁↓†(-2,0), 9: d₁↓†(0,+2), 10: d₁↓(+2,0)
    # 11: F₁d₂↓(0,-2), 12: F₁d₂↓†(-2,0), 13: F₁d₂↓†(0,+2), 14: F₁d₂↓(+2,0)
    aux_x_idx[2] = Index([
        QN(("Nf", 0, -1), ("Sz", 0)) => 6,
        QN(("Nf", 0, -1), ("Sz", -2)) => 1,
        QN(("Nf", -2, -1), ("Sz", 0)) => 1,
        QN(("Nf", 0, -1), ("Sz", 2)) => 1,
        QN(("Nf", 2, -1), ("Sz", 0)) => 1,
        QN(("Nf", 0, -1), ("Sz", -2)) => 1,
        QN(("Nf", -2, -1), ("Sz", 0)) => 1,
        QN(("Nf", 0, -1), ("Sz", 2)) => 1,
        QN(("Nf", 2, -1), ("Sz", 0)) => 1
    ], "FTNO,Backbone,x=(2-3),y=1"; dir=ITensors.Out)

    # aux_x_idx[3]: B↑ → B↓, dim=12
    # 1-8: (0,0)
    # 9: (+1,-1), 10: (-1,+1), 11: (+1,-1), 12: (-1,+1)
    aux_x_idx[3] = Index([
        QN(("Nf", 0, -1), ("Sz", 0)) => 8,
        QN(("Nf", 1, -1), ("Sz", -1)) => 1,
        QN(("Nf", -1, -1), ("Sz", 1)) => 1,
        QN(("Nf", 1, -1), ("Sz", -1)) => 1,
        QN(("Nf", -1, -1), ("Sz", 1)) => 1
    ], "FTNO,Backbone,x=(3-4),y=1"; dir=ITensors.Out)

    if !conserve_qns
        for x = 1:Lx, y = 1:(Ly-1)
            aux_y_idx[x, y] = removeqns(aux_y_idx[x, y])
        end
        for x = 1:(Lx-1)
            aux_x_idx[x] = removeqns(aux_x_idx[x])
        end
    end

    return phys_idx, aux_x_idx, aux_y_idx
end


# ─── Intra-dimer hopping parameter normalization ───
# Accepts a scalar (broadcast to all four backbone tensors) or a length-4
# vector indexed by backbone x = [A↑, A↓, B↑, B↓]. Returns Vector{Float64}.
function _normalize_cluster_t(t_raw)
    if t_raw isa Number
        return fill(Float64(t_raw), 4)
    elseif t_raw isa AbstractVector
        length(t_raw) == 4 || error(
            "model_params[\"t\"] must be a scalar or a length-4 vector " *
            "[t_c↑, t_c↓, t_d↑, t_d↓]; got length $(length(t_raw))")
        return Float64.(collect(t_raw))
    else
        error("model_params[\"t\"] must be a Number or a length-4 vector; " *
              "got $(typeof(t_raw))")
    end
end


# ─── FTNO model construction ───

function ftno_cluster_aim_model(model_params::Dict{String,Any})

    N_bath = model_params["N_bath"]
    conserve_qns = model_params["conserve_qns"]
    U = model_params["U"]
    U′ = model_params["U′"]
    J = model_params["J"]
    tvec = _normalize_cluster_t(model_params["t"])   # [A↑, A↓, B↑, B↓]
    εₖ = model_params["εₖ"]    # 4 × (N_bath+2): [imp_site1, imp_site2, bath1, ..., bathN]
    Vₖ = model_params["Vₖ"]    # 4 × (N_bath+2) × 2: site-dependent V_jmk (ComplexF64)

    # Cache the bath columns (3:end drops the two impurity columns) for the Aufbau seed.
    # Column y+1 holds phys site y, so bath site j = 1..N_bath is column j+2.
    _LAST_CLUSTER_BATH_EPS[] = Matrix{Float64}(real.(εₖ[:, 3:end]))

    Lx = 4
    Ly = N_bath + 1

    Ws = Matrix{ITensor}(undef, Lx, Ly)
    phys_idx, aux_x_idx, aux_y_idx = ftno_cluster_indices(N_bath; conserve_qns=conserve_qns)

    # Bath tensors (phys y=2,...,Ly maps to εₖ/Vₖ column y+1)
    for x = 1:2:Lx
        for y = 2:Ly
            is_edge = (y == Ly)
            l = dag(aux_y_idx[x, y-1])
            r_up = is_edge ? nothing : aux_y_idx[x, y]
            r_dn = is_edge ? nothing : aux_y_idx[x+1, y]

            Ws[x, y] = W_cluster_bath_spin_up(
                phys_idx[x, y], l, r_up, εₖ[x, y+1],
                ComplexF64(Vₖ[x, y+1, 1]), ComplexF64(Vₖ[x, y+1, 2]); edge=is_edge)
            Ws[x+1, y] = W_cluster_bath_spin_down(
                phys_idx[x+1, y], dag(aux_y_idx[x+1, y-1]), r_dn, εₖ[x+1, y+1],
                ComplexF64(Vₖ[x+1, y+1, 1]), ComplexF64(Vₖ[x+1, y+1, 2]); edge=is_edge)
        end
    end

    # Impurity tensors (y=1, ε₁=εₖ[x,1], ε₂=εₖ[x,2])
    # x=1: A↑
    Ws[1, 1] = W_cluster_imp_A_up(
        phys_idx[1, 1], aux_x_idx[1], aux_y_idx[1, 1],
        εₖ[1, 1], εₖ[1, 2], tvec[1])

    # x=2: A↓
    Ws[2, 1] = W_cluster_imp_A_down(
        phys_idx[2, 1], aux_x_idx[2], dag(aux_x_idx[1]), aux_y_idx[2, 1],
        εₖ[2, 1], εₖ[2, 2], tvec[2], U)

    # x=3: B↑
    Ws[3, 1] = W_cluster_imp_B_up(
        phys_idx[3, 1], aux_x_idx[3], dag(aux_x_idx[2]), aux_y_idx[3, 1],
        εₖ[3, 1], εₖ[3, 2], tvec[3], U′, J)

    # x=4: B↓
    Ws[4, 1] = W_cluster_imp_B_down(
        phys_idx[4, 1], dag(aux_x_idx[3]), aux_y_idx[4, 1],
        εₖ[4, 1], εₖ[4, 2], tvec[4], U, U′, J)

    return Ws, phys_idx, aux_x_idx, aux_y_idx
end


# ─── Initial state construction ───

# Named per-site impurity presets for the fixed 2-orbital, 2-site cluster (Lx=4).
# Backbone x → (orbital, spin):  x=1 A↑ (orb0,↑)  x=2 A↓ (orb0,↓)  x=3 B↑ (orb1,↑)  x=4 B↓ (orb1,↓)
# 2SiteFermion basis:  |00⟩=Emp  |10⟩=Occ1  |01⟩=Occ2  |11⟩=Occ12  (|10⟩+|01⟩)/√2=Bond
#
#   "MO":  A↑=|10⟩+|01⟩ (Bond)   A↓=|10⟩+|01⟩ (Bond)   B↑=|10⟩ (Occ1)    B↓=|00⟩ (Emp)
#   "DE":  A↑=|10⟩+|01⟩ (Bond)   A↓=|00⟩ (Emp)          B↑=|11⟩ (Occ12)   B↓=|00⟩ (Emp)
const _CLUSTER_IMP_PRESETS = Dict{String,Vector{String}}(
    "MO" => ["Bond", "Bond", "Occ1",  "Emp"],
    "DE" => ["Bond", "Emp",  "Occ12", "Emp"],
)


# Resolve `imp_init` into a length-Lx vector of 2SiteFermion StateNames.
# The impurity configuration is chosen INDEPENDENTLY of ρ (ρ only fills the bath),
# except for the "afm" seed, which is derived from ρ.
#   - a named preset ("MO"/"DE") → the per-site pattern above (requires Lx=4)
#   - "afm"                      → ρ-derived antiferromagnetic seed
#   - any single StateName       → that state applied uniformly to every backbone site
function _resolve_cluster_imp_states(imp_init::String, Lx::Int, ρ::Float64)
    if haskey(_CLUSTER_IMP_PRESETS, imp_init)
        Lx == 4 || error("imp_init=\"$imp_init\" preset is defined only for the " *
                         "2-orbital, 2-site cluster (Lx=4); got Lx=$Lx")
        return copy(_CLUSTER_IMP_PRESETS[imp_init])
    elseif imp_init == "afm"
        imp_occ = clamp(round(Int, ρ * 2), 0, 2)
        return [imp_occ == 0 ? "Emp" :
                imp_occ == 1 ? (x % 2 == 1 ? "Occ1" : "Occ2") :
                "Occ12" for x in 1:Lx]
    else
        return fill(imp_init, Lx)
    end
end

# Distribute `N_bath_tot` bath electrons over the four arms of the Lx=4 cluster at total
# bath magnetization `Sz_bath_tot` (in units of ħ, so ±1/2, ±3/2, ... for odd N_bath_tot).
# Backbone order is x=1 A↑, x=2 A↓, x=3 B↑, x=4 B↓, hence
#     N_up = n[1] + n[3],  N_dn = n[2] + n[4],
#     N_bath_tot = N_up + N_dn,  Sz_bath_tot = (N_up - N_dn)/2.
# Within each spin channel the electrons are split as evenly as possible between the two
# orbitals; an odd count puts the extra electron on orbital B, which carries the local
# moment (Occ12) in the DE impurity seed.
function _resolve_cluster_bath_occupations(N_bath_tot::Int, Sz_bath_tot::Real,
    Lx::Int, n_bath::Int)

    Lx == 4 || error("(N_bath_tot, Sz_bath_tot) placement is defined only for the " *
                     "2-orbital, 2-site cluster (Lx=4); got Lx=$Lx")
    N_bath_tot >= 0 || error("N_bath_tot must be non-negative; got $N_bath_tot")

    twoSz = round(Int, 2 * Sz_bath_tot)
    isapprox(2 * Sz_bath_tot, twoSz; atol=1e-12) ||
        error("Sz_bath_tot must be an integer or half-integer; got $Sz_bath_tot")
    iseven(N_bath_tot + twoSz) ||
        error("parity mismatch between N_bath_tot=$N_bath_tot and Sz_bath_tot=" *
              "$Sz_bath_tot: N_bath_tot + 2*Sz_bath_tot must be even")

    N_up = (N_bath_tot + twoSz) ÷ 2     # arms x=1 (A↑) and x=3 (B↑)
    N_dn = (N_bath_tot - twoSz) ÷ 2     # arms x=2 (A↓) and x=4 (B↓)
    (N_up >= 0 && N_dn >= 0) ||
        error("|Sz_bath_tot|=$(abs(Sz_bath_tot)) is too large for N_bath_tot=" *
              "$N_bath_tot: got N_up=$N_up, N_dn=$N_dn")

    n_occ = [fld(N_up, 2),      # x=1  A↑
             fld(N_dn, 2),      # x=2  A↓
             cld(N_up, 2),      # x=3  B↑  (extra electron of an odd N_up)
             cld(N_dn, 2)]      # x=4  B↓  (extra electron of an odd N_dn)

    all(0 .<= n_occ .<= n_bath) ||
        error("per-arm bath capacity exceeded: n_occ=$n_occ but each arm holds only " *
              "n_bath=$n_bath levels (N_bath_tot=$N_bath_tot, Sz_bath_tot=$Sz_bath_tot)")

    return n_occ
end

# Aufbau variant of the placement above, used when bath_init="aufbau".
#
# The sector (N_bath_tot, Sz_bath_tot) fixes only the per-spin-channel totals N_up and N_dn;
# how each channel splits between its two arms (A↑/B↑, A↓/B↓) is a free parameter that the
# even split above resolves by symmetry and this function resolves by energy instead. Since
# the bath is non-interacting, the lowest product state at fixed N_up/N_dn simply occupies
# the N_ch lowest ε levels of the channel. With the even split, the electrons do not seem to
# move easily between the arms during DMRG, so the Aufbau placement is recommended.
#
# Returns (n_occ, occ_sites): the per-arm counts and, for each arm, the bath sites to fill.
# The sites matter because the discretizer does not store levels in ascending ε, so filling
# "the first n_occ sites" would occupy positive levels while leaving negative ones empty.
function _resolve_cluster_bath_aufbau(N_bath_tot::Int, Sz_bath_tot::Real,
    Lx::Int, n_bath::Int, eps_bath::AbstractMatrix{<:Real})

    # The inputs are checked here, separately from `_resolve_cluster_bath_occupations`,
    # which handles the even-split path.
    Lx == 4 || error("(N_bath_tot, Sz_bath_tot) placement is defined only for the " *
                     "2-orbital, 2-site cluster (Lx=4); got Lx=$Lx")
    N_bath_tot >= 0 || error("N_bath_tot must be non-negative; got $N_bath_tot")
    size(eps_bath) == (Lx, n_bath) ||
        error("eps_bath must be $(Lx)×$(n_bath) (arm × bath site); " *
              "got $(size(eps_bath))")

    twoSz = round(Int, 2 * Sz_bath_tot)
    isapprox(2 * Sz_bath_tot, twoSz; atol=1e-12) ||
        error("Sz_bath_tot must be an integer or half-integer; got $Sz_bath_tot")
    iseven(N_bath_tot + twoSz) ||
        error("parity mismatch between N_bath_tot=$N_bath_tot and Sz_bath_tot=" *
              "$Sz_bath_tot: N_bath_tot + 2*Sz_bath_tot must be even")

    N_up = (N_bath_tot + twoSz) ÷ 2     # arms x=1 (A↑) and x=3 (B↑)
    N_dn = (N_bath_tot - twoSz) ÷ 2     # arms x=2 (A↓) and x=4 (B↓)
    (N_up >= 0 && N_dn >= 0) ||
        error("|Sz_bath_tot|=$(abs(Sz_bath_tot)) is too large for N_bath_tot=" *
              "$N_bath_tot: got N_up=$N_up, N_dn=$N_dn")

    occ_sites = [Int[] for _ in 1:Lx]
    for (arms, N_ch, ch) in (((1, 3), N_up, "up"), ((2, 4), N_dn, "dn"))
        N_ch <= 2 * n_bath ||
            error("$ch channel needs $N_ch electrons but its two arms hold only " *
                  "$(2 * n_bath) levels (N_bath_tot=$N_bath_tot, " *
                  "Sz_bath_tot=$Sz_bath_tot)")
        # Sorting (ε, arm, site) tuples breaks ties by (arm, site), so the result is
        # deterministic and the two degenerate bath sites of a set, which the discretizer
        # stores on consecutive sites, stay adjacent — they are filled together.
        pool = sort!([(eps_bath[x, j], x, j) for x in arms for j in 1:n_bath])
        for (_, x, j) in pool[1:N_ch]
            push!(occ_sites[x], j)
        end
    end
    foreach(sort!, occ_sites)

    return length.(occ_sites), occ_sites
end

# (N_bath_tot, Sz_bath_tot) set the bath electron count and its spin polarization; the
# electrons are spread over the four arms by `_resolve_cluster_bath_occupations`, and each
# arm is then filled from its lowest bath level upward. imp_init selects the impurity
# configuration independently: imp_init ∈ {"MO", "DE", or any single 2SiteFermion StateName
# ("Emp"/"Occ1"/"Occ2"/"Occ12"/"Bond") applied uniformly}.
#
# bath_init="aufbau" instead fills the lowest-ε levels of each spin channel,
# taking the bath energies from `eps_bath`, which defaults to the model built most recently.
function ftns_cluster_initial_state(phys_idx::AbstractMatrix{<:Index},
    N_bath_tot::Int, Sz_bath_tot::Real, ρ::Float64;
    conserve_qns=true, imp_init::String="DE", bath_init::String="pair_symmetric",
    eps_bath::Union{Nothing,AbstractMatrix{<:Real}}=_LAST_CLUSTER_BATH_EPS[])

    Lx = size(phys_idx, 1)
    Ly = size(phys_idx, 2)

    Ts = Matrix{ITensor}(undef, Lx, Ly)
    aux_x_idx = Vector{Index}(undef, Lx - 1)
    aux_y_idx = Matrix{Index}(undef, Lx, Ly - 1)

    # Per-backbone-site impurity states, chosen independently of ρ (ρ only fills the bath)
    imp_states = _resolve_cluster_imp_states(imp_init, Lx, ρ)

    # Per-arm bath electron counts from the requested (N_bath_tot, Sz_bath_tot) sector.
    # bath_init="aufbau" also pins down which sites each arm fills; the even split leaves
    # that to the bath_init branch inside the arm loop below.
    if bath_init == "aufbau"
        eps_bath === nothing &&
            error("bath_init=\"aufbau\" needs the bath on-site energies: call " *
                  "ftno_cluster_aim_model first (it caches them) or pass eps_bath")
        n_occ_arms, occ_sites = _resolve_cluster_bath_aufbau(
            N_bath_tot, Sz_bath_tot, Lx, Ly - 1, eps_bath)
    else
        n_occ_arms = _resolve_cluster_bath_occupations(N_bath_tot, Sz_bath_tot, Lx, Ly - 1)
        occ_sites = nothing
    end
    @info "Bath occupation per arm [A↑, A↓, B↑, B↓] = $n_occ_arms (bath_init=$bath_init)"

    # Product state for each arm
    for x = 1:Lx
        # Impurity (y=1): 2SiteFermion states
        # Bath (y=2,...): Fermion states
        n_bath = Ly - 1
        n_occ_bath = n_occ_arms[x]

        bath_state = fill("Emp", n_bath)
        if occ_sites !== nothing
            # bath_init="aufbau": occupy the sites chosen by energy. Site order is not
            # ascending in ε, so the index list — not a count — is what must be honoured.
            for j in occ_sites[x]
                bath_state[j] = "Occ"
            end
        elseif bath_init == "pair_symmetric"
            # The cluster bath discretizer stores the degenerate bath sites of a set in
            # consecutive levels, so fill them in pairs to avoid seeding an
            # artificial site imbalance in the diagonal-bath benchmark.
            n_occ_pairs = fld(n_occ_bath, 2)
            for p in 1:n_occ_pairs
                i = 2p - 1
                bath_state[i] = "Occ"
                bath_state[i + 1] = "Occ"
            end
            if isodd(n_occ_bath)
                bath_state[2n_occ_pairs + 1] = "Occ"
            end
        elseif bath_init == "sequential"
            for i in 1:n_occ_bath
                bath_state[i] = "Occ"
            end
        else
            throw(ArgumentError("unknown bath_init=$bath_init"))
        end


        # Impurity initial state (resolved above, independent of ρ)
        imp_state = imp_states[x]

        # Build arm as MPS for bath sites
        if n_bath > 0
            bath_mps = MPS(phys_idx[x, 2:Ly], bath_state)
            [replacetags!(linkinds, bath_mps, "Link,l=$(y)", "FTNS,Arm,x=$(x),y=($(y+1)-$(y+2))") for y in 1:n_bath]
            Ts[x, 2:Ly] .= bath_mps
            aux_y_idx[x, 2:end] .= linkinds(bath_mps)
        end

        # Impurity tensor with arm link
        imp_tensor = state(phys_idx[x, 1], imp_state)
        if n_bath > 0
            # Create arm link between impurity and first bath
            if conserve_qns
                arm_link = Index([QN("Nf", 0, -1) => 1],
                    "FTNS,Arm,x=$(x),y=(1-2)"; dir=ITensors.Out)
            else
                arm_link = Index(1, "FTNS,Arm,x=$(x),y=(1-2)")
            end
            aux_y_idx[x, 1] = arm_link
            imp_tensor = imp_tensor * onehot(arm_link => 1)
            Ts[x, 2] = Ts[x, 2] * onehot(dag(arm_link) => 1)
        end
        Ts[x, 1] = imp_tensor
    end

    # Backbone auxiliary indices (dim=1 for product state)
    for x = 1:(Lx-1)
        if conserve_qns
            aux_x_idx[x] = Index([QN("Nf", 0, -1) => 1],
                "FTNS,Backbone,x=($(x)-$(x+1)),y=1"; dir=ITensors.Out)
        else
            aux_x_idx[x] = Index(1, "FTNS,Backbone,x=($(x)-$(x+1)),y=1")
        end
    end

    # Attach backbone indices to impurity tensors
    for x = 1:Lx
        if x == 1
            Ts[x, 1] = Ts[x, 1] * onehot(aux_x_idx[x] => 1)
        elseif x == Lx
            Ts[x, 1] = Ts[x, 1] * onehot(dag(aux_x_idx[x-1]) => 1)
        else
            Ts[x, 1] = Ts[x, 1] * onehot(aux_x_idx[x] => 1, dag(aux_x_idx[x-1]) => 1)
        end
    end

    return Ts, aux_x_idx, aux_y_idx
end


end # module ClusterAndersonImpurityModel
