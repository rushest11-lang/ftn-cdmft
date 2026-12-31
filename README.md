# FTNCDMFT.jl

Julia code that solves dynamical mean-field theory (DMFT) and cluster DMFT (CDMFT) directly on the real-frequency axis with an impurity solver based on fork tensor networks (FTN). The temperature is zero.

The method and the results are described in

> Tae-Young Lee, Jeong-Hyeok Cha, Heung-Sik Kim, Hyun-Yong Lee,
> "Fork Tensor Network Solver for Cluster Dynamical Mean-Field Theory", arXiv:2611.40656.

The FTN core (states and operators, DMRG, TDVP, CBE) and the impurity models are not part of this repository. This package depends on [fork-tensor-networks](https://github.com/hyunyonglee/fork-tensor-networks) by Hyun-Yong Lee, which is downloaded separately at installation (see [Requirements and installation](#requirements-and-installation)).

## What it computes

- **Single-site DMFT**: the multi-orbital Hubbard–Kanamori model on the Bethe lattice (one to three orbitals).
- **CDMFT**: the two-orbital dimer on the two-plane Bethe lattice. The cluster has two sites and the orbitals are c and d. With `afm = true` the antiferromagnetic solution is obtained.

The impurity model is represented as a fork tensor network. Each combination (m, σ) of orbital and spin is one arm, and the arms are connected by the backbone. The first tensor of an arm is the impurity (in the cluster calculation it holds the two cluster sites together), and the remaining tensors are the bath sites of that (m, σ).

One DMFT iteration consists of three steps.

| step | task | method |
|---|---|---|
| step1 | ground state of the impurity model | single-site DMRG with controlled bond expansion (CBE) |
| step2 | Green's functions G^>(t), G^<(t) | TDVP on the complex-time contour (angle θ) |
| step3 | spectral function, self-energy, bath of the next iteration | ESPRIT fit of G(t) by a sum of exponentials, then the self-consistency equation and the discretization of the hybridization into a bath |

The single-site calculation uses scalar-valued ESPRIT; the cluster calculation uses matrix-valued ESPRIT on the 2 × 2 matrix G_ij(t) of each arm.

## Requirements and installation

- Julia 1.12 (`Manifest.toml` was generated with Julia 1.12.6).
- [fork-tensor-networks](https://github.com/hyunyonglee/fork-tensor-networks): the FTN core and the impurity models. It is downloaded as shown below.
- Main packages: ITensors, ITensorMPS, HDF5, QuadGK, Plots.

Download this repository, download fork-tensor-networks inside it, and install the packages:

```sh
git clone https://github.com/rushest11-lang/ftn-cdmft.git
cd ftn-cdmft
git clone https://github.com/hyunyonglee/fork-tensor-networks
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

fork-tensor-networks has to be in the top-level folder of this repository under the name `fork-tensor-networks/`. If it is missing, `using FTNCDMFT` stops with an error that points to this section.

All commands below are run from the top-level folder of the repository.

MKL is not required. The step1 and step2 scripts use MKL if MKL.jl can be loaded and run with OpenBLAS otherwise.

## Folder layout

```
configs/                  example configs
scripts/dmft/             scripts for single-site DMFT
scripts/cdmft/            scripts for CDMFT
src/DMFT/                 bath discretization, Green's functions, ESPRIT, self-consistency
fork-tensor-networks/     downloaded separately, not part of this repository
    src/                  FTN states and operators, DMRG, TDVP, CBE
    models/               Hamiltonians of the impurity models (single-site, cluster)
```

## Running

### Single-site DMFT

```sh
julia --project=. scripts/dmft/DMFTLoop.jl configs/dmft_config_example.toml
```

The loop script copies the config to `work_dir` and runs step1, step2 and step3 of every iteration as separate Julia processes. The steps can also be run one by one:

```sh
julia --project=. scripts/dmft/step1_ground_state.jl    --config <config> --iteration 1
julia --project=. scripts/dmft/step2_greens_function.jl --config <config> --iteration 1 --site 1 --type greater
julia --project=. scripts/dmft/step3_spectral.jl        --config <config> --iteration 1
```

`--site` is the arm index (from 1 to 2·N_orb) and `--type` is `greater` or `lesser`. Switching on `spin_symmetric`, `orbital_symmetric` and `ph_symmetric` in `[solver]` reduces the number of step2 runs accordingly.

### CDMFT

```sh
julia --project=. scripts/cdmft/ClusterDMFTLoop.jl configs/cdmft_config_example.toml
```

To run the steps one by one:

```sh
julia --project=. scripts/cdmft/cluster_step1_ground_state.jl    --config <config> --iteration 1
julia --project=. scripts/cdmft/cluster_step2_greens_function.jl --config <config> --iteration 1 --arm 1 --site_j 1 --type greater
julia --project=. scripts/cdmft/cluster_step2_greens_function.jl --config <config> --iteration 1 --all
julia --project=. scripts/cdmft/cluster_step3_spectral.jl        --config <config> --iteration 1
```

One step2 run computes one column j of G_ij(t) of one arm, for either greater or lesser. Without symmetries, every iteration needs 4 arms × 2 values of `site_j` × (greater, lesser) = 16 runs. These runs are independent of each other and can be distributed over several nodes. `--all` computes all of them one after another in a single process.

### Parallel execution

Set in the `[parallel]` section.

| key | meaning |
|---|---|
| `max_concurrent` | number of step2 processes running at the same time |
| `nodes` | if not empty, the step2 processes are distributed over these nodes in turn by `ssh` |
| `[parallel.step1]`, `[parallel.step2]` | `julia_threads` and `blas_threads` of one process |
| `threaded_blocksparse` | whether the block-sparse threading of ITensors is used |

## Configuration file

| section | main keys |
|---|---|
| `[model]` | `U`, `J` (`U_prime` defaults to U − 2J), `mu`, `half_bandwidth` (D), `N_orb`, `N_bath` (number of bath sites per (m, σ)), `conserve_qns` |
| `[model]`, single-site only | `geometry` (`"star"` or `"double chain"`), `rho` |
| `[model]`, cluster only | `t_cluster`, `N_bath_tot`, `Sz_bath_tot`, `imp_init`, `afm_h` |
| `[solver]` | `theta` (contour angle θ), `ph_symmetric`, `spin_symmetric`, `orbital_symmetric` |
| `[dmrg]` | `chi_x` (bond dimension of the backbone), `chi_y` (bond dimension of the arms), `max_iter`, `convergence_tol`, `method`, `subspace_expansion` |
| `[tdvp]` | `chi_x`, `chi_y`, `dt`, `max_step`, `method`, `subspace_expansion` |
| `[esprit]` | `epsilon`; `pole_filter_mode` for single-site, `pole_window` for cluster |
| `[dmft]` | `max_iterations`, `mixing_gamma`, `convergence_tol`, `omega_grid_range`, `omega_grid_points`, `adaptive_discretization` |
| `[dmft]`, cluster only | `afm`, `afm_h_iters`, `target_N`, `eta`, `alpha_mu`, `outer_tol`, `inner_tol` |
| `[plotting]` | `enabled` |
| `[paths]` | `work_dir` |

The meaning of some keys is spelled out below.

### `mu` and the μ of the paper

`mu` in the config is the shift of the impurity level away from its half-filling position.

```
ε_d = ε_half + mu,     ε_half = −U/2 − (N_orb − 1)(2U′ − J)/2
```

`mu = 0` is half filling; a positive `mu` raises the level and lowers the number of electrons.

The μ adjusted by the outer loop of CDMFT (recorded in `convergence.dat`) has the opposite sign. It starts from −`mu`, and the impurity level of the next iteration is `ε_half − μ`. Its relation to the μ of the paper is

```
μ(paper) = μ(convergence.dat) − ε_half
```

With the values of `configs/cdmft_config_example.toml`, ε_half = −5.0, so that, for example, μ = −2.61 in `convergence.dat` corresponds to μ = 2.39 in the paper.

### `rho` and the particle-number sector

- Single-site: the initial state has round(`rho` × (N_bath + 1)) electrons on each arm. With `conserve_qns = true` this fixes the particle-number sector of the calculation. The default is 0.5.
- Cluster: `rho` is not written in the config. The sector is set directly by `N_bath_tot` and `Sz_bath_tot` (see "CDMFT usage guide" below).

### Units of time and frequency

- `dt` is an absolute time in both codes; it is not multiplied by D. The total time is `dt × max_step`.
- `omega_grid_range` is in units of D for single-site and an absolute energy for cluster. A single number x gives [−x, x]; two numbers give [minimum, maximum].
- `pole_window` of the cluster code is also an absolute energy.

### `epsilon` of ESPRIT

- Single-site (scalar-valued ESPRIT): an absolute tolerance. Components with singular value σ_i < ε are dropped.
- Cluster (matrix-valued ESPRIT): a relative tolerance. Components with σ_i/σ_max < ε are dropped. Give four values, one per arm (in the order c↑, c↓, d↑, d↓), or a single number.

### Broadening η

- Single-site: η = 1e-10 is fixed in the code and there is no config key. It is used when the spectral function is evaluated from the pole representation obtained by ESPRIT.
- Cluster: set by `eta` in `[dmft]`; the default is 1e-2. It is used when the poles of the matrix-valued ESPRIT are evaluated on the frequency grid and in the self-consistency (inner loop, outer loop, Weiss field).

### Bath discretization

With `adaptive_discretization = true` the intervals are chosen so that each carries the same weight of the hybridization (equal weight); with `false` they have the same width (equal width).

### Self-consistency of CDMFT

- `eta`: see "Broadening η" above.
- `target_N`: the target occupation. With `afm = true` it is the value of the whole dimer (the sum over the four arms); with `afm = false` it is the value of one arm.
- `alpha_mu`, `outer_tol`: the update ratio and the convergence criterion of the outer loop that adjusts μ. `inner_tol` is the convergence criterion of the inner loop inside it, which computes the local Green's function of the lattice.

### Antiferromagnetic calculation

With `afm = true` the calculation proceeds as follows.

- All arms share a single μ.
- The hybridization uses the local Green's function of the opposite spin (spin swap).
- The spectral functions of G_imp and G_loc are projected onto positive semidefinite matrices.
- A weak magnetic field is applied during the first `afm_h_iters` iterations. `afm_h × pattern` is added to the levels of the arms (c↑, c↓, d↑, d↓).

The pattern follows from `imp_init`: [−1, −1, −1, 0] for `"MO"` and [−1, 1, −1, 1] for `"DE"`. If `afm_h_pattern` is given in `[model]`, that value is used. `imp_init` also sets the initial product state of the cluster.

## CDMFT usage guide

Two things have to be chosen by hand in a CDMFT calculation: the quantum-number sector of the ground state and the `epsilon` of ESPRIT. The calculation proceeds as follows.

1. Write the quantum-number sector in the config as `N_bath_tot` and `Sz_bath_tot`, and run with `conserve_qns = true`.
2. If the sector is not known, find it first with `conserve_qns = false`, write the values in the config, and then run with `conserve_qns = true`.
3. In step3, among the sets of `epsilon` per arm, find the set that satisfies the positive semidefinite (PSD) condition best and gives physical peaks, and write it in `[esprit]` of the config.

### Choosing the quantum-number sector

A calculation with `conserve_qns = true` stays within the sector of total particle number and S_z fixed by the initial state. The sector is set by `N_bath_tot` (the total number of bath electrons) and `Sz_bath_tot` (the total S_z of the bath). If the values are not known, they are found as follows.

1. Run step1 with `conserve_qns = false` and a small bond dimension (for example 60).
2. Read `N_tot` and `Sz_tot` from the `sector_values` line of `iter1/filling.dat`.
3. Set `N_bath_tot = N_tot − 3`. `Sz_bath_tot` is `Sz_tot − 1/2` for MO and `Sz_tot − 3/2` for DE. (At the filling of the example config, the initial state of the impurity has three electrons.)
4. Run the main calculation with `conserve_qns = true` and check that its ground-state energy is not higher than the value of step 1. If it is, reconsider the sector or `imp_init`.

### Choosing `epsilon` in step3

`epsilon` is the tolerance below which the matrix-valued ESPRIT discards components, with one value per arm (in the order c↑, c↓, d↑, d↓). The number of poles, and with it the shape of the spectral function, depends on this value, so candidate sets are compared and one is chosen. In the paper the value is chosen separately for each arm and lies between 1e-7 and 1e-2.

step3 reads only the output of step1 and step2, so it is enough to change `epsilon` in the config and run step3 again. Running it again replaces the step3 output of that iteration (including `bath_params.dat`) with the new result.

```sh
julia --project=. scripts/cdmft/cluster_step3_spectral.jl --config <config> --iteration 1
```

The candidates are compared in two ways.

- **PSD condition**: with `afm = true`, step3 projects the spectral function A(ω) of the impurity to a PSD matrix and prints the following line for each arm (in `iterN/step3.log` when run by the loop). `neg wt` is the weight of the negative eigenvalues removed by the projection, and `∫A11` and `∫A22` are the integrals before and after the projection. The smaller `neg wt` is and the closer the integrals after the projection are to 1, the less the projection was needed.

  ```
  [arm 1 PSD] min λ = ..., neg wt = ..., ∫A11 ... -> ..., ∫A22 ... -> ...
  ```

- **Physical peaks**: plot A(ω) from `spectral_orb*_*_A*.dat` (before the projection) and `spectral_psd_orb*_*_A*.dat` (after the projection), and check that the peaks are at positions that have a physical explanation and that there are no narrow, tall artificial peaks.

Write the chosen set in the config.

```toml
[esprit]
epsilon = [1e-2, 1e-2, 1e-3, 1e-3]
```

## Output

All output is written under `work_dir`. `work_dir` is a path relative to the folder in which the command is run.

```
work_dir/
  dmft_config.toml     copy of the config used for the run
  initial_bath.dat     bath of iteration 1
  dmft_history.dat     convergence record per iteration
  iterN/
    energy.dat, filling.dat, ground_state.h5    step1: energy, occupations, ground state
    G_greater_*.dat, G_lesser_*.dat             step2: G^>(t), G^<(t)
    (files in the table below)                  step3
    bath_params.dat                             bath of the next iteration
    convergence.dat, timing.dat, step*.log
```

The main files written by step3 are

| calculation | file | content |
|---|---|---|
| single-site | `spectral_site*.dat` | spectral function A(ω) |
| single-site | `selfenergy_site*.dat` | self-energy Σ(ω) |
| single-site | `hybridization_site*.dat`, `hybridization_poles_site*.dat` | new hybridization |
| single-site | `esprit_site*.dat`, `esprit_filtered_site*.dat` | poles and weights of ESPRIT |
| cluster | `matrix_esprit_arm*_*.dat` | poles and weights of the matrix-valued ESPRIT (before and after filtering) |
| cluster | `GR_matrix_*.dat`, `GR_matrix_psd_*.dat` | retarded Green's function of the impurity (before and after the projection) |
| cluster | `Sigma_matrix_arm*.dat` | self-energy |
| cluster | `G_loc_matrix_arm*.dat`, `G_loc_psd_matrix_arm*.dat` | local Green's function of the lattice |
| cluster | `Delta_*_matrix_arm*.dat` | hybridization |

## Citation

To be added.

## License

This package is released under the MIT License; see [`LICENSE`](LICENSE). The license covers the code in this repository only. fork-tensor-networks is a separate repository and is not covered by it.
