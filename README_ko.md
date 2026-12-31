# FTNCDMFT.jl

Fork tensor network(FTN) 기반 impurity solver로 dynamical mean-field theory(DMFT)와 cluster DMFT(CDMFT)를 실수 진동수 축에서 직접 푸는 Julia 코드입니다. 온도는 0입니다.

방법과 결과는 다음 논문에 있습니다.

> Tae-Young Lee, Jeong-Hyeok Cha, Heung-Sik Kim, Hyun-Yong Lee,
> "Fork Tensor Network Solver for Cluster Dynamical Mean-Field Theory", arXiv:2611.40656.

FTN core(state와 operator, DMRG, TDVP, CBE)와 impurity model 코드는 이 저장소에 들어 있지 않습니다. 이 패키지는 Hyun-Yong Lee의 [fork-tensor-networks](https://github.com/hyunyonglee/fork-tensor-networks)에 의존하며, 설치할 때 그 저장소를 따로 받습니다([요구 사항과 설치](#요구-사항과-설치) 참고).

## 계산하는 것

- **Single-site DMFT**: Bethe lattice 위의 multi-orbital Hubbard–Kanamori 모형 (orbital 1–3개).
- **CDMFT**: two-plane Bethe lattice 위의 two-orbital dimer. cluster site가 2개이고 orbital은 c와 d입니다. `afm = true`이면 antiferromagnetic 해를 구합니다.

Impurity model은 fork tensor network로 나타냅니다. orbital과 spin의 조합 (m, σ) 하나가 arm 하나이고, arm들은 backbone으로 이어집니다. arm의 첫 tensor가 impurity이고(cluster 계산에서는 cluster site 2개를 함께 담습니다), 나머지 tensor가 그 (m, σ)의 bath site입니다.

DMFT iteration 한 번은 세 step으로 이루어집니다.

| step | 하는 일 | 방법 |
|---|---|---|
| step1 | impurity model의 ground state | single-site DMRG와 controlled bond expansion(CBE) |
| step2 | Green's function G^>(t), G^<(t) | complex-time contour(각 θ) 위의 TDVP |
| step3 | spectral function, self-energy, 다음 iteration의 bath | ESPRIT으로 G(t)를 지수 함수의 합으로 맞춘 뒤 self-consistency를 풀고 hybridization을 bath로 이산화 |

Single-site 계산은 scalar-valued ESPRIT을 쓰고, cluster 계산은 arm마다 2 × 2 행렬 G_ij(t)에 matrix-valued ESPRIT을 씁니다.

## 요구 사항과 설치

- Julia 1.12 (`Manifest.toml`은 Julia 1.12.6으로 만들었습니다).
- [fork-tensor-networks](https://github.com/hyunyonglee/fork-tensor-networks): FTN core와 impurity model. 아래 순서대로 따로 받습니다.
- 주요 패키지: ITensors, ITensorMPS, HDF5, QuadGK, Plots.

이 저장소를 받고, 그 안에 fork-tensor-networks를 받은 다음, 패키지를 설치합니다.

```sh
git clone https://github.com/rushest11-lang/ftn-cdmft.git
cd ftn-cdmft
git clone https://github.com/hyunyonglee/fork-tensor-networks
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

fork-tensor-networks는 이 저장소의 최상위 폴더에 `fork-tensor-networks/`라는 이름으로 있어야 합니다. 없으면 `using FTNCDMFT`가 이 절을 가리키는 오류와 함께 멈춥니다.

아래 명령은 모두 저장소 최상위 폴더에서 실행합니다.

MKL은 필수가 아닙니다. step1과 step2 스크립트는 MKL.jl을 불러올 수 있으면 MKL을 쓰고, 없으면 OpenBLAS로 실행합니다.

## 폴더 구성

```
configs/                  example config
scripts/dmft/             single-site DMFT 실행 스크립트
scripts/cdmft/            CDMFT 실행 스크립트
src/DMFT/                 bath 이산화, Green's function, ESPRIT, self-consistency
fork-tensor-networks/     따로 받는 저장소, 이 저장소에는 들어 있지 않음
    src/                  FTN state와 operator, DMRG, TDVP, CBE
    models/               impurity model의 Hamiltonian (single-site, cluster)
```

## 실행

### Single-site DMFT

```sh
julia --project=. scripts/dmft/DMFTLoop.jl configs/dmft_config_example.toml
```

loop 스크립트는 config를 `work_dir`에 복사하고, iteration마다 step1, step2, step3을 별도의 Julia process로 실행합니다. step을 따로 실행할 수도 있습니다.

```sh
julia --project=. scripts/dmft/step1_ground_state.jl    --config <config> --iteration 1
julia --project=. scripts/dmft/step2_greens_function.jl --config <config> --iteration 1 --site 1 --type greater
julia --project=. scripts/dmft/step3_spectral.jl        --config <config> --iteration 1
```

`--site`는 arm 번호(1부터 2·N_orb까지)이고 `--type`은 `greater` 또는 `lesser`입니다. `[solver]`의 `spin_symmetric`, `orbital_symmetric`, `ph_symmetric`을 켜면 그만큼 step2 실행 수가 줄어듭니다.

### CDMFT

```sh
julia --project=. scripts/cdmft/ClusterDMFTLoop.jl configs/cdmft_config_example.toml
```

step을 따로 실행할 때는 다음과 같습니다.

```sh
julia --project=. scripts/cdmft/cluster_step1_ground_state.jl    --config <config> --iteration 1
julia --project=. scripts/cdmft/cluster_step2_greens_function.jl --config <config> --iteration 1 --arm 1 --site_j 1 --type greater
julia --project=. scripts/cdmft/cluster_step2_greens_function.jl --config <config> --iteration 1 --all
julia --project=. scripts/cdmft/cluster_step3_spectral.jl        --config <config> --iteration 1
```

step2의 실행 하나는 arm 하나의 G_ij(t)에서 열 j 하나를 greater 또는 lesser에 대해 계산합니다. 대칭을 쓰지 않으면 iteration마다 arm 4개 × `site_j` 2개 × (greater, lesser) = 16개의 실행이 필요합니다. 이 실행들은 서로 독립이라 여러 노드에 나누어 돌릴 수 있습니다. `--all`은 한 process 안에서 전부를 차례로 계산합니다.

### 병렬 실행

`[parallel]` 구역으로 정합니다.

| 항목 | 뜻 |
|---|---|
| `max_concurrent` | 동시에 실행하는 step2 process 수 |
| `nodes` | 비어 있지 않으면 step2 process를 `ssh`로 이 노드들에 차례로 나누어 실행 |
| `[parallel.step1]`, `[parallel.step2]` | process 하나가 쓰는 `julia_threads`와 `blas_threads` |
| `threaded_blocksparse` | ITensors의 block-sparse threading 사용 여부 |

## 설정 파일

| 구역 | 주요 항목 |
|---|---|
| `[model]` | `U`, `J` (`U_prime`의 기본값은 U − 2J), `mu`, `half_bandwidth`(D), `N_orb`, `N_bath`((m, σ)마다의 bath site 수), `conserve_qns` |
| `[model]`, single-site만 | `geometry` (`"star"` 또는 `"double chain"`), `rho` |
| `[model]`, cluster만 | `t_cluster`, `N_bath_tot`, `Sz_bath_tot`, `imp_init`, `afm_h` |
| `[solver]` | `theta`(contour 각 θ), `ph_symmetric`, `spin_symmetric`, `orbital_symmetric` |
| `[dmrg]` | `chi_x`(backbone의 bond dimension), `chi_y`(arm의 bond dimension), `max_iter`, `convergence_tol`, `method`, `subspace_expansion` |
| `[tdvp]` | `chi_x`, `chi_y`, `dt`, `max_step`, `method`, `subspace_expansion` |
| `[esprit]` | `epsilon`. single-site는 `pole_filter_mode`, cluster는 `pole_window` |
| `[dmft]` | `max_iterations`, `mixing_gamma`, `convergence_tol`, `omega_grid_range`, `omega_grid_points`, `adaptive_discretization` |
| `[dmft]`, cluster만 | `afm`, `afm_h_iters`, `target_N`, `eta`, `alpha_mu`, `outer_tol`, `inner_tol` |
| `[plotting]` | `enabled` |
| `[paths]` | `work_dir` |

몇 가지 항목은 뜻을 따로 적어 둡니다.

### `mu`와 논문의 μ

config의 `mu`는 impurity level을 half filling 자리에서 옮기는 양입니다.

```
ε_d = ε_half + mu,     ε_half = −U/2 − (N_orb − 1)(2U′ − J)/2
```

`mu = 0`이면 half filling이고, `mu`가 양수이면 level이 올라가 전자 수가 줄어듭니다.

CDMFT의 outer loop가 맞추는 μ(`convergence.dat`에 기록됩니다)는 부호가 반대입니다. 시작값은 −`mu`이고, 다음 iteration의 impurity level은 `ε_half − μ`입니다. 논문의 μ와는 다음 관계에 있습니다.

```
μ(논문) = μ(convergence.dat) − ε_half
```

`configs/cdmft_config_example.toml`의 값에서는 ε_half = −5.0이므로, 예를 들어 `convergence.dat`의 μ = −2.61은 논문의 μ = 2.39에 해당합니다.

### `rho`와 입자수 섹터

- Single-site: 초기 상태에서 arm마다 round(`rho` × (N_bath + 1))개의 전자를 둡니다. `conserve_qns = true`이면 이 값이 계산의 입자수 섹터를 정합니다. 기본값은 0.5입니다.
- Cluster: config에 `rho`를 적지 않습니다. 섹터는 `N_bath_tot`와 `Sz_bath_tot`로 직접 정합니다 (아래 "CDMFT 사용 가이드").

### 시간과 진동수의 단위

- `dt`는 두 코드 모두 절대 시간입니다. D를 곱하지 않습니다. 전체 시간은 `dt × max_step`입니다.
- `omega_grid_range`는 single-site에서는 D 단위이고, cluster에서는 절대 에너지입니다. 수 하나를 주면 [−x, x], 수 두 개를 주면 [최솟값, 최댓값]입니다.
- cluster의 `pole_window`도 절대 에너지입니다.

### ESPRIT의 `epsilon`

- Single-site (scalar-valued ESPRIT): 절대 기준입니다. singular value σ_i < ε인 성분을 버립니다.
- Cluster (matrix-valued ESPRIT): 상대 기준입니다. σ_i/σ_max < ε인 성분을 버립니다. arm마다 하나씩 네 개(c↑, c↓, d↑, d↓ 순서)를 주거나 수 하나를 줍니다.

### Broadening η

- Single-site: η = 1e-10으로 코드에 정해져 있고 config 항목은 없습니다. ESPRIT으로 얻은 pole 표현에서 spectral function을 계산할 때 쓰입니다.
- Cluster: `[dmft]`의 `eta`로 정하고 기본값은 1e-2입니다. matrix-valued ESPRIT의 pole을 진동수 격자 위에서 계산할 때와 self-consistency(inner loop, outer loop, Weiss field)에서 쓰입니다.

### Bath 이산화

`adaptive_discretization = true`이면 hybridization의 weight가 같도록 구간을 나누고(equal weight), `false`이면 폭이 같도록 나눕니다(equal width).

### CDMFT의 self-consistency

- `eta`: 위 "Broadening η"를 보세요.
- `target_N`: target occupation입니다. `afm = true`에서는 dimer 전체(네 arm의 합)의 값이고, `afm = false`에서는 arm 하나의 값입니다.
- `alpha_mu`, `outer_tol`: μ를 맞추는 outer loop의 갱신 비율과 수렴 기준입니다. `inner_tol`은 그 안에서 lattice의 local Green's function을 구하는 inner loop의 수렴 기준입니다.

### Antiferromagnetic 계산

`afm = true`이면 다음과 같이 계산합니다.

- 모든 arm이 μ 하나를 함께 씁니다.
- hybridization에 반대 spin의 local Green's function을 씁니다 (spin swap).
- G_imp와 G_loc의 spectral function을 positive semidefinite 행렬로 projection합니다.
- 처음 `afm_h_iters`번의 iteration 동안 weak magnetic field를 겁니다. arm (c↑, c↓, d↑, d↓)의 level에 `afm_h × pattern`이 더해집니다.

pattern은 `imp_init`에서 정해집니다. `"MO"`이면 [−1, −1, −1, 0], `"DE"`이면 [−1, 1, −1, 1]입니다. `[model]`에 `afm_h_pattern`을 적으면 그 값을 씁니다. `imp_init`은 cluster의 초기 product state도 정합니다.

## CDMFT 사용 가이드

CDMFT 계산에서 직접 정해야 하는 것은 ground state의 양자수 섹터와 ESPRIT의 `epsilon`입니다. 계산은 다음 순서로 합니다.

1. 양자수 섹터를 config의 `N_bath_tot`와 `Sz_bath_tot`에 적고 `conserve_qns = true`로 실행합니다.
2. 섹터를 모르면 먼저 `conserve_qns = false`로 섹터를 찾고, 그 값을 적은 뒤 `conserve_qns = true`로 실행합니다.
3. step3에서는 arm별 `epsilon` 조합 가운데 positive semidefinite(PSD) 조건을 가장 잘 만족하고 물리적인 peak를 주는 조합을 찾아 config의 `[esprit]`에 적습니다.

### 양자수 섹터 정하기

`conserve_qns = true`인 계산은 초기 상태가 정한 전체 입자수와 S_z의 섹터 안에서만 이루어집니다. 섹터는 `N_bath_tot`(bath 전자 수의 합)과 `Sz_bath_tot`(bath의 S_z 합)으로 정합니다. 값을 모르면 다음 순서로 찾습니다.

1. `conserve_qns = false`와 작은 bond dimension(예: 60)으로 step1을 실행합니다.
2. `iter1/filling.dat`의 `sector_values` 줄에서 `N_tot`와 `Sz_tot`를 읽습니다.
3. `N_bath_tot = N_tot − 3`으로 둡니다. `Sz_bath_tot`는 MO에서 `Sz_tot − 1/2`, DE에서 `Sz_tot − 3/2`입니다. (example config의 filling에서 impurity의 초기 상태는 전자 3개를 가집니다.)
4. `conserve_qns = true`로 본 계산을 실행하고, 그 ground-state energy가 1의 값보다 높지 않은지 확인합니다. 높으면 섹터나 `imp_init`을 다시 봅니다.

### step3의 `epsilon` 고르기

`epsilon`은 matrix-valued ESPRIT이 버리는 성분의 기준이고, arm마다 하나씩(c↑, c↓, d↑, d↓ 순서) 줍니다. 값에 따라 pole의 수가 달라지고 spectral function의 모양도 달라지므로, 후보 조합을 비교해서 고릅니다. 논문에서는 arm마다 따로 골랐고 값은 1e-7에서 1e-2 사이입니다.

step3은 step1과 step2의 출력만 읽으므로, config의 `epsilon`을 바꾸어 step3만 다시 실행하면 됩니다. 다시 실행하면 그 iteration의 step3 출력(`bath_params.dat` 포함)이 새 값으로 바뀝니다.

```sh
julia --project=. scripts/cdmft/cluster_step3_spectral.jl --config <config> --iteration 1
```

후보는 두 가지로 비교합니다.

- **PSD 조건**: `afm = true`에서 step3은 impurity의 spectral function A(ω)를 PSD 행렬로 projection하고, arm마다 다음 줄을 출력합니다(loop로 실행하면 `iterN/step3.log`에 있습니다). `neg wt`는 projection이 없앤 음의 고윳값의 weight이고, `∫A11`과 `∫A22`는 projection 전과 후의 적분입니다. `neg wt`가 작고 projection 뒤의 적분이 1에 가까울수록 projection이 덜 필요했다는 뜻입니다.

  ```
  [arm 1 PSD] min λ = ..., neg wt = ..., ∫A11 ... -> ..., ∫A22 ... -> ...
  ```

- **물리적인 peak**: `spectral_orb*_*_A*.dat`(projection 전)과 `spectral_psd_orb*_*_A*.dat`(projection 후)의 A(ω)를 그려서, peak가 물리적으로 설명되는 자리에 있고 좁고 높은 인공적인 peak가 없는지 봅니다.

고른 조합을 config에 적습니다.

```toml
[esprit]
epsilon = [1e-2, 1e-2, 1e-3, 1e-3]
```

## 출력

출력은 모두 `work_dir` 아래에 쓰입니다. `work_dir`는 명령을 실행한 폴더를 기준으로 한 경로입니다.

```
work_dir/
  dmft_config.toml     실행에 쓴 config의 사본
  initial_bath.dat     iteration 1의 bath
  dmft_history.dat     iteration별 수렴 기록
  iterN/
    energy.dat, filling.dat, ground_state.h5    step1: 에너지, 점유, ground state
    G_greater_*.dat, G_lesser_*.dat             step2: G^>(t), G^<(t)
    (아래 표의 파일들)                          step3
    bath_params.dat                             다음 iteration의 bath
    convergence.dat, timing.dat, step*.log
```

step3이 쓰는 주요 파일은 다음과 같습니다.

| 계산 | 파일 | 내용 |
|---|---|---|
| single-site | `spectral_site*.dat` | spectral function A(ω) |
| single-site | `selfenergy_site*.dat` | self-energy Σ(ω) |
| single-site | `hybridization_site*.dat`, `hybridization_poles_site*.dat` | 새 hybridization |
| single-site | `esprit_site*.dat`, `esprit_filtered_site*.dat` | ESPRIT의 pole과 weight |
| cluster | `matrix_esprit_arm*_*.dat` | matrix-valued ESPRIT의 pole과 weight (filter 전과 후) |
| cluster | `GR_matrix_*.dat`, `GR_matrix_psd_*.dat` | impurity의 retarded Green's function (projection 전과 후) |
| cluster | `Sigma_matrix_arm*.dat` | self-energy |
| cluster | `G_loc_matrix_arm*.dat`, `G_loc_psd_matrix_arm*.dat` | lattice의 local Green's function |
| cluster | `Delta_*_matrix_arm*.dat` | hybridization |

## 인용

추가 예정입니다.

## License

이 패키지는 MIT License로 공개합니다. [`LICENSE`](LICENSE) 파일을 보세요. 이 License는 이 저장소에 있는 코드에만 적용됩니다. fork-tensor-networks는 별도의 저장소이며 이 License의 대상이 아닙니다.
