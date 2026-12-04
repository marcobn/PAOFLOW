# Spin–Orbit Basis Conventions (j→lm rotation and L·S)

This page explains a fix to two of PAOFLOW's spin–orbit routines:

- `j_to_lm_hamiltonian` (`hamiltonian/do_j_to_lm.py`);
- the L·S operator of `adhoc_spin_orbit` (`hamiltonian/do_spin_orbit.py`).

Both used conventions that disagree with the orbital basis PAOFLOW Hamiltonians are actually written in. It also states which results change.

## Summary

| | Old behaviour | Effect | Fixed by |
|---|---|---|---|
| `j_to_lm_hamiltonian` | Hand-written U_p, U_d mix the j = l−½ and j = l+½ states of equal m_j | Eigenvalues are correct, but spin and orbital character are scrambled within each shell. | U_l is generated from QE's own construction (l = 0–3). |
| L matrices (`_angular_momentum_matrices`, hardcoded `soc_<l>_<layout>` kernels) | L_x, L_y have the opposite sign to the basis | The added term is λ(−L_xS_x − L_yS_y + L_zS_z): true L·S with the spin frame rotated by π about z, i.e. M effectively rotated by π about z. Energies are unchanged for M ∥ z or in-plane; in-plane DMI and J_xz, J_yz have the wrong sign. | L is built in the QE real basis; every layout uses `build_generic_soc`. |
| Hardcoded d kernels of the `spd`, `sspd`, `ssppd` layouts | Missing Hermitian-conjugate entries | Non-Hermitian SOC term for θ ≠ 0 | Replaced by `build_generic_soc` (above). Upstream also rebuilt these kernels from the shell block (16 Nov 2026, `_placed_shell_block`, at φ + π). |
| Orbital angular momentum `Lj` of scalar and ad hoc SOC bases (`build_L_from_orb`) | Hand-written table with the same L_x, L_y sign as Bug 2; no f shells; no `orb_atom` entry for `spds` and generic layouts | In-plane components of every orbital observable have the wrong sign; f orbitals get L = 0; the labels of the atoms after an `spds`/generic atom are shifted | `Lj` is built per shell from `_angular_momentum_matrices` (Bug 3). |

## Root cause

Both bugs come from the same assumption: real harmonics **without** the Condon–Shortley sign. Let D_l = diag((−1)^m) on the real orbitals of a shell. Let P_l be −1 on the j = l−½ columns and +1 on the j = l+½ columns. Then, exactly:

- U_l^old = (D_l ⊗ 1_spin) C_l P_l, where C_l is the true QE basis. So the old matrices are also in the other common Clebsch–Gordan sign convention for j = l−½.
- L^old = D_l L D_l = (−L_x, −L_y, L_z).

The old code was internally consistent (old L·S is diagonal in the old J basis), which is why its tests passed. It is inconsistent with the basis `projwfc.x` and `calc_ylmg` actually produce.

A detailed write-up with the explicit matrices is in the PDF report `paoflow_soc_fix.pdf` (CrSBr project).

## The basis PAOFLOW works in

Both projection routes give Hamiltonians in the **QE real-harmonic basis**:

- `projwfc.x` (`read_atomic_proj_QE`);
- PAOFLOW's internal projections (`calc_ylmg`).

Within a shell the orbitals are ordered m = 0, then (cos, sin) pairs for |m| = 1…l:

- p: p_z, p_x, p_y;
- d: d_z², d_xz, d_yz, d_x²−y², d_xy.

These harmonics **carry the Condon–Shortley sign**:

- QE `upflib/ylmr2.f90` has P₁¹ = −sin θ;
- PAOFLOW `calc_ylmg` has `ylmg[:, 2] = -n1 * kGx`.

So the "p_x" orbital is ∝ −x, p_y ∝ −y, d_xz ∝ −xz, d_yz ∝ −yz (every orbital with odd |m|).

QE combines them into complex harmonics with `rot_ylm` (`upflib/init_us_1.f90`):

$$
Y_{l,+m} = \tfrac{1}{\sqrt2}\left(Y^{c}_{m} + i\,Y^{s}_{m}\right), \qquad
Y_{l,-m} = \tfrac{(-1)^m}{\sqrt2}\left(Y^{c}_{m} - i\,Y^{s}_{m}\right),
$$

Because of the sign in the real harmonics, these are the standard Condon–Shortley Y_lm.

### Fully relativistic atomic states

`projwfc.x` uses `atomic_wfc_so` (`Modules/atomic_wfc_mod.f90`). For each χ of the UPF file with quantum numbers (l, j), it builds

$$
|l\,j\,m_j\rangle \;=\; i^{\,l}\sum_{\sigma=\uparrow,\downarrow} c_\sigma(l,j,m_j)\; Y_{l,\,m_j-\sigma}\;\chi_\sigma ,
$$

- c_σ: Clebsch–Gordan coefficients from `upflib/spinor.f90`;
- m_l of each spin component: from `upflib/sph_ind.f90`.

Ordering:

- the j = l−½ block comes before the j = l+½ block, as UPF files list them;
- m_j is ascending inside each block.

The factor i^l is the same as in the collinear atomic wavefunctions, so it drops out of the comparison with collinear Hamiltonians.

**PAOFLOW's internal spinor harmonics (`calc_ylmg_so`) are the same states** (verified numerically to 10⁻¹⁵), so one transformation serves both projection routes.

## Bug 1: `j_to_lm_hamiltonian`

The rotation is H_lm = U H_J U†, with U block-diagonal per (n, l) shell. The old hand-written U_p and U_d were *not* the matrices of the states above. The table gives |C_l† U_l^old| between the true basis C_l and the old matrices, restricted to the (j = l−½, j = l+½) pairs of equal m_j:

| shell | overlaps |
|---|---|
| p | 1/3 and 0.943 (instead of 1 and 0) |
| d | 0.2 / 0.98 and 0.6 / 0.8 |

The old "lm" basis was therefore a unitary mixture of spin and orbital character inside each shell.

- **Eigenvalues are unchanged**: band structures, DOS and Fermi surfaces were correct.
- **Anything that reads the orbital or spin character was wrong**, for example:
  - orbital- and site-projected bands after `j_to_lm_hamiltonian`;
  - spin decompositions;
  - mirror-, orbital- and HOTI-indicator routines that call `j_to_lm_hamiltonian`;
  - Hamiltonians exported to codes such as TB2J.

How it showed up (monolayer CrSBr, ferromagnet with M ∥ z, Cr 3d shell of the R = 0 block):

| | Old U | Fixed U |
|---|---|---|
| ↑↑ and ↓↓ diagonals | Interleaved orbital by orbital (z², xz, yz "lower in ↓", x²−y², xy "lower in ↑") | Majority −1.3 to −1.8 eV, minority +0.4 to +1.3 eV |
| On-site spin-flip and imaginary terms | 0.5–0.8 eV, about 20× the Cr SOC scale | ≈ 15–30 meV, the λ L·S scale |

**Fix.** `U_l_QE(l)` now returns `qe_spinor_shell(l)`. That function is a direct transcription of `atomic_wfc_so`: `_qe_spinor_cg` = `spinor`, `_qe_sph_ind` = `sph_ind`, `qe_rot_ylm` = `rot_ylm`. It covers l = 0–3. `U_s_QE`, `U_p_QE`, `U_d_QE` and `build_U_spd` keep their signatures. f shells (l = 3) are now supported, with labels in `ORBITALS_QE`.

## Bug 2: sign of L_x, L_y in the SOC operator

`adhoc_spin_orbit` adds an on-site term (Abate–Asdente), with spin quantised along n̂(θ, φ):

$$
H_{\uparrow\uparrow} = \tfrac{\lambda}{2}\,\mathbf L\cdot\hat n, \qquad
H_{\downarrow\downarrow} = -\tfrac{\lambda}{2}\,\mathbf L\cdot\hat n, \qquad
H_{\uparrow\downarrow} = \tfrac{\lambda}{2}\left(\mathbf L\cdot\hat\theta - i\,\mathbf L\cdot\hat\phi\right).
$$

The old L matrices in `_angular_momentum_matrices` were correct for real harmonics **without** the Condon–Shortley sign. In the actual basis they are (−L_x, −L_y, L_z). This triple still satisfies the angular-momentum algebra, which is why the earlier parity and Hermiticity tests did not catch it. The hardcoded `soc_<l>_<layout>` kernels were derived with the same convention.

Consequences:

- The added operator is λ(−L_xS_x − L_yS_y + L_zS_z). This is true L·S with the spin frame rotated by π about z relative to the lattice.
- A calculation that asks for M along n̂ actually describes M along R_z(π) n̂.
- **Energies (bands, MAE) unchanged** for M ∥ z, for in-plane M (R_z(π) n̂ = −n̂, and time reversal applies), and for any direction if the crystal has C₂z or σ_h symmetry. For tilted directions in lower-symmetry crystals, the old energies belong to the rotated direction.
- **Wrong sign:** spin-frame quantities that are odd under a π rotation about z:
  - in-plane DMI components D_x, D_y;
  - off-diagonal exchange J_xz, J_yz;
  - x and y spin textures.

For the hardcoded kernels:

$$
\text{kernel}_\text{old}(\theta,\phi) \;=\; \text{kernel}_\text{true}(\theta,\phi+\pi).
$$

This holds exactly (the kernels that were non-Hermitian are now built this way by `_placed_shell_block`), and the parity tests check it.

How it showed up (CrSBr, fully relativistic H in the fixed basis): projecting the on-site block onto λ L·S gives:

| | Cr 3d (eV) | S 3p (eV) | Br 4p (eV) |
|---|---|---|---|
| spin-diagonal part | 0.029 | 0.042 | 0.310 |
| spin-flip part, fixed L | 0.030 | 0.044 | 0.307 |
| spin-flip part, old L | **negative** | **negative** | **negative** |

The fixed values are also close to free-atom values.

**Fix.**

- `_angular_momentum_matrices(l)` builds L from the standard complex-basis matrices and `rot_ylm`, for l = 0–3:

  $$
  L^{\text{real}} = R^{T} L^{\text{complex}} R^{*}, \qquad Y_m = \sum_n R_{mn} Y^{\text{real}}_n .
  $$

- `do_spin_orbit_H` builds **every** layout with `build_generic_soc`.
- For the legacy layout names, `_LEGACY_LAYOUTS` holds explicit shell masks that reproduce the shells the old kernels acted on. For `ssppd` that means SOC on the second (valence) p shell only.
- `do_spin_orbit_H` no longer calls the hardcoded kernels, which had non-Hermitian d blocks for `spd`, `sspd` and `ssppd`.
- f shells use upstream's `lambda_f` block (`HR_soc_f`). The l = 3 matrices added upstream (autoSOC, "SOC 4f")
  were taken from the real-harmonic table without Condon-Shortley signs. They equal the matrices above with the sign
  of every m ≠ 0 harmonic flipped, so Lx and Ly do not generate rotations of `calc_ylmg`. They are replaced by the
  `rot_ylm` construction like l = 1, 2 (merged onto develop-marcio 8fa1480e, 17 Nov 2026).
- The hardcoded kernels remain in the file for reference only.
- The `ssp` layout still gets no SOC on its p shell, as before. This is unchanged on purpose; flagged for review.

## Bug 3: sign of L_x, L_y in the orbital operator `Lj` (4 Dec 2026)

`orbital_operator` builds `Lj` in three ways:

- **Fully relativistic** (`dftSO` without `adhoc_SO`): L = J − S in the |j, m_j⟩ basis, from `j_matrix` and `clebsch_gordan`. For l = 0–3, J, S and J − S equal U_l† (·) U_l of the operators in the real-harmonic × spin basis, with the `U_l_QE` above. **Correct**; unchanged.
- **Scalar** (no SOC) and **ad hoc SOC** (including after `spinor_basis`): `build_L_from_orb` of the orbital labels `orb_atom`. This was a hand-written Cartesian table (L_k)_ij = −i ε_kij for p_x ∝ x, p_y ∝ y. In the Condon–Shortley basis (p_x ∝ −x, p_y ∝ −y, d_zx ∝ −zx, d_yz ∝ −yz) it gives −L_x, −L_y, +L_z: the same rotation by π about z as Bug 2. The algebra ([L_x, L_y] = iL_z, L²) is unchanged, so checks of the algebra alone do not catch it.

Consequences: every in-plane orbital quantity had the wrong sign. Within an ad hoc SOC run, `Lj` was also inconsistent with the SOC term once Bug 2 was fixed. For `magnetic_field`, the orbital Zeeman term of an in-plane field acted as if the field were rotated by π while the spin term did not.

Two related defects:

- f shells had no entries, so L = 0.
- `build_arrays_adhoc_soc` appended no `orb_atom` entry for the `spds` and generic layouts. The zip with `atoms` then shifted the labels of the later atoms. The scalar route caught the size mismatch. The ad hoc route silently filled only part of `Lj`.

**Fix.**

- `orbital_angular_momentum_matrices(atoms, shells)` (`topology/j_matrix.py`) places `_angular_momentum_matrices(l)` per shell. `build_L_from_orb` splits the labels into shells and calls it. f shells are included.
- `build_arrays_adhoc_soc` generates `orb_atom` from the shells (`orbital_labels`) for every layout. The labels of the hardcoded layouts are unchanged.
- The ad hoc route of `orbital_operator` raises if the labels do not cover the basis.
- **After `doubling_Hamiltonian` or `supercell_Hamiltonian`.** `adhoc_spin_orbit` and `spinor_basis` order the spinor orbitals of the cell as [up, down]. A later doubling or supercell repeats that whole block, so the basis is [up, down] per copy. `orbital_operator` and `spin_operator` called afterwards used to split the replicated cell as one [up, down] block, which put spin up and down on the wrong orbitals. The attribute `spinor_cell_copies` now counts the copies: it is set to 1 where the spinor basis is made and multiplied by every doubling and supercell. The operators are 𝟙_c ⊗ 𝟙₂ ⊗ L and 𝟙_c ⊗ σ/2 ⊗ 𝟙_n (`spinor_orbital_operator`, `spinor_spin_operator`), the same as building them first and doubling them with the Hamiltonian. Doubling now also repeats `orb_atom` and, for the fully relativistic `Sj`, `sh_l` and `sh_j`, as `supercell_Hamiltonian` already did. Before, a fully relativistic `spin_operator` after doubling stopped with "Wrong number of shells".

Tests: `tests/unit/topology/test_orbital_angular_momentum.py` and `tests/unit/hamiltonian/test_spinor_operators_after_doubling.py`. L generates rotations of the `calc_ylmg` harmonics (l = 1–3). Σ_a S_a L_a is the ad hoc SOC kernel `_shell_soc_block`. The spinor `Lj` reproduces `build_generic_soc` for an spdf atom. There is one `orb_atom` entry per atom for every layout.

## What changes for users

| Result | Changes? |
|---|---|
| Band energies, DOS, Fermi level (fully relativistic SOC) | No |
| Ad hoc SOC energies and MAE, M ∥ z or in-plane, or any direction with C₂z / σ_h | No |
| Ad hoc SOC energies, tilted M in low-symmetry crystals | **Yes**: the old ones belonged to R_z(π) n̂ |
| Orbital-, site- or spin-projected quantities after `j_to_lm_hamiltonian` | **Yes**, now correct |
| Topology routines that call `j_to_lm_hamiltonian` (mirror Chern, orbital Chern, HOTI indicators) | May change: re-run fully relativistic cases |
| Ad hoc SOC, M ∥ z: H itself | **Yes** (spin-flip sign); spectrum unchanged |
| Ad hoc SOC: in-plane DMI, J_xz, J_yz, x/y spin textures | **Yes**, sign now correct |
| Ad hoc SOC with layouts `spd`, `sspd`, `ssppd` at θ ≠ 0 | **Yes**: the operator is now Hermitian |
| `Lj` (scalar or ad hoc SOC basis): L_z results, e.g. orbital Hall with `spol` = z | No |
| `Lj` (scalar or ad hoc SOC basis): in-plane L (orbital Hall with `spol` = x, y, orbital texture, orbital Rashba–Edelstein, Kubo responses of `Lj`) | **Yes**, sign now correct |
| `magnetic_field` with an in-plane field (orbital Zeeman term) | **Yes**: the orbital term no longer sees the field rotated by π |
| Ad hoc SOC or `spinor_basis`: `Sj`, `Lj` computed after `doubling_Hamiltonian` / `supercell_Hamiltonian` (dense) | **Yes**, now in the basis order of the Hamiltonian |
| `Lj` of fully relativistic runs (L = J − S) | No: already correct |

**Hamiltonians saved with the old code** can be converted without rerunning PAOFLOW. Per (n, l) shell, apply

$$
H_\text{new} = W H_\text{old} W^\dagger, \qquad W = U_l^\text{new}\,(U_l^\text{old})^\dagger .
$$

For example, the old matrices can be taken from git history: `git show <old-rev>:src/PAOFLOW/hamiltonian/do_j_to_lm.py`.

## Tests

New, `tests/unit/hamiltonian/test_soc_conventions.py`. These tests tie the conventions to the basis functions themselves, not to earlier code:

- `test_L_generates_rotations_of_paoflow_harmonics`: rotated `calc_ylmg` harmonics satisfy Y_n(R⁻¹r) = Σ_m Y_m(r) [e^{−iα n̂·L}]_mn, for rotations about x, y, z and l = 1–3. This fixes the signs of L_x, L_y and L_z.
- `test_U_matches_paoflow_spinor_harmonics`: `U_l_QE(l)` equals the coefficients of `calc_ylmg_so` in the real-harmonic × spin basis, for l = 0–3.
- `test_LS_diagonal_in_J_basis`: U† (L·σ/2) U = diag(−(l+1)/2 for j = l−½, l/2 for j = l+½), and J_z is diagonal with m_j ascending.
- `test_L_algebra`, `test_LS_rotation_invariant`, `test_build_U_spd_global_spin_block`.

11 of these 22 tests fail on the old code.

Updated, `tests/unit/hamiltonian/test_soc_generic.py`: the parity tests compare old kernels at φ + π with the generic builder at φ.

Unit suite after the change: 954 passed. The 2 failures (`test_basis_gen_radial`) are unrelated and also fail before the change.

Checks on real data (monolayer CrSBr, QE 7.5, PSlibrary PAW, `projwfc.x` projections):

- Fixed `j_to_lm_hamiltonian` vs an independent re-rotation of the old output: max |ΔH| = 4 × 10⁻¹⁵ eV.
- Fixed `adhoc_spin_orbit` (M ∥ z) vs an independent implementation of collinear H + λ L·σ/2: max |ΔH| = 2 × 10⁻¹⁵ eV.

## References (QE 7.6 source)

- `Modules/atomic_wfc_mod.f90`: `atomic_wfc_so`, `atomic_wfc_so2`.
- `upflib/spinor.f90`, `upflib/sph_ind.f90`: Clebsch–Gordan coefficients, m_l of the spinor components.
- `upflib/init_us_1.f90`: `rot_ylm`.
- `upflib/ylmr2.f90`: real spherical harmonics (Condon–Shortley sign).
- `PP/src/projwfc.f90`: uses `atomic_wfc_nc_proj` → `atomic_wfc_so` for fully relativistic pseudopotentials.
