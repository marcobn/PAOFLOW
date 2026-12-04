# PAW spin–orbit operator in the PAO basis — implementation plan

Status: plan of 4 Dec 2026, branch `paw-soc` (from `develop-marcio` c1f4c4f4). Tests run in
a validation directory outside the repository. **Implemented the same day, stages 1-6 (VASP);
results in [paw-soc](paw-soc.md). Open: the QE port (UPF adapter, Q1-Q5).**

## Goal

Add to PAOFLOW the spin–orbit operator that VASP applies inside the PAW spheres, projected on the PAO
basis of a **collinear (or non-magnetic) scalar-relativistic run**, so that `H_col + A` is a spinor
Hamiltonian with first-principles SOC without a non-collinear SOC calculation.

Two forms:

- **Bloch (k-dependent)**: the PAW operator projected through the Bloch states of every k point,
  `A(k)` then `A(R)` by FFT, in three representations (`raw`, `band`, `pert`).
- **On-site (k-independent)**: `xi L.S` on the atom's own PAO shells, R = 0 only, no wavefunctions.

The same code must serve QE (UPF PAW datasets): only one radial adapter depends on the DFT code.

## Theory (summary)

One-centre PAW SOC (second variation on scalar-relativistic partial waves):

    V_SO = sum_a sum_ij |p_i^a> xi_ij^a (L.sigma/2) <p_j^a|
    xi_ij = int u_i^AE(r) xi(r) u_j^AE(r) dr   (same l, l > 0, inside the PAW sphere)
    xi(r) = K(r)/(2c^2) (1/r) dV_AE/dr,   K(r) = (1 - V_AE/(2c^2))^-2   (Hartree a.u.)

with the AE partial waves `u = r phi` and the spherical AE potential of the dataset (nucleus included).
In the PAO basis (orbitals Löwdin-orthonormalised in the augmented metric, as `augmented_proj_k`):

- `A_raw(k) = B^+ Xi B`, `B = <beta|phi~>` (the operator on the PAO subspace, no bands);
- `A_band(k) = a V a^+` (the operator between the bands PAOFLOW keeps, mapped by the projections `a`);
- `A_pert(k) = A_band + T + T^+`, `T` = first-order rotation of the kept subspace by V
  (weight `(E_n - eta)/(E_n - E_m)`, n kept, m excluded); `delta H` of PAOFLOW's
  `a E a^+ + eta (1 - a a^+)` (shift_type 1) to first order in V. Fixes carried over: the weight
  takes E_n of spin s2 (27 Nov), pairs with `E_n = E_m = eta` have weight 0 (30 Nov).

Production (CrSBr) uses `A_pert` and keeps only the SOC-like class `i Im(A_x, A_y, A_z)` of the spin
components (`soc_like_only=True`).

Derivation and tests: report `report/pawsoc_paoflow` (CrSBr project).

## Design

Everything k-dependent is already DFT-code agnostic in PAOFLOW: `beta(k+G)` and `<beta|.>`
(`AugmentedOverlap` / `KleinmanBylanderProjectors`, POTCAR and UPF), the wavefunctions
(`read_dft_wfc`), the PAO orbitals and their augmented Löwdin factor. The only code-specific input is
the radial data for `xi_ij`.

New module `hamiltonian/paw_spin_orbit.py`:

1. `ae_soc_radial(dataset)` -> `r` (bohr), `V_AE` (Ha, nucleus included), AE partial waves, `l` of
   each projector, bound partial waves `(label, projector)`.
   - POTCAR: stored grid (ends at the PAW radius), `aepotential - Z/r` (the POTCAR AE potential has
     no nuclear term; checked 22 Nov on Cr_pv/S/Br).
   - UPF: **stub** (`NotImplementedError`) for the QE port (below).
2. `xi_matrix(radial)` -> `xi_ij` (eV).
3. `projector_soc_matrix(kb, xi)` -> `Xi` (2P x 2P, spin-block order), L.S from
   `do_spin_orbit._shell_soc_block(0, 0, l)` (QE real harmonics, Condon–Shortley).
4. Bloch kernel at one k (both spins): `A_raw`, `A_band`, `A_pert`.
5. `select_bands(...)`: the band selection of `build_Hks` factored out and shared, so `H` and `A`
   always use the same bands.
6. On-site operator: `partial_wave` (xi_ii of the bound partial wave on the PAO shell with the same
   label; unbound shells none) and `projected` (one-centre limit
   `sum_ij <phi_mu|p_i> xi_ij <p_j|phi_nu>` with radial overlaps; every shell, shell-shell couplings).

API, `PAOFLOW.paw_spin_orbit(mode='bloch'|'onsite', operator='pert'|'band'|'raw',
soc_like_only=True, onsite='partial_wave'|'projected', add=True, fname=None)`:

- after `pao_hamiltonian`, before doubling / supercells / interpolation;
- stores `arry['paw_soc_R']` (2N, 2N, nk1, nk2, nk3), block order [all up][all down], the R index of
  `HRs`; `add=True` calls `spinor_basis()` (collinear `diag(H_up, H_dn)`) and adds it to `HRs`;
- `fname`: npz with the keys of the CrSBr pipeline `PAWSOC_R.npz` (`A_raw`, `A_band`, `A_pert`,
  `grid`, `xi`, `labels`);
- refuses: `adhoc_SO` already applied, dftSO runs (LSORBIT / FR QE), shift_type != 1 (Bloch `band`
  and `pert`), sparse mode.
- MPI: k points with `scatter_full` (the partition of `projections` / `build_Hks`), gathered on rank 0.

## Symmetry-reduced k grids (phase 2)

The full grid is a limitation of the first implementation, not of the method:

- spatial operations of a collinear run keep each spin channel, and `Xi` is invariant under a joint
  rotation of orbitals and spin, so for all three representations
  `A(Sk) = (D_spin(S) x U_orb(S,k)) A(k) (...)^+` (`U_orb` as for `H` in `pao_sym`, `D_spin` the SU(2)
  matrix of the proper part);
- time reversal of a collinear run is complex conjugation within each spin channel (no spin flip): the
  spinor rule `A(-k) = s_y A(k)* s_y` holds for `A_raw` only. `A(-k)` is therefore computed directly from
  `psi_s(-k) = psi_s(k)*` (`G -> -G`).
- as implemented: the stored wavefunctions are transformed (rotation and translation phase, or conjugation)
  and the same kernel is evaluated at every grid point, so no orbital or spin rotation matrices are needed.

Validation: ref_0 NSCF from the production CHGCAR with ISYM -1 / 0 / 2; the unfolded `A` vs the direct
full-grid `A`.

## Validation

Unit tests (shipped, no POTCAR, licence): hydrogenic `xi` (Coulomb, analytic), L.S blocks, Hermiticity,
the selection helper.

Integration (CrSBr data, read-only, skipped when absent), in the validation directory (outside the repository):

| | test | target |
|---|---|---|
| V1 | xi tables | Cr 3p 0.7174, Cr 3d 0.0502, S 3p 0.061, Br 4p 0.337 eV |
| V2 | ref_0 Bloch | `A_raw`, `A_band`, `A_pert` = DATA `PAWSOC_R.npz` (1e-10); LKAG J/D = DATA |
| V3 | ripple_y7_A1.50, one set2 supercell | 0/0 path; larger cell |
| V4 | MPI | 1 vs 4 ranks identical |
| V5 | on-site `partial_wave` | = `lkag_onsite.py potcar` |
| V6 | IBZ (phase 2) | ISYM 0 / 2 unfolded = ISYM -1 |
| V7 | `select_bands` refactor | H_col bit-identical |

## QE port (same code path)

- Q1: UPF adapter — `PP_PAW/PP_AE_VLOC` (Ry; check `r V -> -2Z` at r -> 0, i.e. nucleus included,
  unlike POTCAR), PAW radius (`PP_AUGMENTATION` `cutoff_r_index`), `PP_AEWFC` (read already),
  bound states from `PP_CHI` (label, occupation) matched to projectors by `l` and energy.
- Q2: `read_QE_wfc` maps ispin 0 to `wfcdw` (`do_atwfc_proj.py`): fix before using spin-polarised QE runs
  (the spin-flip blocks of A pair the spins explicitly).
- Q3: scalar-relativistic datasets only; refuse `has_spinorbit` UPFs and `lspinorb` runs.
- Q4: reference = QE FR PAW; expect a small systematic difference (QE FR PAW uses j-dependent partial
  waves, this operator is second variation on SR partial waves).
- Q5: pslibrary PAW UPFs can be shipped: an end-to-end unit test is possible for QE.

## Stages

1. Radial `xi`, `Xi`, unit tests.
2. `select_bands` (bit-identical).
3. Bloch kernel, API, MPI; V1-V4.
4. On-site variants; V5.
5. IBZ unfolding; V6.
6. Docs (`docs/internals/paw-soc.md`).
