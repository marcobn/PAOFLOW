# PAW spin–orbit operator in the PAO basis

`PAOFLOW.paw_spin_orbit()` adds to the PAO Hamiltonian of a **collinear (or non-magnetic),
scalar-relativistic** run the spin–orbit term that VASP applies inside the PAW spheres. The
result is a spinor Hamiltonian with first-principles SOC, without a non-collinear SOC calculation:

    H = diag(H_up, H_dn) + A

Code: `hamiltonian/paw_spin_orbit.py`.
Plan and design: [paw-soc-plan](paw-soc-plan.md).
Derivation and physics tests: CrSBr report `report/pawsoc_paoflow`.

## Usage

```python
pf = PAOFLOW.PAOFLOW(savedir='run', outputdir='out', dft='VASP')   # ISPIN 2, LREAL .FALSE.
pf.projections(basispath='run/BASIS', configuration=conf)          # augmented (PAW) projections
pf.projectability(pthr=0.95)
pf.pao_hamiltonian(shift_type=1, expand_wedge=True)
pf.paw_spin_orbit()        # mode='bloch', operator='pert', soc_like_only=True
```

| argument | values | meaning |
|---|---|---|
| `mode` | `'bloch'` (default) | k-dependent: the operator projected through the Bloch states of every grid point; the wavefunctions are read again |
| | `'onsite'` | k-independent: ξ **L·S** on each atom's own PAO shells, R = 0 only, no wavefunctions |
| `operator` | `'pert'` (default), `'band'`, `'raw'` | Bloch representation (below) |
| `soc_like_only` | `True` (default) | keep only i Im(A_x, A_y, A_z), the SOC-like class (CrSBr production); `False` adds the full A |
| `onsite` | `'partial_wave'` (default), `'projected'` | on-site strengths (below) |
| `add` | `True` (default) | `spinor_basis()`, then `HRs += A`; `False` only stores `arry['paw_soc_R']` |
| `fname` | `None` or a file name | npz in the output directory. Bloch: `A_raw`, `A_band`, `A_pert`; on-site: `A_onsite`. Both also store `grid`, `xi`, `labels` (the keys of the CrSBr pipeline `PAWSOC_R.npz`) |

Call order: after `pao_hamiltonian`, before doubling, supercells or `interpolated_hamiltonian`.

The call refuses (`ValueError`) when:
- the run already has SOC (`dftSO`);
- `adhoc_spin_orbit` was applied;
- the operator was already added;
- the augmented projections are missing;
- `operator` is `'band'` or `'pert'` and `shift_type != 1`;
- the run is sparse (dense-only, with a reason in `DENSE_ONLY_REASONS`).

## Operator

    V_SO = Σ_a Σ_ij |p̃_i^a⟩ ξ_ij^a (L·σ/2) ⟨p̃_j^a|
    ξ_ij = ∫ u_i^AE ξ(r) u_j^AE dr        (same l > 0, inside the PAW sphere)
    ξ(r) = K(r)/(2c²) (1/r) dV_AE/dr       K = (1 − V_AE/2c²)⁻²   (Hartree a.u.)

**Bloch representations** at each k. Here B = ⟨β|φ̃⟩ are the projections on the PAO orbitals, Löwdin-orthonormalised in the augmented metric, and a are the normalised projections of the bands that build H (`select_bands`, shared with `build_Hks`):

| operator | definition |
|---|---|
| `raw` | B† Ξ B: the operator on the PAO subspace |
| `band` | a V a†: the operator between the kept bands |
| `pert` | `band` + T + T†. T is the first-order rotation of the kept subspace by V (kept band n, excluded band m, weight (E_n − η)/(E_n − E_m)), i.e. the first-order change of a E a† + η(1 − a a†) (`shift_type=1`) |

The A_pert weight carries two rules:
- E_n is taken from the spin of the kept band.
- Pairs with E_n = E_m = η get weight 0. A degeneracy away from η raises an error.

**On-site strengths:**

| variant | definition |
|---|---|
| `partial_wave` | ξ_ii of each bound partial wave on the PAO shell with the same label (POTCAR: the `pswfc` of the dataset). Unbound shells get none |
| `projected` | Σ_ij ⟨φ_μ\|p̃_i⟩ ξ_ij ⟨p̃_j\|φ_ν⟩ from the reciprocal-space tables up to the wavefunction cutoff, Löwdin-normalised per (atom, l) with the one-centre augmented overlap. Covers every shell, including shell–shell terms such as Cr 3P–4P |

**Conventions:**
- Block order is [all up][all down].
- L·S is in the QE real-harmonic basis with Condon–Shortley signs (`do_spin_orbit._shell_soc_block`).
- A(R) has the R index of `HRs`.

## Code dependence

Only `ae_soc_radial(dataset)` depends on the DFT code.

**POTCAR.** It uses the stored grid, which ends at the PAW sphere. The potential is `aepotential − Z/r`: the POTCAR AE potential has no nuclear term.

**UPF.** The UPF case raises `NotImplementedError`. The QE port needs:
- `PP_PAW/PP_AE_VLOC` (Ry; the nuclear term is presumably included, check r·V → −2Z);
- the PAW radius;
- the bound states (`PP_CHI` labels and occupations, matched to projectors).

The rest is shared:
- β(k+G) and ⟨β|·⟩ from `AugmentedOverlap`;
- the wavefunctions from `read_dft_wfc`;
- the Löwdin factor.

QE prerequisite: the `read_QE_wfc` spin mapping of `nspin = 2` runs (ispin 0 → `wfcdw`) must be fixed first. The spin-flip blocks of A pair the two spin channels explicitly.

## k grids

`pao_hamiltonian(expand_wedge=True)` replaces `kpnts` and `nkpnts` with the full grid (on rank 0). `projections()` therefore keeps the DFT list in `kpnts_dft` and `nkpnts_dft`, and the operator reads the wavefunctions with it.

A **symmetry-reduced** grid (VASP ISYM 0 / 2, QE with symmetry) is unfolded in `k_images` and `image_wfc` by **transforming the stored wavefunctions**, then evaluating the same kernel at every grid point:

- **Space-group operation {S|t}.** ψ_Sk(r) = ψ_k(S⁻¹(r − t)): the plane wave k + G goes to S(k + G), and its coefficient is multiplied by e^{−iS(k+G)·t}.
  - Operations that map spin up onto spin down are skipped (`sym_TR`).
  - Collinear spin is left untouched.
- **Time reversal of a collinear run.** k + G goes to −(k + G) with the coefficients conjugated, within each spin channel and without a spin flip.
  - This is why the spinor relation A(−k) = σ_y A(k)* σ_y cannot be used for `band` and `pert`: it would pair the up bands with the down bands.

Every quantity of the operator depends only on the total wavevector k + G. The image therefore does not need to be reduced to the grid representative, and no orbital or spin rotation matrices are involved.

## Validation (4 Dec 2026)

The runs, scripts and results are in a validation directory outside the repository. The reference is the CrSBr production data (read-only): `DATA/structures/*/hamiltonians` and the pipeline `lkag.py`.

| | test | result |
|---|---|---|
| unit | `tests/unit/hamiltonian/test_paw_spin_orbit.py` | 14 passed: hydrogenic ξ_2p = Z⁴/48c², L·S spectrum, Ξ assembly, SOC-like class, first-order weights, `select_bands`, on-site assignment, `image_wfc` |
| V1 | ξ tables vs the pipeline | identical (Cr 3p 0.7174, 3d 0.0502; S 3p 0.0610; Br 4p 0.3370 eV) |
| V2 | ref_0: A_raw, A_band, A_pert vs DATA `PAWSOC_R.npz` | ≤ 1.3e-13 eV (max \|A\| 0.36 eV) |
| V2 | ref_0: LKAG J, D of `H_model` vs DATA `lkag_model_nofield` | 32 bonds, \|dJ\| 2e-14, \|dD\| 8e-14 meV |
| V3 | ripple_y7_A1.50 (one 0/0 pair at the shift), set2 egg_2x3_A0.20 | A ≤ 8e-14 eV, H_model = production model ≤ 2.3e-12 eV |
| V4 | 1 vs 4 MPI ranks | ≤ 7e-14 eV |
| V5 | on-site `partial_wave` vs `lkag_onsite.py potcar` | identical |
| V6 | ref_0 NSCF ISYM 0 (151 k) / 2 (88 k) unfolded vs ISYM −1 (300 k), the same CHGCAR | A_raw ≤ 1.7e-14 eV at the 149 / 212 unfolded points; LKAG \|dJ\| ≤ 3e-4, \|dD\| ≤ 4e-5 meV (see below) |
| V7 | H_col after the `select_bands` refactor vs DATA | identical on ref_0 (serial, 0.0); ≤ 2.3e-12 eV on the supercells (4 ranks × 12 threads vs serial production: summation order) |

**V6 in detail.**

Two PAOFLOW conventions make separate NSCF runs differ even without symmetry:
- **E_F reference.** PAOFLOW references the eigenvalues to E_F, and for this insulator VASP places E_F differently in the gap from run to run (by 5–12 meV). H_col then differs by ΔE_F·1.
- **Automatic shift.** The shift η follows band bnd + 1.

V6 therefore fixes η in absolute energy and compares H with E_F aligned. On that basis:
- H_col agrees to 1.5e-5 eV (ISYM 0) and 1.1e-4 eV (ISYM 2). This is PAOFLOW's existing `pao_sym` expansion.
- A_raw has no bands in it and agrees to 1.7e-14 eV, so the rotation and time-reversal images are exact.
- A_band agrees to 4e-6 eV.
- A_pert differs by up to 7–9e-3 eV in k space. The difference is the same at the irreducible points, where no symmetry is involved, so it comes from how the separate NSCF runs converge the excluded bands, which T sums over.
- In LKAG J and D this is negligible. Each run against production:

| run | \|dJ\| (meV) | \|dD\| (meV) |
|---|---|---|
| ISYM −1 | 6.2e-4 | 3.8e-5 |
| ISYM 0 | 4.9e-4 | 4.6e-5 |
| ISYM 2 | 6.0e-4 | 2.4e-5 |

  Between the runs: ISYM 0 vs −1 differ by 3.2e-4 / 3.3e-5 meV, and ISYM 2 vs −1 by 3.0e-4 / 3.6e-5 meV.

So the symmetry-reduced runs reproduce the full-grid J and D to the run-to-run precision of the DFT input.

On-site strengths on ref_0 (eV), compared with the on-site L·S part of A_pert:

| shell | `partial_wave` | `projected` | A_pert R = 0 |
|---|---|---|---|
| Cr 3P | 0.7174 | 0.7186 | 0.7281 |
| Cr 3D | 0.0502 | 0.0538 | 0.0559 |
| Cr 4P | – | 0.0216 | 0.0206 |
| S 3P | 0.0610 | 0.0607 | 0.0588 |
| Br 4P | 0.3370 | 0.3366 | 0.3460 |

`projected` also gives Cr 3P–4P 0.1235 and Br 4D 0.0029 eV.

Cost on ref_0 (serial, 300 k): H_col 49 s, Bloch operator 37 s, on-site < 1 s.
