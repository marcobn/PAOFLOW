# Response engine: one band-matrix provider behind the physics-named methods

PAOFLOW computes its linear responses along two families of routes.
- The older routes, one per property: `anomalous_Hall`, `spin_Hall` and `orbital_Hall` (`do_Hall.py`),
  `linear_response` (`linear_response_eqn1.py`, `_eqn3.py`, `_eqn245.py`), `conductivity`
  (`do_conductivity.py`), `rashba_edelstein` (`do_rashba_edelstein.py`) and `dielectric_tensor`
  (`do_epsilon.py`).
- The Kubo–Bastin engines, `kubo_response` and `kubo_optical_response` (`kubo_bastin.py`,
  `kubo_optical.py`, `kubo_kernels.py`, `kubo_operators.py`; see [Kubo–Bastin](kubo-bastin.md)), of which
  every older route is a limit.

Each family, and the sparse mirror of each route (`sparse/properties/`), built its own band matrices.
A change of the states that enter the band sums, such as the restriction to the eigenstates below
$W = \kappa - 0.3$ eV (`validation/projection_window_2026-12-15/REPORT.md`), would have had to go into six
dense modules and five sparse ones. This page records the plan that removes the redundancy, in three
steps, and what each step changed.

- **Step 1**, refactor with outputs unchanged: done (15 Dec 2026).
- **Step 2**, physics changes: planned; each item waits for a decision listed below.
- **Step 3**, deprecations: planned.

## Decisions

- **The physics-named methods stay the interface** (15 Dec 2026). `spin_Hall`, `orbital_Hall`,
  `anomalous_Hall`, `rashba_edelstein`, `conductivity`, `dielectric_tensor` and `linear_response` keep their
  names, arguments, output files and conventions; the integration tests, examples, generators and docs call
  them. `kubo_response` and `kubo_optical_response` stay the general methods (any operator, any term).
- **One engine behind them.** The band matrices of every route come from one provider in
  `kubo_operators.py`; the kernels are those of `kubo_kernels.py` where the route has the same physics.
  Each route keeps its own settings, occupations, sign and writer.
- **Physics changes come after the refactor**, one at a time, each with its validation (step 2).

## The two families

| Physics | Older route (dense; sparse mirror) | Kubo route | Relation |
|---|---|---|---|
| Static AHC, SHC, OHC | `anomalous_Hall`, `spin_Hall`, `orbital_Hall` (`do_Hall`; `sparse/properties/hall.py`); `linear_response` Eq. 3 | `kubo_response`, `intrinsic` | Same Berry sum and kernel (`kubo_kernels.berry_curvature`). Differences: band range (all `nawf` vs `bnd`); `anomalous_Hall` has the opposite sign; only the older routes write the `.bxsf` |
| Fermi-surface and Fermi-sea terms | `linear_response` Eqs. 1, 2, 4, 5 (`sparse/properties/linear_response.py`) | `surface`, `sea`, `surface_intraband` | Limits of the Kubo–Bastin formula; Eq. 1 is `surface_kernel` itself |
| Intraband conductivity | `conductivity` (`sparse/properties/band_diagonal.py`) | `surface_intraband` as η → 0 | Limit, with the adaptive Gaussian instead of a Lorentzian |
| Rashba–Edelstein | `rashba_edelstein` (texture route, or `intra_band=True`; `sparse/properties/rashba_edelstein.py`); `linear_response('ree')` | `spin_density`, `orbital_density` | Limit; `linear_response('ree')` has the opposite sign |
| AC Hall (MCD, SCD, OCD) | `do_ac=True` of the Hall methods | `kubo_optical_response` | Different lineshape: $1/(\varepsilon_{nm}^2-(\omega+i\eta)^2)$ in the older route, the damped oscillator in `kubo_optical` (Nov 15 2026). Fe MCD: correlation −0.968 |
| ε(ω) | `dielectric_tensor` (`do_epsilon`; `sparse/properties/dielectric.py`) | `kubo_optical_response('charge_current')` | Interband parts identical to the printed digits; differences in the intraband window, the widths and the antisymmetric part |

## The engine after step 1

| Layer | Where | What |
|---|---|---|
| Operators | `kubo_operators.response_operator`, `current_operator`, `project_operator` | The response operator of an observable in the PAO basis, in the `dHksp` convention: $\partial_aH$, $\tfrac12\{O,\partial_aH\}$, $O$ or a user matrix, with the orbital projection $\tfrac12(PO+OP)$ |
| Band matrices | `kubo_operators.band_pair_k` (one k-point, the data given: dense or sparse), `band_pair` (from the DataController), `band_pair_arrays` (stacked over the local k-points) | The response and field operators in the band basis, degenerate groups rotated by `perturb_split`, no sign applied. **The one place where band matrices are formed** |
| Signed band matrices | `kubo_operators.band_matrices_k`, `band_matrices` | `band_pair_k` with the signs of `OBSERVABLES`, for the Kubo engines |
| Kernels | `kubo_kernels` (`berry_curvature`, `surface_kernel`, `sea_kernel`, `optical_kernel`, occupations) | Shared where the physics is the same; the route-specific ones stay in their modules (`chi2_k`, `surf_k`, `sea_k` of Eqs. 2, 4, 5; `smear_sigma_block` of the AC Hall; `ree_tensor`) |
| Sums, reductions, writers | per route | Unchanged: file names, units, signs, MPI reductions |

Route map:

| Method | Observable and indices | Provider call | Kernel, files |
|---|---|---|---|
| `anomalous_Hall` | `charge_current` `(i, j)` | `do_Hall.berry_curvature_component` → `band_pair` (spin 0); AC: `band_pair_arrays(spins=[0])` | `berry_curvature` → `berry_integral` → `ahcEf_ij.dat`, `Berry_ij.bxsf`; `smear_sigma_block` → `MCD*` |
| `spin_Hall` | `spin_current` `(s, i, j)`, projector `shc_proj` | as above, `legacy_matmul=True` | `shcEf_s_ij.dat`, `Spin_Berry_*.bxsf`, `SCD*` |
| `orbital_Hall` | `orbital_current` `(l, i, j)`, projector `ohc_proj` | as above | `ohcEf_l_ij.dat`, `Orbital_Berry_*.bxsf`, `OCD*` |
| `linear_response` | `RESPONSE_OBSERVABLES` (`linear_response_eqn1.py`): `shc` → `spin_current` (spin, current, field), `ree` → `spin_density` (spin, field), `cond`, `ahc` → `charge_current` (current, field) | `linear_response_pairs` → `band_pair_arrays` | `surface_kernel` (Eq. 1), `berry_curvature` (Eq. 3), `chi2_k`/`surf_k`/`sea_k` (Eqs. 2, 4, 5) → `SHC_*`, `REE_*`, `Cond_*`, `AHC_*` |
| `conductivity` | `charge_current` `(i, j)`, diagonal | `velocity_products_k` → `band_pair_k` | `conductivity_from_products` → `cond_ij_s.dat` |
| `rashba_edelstein(intra_band=True)` | `spin_density` or `orbital_density` `(s, i)`, projector `ree_proj` | `band_pair` → `ree_intra_diagonals` | `ree_intra_from_products` → `*reeEf_*.dat` |
| `rashba_edelstein` (texture route) | band-diagonal texture of `spin_texture` | none (not a band pair) | `ree_tensor`, unchanged |
| `kubo_response`, `kubo_optical_response` | any | `band_matrices` → `band_pair_k` (`legacy_matmul=True`) | `kubo_*.dat` |
| `dielectric_tensor` | — | its own (`pksp`, `eps_loop`) | unchanged; step 2 |

The sparse properties call `band_pair_k` on the live `KPoint` (`kp.dhk`, `kp.V`, `kp.degen`, the CSR
`Sj`/`Lj` and projector): `hall.py`, `linear_response.py`, `rashba_edelstein.py`, `band_diagonal.py`
(through `velocity_products_k`) and `kubo.py` (through `band_matrices_k`).

## Step 1: refactor with outputs unchanged (done, 15 Dec 2026)

What changed:
- `kubo_operators.py`: `response_operator`, `current_operator`, `project_operator`, `band_pair_k`,
  `band_pair`, `band_pair_arrays`; `band_matrices_k` is now `band_pair_k` plus the signs. A `custom`
  operator may be a scipy sparse matrix.
- `do_Hall.py`:
  - the static Hall sums form the band pair one k-point at a time (`berry_curvature_component`,
    `berry_integral`). Until now the routes stored two `(nk, nawf, nawf, nspin)` arrays and read spin 0
    only; the AC route now stores spin 0 only;
  - `current_operator` and `project_current` remain under their names, as aliases of the provider;
    `do_spin_current`, `do_orbital_current` and `do_Berry_curvature` (array input) remain.
- `linear_response_eqn1.py`, `_eqn3.py`, `_eqn245.py`: one `linear_response_pairs` replaces the twelve copies
  of the operator loops; the private `spin_current` wrappers are gone.
- `do_conductivity.velocity_products_k` and `do_rashba_edelstein` (`ree_intra_diagonals`; the intraband route
  passes its projector to the provider; `ree_intra_products_k` remains).
- `sparse/properties/hall.py`, `linear_response.py`, `rashba_edelstein.py`.
- Test: `tests/unit/response/test_band_pair_provider.py` (the provider's contract).

Not in step 1, on purpose:
- **AC Hall and `dielectric_tensor`.** Their lineshape, windows and widths differ from `kubo_optical`;
  merging them changes outputs (step 2). Their band matrices already come from the provider (AC Hall) or
  stay with `do_epsilon`.
- **The occupation sums.** `do_Hall.berry_occupation_sum`, `linear_response_eqn3.eqn3_occupied_sum`,
  `linear_response_eqn245.occupied_sum`/`surface_sum` and `kubo_bastin.occupation_sum` compute the same
  occupation-weighted sums, but they add the terms in different orders (per k-point and then over k, or over
  the flattened `(k, n)` array). Merging them moves the last bits of the outputs; it goes with step 2, where
  the outputs change anyway.

**The products of the currents (`legacy_matmul`).** On a DFT run `dHksp` is stored with the k index
fastest, so each slice `dHksp[ik, a, :, :, ispin]` is strided. `np.dot` copies such a slice before the
BLAS call, `@` multiplies it outside BLAS, and the two round differently (1e-15 relative per element).
Before step 1, `orbital_Hall` and `linear_response('shc')` formed their currents with `np.dot`, while
`spin_Hall` and the Kubo engines used `@`. One product for all would have moved one family at round-off
(Fe: `shcEf` by 1.6e-14 relative, `kubo_orbital_current` by 8.7e-13). The provider therefore uses `np.dot`
(as `perturb_split` does, and BLAS is faster on these slices), and `spin_Hall` and the Kubo engines pass
`legacy_matmul=True`. Step 2 removes the flag. On the models of the unit tests the arrays are contiguous
and the two products agree bit for bit.

Verification (all outputs byte-identical, HEAD worktree against the working tree):

| Group | Data | Routes | Files |
|---|---|---|---|
| `models` | Kane–Mele, Haldane, Weyl, magnetic Rashba gas, s+p square (`tests/unit/response/_kubo_cases.py`) | the 34 frozen cases and 19 more: `orbital_Hall`, `linear_response` Eqs. 2, 4, 5 for the SHC, `rashba_edelstein` (both routes, spin and orbital), `conductivity`, `kubo_response` (spin and orbital currents and densities, torque, temperature), `kubo_optical_response` | 115 |
| `fe` | example04, spin–orbit, dense | every route above, with and without the site projections | 36 |
| `fe_sparse` | example04, `sparse=True` | the same routes on the sparse backend | 36 |
| `pt_lsda` | example03, collinear, nspin = 2 | `orbital_Hall`, `conductivity`, `linear_response` (`cond`, `ahc`), `kubo_response` | 19 |
| `si` | example01, scalar | as `pt_lsda` | 15 |

Unit tests: `tests/unit/response` and `tests/unit/sparse` (including `test_sparse_dispatch.py`),
`test_kubo_legacy_parity.py`. Workspace: `validation/response_engine_step1_2026-12-15/` (`harness.py`,
`compare.py`).

## Step 2: physics changes (planned)

Each item is a separate change with its own validation; each changes outputs and needs a decision first.

**2a. Band policy in the provider.** One helper returns $P_W(\mathbf k)$, the projector on the
eigenstates below $W = \kappa - 0.3$ eV, and `band_pair_k` applies it by the kind of term
(`validation/projection_window_2026-12-15/REPORT.md`):
- geometric terms (independent of κ) keep every state: the Berry curvature of the AHC and of the conserved
  spin current, topology, band curvature;
- the currents $\{O, v\}$ and the orbital moment are formed as $J_W = \tfrac12(O P_W v + v P_W O)$ (these
  grow with κ when formed in the whole space): `spin_Hall`, `orbital_Hall`, `kubo_response`,
  `kubo_optical_response`, `orbital_moment`, `orbital_magnetization`;
- the resonant and virtual pairs (these decay as 1/κ) stop at $W$: AC Hall, `dielectric_tensor`,
  `nonlinear_optics`;
- the intrinsic charge term of `kubo_response`, limited to `bnd` today, returns to every state;
- a warning when the shift is larger than the automatic value: a large shift degrades the gradient and
  removes none of the three effects.

Decision: new default or option. At the automatic κ the change moves the OHC of MoS2 by −26 %, its valley
orbital moment by −10 % and the SHC of Pt by +3.5 %.

**2b. AC Hall lineshape.** The MCD/SCD/OCD outputs of `do_ac=True` move to the damped oscillator of
`kubo_kernels.optical_kernel` (no sub-gap absorption ∝ η). Decision: constant η (as `kubo_optical`) or the
adaptive pair widths `deltakp2` the older route uses.

**2c. Signs.** `anomalous_Hall` and `linear_response('ahc')` report $\sigma_{xy}$ for the moment along the
run's spin axis, the opposite of `kubo_response`; `linear_response('ree')` takes `dHksp` as the velocity.
Decision: keep and document, or align with `kubo_response`.

**2d. One occupation sum** in `kubo_kernels`, for the four copies listed above (last-bit changes), and
removal of `legacy_matmul`.

## Step 3: deprecations (planned)

- `linear_response`: a `FutureWarning` that names the `kubo_response` term of each `(response, flags)`
  (the table of [Kubo–Bastin](kubo-bastin.md), "Sign convention and the older routes"). It has no users in
  the integration tests, examples or generators; one docs page.
- `conductivity`: possibly the same, towards `kubo_response(..., terms=('surface_intraband',))`; not
  identical (adaptive Gaussian against a constant η). Decision.
- The `do_*` modules stay (no renames); functions left without callers are removed only at the release that
  removes the deprecated method.

## Action sequence

Step 1 (as done):
1. Provider functions in `kubo_operators.py`; `band_matrices_k` on top of them.
2. Dense routes onto the provider: `do_Hall`, `linear_response_eqn*`, `do_conductivity`,
   `do_rashba_edelstein`.
3. Sparse properties onto the provider: `hall.py`, `linear_response.py`, `rashba_edelstein.py`.
4. Unit tests, then the byte-identity harness on models, Fe (dense and sparse), Pt LSDA and Si.
5. `pre-commit run` on the changed files.

Step 2a:
1. `P_W` helper in `kubo_operators.py` (from `E_k`, `v_k` and the shift), with the option or default decided.
2. Apply it in `band_pair_k` by the kind of term; the same helper in `orbital_moment` and
   `orbital_magnetization`.
3. Sparse side: the same helper on the full-spectrum `KPoint`.
4. Tests on a synthetic model with a filtered state (the κ dependence vanishes for $J_W$); `CHANGED` entries
   with the reason in `test_kubo_legacy_parity.py`.
5. Validation: the κ scan of MoS2 and Pt (`validation/projection_window_2026-12-15/`).
6. Docs: this page, [Kubo–Bastin](kubo-bastin.md) ("Band sums stop at the projectability shift").

Steps 2b–2d and 3: the same sequence (provider or kernel change, sparse side, tests with `CHANGED`
entries, validation, docs).

## Verification procedure

```bash
python -m pytest -q tests/unit/response tests/unit/sparse
python -m pytest tests/unit/sparse/test_sparse_dispatch.py
git worktree add --detach /tmp/paoflow_head HEAD
python harness.py /tmp/paoflow_head <out>/head <group>      # group: models, fe, fe_sparse, pt_lsda, si
python harness.py <repo> <out>/new <group>
python compare.py <out>/head/<group> <out>/new/<group>      # byte identity; relative difference otherwise
pre-commit run --files <changed files>
git worktree remove /tmp/paoflow_head
```

The harness reads copies of the example01, example03 and example04 saves of the QE test asset
(`/tmp/resp_step1/data/`).

## Found on the way

- `tests/unit/sparse/test_sparse_soc_parity.py` and `test_sparse_ported_methods.py` look for
  `examples/qe_examples/example04/fe.save`, removed with the examples restructure, so they always skip (and
  unit tests must not read `examples/`). On a copy of the example04 asset 13 of the 14 SOC tests pass;
  `test_linear_response_files[Cond_xy.dat]` fails at HEAD as well (relative difference 1.08e-5, tolerance
  1e-5). To fix: read the save from the test-asset cache, and set the tolerance from the measured difference.
