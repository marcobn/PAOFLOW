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
- **Step 2**, physics changes: 2a (the window of the filtered states, an option) and 2e (the position
  dipoles of the geometric terms in derivative form, the default with dipoles) done (15 Dec 2026); 2b–2d
  planned, each waiting for a decision listed below.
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
- **Position dipoles in the geometric terms take the derivative form** (15 Dec 2026, step 2e): the
  default `gradient_and_momenta(dipole_curvature='derivative')` whenever the dipoles are on; `'kubo'`
  keeps the Kubo products for comparison.
- **The window of the filtered states is an option, off by default** (15 Dec 2026, step 2a). One run-level
  setting, `pao_hamiltonian(filtered_states='window', window_margin=0.3)`, read by the provider and by
  every route that sums over bands, dense and sparse. The default `'keep'` leaves every output as it was.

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

## Step 2: physics changes

Each item is a separate change with its own validation; each changes outputs and needs a decision first.

**2a. The window of the filtered states (done, 15 Dec 2026; an option).** The PAO Hamiltonian is
$H = AEA^\dagger + \kappa Q$: its filtered eigenstates $q$ sit at the shift $\kappa$, and
$(\partial H)_{nq} = (\kappa - E_n)\langle n|\partial q\rangle$. Each term of a band sum carries a power of
$\kappa$ and falls in one of three kinds (`validation/projection_window_2026-12-15/REPORT.md`). With
`pao_hamiltonian(filtered_states='window')` the terms that depend on the energy of the filtered states stop
at the window top $W = \kappa -$ `window_margin` (0.3 eV by default); the geometric terms keep every state.

| Kind | Terms | With the window | Routes |
|---|---|---|---|
| geometric | Berry curvature of the static charge current; band curvature; generalized derivative $r_{;a}$ of the non-linear optics | every state (unchanged) | `anomalous_Hall` (DC), `linear_response('ahc', 'cond')`, the charge current of `kubo_response` (every state instead of `bnd`), the Berry term of `orbital_magnetization`, `topology`, `effective_mass` |
| growing | currents $\{O, v\}$ of an on-site operator; orbital moment | $J_W = \tfrac12(O P_W v + v P_W O)$, sums below $W$; moment: intermediate states below $W$ | `spin_Hall`, `orbital_Hall` (DC and AC), `linear_response('shc')`, the spin and orbital currents of `kubo_response` and `kubo_optical_response`, `orbital_moment`, the moment term of `orbital_magnetization` |
| decaying, resonant | densities, torques, custom operators; every optical pair | pairs below $W$ | `linear_response('ree')`, the other observables of `kubo_response`, every observable of `kubo_optical_response`, the AC Hall (MCD, SCD, OCD), the resonant and virtual pairs of `nonlinear_optics` |

Not affected: `dielectric_tensor` (its sums already stop at `bnd`), `jdos`, `conductivity`, `rashba_edelstein`,
the Boltzmann and DOS routes (diagonal elements only), the coupled response of `nonlinear_optics`
(`coupling`; it has its own active space). Models have `shift = inf`: the option does nothing.

What changed:
- `kubo_operators.py`: `FILTERED_STATES`, `WINDOW_MARGIN`, `window_top` (the energy zero of `E_k` or of
  `HRs`), `windowed_term` (the kind of term: `False` only for the static charge current),
  `term_window_top`, `states_in_window`, `window_current` ($J_W$ as $(OV_W)(\partial H V_W)^\dagger$ plus its
  adjoint, sparse operands allowed), `restrict_pairs`. `response_operator(window_states=)`,
  `band_pair_k(inside_window=)`, `band_pair`/`band_pair_arrays`/`band_matrices(window_top=)`,
  `band_matrices_k(inside_window=)`; `physical_bands(observable=, dynamic=)` returns, with the window, the
  largest number of states below $W$ at a local k-point (every band for the static charge current).
- Routes: `do_Hall` (DC: `term_window_top(observable)`; AC: `dynamic=True`), `linear_response_pairs`,
  `kubo_bastin` and `kubo_optical`, `orbital_moment.moment_and_curvature(inside_window=)` and
  `PAOFLOW.orbital_moment`, `nonlinear_optics.restrict_to_window` (after `band_geometry` in the
  independent-particle engine, after `band_curvature` in the density-matrix engine; for a molecule with
  `complement_shift`, $W$ is at most the moved complement minus the margin).
- Sparse: `sparse/properties/hall.py`, `kubo.py` (`dynamic` class attribute, `_window_top`),
  `linear_response.py`, `orbital_moment.py`, on the full-spectrum `KPoint`. `pao_hamiltonian` is a
  `sparse_override` whose engine method forwards its arguments to the dense body, so the setting reaches
  the sparse run unchanged.
- `PAOFLOW.pao_hamiltonian(filtered_states='keep', window_margin=0.3)`: stores the attributes
  `filtered_states` and `window_margin`; `'window'` with `shift_type=2` raises (the filtered states then sit
  at zero energy). `pao_eigh` records `eigenvalue_offset` when it refers `E_k` to the valence-band top
  (`HubbardU`), so that $W$ stays in the energy zero of `E_k`.
- `do_projectability.warn_shift_above_automatic`: a warning when a shift given by hand lies above the
  automatic value (a larger shift degrades the gradient and removes no dependence on it).
- Test: `tests/unit/response/test_filtered_states_window.py`.

Verification:
- Default `'keep'`: every output byte-identical to HEAD (the step-1 harness, 221 files, and the orbital
  moment, orbital magnetization and non-linear optics of the `extra` group, 18 files).
- Synthetic k-point with $H = AEA^\dagger + \kappa Q$ (unit test): with the window the spin-current pairs, the
  Berry curvature of $J_W$ and the orbital moment do not depend on $\kappa$ (2, 5, 20 eV); without it the
  current grows; the Berry curvature of the charge current over every state never depends on $\kappa$.
- Si fixture on its DFT grid: `orbital_Hall` with the window equals the independent $J_W$ sum of
  `kappa_classes.py` to the printed digits, at the automatic $\kappa$ and at $\kappa + 5$ eV; it equals the
  intrinsic term of `kubo_response` (same regulariser); dense and sparse agree (OHC within 1e-5, orbital
  moment of the isolated states within 3e-5, relative).
- MoS2 (NC, standard basis, DFT grid) and Pt (`pt_fr`, DFT grid and default interpolation), the κ scan of
  `projection_window_2026-12-15` through the public methods with the window: `spin_Hall`, `orbital_Hall`,
  the intrinsic term of `kubo_response` and `orbital_moment` equal the independent $J_W$ sums of
  `kappa_classes.py` to the printed digits at every κ.

  | | κ (auto) | +5 | +20 | +40 |
  |---|---|---|---|---|
  | MoS2 OHC, window (keep) | 362.5 (489.0) | 362.5 (647.2) | 362.5 (1021.4) | 362.5 (1465.6) |
  | MoS2 SHC in the gap, window (keep) | −0.30 (0.05) | −0.30 (0.04) | −0.30 (0.03) | −0.30 (0.02) |
  | MoS2 $m_z$ top valence band at K ($\mu_B$), window (keep) | 2.495 (2.782) | 2.493 (3.048) | 2.486 (3.846) | 2.477 (4.910) |
  | Pt SHC, interpolated grid, window (keep) | 1907.9 (1843.3) | 1724.0 (1662.9) | 3532.8 (3533.0) | |

  In MoS2 every windowed quantity is independent of κ, and the Berry curvature (every state) is unchanged.
  In Pt the windowed SHC still moves with κ: the error of the Fourier representation of the projector enters
  the gradient multiplied by the distance between the bands and κ, an effect no band restriction removes;
  the automatic κ stays the best choice.

Workspace: `validation/response_engine_step2a_2026-12-15/` (`harness.py <repo> <out> <group>[:window]`,
`compare.py`, `library_window.py`, `run_window_scan.sh`, `tabulate_window.py`, `REPORT.md`).

**2b. AC Hall lineshape.** The MCD/SCD/OCD outputs of `do_ac=True` move to the damped oscillator of
`kubo_kernels.optical_kernel` (no sub-gap absorption ∝ η). Decision: constant η (as `kubo_optical`) or the
adaptive pair widths `deltakp2` the older route uses.

**2c. Signs.** `anomalous_Hall` and `linear_response('ahc')` report $\sigma_{xy}$ for the moment along the
run's spin axis, the opposite of `kubo_response`; `linear_response('ree')` takes `dHksp` as the velocity.
Decision: keep and document, or align with `kubo_response`.

**2d. One occupation sum** in `kubo_kernels`, for the four copies listed above (last-bit changes), and
removal of `legacy_matmul`.

**2e. Position dipoles in the geometric terms: the derivative form (done, 15 Dec 2026; the default with
dipoles).**

*The problem.* With `position_dipoles` (the default for internal projections since 15 Nov 2026) the
velocity is $v = \partial H + i[H, \hat\tau + \mathbf d]$, and every route multiplies its matrix elements in a
Kubo sum over the PAO states. For $n \neq m$, in the convention of `dHksp` ($= -v$),
$G_{nm} = i(E_n - E_m)(\mathcal A + c)_{nm}$, with $\mathcal A$ the connection of the eigenvectors and
$c = -U^\dagger(\hat\tau + \mathbf d)U$ the position of the basis in the band basis. A geometric sum then
contains products $c^x_{nl} c^y_{ln}$ over the PAO states $l$ only. These stand for a sum over the complete
space, and the states outside the basis do not drop out with their energy. In MoS2
(`validation/dipoles_window_MoS2_2026-12-15/REPORT.md`, tests (c) and (d)):

- the dipoles make the velocity between the same DFT states independent of the preset (1–2% between
  standard and extended, against 71–90% without them), so $\mathbf d$ itself is right;
- the mirror Chern number in the gap, an integer, comes out as $2$–$4.7\cdot10^{-3}$ from the Kubo sum with
  dipoles, converged in k and dependent on the preset. This is the in-gap SHC of test (a);
- the excess is exactly $cc - \mathrm{curl}$, the curvature of the position connection truncated to the PAO
  space. With the products $cc$ replaced by the derivative of $\mathbf d$, the form of X. Wang, J. R. Yates,
  I. Souza and D. Vanderbilt, Phys. Rev. B 74, 195118 (2006), the integer comes back in every preset.

*The formula.* At one k-point, with $\Omega^K_n$ the Berry curvature of the Kubo sum of a route (the
matrices of `band_pair_k`, whose signs cancel in the product), the derivative form is
$\Omega^D_n = \Omega^K_n + \Delta_n$ with

$$
\Delta_n = \mathrm{Re}\,[\tfrac12\{O, \mathrm{Curl}\}]_{nn}
  + 2\sum_{m}\mathrm{Im}\,[p^i_{nm}\,c^j_{mn}]\,w_{nm},
\qquad w_{nm} = \frac{\varepsilon_{nm}^2}{\varepsilon_{nm}^2+\delta^2},
\qquad p^i = \tfrac12\{O, c^i\},\qquad
\mathrm{Curl} = U^\dagger(\partial_{k_i} d_j - \partial_{k_j} d_i)U,
$$

$O = 1$ for the charge current and $O = S_a$ for the spin current $\tfrac12\{S_a, v\}$. The sum runs over
every PAO state $m$, with $w_{nm} = 0$ for the pairs the Kubo sum drops (below the cutoff). $\Delta$ is the
contribution of the space outside the PAO basis, so it does not depend on which PAO states a route sums
over (`kubo_kernels.position_curvature_correction`).

- The second term cancels the products $c^i c^j$ that the Kubo sum forms over the PAO states, with the
  weight they have there (the same regulariser $\delta$ and cutoff). The curl restores the product over the
  complete space at weight 1, since the curvature of the position connection of a complete basis vanishes.
- Computed as $\mathrm{curl}_n + 2\,\mathrm{Im}[U^\dagger\tfrac12\{O, X^i\}X^jU]_{nn}
  - 2\sum_m (1 - w_{nm})\,\mathrm{Im}[p^i_{nm}c^j_{mn}]$, with $X = -(\hat\tau + \mathbf d)$. The second
  term is formed in the orbital basis, that is over the whole PAO space; the last runs over the states at
  hand. A state the caller has not solved (sparse) enters at $w = 1$. Nothing depends on the energy of the
  states outside the sum, $\kappa$ included.
- Charge current, $\delta \to 0$: exact, the Berry curvature of the eigenvectors. For any periodic
  $\mathbf d$, $\int\Omega^D$ is the Chern number of the eigenvectors.
- Spin current: $S_a$ commutes with the position and maps the basis into itself (one radial function per
  shell and $l$). The states outside the PAO space enter at the far-state estimate,
  $-\mathrm{Im}[(\{O, c^i\}Qc^j)_{nn}]$ with the energy ratio $(E_l - E_m)/(E_n - E_m) \to 1$; the
  symmetric part of their products (the quantum metric of the basis) is left out. Exact for a conserved
  spin, where $\Delta^S_n = s_n\Delta_n$. The design draft wrote $\mathrm{Im}(S[c^i, c^j])_{nn}$, which is
  wrong for a non-conserved spin; the form above is the derived one.
- Within a degenerate group the per-band values depend on the rotation; the group sums and every
  occupation-weighted quantity do not. A band limit that cuts a degenerate group (`bands=` of
  `kubo_response`) makes both the Kubo sum and $\Delta$ depend on the rotation.
- The window of step 2a and the band limit act on the rows only (decision D2, option B): $\Delta_n$ is
  computed with every state, set to zero for $n \notin W$ and kept for the first `nb` bands. The products
  with the PAO states above the window stay in the Kubo terms the window removes, so
  $\Omega^D_W = \Omega^D - K_{\mathrm{above}}$: the window acts on the derivative form exactly as on the
  Kubo sum. Option A ($m \in W$ only, the states above the window counted at weight 1 through the curl, as
  if they were outside the basis) was implemented first and dropped after the MoS2 validation: it adds
  9–20$\cdot10^{-3}$ spin Chern units to the windowed in-gap SHC of the standard and extended presets.

*Scope.*

| Term | Derivative form | Why |
|---|---|---|
| Berry curvature of the charge current: `anomalous_Hall` (DC, `ahcEf`, `Berry_ij.bxsf`), `linear_response('ahc')` (Eq. 3), the intrinsic charge current of `kubo_response` | yes | exact |
| Spin currents $\tfrac12\{S_a, v\}$: `spin_Hall` (DC), `linear_response('shc')` (Eq. 3), the intrinsic spin current of `kubo_response` | yes | exact for a conserved spin, the metric part left out otherwise. In MoS2 that part is at most the 10–35% of the in-gap $S_z$ excess that the mirror Chern number does not explain (extended and minimal presets) |
| A site-projected current (`spin_Hall(shc_proj=...)`, `projection=` of `kubo_response`) | raises | no derivation carries over to $\tfrac12(PJ + JP)$; `NotImplementedError` names `dipole_curvature='kubo'` |
| Orbital currents $\tfrac12\{L_z, v\}$ | no | $L_z$ does not commute with the position: the replacement needs $\langle w|L\,r|w\rangle$. The truncation error stays (estimated at about 1% of the windowed OHC of MoS2, not measured) |
| `orbital_moment`, `orbital_magnetization` | no | the moment has the weight $E_l - E_n$, not geometric; `orbital_magnetization(method='modern')` refuses dipoles for atomic bases, so its Berry term never sees them |
| Surface and sea terms of `kubo_response`, AC Hall | no | finite-frequency or broadened terms: the missing states enter with energy denominators |
| Non-linear optics with dipoles (shift current, generalized derivative) | not in 2e | needs the full derivative $\partial_a d_b$, not only its curl (Ibañez-Azpiroz, Tsirkin, Souza 2018); `position_dipole_curl` builds the six derivatives on the way |
| Optics, densities | no | decaying or resonant terms |

*Implementation.*

- `hamiltonian/position_dipoles.py`: `position_dipole_curl(dc, kgrid, step=CURL_STEP, **table_params)`,
  central differences of `position_dipoles_on_grid` at $\mathbf k \pm \delta\hat e_a$
  ($\delta = 10^{-4}$ bohr$^{-1}$; six builds per k-point, in blocks of k within 1 GB);
  `position_dipole_geometry(dc)` builds $\mathbf d$ and its curl at the local k-points (the `scatter_full`
  layout of `dHksp`) on first use and caches them (`arrays['position_dipoles_k']`,
  `arrays['position_dipole_curl_k']`); `drop_position_dipole_geometry` removes them
  (`gradient_and_momenta`, `position_dipole_correction`). `position_dipole_correction` stores its table
  parameters in `arrays['_PD_params']`, so the curl is that of the dipoles of the velocity, and sets
  `attr['velocity_dipoles']` when it injects.
- `kubo_operators.py`: `DIPOLE_CURVATURE_FORMS`, `DIPOLE_CURVATURE_OBSERVABLES`,
  `dipole_curvature_applies(attr, observable, dipoles=None)`, `orbital_centres(Dnm, n)`,
  `position_pair_k` ($p^i$, $c^j$, the curl diagonal), `position_curvature_k` (the correction from the data
  of one k-point, shared with the sparse backend) and `position_curvature` (from the DataController, `None`
  when the form does not apply). The contract of `band_pair_k` is unchanged.
- Routes: `do_Hall.berry_curvature_component` adds the correction at every k-point (and raises for a
  projected current before the k loop, on every rank), `linear_response_eqn3.calc_chi2` likewise, the
  intrinsic term of `kubo_bastin_response` subtracts it from `omega` (minus the curvature).
- A run that computes only optics or transport builds neither $\mathbf d$ nor its curl.

*Interface.* `gradient_and_momenta(..., dipole_curvature='derivative')`, stored in
`attr['dipole_curvature']`; `'kubo'` keeps the Kubo products of the dipole velocity, the form before
15 Dec 2026. No effect without dipoles. A driver reads as before:

```python
paoflow.gradient_and_momenta()           # dipoles on for internal projections, derivative form
paoflow.adaptive_smearing()
paoflow.anomalous_Hall(emin=-1.0, emax=1.0, ne=201)
```

- No new output file: `ahcEf_ij.dat`, `Berry_ij.bxsf`, `shcEf_*.dat` and the `kubo_response` files change
  content only. The argument enters the run record through the recorded call (`@recorded` on the class),
  so the fair-records skill asks for no catalogue entry.
- No `CHANGED` entries: the legacy references (`test_kubo_legacy_parity.py`, the models) and the QE
  integration references with Hall routes (examples 04, 05, 07, 08, 14) use projwfc projections, without
  dipoles. Every run with internal projections and a geometric route of the charge or spin current changes.

*Sparse role.* `SparseEngine.gradient_and_momenta` takes `dipole_curvature` with the same default. The
mesh pass gives each k-point `kp.position_dipoles`, the $\mathbf d(\mathbf k)$ of the velocity term, built
once and shared with `_DipoleGradient`. `SparseEngine.position_curvature_at` builds the curl once per
k-point (kept on the `KPoint`) and calls `position_curvature_k`, with the orbital centres of the `Dnm` the
engine keeps (`_Dnm`; the arrays lose it at the conversion). `hall.py`, `linear_response.py` (Eq. 3) and
`kubo.py` (intrinsic term) add it; `hall.py` and `kubo.py` raise for a projected current in `prepare`.
Per-k dense scratch within `dense_n_max`, as the dipole term; no k-indexed dense array.

*Tests.*

- `tests/unit/response/test_dipole_curvature.py`, a truncated model: a complete lattice model of $N$
  orbitals and a periodic isometry $M(\mathbf k) = e^{iK(\mathbf k)}[:, :n]$ define a basis with
  $H = M^\dagger H_N M$ and $X = iM^\dagger\partial M$; the exact Berry curvature of the states $MU$ comes from
  the Kubo sum of $\tilde H = MHM^\dagger + \Lambda(1 - MM^\dagger)$ in the complete space, all derivatives
  analytic. $\Omega^D$ reproduces it to $10^{-8}$ at every k; $\Omega^K$ misses it by more than 1%; the
  Chern number of an isolated band is the integer of the exact curvature ($3\cdot10^{-8}$ on $32^2$), the
  Kubo sum gives 0.043. Any periodic $\mathbf d$ keeps the Chern number of $H$ ($10^{-8}$). A conserved spin
  (two spin blocks) gives $s_n$ times the exact curvature. Also: $O = 1$ through the spin branch equals the
  charge current; the regularised correction removes exactly the weighted products; the window zeroes the
  rows outside $W$ and the band limit slices the rows of the correction computed with every state; the
  diagonal component, the projector and the orbital current.
- `tests/unit/sparse/test_sparse_dipole_curvature.py`, the Si fixture with a synthetic periodic
  $\mathbf d(\mathbf k)$ in both pipelines (real Si dipoles keep PT, under which the correction vanishes band
  by band): $\Delta$ of the dense cache and of the sparse pass at the same k-points (the full spectrum, as
  the Hall, Kubo and linear-response properties ask), summed over degenerate groups, to $10^{-10}$; the
  intrinsic term of `kubo_response` dense against sparse ($5\cdot10^{-4}$: the Kubo products alone differ
  by $10^{-3}$, from the adaptive widths inside degenerate groups, which sparse takes from the dressed
  velocity); `position_dipole_curl` against the analytic curl; the projector raises in both.
- The sign of `dHksp` that fixes $c = -U^\dagger(\hat\tau + \mathbf d)U$ is pinned by
  `tests/unit/hamiltonian/test_velocity_hellmann_feynman.py` (`pksp` $= -\partial E/\partial k$).

*Validation:* `validation/dipole_curvature_2026-12-15/REPORT.md` (MoS2 through the public methods, Fe).

*Decisions (15 Dec 2026).*

- **D1, the default:** `'derivative'` whenever the dipoles are on.
- **D2, spin currents:** phase 2 implemented with the spin-weighted correction. With the window, option B
  ($\Delta$ from every PAO state, the window and the band limit on the rows). Option A was announced first
  and replaced after the validation (above).
- **D3, the curl:** central differences; the analytic derivative of the Löwdin formula (it needs
  $\partial^2 S^{1/2}$) if the cost matters.

Not part of 2e: an orbital operator that does not depend on the basis. In MoS2 the atomic $L_z$ of
`orbital_operator` differs by 20–41% between presets on the same states and causes the preset dependence of
the windowed OHC with dipoles (+18%), while the sphere $L_z$ of the validation agrees within 2–4% at every
level (test (e) of the same report). Implemented as `orbital_operator(method='sphere')`:
[sphere orbital operator](orbital-operator-plan.md).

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

Step 2a (as done):
1. Window helpers in `kubo_operators.py` (`window_top`, `windowed_term`, `window_current`,
   `restrict_pairs`); the option in `pao_hamiltonian`, off by default.
2. The provider applies them (`band_pair_k`, `band_matrices_k`); each route passes the window of its term;
   `orbital_moment`, `nonlinear_optics`.
3. Sparse side: the same helpers on the full-spectrum `KPoint`.
4. Tests on a synthetic k-point with filtered states and on the Si fixture. No `CHANGED` entries: the
   default leaves every output as it was.
5. Validation: the default against HEAD (byte identity); the κ scan of MoS2 and Pt with the window
   against the independent sums of `validation/projection_window_2026-12-15/`.
6. Docs: this page, [Kubo–Bastin](kubo-bastin.md) ("Band sums stop at the projectability shift").

Step 2e (as done):
1. `position_dipole_curl` (central differences of the tables) and `position_dipole_geometry` (the cache of
   the local k-points); the table parameters stored by `position_dipole_correction`.
2. `position_pair_k`, `position_curvature_k`, `position_curvature` and the kernel
   `position_curvature_correction`; the truncated model, the identity test and the conserved spin.
3. Routes: `do_Hall` (charge and spin currents), `linear_response_eqn3`, `kubo_bastin` (intrinsic); the
   `dipole_curvature` setting in `gradient_and_momenta`.
4. Sparse side (`hall.py`, `linear_response.py`, `kubo.py`, `SparseEngine.gradient_and_momenta`,
   `position_curvature_at`, `kp.position_dipoles`) and the Si parity test; `test_sparse_dispatch.py`.
5. Validation (MoS2, Fe); no `CHANGED` entries (no reference uses dipoles with a geometric route); docs:
   this page, [position dipoles](position-dipoles.md).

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
- `interpolated_hamiltonian(nfft1=...)` with a grid coarser than the DFT one truncates `HRs` in `zero_pad`
  without an error when the shapes broadcast (Si fixture, DFT grid 12³: `nfft=8` gives the Γ eigenvalue
  −9.16 eV instead of −11.34 eV) and raises a broadcast error otherwise (`nfft=6`). The sparse backend
  evaluates the full bond list and is right on the coarser grid. To fix: raise a `ValueError` when an `nfft`
  is smaller than the DFT grid.
- Dense and sparse runs of the step-1 harness use different meshes (the dense one the DFT grid, the
  sparse one its default mesh), so the harness compares each backend only with itself.
