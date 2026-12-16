# Plan: an orbital angular momentum operator that does not depend on the basis

Status: design only (15 Dec 2026). Nothing here is implemented. It follows step 2e of the
[response engine](response-engine.md), which leaves the orbital current on the Kubo products, and the
MoS2 studies `validation/ohc_basis_MoS2_2026-12-15`, `validation/ohc_basis_MoS2_NC_2026-12-15` and
`validation/dipoles_window_MoS2_2026-12-15` (test (e)).

## The problem

`orbital_operator` builds `arrays['Lj']`, the on-site $\mathbf L$ of the atomic orbitals, block-diagonal on
every atom and the same at every k, and assigns it to the Löwdin orbitals $\omega = \varphi S^{-1/2}$. In a
large basis the diffuse polarization orbitals (Mo $p$, S $d$ in MoS2) take Löwdin weight that the minimal basis
gives to the neighbouring atom, and the atomic operator counts it with the $m$ of the wrong centre:

- $\langle L_z\rangle$ of the S $p$ band at K: 0.99 / 0.53 / 0.41 in the NC minimal / standard / extended
  presets against 0.56 from the DFT states (PAW: 0.985 / 0.515 / 0.386 against 0.438). The PAO states
  themselves converge to the reference (slopes 1.01–1.03 in the larger presets), so the states are right and
  the operator is wrong.
- Between the same states, the atomic $L_z$ of the standard and extended presets differs by 20% within the
  energy levels and by 41% between them; the sphere operator below, by 2%.
- Windowed OHC of MoS2 with dipoles, NC, $(\hbar/e)$ S/cm: 481.4 / 567.4 (standard / extended, +17.9%)
  with the atomic operator, 392.8 / 382.2 (−2.7%) with the sphere operator. The preset dependence of the
  OHC with dipoles is the operator's, not the velocity's.

## What exists

| Operator | Where | Verdict in MoS2 |
|---|---|---|
| atomic $L$ (`Lj`) | `orbital_operator`, `topology/j_matrix.py` | labels of the wrong centre in large bases |
| $S^{1/2} L S^{1/2}$ | validation scripts | counts twice the radial shells of equal $l$ on one atom (4D, 5D, 6D are not orthogonal): scale grows with the basis (slopes 1.45 / 1.67 / 1.93) |
| $\Lambda(\mathbf k)$, the angular momentum of the Löwdin orbitals about their own centres, two-centre | `hamiltonian/orbital_angular_momentum.py` (used by `orbital_magnetization(inter_site=True)`) | 13–21% scatter against the reference; fails through $\partial_{\mathbf k}S^{-1/2}$ when $S$ is nearly singular (full OHC of the extended preset: 25) |
| sphere weights | `response/orbital_moment.sphere_weights` (`orbital_magnetization(sphere_radius=...)`) | one-centre only: scales each shell's on-site $L$ by its radial weight inside the sphere; the tail of an orbital inside another atom's sphere is not counted, which is the failure above |
| sphere $L_z$ from plane waves | `validation/ohc_basis_MoS2_NC_2026-12-15/ohc_nc.py` (`SphereLz`), not in the library | the reference: within 2–4% between presets at every level of test (e) |

## The operator

For atom $a$ with a sphere of radius $R_a$ about $\boldsymbol\tau_a$, the angular momentum about the atom
inside its sphere, $\hat L^{(a)} = \theta(R_a - |\mathbf r - \boldsymbol\tau_a|)\,(\mathbf r - \boldsymbol\tau_a)\times\mathbf p$, and in the Löwdin basis

$$
L^{\rm sph}(\mathbf k) = S(\mathbf k)^{-1/2}\,\tilde L(\mathbf k)\,S(\mathbf k)^{-1/2},
\qquad
\tilde L_{ij}(\mathbf k) = \sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}\sum_a
  \langle\varphi_{i\mathbf 0}|\hat L^{(a)}|\varphi_{j\mathbf R}\rangle .
$$

- An operator in real space projected on the PAO space: on the same states it gives the same matrix
  elements whatever the preset. It does not depend on $\kappa$ (the energy of the filtered states).
- It is the atom-centred approximation of all-electron codes. The interstitial region carries no
  angular momentum, so the result depends on the radii (non-overlapping spheres; in MoS2 Mo 2.3,
  S 2.2 bohr against a 4.56 bohr bond).
- $\hat L^{(a)}$ commutes with $\theta$ and with the radial part, so within the sphere it is diagonal in
  the spherical harmonics about $\boldsymbol\tau_a$ ($m$ for $L_z$; ladder operators for $L_x$, $L_y$).
- It does not commute with the position, so the derivative form of step 2e still does not apply to the
  orbital current. It changes the operator of the current, not the truncation of the sum.
- It depends on k, through $S(\mathbf k)$ and the Bloch sums. Today every consumer takes a k-independent
  `Lj` (below).

## Construction

**Route A, plane waves** (as `SphereLz`). Expand the Bloch sums of the atomic orbitals in plane waves at
each k (`calc_atwfc_k` on a G sphere from `gkspace_at`, no wavefunction files needed), project them on
$j_l(|\mathbf k+\mathbf G|r)Y_{lm}$ about each atom (Gauss–Legendre in $r$ up to $R_a$, `LMAX = 4`,
32 nodes in the validation), and contract. Validated, simple. Costly: per k and atom about
$n_r(2l+1)\cdot n_{pw}\cdot n_{awf}$ for each $l$ and spin, with $n_{pw}$ in the thousands; a G sphere per
k-point; no real-space form, so no bond list for the sparse backend.

**Route B, one-centre expansions in real space** (recommended). For each sphere $a$ and each orbital
$\varphi_i(\mathbf r - \boldsymbol\tau_i - \mathbf R)$ that reaches it, the expansion about
$\boldsymbol\tau_a$,

$$
f^{i\mathbf R}_{a,LM}(r) = \int d\Omega\; Y^*_{LM}(\hat\Omega)\;
  \varphi_i(\boldsymbol\tau_a + r\hat\Omega - \boldsymbol\tau_i - \mathbf R),
\qquad r \le R_a,
$$

on a radial grid and the angular quadrature of `_two_center` (`_SPHERE_DIRS`, `_SPHERE_WEIGHTS`), or
analytically through `radial_bessel_transform` and Gaunt coefficients. Then

$$
\langle\varphi_{i\mathbf 0}|\hat L^{(a)}_z|\varphi_{j\mathbf R}\rangle
  = \sum_{LM} M\int_0^{R_a} r^2 dr\, f^{i\mathbf 0\,*}_{a,LM}(r)\, f^{j\mathbf R}_{a,LM}(r).
$$

- Real-space tables $\tilde L(\mathbf R)$, k-independent, of the shape of `HRs`; Bloch sums at any k.
  The on-site case ($\boldsymbol\tau_i = \boldsymbol\tau_a$, $\mathbf R = 0$) reduces to the
  `sphere_weights` factor times the atomic $L$; the off-centre expansions are what route A computes and
  the one-centre weights miss.
- Pairs: every (orbital, sphere) within $r_{\rm cut} + R_a$, the same neighbour search as
  `enumerate_pao_pairs` (cut at `pao_tol`). The cost is that of the position tables.
- `LMAX` of the off-centre expansions is a convergence parameter (route A used 4); the test below fixes
  it against route A.
- Spinors (`dftSO`): the spatial tables in $|lm\sigma\rangle$, then `to_paoflow_orbital_basis`, as the
  position tables; $\hat L$ acts on the orbital part only.

**$S(\mathbf k)^{-1/2}$** must be the metric of the projections, so that $L^{\rm sph}$ and $H$ share the
Löwdin basis. The position dipoles already build $S(\mathbf k)$ from two-centre tables
(`assemble_position_kspace`); the open point of the basis study (tables cut at 10 bohr in the projections,
not in the tables) applies here too.

**PAW.** The metric of the projections is $1 + \sum|\tilde p\rangle q\langle\tilde p|$
(`projection/augmentation.py`). The all-electron operator inside the PAW sphere adds the one-centre term

$$
\sum_{a,\,bc}\langle\varphi_i|\tilde p_b\rangle\,
  \big(\langle\phi^{\rm AE}_b|\hat L^{(a)}|\phi^{\rm AE}_c\rangle
     - \langle\tilde\phi_b|\hat L^{(a)}|\tilde\phi_c\rangle\big)\,
  \langle\tilde p_c|\varphi_j\rangle ,
$$

diagonal in $l$ and $m$ (the partial waves are $\phi_{nl}(r)Y_{lm}$), with radial integrals up to
$\min(R_a, r_{\rm PAW})$; the projections $\langle\tilde p|\varphi\rangle$ are those of the augmented
metric. This is the reference of the PAW study (one-centre expansion with all-electron partial waves,
Mo 1.80 bohr). Ultrasoft data have no all-electron partial waves: raise, or the pseudo part with a
warning (decision 3).

## Consumers

`Lj` is read as a k-independent `(3, nawf, nawf)` array by:

| Consumer | Use | With $L^{\rm sph}$ |
|---|---|---|
| `orbital_Hall`, `kubo_response(observable='orbital_current')`, `berry_curvature(orbital_Hall=True)` (`do_Hall.py`, `kubo_operators.py` `'Lj'`, `topology/do_berry_curvature.py`; sparse `hall.py`) | the current $\tfrac12\{L_z, v\}$ | phase 1 |
| `rashba_edelstein` (orbital), `orbital_texture` (dense and sparse) | expectation values | phase 2 |
| `orbital_moment`, `orbital_magnetization('aca')`, `orbit_spin_splitting` | the atom-centred moment | stay atomic: the 'aca' column is defined by the atomic $L$; `inter_site=True` has its own $\Lambda$ |
| `magnetic_field(orbital=True)`, `self_consistent_spin` | Zeeman term $\mu_B\mathbf L\cdot\mathbf B$ in $H(\mathbf R)$ | stay atomic: a k-dependent term enters $H$ through its own $\mathbf R$ tables, a separate change |

The provider (`band_pair_k`, `windowed_term`) takes the operator of the term as a `(n, n)` matrix at
each k already; the change is where it comes from: `arrays['Lj'][c]` today, the k-point slice of
$L^{\rm sph}$ with the new method.

## Interface (proposal)

```python
paoflow.orbital_operator()                                       # atomic, unchanged default
paoflow.orbital_operator(method='sphere', radii={'Mo': 2.3, 'S': 2.2})
paoflow.orbital_Hall(...)                                        # uses the operator built above
```

- `method='atomic' | 'sphere'`, stored in `attr['orbital_operator']`. `radii` in bohr per species; the
  default (decision 2) from the nearest-neighbour distances, non-overlapping. `l_max` keyword with the
  default fixed by the convergence test.
- Storage: the real-space tables $\tilde L(\mathbf R)$ (`arrays['Lj_R']`, reused by every later route);
  $L^{\rm sph}$ at the local k-points built on first use and cached like `position_dipole_geometry`
  (`arrays['orbital_operator_k']`, the memory of `dHksp`), dropped when the Hamiltonian or the grid
  changes. `arrays['Lj']` keeps the atomic operator for the consumers that stay atomic.
- No new output file; the argument enters the record through the recorded call (fair-records: no
  catalogue entry). If the tables are written for reuse, they need a catalogue term.

## Sparse role

The tables are a bond list like the sparse Hamiltonian; $\tilde L(\mathbf k)$ per k-point from it. The
Löwdin product $S^{-1/2}\tilde L S^{-1/2}$ is dense per k, so `method='sphere'` runs while
`nawf <= dense_n_max`, as the position dipoles; above it, it raises with the reason (no silent fallback to
the atomic operator). `SparseEngine.orbital_operator(method=...)`; the sparse `hall.py`, `texture.py` and
`rashba_edelstein.py` take the operator of the `KPoint` (`kp.orbital_operator`, built in the mesh pass
like `kp.position_dipoles`).

## Tests

- Route B against route A on a NC fixture at a few k-points (the Si save of `tests/data`), all three
  components, to the quadrature tolerance; the `LMAX` convergence.
- $R_a \to$ large, one isolated atom: $L^{\rm sph} \to$ the atomic $L$; one orbital far from every other
  sphere: its on-site block equals `sphere_weights` times the atomic $L$.
- Hermiticity; $[L^{\rm sph}_z, H] = 0$ on a model with an axial symmetry; time reversal flips it.
- The k-dependence: dense against sparse at the same k-points.
- PAW: the one-centre term reproduces $\langle L_z\rangle$ of the PAW study for one band (data in
  `tests/data` only if small; otherwise an integration test).

## Validation

- MoS2 NC and PAW, three presets, κ_auto: band $\langle L_z\rangle$ against the DFT references of the
  basis studies; the windowed OHC with and without dipoles (target: the 2–4% spread of the sphere
  operator of test (e)).
- Radii: MoS2 and Pt at ±10% of the chosen radii, and the touching-sphere limit.
- Pt (fcc, the SHC/OHC benchmark) and Fe: OHC with both operators; cost per k-point against the position
  dipoles.

## Decisions for the developer

1. Route B (real-space one-centre expansions; recommended: bond list, sparse, any k) or route A (plane
   waves; validated, simpler, no sparse form).
2. Default radii: from the nearest-neighbour distances (non-overlapping, split by covalent radii), or
   always given by the user.
3. Ultrasoft data: raise, or the pseudo part with a warning.
4. Phase 1 consumers: the orbital current only (`orbital_Hall`, `kubo_response`), or also the textures
   and the Edelstein response.
5. Whether `method='sphere'` becomes the default of `orbital_Hall` once validated.

## Action sequence (if approved)

1. `hamiltonian/orbital_sphere_tables.py`: the one-centre expansions, $\tilde L(\mathbf R)$, the PAW term;
   tests against route A.
2. `orbital_operator(method=, radii=, l_max=)`; the cache at the local k-points.
3. Provider and routes of phase 1 (dense); the sparse side with `kp.orbital_operator`.
4. Validation (MoS2 NC/PAW, radii, Pt, Fe) with its `REPORT.md`.
5. Docs: this page becomes the as-done page; [magnetic fields](magnetic-fields.md) and
   [Kubo–Bastin](kubo-bastin.md) cross-references.
