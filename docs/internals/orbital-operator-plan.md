# The sphere orbital angular momentum operator

Status: implemented on 15 Dec 2026 (route B of the plan), as
`orbital_operator(method='sphere', radii=None, l_max=7)`, in `hamiltonian/sphere_angular_momentum.py`.
It follows step 2e of the [response engine](response-engine.md), which leaves the orbital current on the
Kubo products. The validation is in `validation/orbital_sphere_operator_2026-12-15` (REPORT.md).

## The problem

`orbital_operator` builds `arrays['Lj']`, the on-site $\mathbf L$ of the atomic orbitals. It is
block-diagonal on every atom, the same at every k, and assigned to the Löwdin orbitals
$\omega = \varphi S^{-1/2}$. In a large basis the diffuse polarization orbitals (Mo $p$, S $d$ in MoS2) take
Löwdin weight that the minimal basis gives to the neighbouring atom. The atomic operator then counts that
weight with the $m$ of the wrong centre:

- $\langle L_z\rangle$ of the S $p$ band at K: 0.99 / 0.53 / 0.41 in the NC minimal / standard / extended
  presets, against 0.56 from the DFT states (PAW: 0.985 / 0.515 / 0.386 against 0.438). The PAO states
  converge to the reference, so the states are right and the operator is wrong.
- Windowed OHC of MoS2 with dipoles, NC, $(\hbar/e)$ S/cm: 481.4 / 567.4 (standard / extended, +17.9%)
  with the atomic operator. A sphere operator computed from plane waves in the validation scripts
  (route A, below) gives 392.8 / 382.2 (−2.7%). The preset dependence of the OHC with dipoles comes from
  the operator, not from the velocity.

Other operators tried before (validation of the basis studies, `validation/ohc_basis_MoS2*`):

| Operator | Where | Verdict in MoS2 |
|---|---|---|
| $S^{1/2} L S^{1/2}$ | validation scripts | counts the radial shells of equal $l$ on one atom twice (4D, 5D, 6D are not orthogonal) |
| $\Lambda(\mathbf k)$, the angular momentum of the Löwdin orbitals about their own centres | `hamiltonian/orbital_angular_momentum.py` (`orbital_magnetization(inter_site=True)`) | 13–21% scatter against the reference; fails through $\partial_{\mathbf k}S^{-1/2}$ when $S$ is nearly singular |
| sphere weights | `response/orbital_moment.sphere_weights` (`orbital_magnetization(sphere_radius=...)`) | one-centre only: the tail of an orbital inside another atom's sphere is not counted |

## The operator

For atom $a$ with a sphere of radius $R_a$ about $\boldsymbol\tau_a$, the angular momentum about the atom
inside its sphere is
$\hat L^{(a)} = \theta(R_a - |\mathbf r - \boldsymbol\tau_a|)\,(\mathbf r - \boldsymbol\tau_a)\times\mathbf p$.
In the Löwdin basis,

$$
L^{\rm sph}(\mathbf k) = S(\mathbf k)^{-1/2}\,\tilde L(\mathbf k)\,S(\mathbf k)^{-1/2},
\qquad
\tilde L_{ij}(\mathbf k) = \sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}\sum_a
  \langle\varphi_{i\mathbf 0}|\hat L^{(a)}|\varphi_{j\mathbf R}\rangle .
$$

- It is an operator in real space projected on the PAO space: on the same states it gives the same matrix
  elements whatever the preset. It does not depend on $\kappa$.
- It is the atom-centred approximation of all-electron codes. The interstitial region carries no angular
  momentum, so the result depends on the radii (see the validation).
- Within the sphere, $\hat L^{(a)}$ is diagonal in the spherical harmonics about $\boldsymbol\tau_a$.
- It does not commute with the position, so the derivative form of step 2e does not apply to the orbital
  current (`DIPOLE_CURVATURE_OBSERVABLES` holds the charge and spin currents only).
- It depends on k, through $S(\mathbf k)$ and the Bloch sums. Hermitian, and
  $L^{\rm sph}(-\mathbf k) = -L^{\rm sph}(\mathbf k)^*$ (time reversal).

## Construction (route B)

**One-centre expansions.** For each sphere $a$ and each image $\mathbf R$ of orbital $j$ that reaches it,
the expansion about $\boldsymbol\tau_a$,

$$
f^{j\mathbf R}_{a,LM}(r) = \int d\Omega\; Y_{LM}(\hat\Omega)\;
  \varphi_j(\boldsymbol\tau_a + r\hat\Omega - \boldsymbol\tau_j - \mathbf R),
\qquad r \le R_a,
$$

with real harmonics, on 32 Gauss–Legendre radial nodes and the sphere quadrature of `_two_center`
(32 × 65 directions), for $L \le$ `l_max` (default 7, the largest $L$ of `real_spherical_harmonic`).
An orbital on its own centre is expanded exactly (its own $l$, $m$). Then, per k,

$$
G^a_{j,LM}(\mathbf k; r) = \sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R} f^{j\mathbf R}_{a,LM}(r),
\qquad
\tilde L_{ij}(\mathbf k) = \sum_a \sum_{L}\sum_{MM'} \int_0^{R_a} r^2 dr\,
  G^{a*}_{i,LM}\,\langle Y_{LM}|\mathbf L|Y_{LM'}\rangle\, G^a_{j,LM'} .
$$

- Storage: the expansions $f$ per (sphere, site, image) (`SphereExpansions`), not tables
  $\tilde L(\mathbf R)$ of image pairs. The Bloch sum runs on $f$, and the contraction is one block per $L$.
- Pruning: an image enters if its centre lies within the orbital cutoff (radial table below `pao_tol`,
  1e-3) plus $R_a$, and its radial amplitude in $[D - R_a, D + R_a]$ reaches 1e-4 of the maximum
  (`SPHERE_REACH_TOL`). MoS2 NC: 32–74 images per sphere (radii 1.8–2.3 bohr). An unbound shell (the 3D of the
  `Si.pbe-tm-new-gipaw` UPF of `tests/data`, cut at 37 bohr) gives 1611 images and an overlap from the
  tables that is not positive definite. The operator raises then.
- Convergence in `l_max`, off-centre block against a direct quadrature of
  $\langle\varphi_i|\theta L|\varphi_j\rangle$ (two-site model of the unit test): relative error 9.7e-3
  ($l_{\max}$ 2), 4.0e-3 (3), 1.2e-3 (4), 2.75e-4 (5), 4.9e-5 (6), 7.2e-6 (7). In MoS2, $l_{\max}$ 4 and 7
  give OHC values within 0.1%.

**The metric.** $S(\mathbf k)$ comes from the two-centre tables of the position dipoles
(`build_position_tables(include_dipole=False)`), so that $L^{\rm sph}$ and $H$ share the Löwdin basis.
It is the same $S$ to the accuracy of the tables. Route A used the plane-wave $S$; the band matrices of the
two routes differ by 0.8% (MoS2, all presets).

**PAW.** The metric of the projections is $1 + \sum|\tilde p\rangle q\langle\tilde p|$
(`projection/augmentation.py`). The operator adds the one-centre term

$$
\Delta\tilde L(\mathbf k) = \sum_a B^{a\dagger}(\mathbf k)\, \Delta L^a\, B^a(\mathbf k),
\qquad
\Delta L^a_{bc} = \delta_{l_b l_c}\, L^{(l_b)} \int_0^{\min(R_a, r_{\rm PAW})}
  \big(u^{\rm AE}_b u^{\rm AE}_c - \tilde u_b \tilde u_c\big)\, dr ,
$$

with $B = \langle\tilde p|\varphi\rangle$ of `build_projector_augmentation`, in QE's projector order. The
augmented overlap $B^\dagger q B$ is added to $S$. Ultrasoft data without all-electron partial waves raise
`NotImplementedError`, and so does a fully relativistic PAW run (the spinor $q$ of the projections has no
matching partial-wave term yet).

**Spinors.** The tables are spatial, in real harmonics without PAOFLOW's signs.
`to_paoflow_orbital_basis` applies the signs and the $(j, m_j)$ rotation of a spin–orbit basis, or the
doubling of `adhoc_SO`. $\hat L$ acts on the orbital part.

## Interface

```python
paoflow.orbital_operator()                                          # atomic, unchanged default
paoflow.orbital_operator(method='sphere')                           # radii: bonds split where the free-atom densities cross
paoflow.orbital_operator(method='sphere', radii={'Mo': 2.3, 'S': 2.2}, l_max=7)
paoflow.orbital_Hall(...)                                           # uses the operator built above
```

- `method='atomic' | 'sphere'`, stored in `attr['orbital_operator']`. `arrays['Lj']` always keeps the
  atomic operator, for the consumers that stay atomic.
- `radii` in bohr per species. The default (since 16 Dec 2026) splits every bond short enough for the
  spheres to meet ($d_{ab} < d_{\min,a} + d_{\min,b}$) at the point where the spherical densities of the free
  pseudo-atoms are equal, $n_a(x) = n_b(d_{ab} - x)$ (UPF `PP_RHOATOM`, POTCAR atomic density;
  `atomic_densities`, `bond_split`). The crossing closest to the middle is taken within 25–75% of the bond,
  otherwise the end of that range on the side of the weaker density. $R_a = \min_b s_{ab}$, and a species
  takes the smallest $R$ of its atoms, so $R_a + R_b \le d_{ab}$ and the spheres touch along the shortest
  bonds. Equal atoms, or a species without a density, give half the bond: the earlier default. Unknown
  labels, non-positive radii and overlapping spheres raise `ValueError`.
- `dos(pdos_method='sphere')` prints, on rank 0, the electrons of the occupied states in every sphere by
  $l$, in the interstitial (with its share of the total) and in all, next to `nelec`. Nothing new is
  written to a file.
- The setup (tables, expansions, PAW term) goes in `arrays['_LS_setup']`. The operator at the local
  k-points is built on first use and cached in `arrays['orbital_operator_k']`, with the grid it was built
  on (`orbital_operator_geometry`). A new grid rebuilds it. A basis that differs from `v_k` (a doubled
  cell) raises: call `orbital_operator(method='sphere')` on the cell of the Hamiltonian.
- No new output file. The arguments enter the record through the recorded call.

**Consumers.**

| Consumer | With `method='sphere'` |
|---|---|
| `orbital_Hall`, `kubo_response` / `kubo_optical_response` (`orbital_current`, `orbital_density`), AC orbital Hall | the sphere operator, through `kubo_operators.base_operator_at` (used by `band_pair` and `band_matrices`) |
| `orbital_texture`, `rashba_edelstein(orbital=True)`, `berry_curvature(orbital_Hall=True)`, sparse texture / Edelstein / path | raise `NotImplementedError` (`require_atomic_orbital_operator`) |
| `orbital_moment`, `orbital_magnetization`, `magnetic_field`, `orbit_spin_splitting`, `self_consistent_spin` | keep the atomic `Lj` by definition (the 'aca' column; the Zeeman term in $H(\mathbf R)$) |

**Sparse role.** `SparseEngine.orbital_operator_at(kp)` builds the operator of one `KPoint` from the same
setup and caches it on the k-point. The Löwdin product is dense per k, so it raises above
`dense_n_max`, as the position dipoles; there is no fallback to the atomic operator. The sparse Hall and
Kubo properties take it for the orbital observables.

## Tests

`tests/unit/hamiltonian/test_sphere_angular_momentum.py`:

- off-centre block against a direct quadrature (the $l_{\max}$ convergence above);
- on-site block equal to the radial weight times the atomic matrix; a large sphere around an isolated
  atom gives the atomic operator (1e-6);
- Hermitian, odd under time reversal, $0 \le \Theta \le S$ for the in-sphere overlap $\Theta$ (it can
  exceed 1);
- the angular blocks, the radii (default, overlap, labels), the partial-wave integrals, the vectorized
  harmonics;
- the ONCV Si UPF of `PSEUDOS/library` through the Si fixture of the position dipoles.

`tests/unit/sparse/test_sparse_sphere_orbital_operator.py`: dense against sparse on the Si fixture, with a
synthetic k-dependent operator in place of the tables (that fixture's tables are not positive definite,
above). It checks the per-k operator (1e-12), the orbital curvature per k (1e-8), the intrinsic orbital
current and `orbital_Hall` (5e-3, the per-band adaptive widths of degenerate groups), the raising
consumers, and the return to the atomic operator.

## Validation

`validation/orbital_sphere_operator_2026-12-15`, $(\hbar/e)$ S/cm.

**MoS2 NC, κ_auto, 15 × 15, windowed OHC at midgap** (margin 0.3 eV), plain / dipole velocity.

| Preset | route A sphere | route B, route-A radii | route B, default radii (2.28) | atomic |
|---|---|---|---|---|
| minimal | 242.8 / 268.8 | 242.9 / 267.1 | 235.5 / 264.4 | 184.5 / 257.4 |
| standard | 323.4 / 392.8 | 323.0 / 391.3 | 311.7 / 388.6 | 362.5 / 481.4 |
| extended | 305.5 / 382.2 | 306.7 / 383.1 | 301.5 / 380.6 | 353.4 / 567.4 |

- The library `orbital_Hall` with `filtered_states='window'` equals the windowed formula of the
  validation to 1e-8.
- Standard → extended with dipoles: −2.1% (route B) against +17.9% (atomic).
- Radii: 0.9 / 0.8 of the default lower the standard OHC to 288.2 / 251.9 (plain) and 365.0 / 329.5
  (dipoles). The interstitial region carries no angular momentum, so the radii are part of the definition.
- Cost: setup 4–8 s, the operator on 225 k-points 0.4–1.9 s (8 ranks).

**bcc Fe** (NC FR, standard preset, 32³), intrinsic $\sigma^z_{xy}$ at $E_F$ (`kubo_response`, every
band), plain / dipole velocity: atomic 4873 / 4372; sphere ($R$ = 2.35 bohr) 7055 / 4484, 0.9 R
6771 / 4481, 0.8 R 6390 / 4458. With dipoles the two operators agree within 2.6% and the radius changes
the result by 0.6%. Cost: setup 4–5 s, the operator on 32 768 k-points 21.5 s (8 ranks), against 12 s
for the dipole gradient.

**GaAs, PAW and NC** (scalar-relativistic, standard presets of each data set, 16³, default radii
2.31 bohr), $\sigma^z_{xy}$ at midgap, windowed `orbital_Hall` / every band (`kubo_response`):

| Data | atomic | sphere | sphere without the PAW term of $L$ |
|---|---|---|---|
| PAW | −116 / −747 | −519 / −405 | −558 / −206 |
| NC | −513 / −1049 | −330 / +539 | |

- The PAW term runs on real data: Hermitian, odd under time reversal. Without it the occupied band
  matrices change by 78% (mostly the Ga 3d semicore, inside $r_{\rm PAW}$) and the windowed OHC by 7%.
- NC and PAW disagree with both operators. The two data sets differ in pseudopotentials, semicore states
  and basis (36 / 31 orbitals), so the pair does not validate the PAW term. It has no reference yet: the
  MoS2 PAW data, which have one, are fully relativistic.
- The every-band sums include the filtered states at $\kappa$ and depend on the basis; use the window.

## Sphere-projected PDOS

`dos(pdos_method='sphere', radii=None, l_max=4)` (`spectrum/sphere_pdos.py`, 16 Dec 2026) uses the same
tables for the density of states. The weight of state $n\mathbf k$ in sphere $a$ and channel $l$ is

$$
w_{al,n\mathbf k} = \sum_\sigma\sum_M \sum_r w_r \Big|\sum_j G^a_{j,lM}(r)\,C_{\sigma,jn}\Big|^2
  + \sum_\sigma (B^aC_\sigma)^\dagger_n\,\Delta Q^a_l\,(B^aC_\sigma)_n ,
\qquad C_\sigma = S^{-1/2}X_\sigma ,
$$

with $X_\sigma$ the eigenvector on the orbitals of the tables (orbital signs; the $[\uparrow;\downarrow]$
blocks of ad-hoc spin-orbit; $W^\dagger\Pi v$ split by spin in fully relativistic runs, with $W$ the
$(j, m_j)$ unitary, `scalar_to_jm_unitary`) and $\Delta Q^a_l$ the PAW charge of the partial waves of
channel $l$ inside the sphere (`partial_wave_charge_blocks`). The amplitudes are contracted directly, so
no $(n_{\rm awf}, n_{\rm awf})$ projector per channel is built.

- Files: `<atom>_<l>_sphere_pdos[dk]_<spin>.dat` per atom and $l \le l_{\max}$,
  `interstitial_sphere_pdos[dk]_<spin>.dat` ($1 - \sum_{al} w$: outside the spheres and $l > l_{\max}$
  inside), `sphere_pdos[dk]_sum_<spin>.dat`. Catalogue terms `sphere_pdos` and `sphere_pdos_sum`.
- States: the `bnd` bands of the total DOS, so channels plus interstitial give `dos[dk]_<spin>.dat` on the
  same grid (`dos_energy_grid`: `emax` clipped at the shift for the DOS and every PDOS, dense and sparse).
- Sparse: `SpherePdosAccumulator` streams the weights of the window states per k-point;
  $S(\mathbf k)^{-1/2}$ is the dense per-k scratch, within `dense_n_max`. The numerically zero widths take
  the grid spacing (`resolvable_widths`), as in the dense PDOS.

Validation (`validation/orbital_sphere_operator_2026-12-15`, `sphere_pdos_library.py`):

- Si, spd and spd+ bases: the valence weights by $l$ equal those of the independent script
  `si_pdos_partition.py` to $10^{-16}$ (spd: s 0.2387, p 0.3105, d 0.0181). The atomic (Löwdin) PDOS puts
  27% (spd) and 23% (spd+) of the valence on the 3D orbitals.
- Dense against sparse on Si with the real tables: $3\times10^{-9}$ of the largest value.
- Channels plus interstitial against the DOS: $10^{-15}$ (Si), $4\times10^{-16}$ (GaAs PAW),
  $3\times10^{-16}$ (MoS2 NC fully relativistic, spinor path).
- PAW: the Ga 3d semicore bands of GaAs are 98% inside the Ga sphere with the one-centre charge, 20%
  without it.
- Cost of the sphere PDOS on 8 ranks: 2.8 s (Si, $18^3$), 4.9 s (GaAs PAW, $16^3$), 4.0 s (MoS2,
  $15 \times 15$); the sparse Si run 14 s.

## Decisions

1. Route B (real-space one-centre expansions), not the plane waves of route A.
2. Default radii: touching spheres that split the bonds where the free-atom densities cross (16 Dec 2026;
   half the nearest-neighbour distance before, still the result between equal atoms); `radii=` overrides.
3. Ultrasoft without all-electron partial waves: raise. Fully relativistic PAW: raise.
4. Phase 1 consumers: the orbital currents and densities of `orbital_Hall`, `kubo_response` and
   `kubo_optical_response`, dense and sparse. Textures and the orbital Edelstein response raise (phase 2).
5. The default stays `method='atomic'`.

## Open points

- Phase 2: `orbital_texture`, `rashba_edelstein(orbital=True)` and the sparse path/texture properties.
- Fully relativistic PAW (the spinor partial-wave term), and a PAW reference (one band of a
  scalar-relativistic PAW data set against the all-electron one-centre expansion of the DFT states).
- Fixed on 16 Dec 2026: the sign of $L_x$, $L_y$ in scalar and ad-hoc spin-orbit runs. The on-site blocks of
  the sphere operator had the opposite sign of `Lj` for $L_x$ and $L_y$ there (the same for $L_z$), while they
  agree with $L = J - S$ of a fully relativistic run in all three components (MoS2). The sphere operator
  applies the measured orbital signs of PAOFLOW's basis, $(-1)^{|m| \bmod 2}$ within a shell
  (`pao_orbital_signs`, `calc_ylmg`); `build_L_from_orb` and the ad-hoc spin–orbit kernels did not. They now
  share `do_spin_orbit._angular_momentum_matrices`, which applies the signs (magnetic-fields note, item 2;
  GaAs spin texture against the fully relativistic run: correlation −0.997 before, +0.997 after).
- Radii: the result depends on them in MoS2 (−6% to −10% for −10%) much more than in Fe. Since 16 Dec
  2026 the default splits the bonds where the free-atom densities cross. In MoS2 the crossing is close to
  the middle of the Mo–S bond (Mo 2.308, S 2.252 bohr against 2.280 for both): the Mo density holds the
  4s4p semicore. The interstitial keeps 4.86 of the 26 electrons (18.7%), and the window OHC moves by
  +0.8% (`validation/sphere_radii_MoS2_2026-12-16`). Covalent radii (Mo 2.712, S 1.849 bohr) leave 23%
  in the interstitial and raise the window OHC by 8%. Bader-like radii, from the self-consistent density,
  remain an option.
