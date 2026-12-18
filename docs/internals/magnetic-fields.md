# Magnetic fields, orbital moments and the spin-orbit kernels

On 16 November 2026 the magnetic-field support of PAOFLOW was investigated and completed. Before, the only coupling
was a spin Zeeman term in `add_external_fields(Bfield=...)`, which had never been tested. The investigation also found
defects in the ad hoc spin-orbit kernels and in `doubling_Hamiltonian`. This note records:
- the coupling PAOFLOW now provides, and its conventions;
- what was wrong;
- how each piece was validated.

Every validation is a unit test:
- `tests/unit/hamiltonian/test_magnetic_field.py`
- `tests/unit/hamiltonian/test_peierls.py`
- `tests/unit/hamiltonian/test_spin_orbit_builders.py`
- `tests/unit/response/test_orbital_moment.py`

## The coupling of the PAO Hamiltonian to a uniform field

| term | method | what it is |
|---|---|---|
| spin and atomic orbital Zeeman | `magnetic_field(field)` | μ_B (**L** + g_s **S**)·**B** on the on-site blocks, **B** in tesla |
| exchange-like Zeeman | `add_external_fields(Bfield=...)` | −**B**·**S** on site, **B** an energy in eV |
| orbital motion (vector potential) | `peierls_field(field or flux_quanta)` | Peierls phases on every hopping, Landau gauge |
| orbital moment of Bloch states | `orbital_moment()` | **m**_n(**k**), μ_B: the itinerant part of the band g-factor |
| orbital magnetization | `orbital_magnetization(emin, emax, ne, method)` | **M**(μ) per cell: itinerant (Berry phase), atom-centred, or both (modern) |
| spinor basis | `spinor_basis()` | doubles a spin-degenerate or collinear run to block-ordered spinors |

All the Hamiltonian terms act on `HRs`. Call them before `interpolated_hamiltonian`; each call adds its own field.

### Conventions

- **Sign.** `magnetic_field` and `peierls_field` use the electron's physical sign (charge −e).
  - The moment −μ_B(**L** + g_s**S**) lines up with **B**.
  - A state circulating counter-clockwise about **B** rises in energy.
  - The orbital moment of a state is m_n = −∂E_n/∂B.
- **`add_external_fields(Bfield)`** keeps its historical convention: −**B**·**S** lowers the spin parallel to **B**. It is
  an exchange field. A physical field **B**_T corresponds to `Bfield` = −g_s μ_B **B**_T, which is 0.116 meV/T for
  g_s = 2.
- **Units.** μ_B = 5.7883818060×10⁻⁵ eV/T. Φ₀ = h/e = 1.47685×10⁶ T·bohr². Orbital moments use
  (e/ħ)·eV·bohr² = μ_B/13.6057.
- **Operators.**
  - `Sj` is σ/2.
  - `Lj` comes from `orbital_operator`:
    - fully relativistic runs: J − S in the |j m_j⟩ basis;
    - ad hoc spin-orbit runs: real harmonics in block order;
    - scalar runs: real harmonics (both with PAOFLOW's orbital signs since 16 Dec 2026, item 2 below).
    - `orbital_operator(method='sphere')` does not change it: the fields, `orbital_moment` and
      `orbital_magnetization` keep this atomic `Lj` ([sphere orbital operator](orbital-operator-plan.md)).
  - Models carry no orbital labels. Pass `orbital_angular_momentum=(Lx, Ly, Lz)` or use `orbital=False`.
- **Spin.**
  - A spin-degenerate run is doubled to spinors automatically by `magnetic_field`.
  - A collinear run (`nspin = 2`) takes only B_z, as ∓g_s μ_B B_z/2 on its two channels. Call `spinor_basis()` first
    for a transverse field.
- **Peierls gauge.**
  - (e/ħ)**A**·d**r** = 2πf s_p ds_q in crystal coordinates. f is the flux through the cell **a**_p × **a**_q in
    units of Φ₀, and the field points along the third lattice vector.
  - The hopping ⟨i,0|H|j,**R**⟩ takes the phase 2πf[(s_p,i + s_p,j + R_p)(s_q,j + R_q − s_q,i)/2 − R_p s_q,j]. The
    last term is the magnetic translation.
  - A cell periodic along **a**_p must hold an integer number of flux quanta: a magnetic supercell built with
    `doubling_Hamiltonian`. A ribbon or flake (open along **a**_p, `cutting_Hamiltonian`) takes any field.
  - Realistic laboratory fields in bulk need supercells of order 10⁴ cells, which is work for the sparse backend.
- **Orbital moment.** m^z_n = (e/ħ) Σ_{m∉D(n)} Im(V^x_nm V^y_mn)/(ε_m − ε_n), with the velocity of
  `gradient_and_momenta`, D_nm term included. States degenerate with n are left out: inside a degenerate group the
  per-band values depend on the basis, but their sum does not.
- **Magnetization.** **M**(μ) = (g/N_k) Σ [f_n **m**_n + (e/ħ) w_n **Ω**_n], with g = 2 for spin-degenerate
  bands and w_n = k_BT ln[1 + e^{(μ−ε_n)/k_BT}], the grand potential of the state: (μ − ε_n)θ(μ − ε_n) at T = 0,
  and ∂w_n/∂μ = f_n. In the gap of a Chern insulator, dM/dμ = (e/h)C × area (Středa). Until 5 Dec 2026 the weight
  was f_n(μ − ε_n), which is right only at T = 0.

### Atom-centred and modern orbital magnetization (5 Dec 2026)

`orbital_magnetization(method=...)`:

| method | what it sums |
|---|---|
| `'itinerant'` (default) | the Berry-phase formula above, with the velocity of `gradient_and_momenta` |
| `'aca'` | the atom-centred moment −μ_B⟨ψ\|**L**_a\|ψ⟩ of the on-site blocks, per atom and per shell |
| `'modern'` | `'aca'` + `'itinerant'` |

- **Why two parts.** The position operator of a basis of atomic orbitals is the orbital centre plus the position
  inside the atom. The velocity ∂H/∂**k** of the orbital centres carries the circulation between atoms, the itinerant
  part. The circulation inside each atom is the angular momentum of the on-site blocks, **L** = **J** − **S** of
  `orbital_operator`. That is the atom-centred approximation (ACA) of all-electron codes, which restrict it to a
  muffin-tin sphere. The sum is the orbital magnetization (Nikolaev and Solovyev, PRB 89, 064428 (2014); the form of
  `orbit_spin_splitting`).
- **No dipoles in `'modern'`.** The position dipoles of internal projections (the default of `gradient_and_momenta`)
  add the intra-atomic position to the velocity. In the truncated basis they then carry part of the atomic
  circulation, through p–d intermediate states, and adding ⟨**L**⟩ counts it twice. `'modern'` raises unless
  `gradient_and_momenta(position_dipoles=False)` was used (`attr['velocity_dipoles']`).
- **`inter_site=True`** (6 Dec 2026) replaces the on-site **L** of the atomic orbitals with the angular momentum of
  PAOFLOW's Löwdin orbitals about their centres, Λ = ½⟨ω_i|(**r** − **τ**_i)×**p** + (**r** − **τ**_j)×**p**|ω_j⟩, for
  orbitals of the same atom and of different atoms (`hamiltonian/orbital_angular_momentum.py`). It comes from two-centre
  tables of the atomic orbitals: the overlap S and the momentum **P** = i∇_**d**S, computed like the position dipoles but
  with the Bessel transforms ∓qJ_l(q) of the gradient. At every k,
  Λ^bra = S^(−1/2) L S^(1/2) + ε_γαβ W_α P_β S^(−1/2), with W = S^(−1/2)τ̂ − τ̂S^(−1/2) − i∂_k S^(−1/2), and Λ is the
  Hermitian part. The 'aca' column then holds the dressed on-site part, the same-atom blocks of Λ averaged over k; the
  rest is written as an extra 'inter-site' column. The option needs norm-conserving pseudopotentials, a DFT projection
  basis and no `sphere_radius`. For S = 1, Λ is exactly the **L** = **J** − **S** of `orbital_operator`: bcc Fe gives
  1e-12.
- **What the inter-site part gives for bcc Fe** (12³ nscf → 64³, `validation/orbital_magnetization_Fe_2026-12-05`):
  dressed on-site 0.0510 μ_B against 0.0515 for the atomic orbitals, inter-site −0.0060 μ_B (antiparallel).
  - The inter-site value is the same from 12³ to 64³ and changes by less than 1e-6 with the table parameters.
  - `'modern'` then gives 0.0564 μ_B instead of 0.0628, so it moves away from Wannier90's `postw90` morb (0.0725; Lopez
    et al., PRB 85, 014435 (2012)) and Hanke's 0.069.
  - Over ±3 eV the inter-site part has the shape of the gap to Wannier90 with the opposite sign (correlation −0.94).
  - The position dipoles in the itinerant velocity add +0.019 μ_B at E_F, with the shape of the gap (+0.85). That
    increment contains the cross terms between the orbital-centre velocity and the intra-atomic dipoles, and the part of
    the atomic circulation that the truncated basis carries (see "No dipoles in `'modern'`" above). The cross terms are
    the likely remainder; they are not computed separately.
- **`sphere_radius`** (bohr, or a dict per species) weights each shell's on-site **L** with the fraction of its radial
  density ∫₀^R R²r²dr inside the sphere, to mimic the muffin-tin ACA. The terms between shells of equal l are
  dropped in that case. Without it, the whole on-site block of each atom counts.
- **Output.** `<fname>.dat` has μ, then the method's total, the ACA, Σ f **m** and Σ w **Ω** (three columns each),
  and with `inter_site` the inter-site part.
  `<fname>_aca_shells.dat` has the blocks, every (atom, shell) and then every atom. The arrays are in
  `arrays['orbital_magnetization_parts']`.
- **Sign.** The moments are those of an electron. In a ferromagnet, compare with the physical spin moment
  −μ_B⟨**σ**⟩. QE prints ⟨**σ**⟩ as the "total magnetization", so for QE's +z the physical moments point along −z.
- **Sparse runs:** `'itinerant'` only (the mesh pass does not keep the eigenvectors).
- **Irreducible-wedge nscf.** Use `projectability(k_weights=True)` with `pao_hamiltonian(expand_wedge=True)`, or
  `PAOFLOW(unfold_kpoints=True)`. With the default plain mean over the stored k-points, the wedge gets a different band
  count and 'auto' shift than the full grid. For bcc Fe (12³, 163 instead of 1728 k-points, magnetic group 4/mm'm') both
  routes reproduce the full-grid H(R) to 1e-7 eV and M(μ) to 1e-5 μ_B; the default shift moves M at E_F by 4e-4 μ_B.
  The Σ f **m** / Σ w **Ω** split depends on the shifted states and on the grid, only their sum is converged.

### What is not included

- **No self-consistent response of the density in `magnetic_field`.** The Zeeman term on a DFT Hamiltonian gives the
  bare Pauli and Van Vleck response. The exchange-correlation (Stoner) enhancement, a factor 2.5–7 in Pt and Pd, comes
  from `self_consistent_spin` and `spin_susceptibility`: see [the spin response](spin-response.md).
- **Interpolation artefact.** The zero-padding interpolation of an even `HRs` grid splits Kramers pairs off the grid
  points by a few meV (5 meV in Pt). That is more than any laboratory Zeeman energy, so use grid points or the
  Wigner–Seitz sums for g-factors.
- **Aliased boundary block.** On an even grid, the `HRs` block at N/2 aliases ±N/2. It takes the Peierls phase of
  R = −N/2. Model hopping lists leave that block empty.

## Spin splitting of quantum-oscillation orbits

Added on 21 November 2026 (`orbit_spin_splitting`, `topology/orbit_spin_splitting.py`), for the NbSn2
quantum-oscillation study. A finite field in `magnetic_field` followed by `fermi_surface` and `pyskeaf` gives the
frequencies of the two spin-split sheets. That route carries only the on-site terms (spin and atomic **L**), and it
needs one Hamiltonian per field direction. `orbit_spin_splitting` works from the zero-field `HRs` and a pyskeaf
orbit-outline file (`pyskeaf(..., verbose=True)`). For every orbit it follows the Kramers pair around the contour,
with the Zeeman matrix of the pair:
- spin, g_s **S**·n̂;
- atomic orbital moment, **L**·n̂;
- itinerant (Bloch) orbital moment of the pair, the non-Abelian form of `orbital_moment`, with the velocity of the
  atomic gauge on the orbital centres. It has no intra-atomic dipoles, so nothing is counted twice with **L**.

It returns the cyclotron mass and g\*m\*/m_e at each level (`spin`, `spin_atomic`, `total`), in two forms:
- adiabatic: the local splitting accumulated in cyclotron time, which is what the finite-field areas measure;
- propagator: from the eigenphases of the path-ordered propagator, which adds the non-Abelian Berry transport of the
  pair (Mikitik–Sharlai; Alexandradinata–Glazman).

The spin factor is R_s = cos(π g\*m\*/2m_e). The propagator phase is known only modulo 2π and sign. It is unfolded to
the branch nearest the adiabatic one; |R_s| needs no unfolding.

## Validation

| check | result |
|---|---|
| `orbit_spin_splitting`, spinor s band (cubic) | g\* = g_s to 10⁻⁹ at every level, m\* = ħ²/2ta² to 0.5 %, the Newton steps put the contour on the energy surface to 10⁻⁸ eV |
| `orbit_spin_splitting`, Pt (fully relativistic, standard basis, 8³) | spin + **L** adiabatic g\* equals the finite-field g\* (30 T, pyskeaf on the split sheets): 2.48 vs 2.48 (2097 T hole orbit), 2.75 vs 2.73 (29.2 kT); the Bloch moment adds +4 % and +34 % to g\*m\* |
| Landé g_J of p and d spin-orbit multiplets, along z and an oblique axis | exact: 5×10⁻¹² eV at 0.1 T (the test asserts 10⁻¹⁰) |
| `Sj` of fully relativistic runs (Pt) | spin algebra to 10⁻¹⁶; H(**R**) time-reversal invariant to 2×10⁻¹¹ eV with Θ = e^{−iπJ_y}(−1)^l K |
| bcc Fe (fully relativistic), 12³ grid | spin moment 2.194 μ_B, orbital 0.0564 μ_B, parallel |
| square lattice, 1/3 flux per plaquette along +z | H(**k**) equals the Harper matrix to 7×10⁻¹⁶; Hofstadter Chern numbers (1, −2, 1) with C = (1/2π)∫Ω, Ω = ∇×𝒜, 𝒜 = i⟨u\|∇u⟩ (the Kubo curvature of `berry_phase`); the lattice plaquette sum of Fukui–Hatsugai–Suzuki, (1/2π)Σ arg ∏⟨u\|u′⟩, is −C: (−1, 2, −1) |
| six-site ring | levels 2t cos(2π(ℓ + Φ/Φ₀)/6) to 10⁻¹²; ℓ = +1 rises in B along +z |
| graphene ribbon, 32 cells, 1/150 flux quanta per cell | n = 1 Landau level 0.6 % below √2 ħv_F/l_B (64 cells, 1/600: 0.1 %; the 0.4 % quoted before came from the 1 % histogram bins of the test) |
| gapped graphene | m(K) = (ħv_F)²/Δ (2.9798 μ_B), equal in both bands, reversed at K′ |
| ring, Bloch formula against Peierls | m_n = −∂E_n/∂B for every state, to all digits |
| Haldane model, Středa | dM/dμ in the gap equals g·ΔN·Ω/(Φ₀μ_B), with ΔN = −1 counted in an 8-cell Peierls supercell |
| MoS2 three-band model | exciton valley g = −3.19: atomic part −4.00, Bloch part +0.81 (measured: about −4) |

## Defects fixed

1. **`add_external_fields` re-applied stored fields.** Every call re-applied the fields stored by earlier calls: a
   Zeeman term followed by a Hubbard-only call doubled the splitting. Each call now applies only its own fields; the
   arrays `Efield`, `Bfield` and `HubbardU` hold the totals. It also builds `Sj` when missing, rejects
   spin-degenerate runs with a clear message, and treats `nspin = 2` as ∓B_z/2.
2. **Non-Hermitian ad hoc spin-orbit kernels.** `soc_d_spd` and `soc_d_ssppd` set only the upper triangle of part of
   the d block, at every quantization axis; `soc_d_sspd` did the same off the z axis.
   - The upper triangle was right, so PAOFLOW's upper-triangle eigensolvers (bands, eigenvectors) were never
     affected. The example07 references are unchanged.
   - Every routine that uses the whole matrix saw a non-Hermitian H: numpy's default eigensolvers, Green's functions,
     products with H. That covers nonlinear optics, coupled response, `find_weyl_points`, `mirror_chern_number`, NEGF
     transport, ARPES and electron-phonon.
   - `soc_p_ps` was Hermitian but not L·S off the z axis.
   - All four now place the generic L·S block, `_shell_soc_block`. It is equal to the independent `soc_d_spds` and to
     every p kernel.
   - **Sign of L_x and L_y (fixed 16 Dec 2026).** The matrices of the kernels and of the scalar and ad hoc `Lj`
     (`build_L_from_orb`) were written for harmonics with p_x ∝ +x, p_y ∝ +y. PAOFLOW's orbitals are Quantum
     ESPRESSO's, with an extra −1 on odd |m| (`calc_ylmg`, `pao_orbital_signs`). L_x and L_y therefore had the
     opposite sign (L_z was right; the f block had a third convention). The L·S spectrum does not depend on it:
     flipping L_x and L_y is a rotation of the spins by π about z. The spin textures do: on GaAs the ad hoc texture
     was the fully relativistic one with S_x, S_y reversed (correlation −0.997), and is now the same
     (+0.997 in every component; `validation/orbital_sphere_operator_2026-12-15`). `_angular_momentum_matrices`
     now applies the orbital signs, every hand-written kernel places the generic block, and `build_L_from_orb`
     reads the same matrices. Unchanged: bands, DOS, S_z observables (spin Hall σ^z), the example07 references.
     Changed: in-plane spin and orbital textures, the orbital Edelstein response, x/y orbital Hall components and
     the orbital Zeeman term of a transverse field in scalar and ad hoc runs, and the spin off-diagonal blocks of
     a written ad hoc Hamiltonian.
3. **`doubling_Hamiltonian` and model positions.**
   - The replica of a model's `tau` (alat units) was shifted in bohr.
   - `Dnm` was extended block-diagonally, zero between the replicas. The D_nm velocity term then had a band-diagonal
     part, up to 2.3 eV·bohr against a scale of 4.65 in doubled gapped graphene. That spoiled band velocities, and
     everything built on them, in doubled cells.
   - `Dnm` is now [[D, D − Δ], [D + Δ, D]], with Δ the replica's offset. The replica's `tau` is shifted in its own
     units, and the orbital centres are stored in `orbital_centres`.
   - The sparse kernel `sparse/doubling.double_axis` had copied the old convention and was corrected the same way.
4. **Orbital centres.** `hamiltonian/orbital_centres.orbital_centres_bohr` serves the electric field, the Zak phase
   and the Peierls phases. Its sources, in order: the stored `orbital_centres`, the projection basis, `tau` per
   orbital, then `tau` per atom with the orbital counts. The model loaders mark their `tau` with
   `tau_units = 'alat'`.

## Code map

| file | content |
|---|---|
| `hamiltonian/magnetic_field.py` | `spinor_basis`, `onsite_magnetic_field`, the constants |
| `hamiltonian/peierls.py` | `flux_quanta_per_cell`, `peierls_phases` |
| `hamiltonian/orbital_centres.py` | `orbital_centres_bohr` |
| `hamiltonian/add_ext_field.py` | electric field, exchange-like Zeeman, Hubbard corrections |
| `response/orbital_moment.py` | `moment_and_curvature`, `magnetization_density` |
| `topology/orbit_spin_splitting.py` | `orbit_spin_splitting`, `pair_orbital_moment`, `read_orbit_outlines` |
| `agentic/orbital_magnetization/` | `MagnetizationModel`, `measurements`, `occupied_spin_moment`, `atom_spin_moments`, `write_run_record`: the library of the agentic workflow in the repository folder `agentic/orbital_magnetization/` ([agentic orbital magnetization](agentic-orbital-magnetization.md)) |
| `hamiltonian/do_spin_orbit.py` | the ad hoc L·S kernels (`_placed_shell_block`) |
| `hamiltonian/do_doubling.py`, `sparse/doubling.py` | supercells (`Dnm`, `tau`, `orbital_centres`) |
