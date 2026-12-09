# Agentic orbital magnetization: modern theory vs the gyromagnetic ratio, FMR and XMCD

`PAOFLOW.agentic.orbital_magnetization` serves the workflow in `agentic/orbital_magnetization/`: computing, converging
and decomposing the orbital magnetization of [magnetic fields](magnetic-fields.md)
(`orbital_magnetization(method='modern' | 'aca', sphere_radius, inter_site)`) and comparing it with measurements. The
data toolkit is the one of [thermo-optics](thermo-optics.md). The agent playbook, lessons learned, prompts and
templates (a run driver, analysis, figures, a dataset and a report outline) live in `agentic/orbital_magnetization/`.

## Modules

| module | role |
|---|---|
| `model` | `MagnetizationModel(output_dir, fermi_level_ev, spin_sigma, system)`: every `orbital_magnetization` file of a folder, recognised by its first header line (the rule of `PAOFLOW.results`), with its `_aca_shells.dat`, and the run record `om_run.json`. Values at the charge-neutral level, oriented along the physical spin moment: `value`, `vector`, `along`, `ratio`, `atom_ratio` (an atom's block over its own Löwdin spin, the counterpart of XMCD), `shells_at`, `summary`. Checks: `closure` (total = ACA + inter-site + Σ f m + Σ w Ω), `transverse` (components the magnetic point group forbids). `streda` (dM/dμ in a gap and the Chern number per spin channel). `convergence_table` over several runs; `read_curve`, `find_curves` |
| `measurements` | g′ ↔ μ_L/μ_S (`ratio_from_gyromagnetic`, `gyromagnetic_from_ratio`), FMR g ↔ μ_L/μ_S, `kittel_van_vleck_sum`, `orbital_fraction`, `split_total_moment` (μ_S, μ_L from M_t), `magnetization_density` (A/m); g_s = 2 by default, the convention of the gyromagnetic literature |
| `run` | run side, called by the driver: `occupied_spin_moment` (⟨σ⟩ per cell), `atom_spin_moments` (⟨σ⟩ of each atom's Löwdin orbitals, adding up to the total), `write_run_record` / `read_run_record` (`om_run.json`: level, spins, spin factor, cell volume and area, settings), `read_pw_magnetization` (total and absolute magnetization of a pw.x output) |

## Design choices

- **One level for every number.** The driver reads the level from `charge_neutral_fermi_level(temperature=0)` after
  `pao_eigh`, which counts the bands of the run (`E_k`, since 8 Dec 2026), and evaluates the spin moment there too.
  Until then the method counted only bands interpolated by Wigner–Seitz sums, while the magnetization sums over the
  zero-padded bands of `interpolated_hamiltonian`; on an even nscf grid the two differ by meV. For bcc Fe
  (12³ → 32³) the levels are −18.7 and −16.0 meV, and the modern M at E_F differs by 0.0015 μ_B, because the T = 0
  curve of a metal steps between k-point states.
- **The spin moment comes from the same run.** ⟨σ⟩ of the occupied states on the same grid and at the same level is
  the denominator of every ratio μ_L/μ_S; the pw.x value (two decimals) is only a check. The atom spins use the
  block-diagonal structure of `Sj` by atom, so they add up exactly to the total.
- **Sign and orientation are explicit.** PAOFLOW writes the electron's moments, and QE prints ⟨σ⟩. The adapter
  projects on −⟨σ⟩/|⟨σ⟩|, so a positive value is parallel to the physical spin moment; any other direction is an
  argument.
- **Only physical parts.** Σ f m and Σ w Ω are read, but the summary marks them as non-physical: they do not converge
  separately in a metal with spin-orbit coupling.
- **Measurements as ratios.** g′ and FMR g give μ_L/μ_S without the saturation moment. The model is also converted to
  the measured variable (the predicted g′), so a comparison can be stated in either.
- **The driver needs no access to internal arrays.** The template reads like a physics workflow; the array access for
  the level, the spins and the record is in `run`.

## Validation

- **Fe run, end to end.** The driver template on the irreducible-wedge nscf of bcc Fe (12³ → 32³, 8 ranks, 49 s,
  1.6 GB on the largest rank, 8 Dec 2026) reproduces the full-grid values of the Fe campaign
  (`validation/orbital_magnetization_Fe_2026-12-05`), campaign values in brackets:
  - level −16.007 meV (−15.995: the campaign's T = 0 bisection, while `charge_neutral_fermi_level` evaluates 0 K at
    1 K); ⟨σ_z⟩ 2.3315 (2.3316);
  - modern 0.063727 (0.063734), ACA 0.051336, ACA in 2.2 bohr spheres 0.046831;
  - Löwdin Λ 0.057297 (0.057304), inter-site −0.005966 μ_B;
  - M(μ) equal to the full grid to 1.4×10⁻⁵ μ_B over ±3 eV.
- **Fe templates.** The analysis and plotting templates ran on that run and a 12³ → 24³ one. The PBE modern ratio
  0.0273 lies 38 % below the g′ ratio 0.0441 ± 0.0012, and the model predicts g′ = 1.948 against 1.919.

## Tests

`tests/unit/agentic/orbital_magnetization/`:
- the writer's files of bcc Fe (`tests/data/orbital_magnetization`): recognition by header, parts, closure to
  10⁻¹², the whole-atom block equal to the ACA, orientation along the spin moment, the run record, `atom_ratio`;
- the gyromagnetic conversions against Reck and Fry's Fe analysis (g′ = 1.919 ± 0.002 → 0.0441 ± 0.0012;
  μ_L/M_t = 4.22 %; M_t = 2.175 → μ_L 0.0918, μ_S 2.083) and the Kittel–Van Vleck identity;
- the pw.x magnetization (noncollinear and collinear);
- the spin expectation of spinors;
- the atom spins of a two-atom antiferromagnet (±1, summing to zero);
- a Zeeman-split level in 1000 T along x through a real PAOFLOW run: ⟨σ⟩ = (−1, 0, 0), and the level of the bands of
  the run (`charge_neutral_fermi_level` after `pao_eigh`) midway between the partners;
- the Haldane model (36², φ = π/2) through a real `orbital_magnetization.dat`: Středa slope −0.43809 μ_B/eV,
  C = −1.0000, the level mid-gap.
