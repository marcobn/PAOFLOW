# Orbital magnetization workflow: playbook for the agent

This is the operating manual for an AI agent (or a person) who computes the **orbital magnetization** of a magnetic crystal with PAOFLOW, converges it, and compares it with **measurements and published calculations**. The theory is the modern theory in the basis of pseudo-atomic orbitals: an atom-centred part −μ_B⟨**L**⟩ plus an itinerant (Berry-phase) part, with an optional inter-site angular momentum (`docs/internals/magnetic-fields.md`). The measurements are the gyromagnetic ratio g′, the ferromagnetic-resonance g, the XMCD sum rules, the saturation magnetization and, for Chern insulators, the Středa slope. The prototype is bcc Fe, fully relativistic PBE and PBE+U, from the validation campaign `validation/orbital_magnetization_Fe_2026-12-05` and its tutorial run kit `validation/orbital_magnetization_tutorial/fe_campaign`.

The tooling is `PAOFLOW.agentic.orbital_magnetization` (`MagnetizationModel`, `measurements`, the run helpers) over PAOFLOW's `orbital_magnetization`. Experimental data in any form go through the shared toolkit `PAOFLOW.agentic.thermo_optics`. A study has these scripts, each started from `templates/`:

| Script | Reads | Writes |
|---|---|---|
| `runs/<case>/om_driver.py` (from `templates/om_driver_template.py`) | the nscf save (read-only), the basis | `runs/<case>/output_<label>/om_*.dat`, `om_run.json` |
| `digitize_sources.py` (from `agentic/thermo_optics/templates/digitize_template.py`) | the sources | `data/<source>.csv`, `checks/*_overlay.png` |
| `analysis.py` | `data/*.csv` + the output folders (read-only) | `tables/summary.csv`, `tables/convergence.csv`, `tables/checks.csv`, `data/model_values.csv`, `tables/metrics.csv`, `tables/summary.md` |
| `plot_figures.py` | the output folders and CSV files only | `figures/*.pdf` + `*.png` |

```python
from PAOFLOW.agentic.orbital_magnetization import MagnetizationModel, convergence_table
from PAOFLOW.agentic.orbital_magnetization import measurements as ms
from PAOFLOW.agentic.orbital_magnetization import read_pw_magnetization
from PAOFLOW.agentic.thermo_optics import digitize as dg, ingest, metrics as mt
from PAOFLOW.agentic.thermo_optics.datasets import make_dataset, write_dataset, read_dataset
```

Read `LESSONS_LEARNED.md` once before starting.

## What is computed and what it goes with

| quantity | where | what it is | compare with |
|---|---|---|---|
| **modern, atomic L** | `om_modern.dat`, total | atom-centred −μ_B⟨**L**⟩ of the on-site blocks + itinerant part | g′ and FMR g (as μ_L/μ_S); M_s − μ_S; modern-theory results of other codes |
| **ACA** (whole orbitals) | `om_modern.dat`, ACA column; `_aca_shells.dat` per atom and shell | the atom-centred approximation | XMCD of the element (its shell at the edge, `atom_ratio`) |
| **ACA in spheres** | `om_aca_R<r>.dat` | the ACA weighted by the radial density inside spheres of radius r | the muffin-tin ACA of all-electron codes (FLEUR, ...), same radius |
| **modern, Löwdin Λ** | `om_lowdin.dat` | the angular momentum of the Löwdin orbitals: dressed on-site + inter-site, + itinerant | the same as the modern total; its distance from it is the error of the decomposition |
| inter-site part | `om_lowdin.dat`, last column | Λ minus its same-atom blocks | not measured alone |
| itinerant part | Σ f **m** + Σ w **Ω** | Berry-phase part with the velocity of the orbital centres | not measured alone; for a tight-binding model it is the whole M |
| Σ f **m**, Σ w **Ω** | separate columns | the two terms of the itinerant part | **never**: each diverges at near-degeneracies, only their sum converges |
| spin moment | `om_run.json`: `spin_sigma` (cell), `atom_spin_sigma` (Löwdin, per atom) | ⟨**σ**⟩ of the occupied states at the same level, same grid | the denominator of every μ_L/μ_S; M_s with the orbital part |
| Středa slope | `MagnetizationModel.streda` | dM/dμ in a gap = g (e/h) C A_c | the Chern number (Berry curvature integral, QAH plateau) |

All values in μ_B per cell from the files; the adapter reads them at the charge-neutral level of the run's own bands and orients them along the physical spin moment −μ_B⟨**σ**⟩ (positive = parallel). Quote per atom or per formula unit, said explicitly.

## The model pipeline

| step | what | cost (bcc Fe, Mac Studio) |
|---|---|---|
| `pw.x` scf | fully relativistic norm-conserving pseudopotentials with the semicore states (PseudoDojo `nc-fr-04`), `noncolin = .true.`, `lspinorb = .true.`, starting magnetization and its direction (`angle1`, `angle2`), cold smearing; the spin-orbit coupling must be in the self-consistent Hamiltonian | 24³: 2 min on 16 ranks |
| keep the scf charge density | copy `<prefix>.save` before the nscf overwrites it (`scf.save`) | — |
| `pw.x` nscf | uniform grid; the irreducible wedge is enough (PAOFLOW unfolds it with the magnetic point group, antiunitary operations included); `nbnd` ≥ spinor orbitals + 10–20 %; `diagonalization = 'cg'` | 12³ wedge (163 k): 0.5 min; full grid 5 min, 3 GB |
| `paoflow-genbasis-ps --pseudo <upf> --out BASIS_PS` | the PAO radial functions of the pseudopotential (default extended preset); the driver takes the `standard` configuration (3s 3p 3d 4s 4p 4d 5s for a 3d metal, 38 spinor orbitals) | seconds |
| `om_driver.py` | `projections` → `projectability(pthr=0.95, k_weights=True)` → `pao_hamiltonian(expand_wedge=True)` → `spin_operator` → `interpolated_hamiltonian(NFFT)` → `pao_eigh` → `gradient_and_momenta(position_dipoles=False)` → `charge_neutral_fermi_level(temperature=0)` (the bands of the run) → `occupied_spin_moment`, `atom_spin_moments` → `orbital_magnetization` modern / ACA in spheres / modern with `inter_site=True` → `write_run_record` | 12³ → 32³: 49 s on 8 ranks (1.6 GB on the largest rank; PAOFLOW estimates 9 GB of arrays in all); 12³ → 64³: 3.5 min on 16 ranks |
| PBE+U | the same inputs plus a `HUBBARD {ortho-atomic}` card with `U` and `J` (Liechtenstein form, FLL) | scf 2 min, nscf 5 min (CG) |

`MagnetizationModel(output_dir)` opens an output folder read-only; `describe()` prints the run record (level, spins, cell, settings) and every curve at the Fermi level along the spin moment. New runs go to new `output_<label>` folders, never into an existing one.

- **Ultrasoft / PAW pseudopotentials**: the projections use the augmented metric, but `inter_site=True` needs norm conservation. Set `INTER_SITE = False` and say so.
- **Collinear functionals without a noncollinear implementation** (r2SCAN in pw.x 7.5): a collinear run with PAOFLOW's ad hoc spin-orbit coupling (`adhoc_spin_orbit`, λ fitted to the FR bands). Report ratios to PBE within the same protocol (`LESSONS_LEARNED.md` #14).
- **Tight-binding models and Chern insulators**: `PAOFLOW(model=...)` → `interpolated_hamiltonian` → `pao_eigh` → `gradient_and_momenta()` → `orbital_magnetization(method='itinerant')` (point orbitals: the itinerant part is the whole M) → `write_run_record(p, out, p.charge_neutral_fermi_level(temperature=0), None)` → `MagnetizationModel(out).streda(window)`.
- **`paoflow-gen` property `orbital_magnetization`** (and PAOFLOW Studio) writes a `main.py` with one method and M at the DFT Fermi level, without the spin moment: a quick look, not the study.

---

## 0. Operating rules (always)

1. **Read-only inputs**: saves, validation folders, other studies' runs.
2. **Ask before compute** above ~10 min of CPU, with the cost: scf + nscf + PAOFLOW per grid and per U, J point. A 64³ interpolation of a 38-orbital spinor basis takes several GB. Follow the machine's rules (ranks, memory, one heavy job at a time).
3. **Settings on every computed number**: functional (with U, J, projectors), pseudopotential, magnetization direction, scf and nscf grids, interpolation grid, basis and threshold, the Fermi level (its shift from the DFT one), temperature, the decomposition (modern / ACA / sphere radius / Löwdin Λ) and the sign convention.
4. **Sign convention**: positive = parallel to the physical spin moment −μ_B⟨**σ**⟩. PAOFLOW writes the electron's moments, and QE prints ⟨**σ**⟩ as the "total magnetization"; `MagnetizationModel` orients both.
5. **Only physical parts**: the total, the ACA, the inter-site part, the itinerant part. Never Σ f **m** or Σ w **Ω** alone.
6. **Converge the total and the ACA**, at the charge-neutral level of the run's own bands (`charge_neutral_fermi_level` after `pao_eigh`), to the precision the comparison needs (bcc Fe: 10⁻³ μ_B at 12³ → 64³).
7. **Compare the measured quantity with its counterpart** (the map of Stage 1); where the experiment gives a ratio, compare ratios μ_L/μ_S, and also in the measured variable (the g′ the model predicts).
8. **Provenance on every experimental number**: the source's own uncertainty, the temperature, the method, the sample; μ_L needs the saturation moment at the same temperature.
9. **A baseline with every metric**: a second measurement, a published calculation at the same level of theory *with its decomposition* (Wannier90 morb, FLEUR modern / muffin-tin ACA), the PBE value when judging PBE+U. Agreement with another code is not a validation.
10. **Symmetry first**: the magnetic point group fixes which components of **M** may be non-zero; the transverse components of the run (`transverse`) are its numerical error bar.
11. **Never lower the projectability threshold** below 0.95; extend the basis instead.
12. **Correct yourself explicitly.**
13. **PAOFLOW conventions**: Python arguments, no config files; library changes with tests and NumPy docstrings.

---

## Stage overview

| Stage | Goal | Tools | Output |
|---|---|---|---|
| 0 | Intake: system, magnetic order, question, existing runs, sources, machine, budget | `describe()`, `read_pw_magnetization`, `ingest.pdf_inventory` | inventory |
| 1 | Physics map and plan | magnetic point group, the measurement map, cost | `PLAN.md` |
| 2 | DFT runs and the magnetic ground state | pw.x scf / nscf, `read_pw_magnetization` | `runs/<case>/`, ground-state table |
| 3 | PAOFLOW run and its checks | `om_driver.py`, `MagnetizationModel` (`closure`, `transverse`, spins) | `output_<label>/`, `tables/checks.csv` |
| 4 | Convergence | `convergence_table` | `tables/convergence.csv` |
| 5 | Data → canonical datasets | thermo-optics `ingest`, `digitize`, `datasets` | `data/*.csv`, `checks/` |
| 6 | Comparison with baselines | `measurements`, `ratio`, `atom_ratio`, `metrics` | `data/model_values.csv`, `tables/metrics.csv` |
| 7 | Diagnosis and beyond PBE | decision tree; PBE+U J scan, functionals | ranked causes, run proposals |
| 8 | Figures and report | `plotting`, `templates/report_template.md` | `figures/`, `REPORT.md` |

## Stage 0: intake

1. **System**: structure, magnetic order (ferro-, ferri-, antiferromagnet with a net moment, Chern insulator, model), the magnetization direction (the easy axis, or several), what is known experimentally (spin moment, T_C).
2. **Existing runs**: open them (`MagnetizationModel(...).describe()`), read the scf output (`read_pw_magnetization`): functional, pseudopotentials, grids, the code version. Runs older than the fixes in `LESSONS_LEARNED.md` (#8, #9, #13) are suspect.
3. **Sources**: per file, the quantity (g′, g, an XMCD ratio, μ_L, M_s, a curve of a published calculation), its temperature, method, sample, and the uncertainty the source quotes.
4. **Audience, deliverable, budget.** Report the inventory and the questions before planning runs.

## Stage 1: physics map and plan

- **Is there an M?** It needs broken time-reversal symmetry and spin-orbit coupling: a collinear magnet without spin-orbit coupling, or a spin-degenerate save, has M = 0 (`paoflow-gen` warns). Write down the magnetic point group with the magnetization direction and the components of **M** it allows.
- **The measurement map**, one row per comparison:

| measurement | what it measures | computed counterpart | tools and caveats |
|---|---|---|---|
| Einstein–de Haas / Barnett g′ | total moment over total angular momentum | μ_L/μ_S of the modern total | `ms.ratio_from_gyromagnetic(g′, δg′)`; the predicted g′ `ms.gyromagnetic_from_ratio`; needs no saturation moment |
| FMR spectroscopic g | total moment over spin angular momentum | μ_L/μ_S of the modern total | `ms.ratio_from_spectroscopic_g`; with a g′ of the same sample, `ms.kittel_van_vleck_sum` ≈ 1 checks the pair (Fe: 1.009) |
| XMCD sum rules | m_L/m_S of the absorbing element's shell | `atom_ratio(name, atom, block)` of the ACA (that atom's shell, its own spin) | atom-projected; the ratio does not need the number of holes; the spin sum rule carries the magnetic dipole term |
| saturation magnetization M_t | μ_S + μ_L per atom or formula unit | spin + modern total | `ms.split_total_moment(M_t, r)` with the ratio at the same temperature |
| polarized neutrons (form factor) | the orbital part in the dipole approximation | ACA | assumptions of the fit |
| Středa / quantum anomalous Hall | dM/dμ = g (e/h) C A_c in a gap | `streda(window, cell_area_bohr2, spin_factor)` | 2D (or per layer); C per spin channel |
| published calculations | — | the same decomposition | Wannier90's LC/IC are not ACA/itinerant; a muffin-tin ACA goes with `om_aca_R<r>` |

- **Plan the runs**: pseudopotentials (FR, norm-conserving), basis, scf and nscf grids, interpolation grids for the convergence, U and J values (a scan, not a single literature value), the temperature, the cost. Write `PLAN.md` and confirm with the user before Stage 2.

## Stage 2: DFT runs and the magnetic ground state

- Inputs from the Fe kit (`validation/orbital_magnetization_tutorial/fe_campaign/pbe`): structure and species changed, inequivalent spins as separate species, direction by `angle1`/`angle2`.
- **Check the ground state** in the scf output before the nscf: `read_pw_magnetization(scf.out)` (total and absolute magnetization), the moment of every site, the energy against other orders if in doubt. A run in another magnetic state gives another orbital moment.
- Copy the scf save, run the nscf (wedge, CG), check that it converged at every k-point.

## Stage 3: PAOFLOW run and its checks

Copy `templates/om_driver_template.py` to `runs/<case>/om_driver.py`, fill the paths and `SETTINGS`, choose the first `NFFT` (32³ for a 3d metal), run it into a new output folder. Then, in `tables/checks.csv`:

| check | how | pass |
|---|---|---|
| projectability | the projectability vector in the log | every band up to a few eV above E_F above 0.95 |
| PAO vs DFT bands | at the nscf k-points or along a path | meV, up to the shift |
| spin | ⟨σ⟩ of `om_run.json` against `read_pw_magnetization` (2 decimals) | equal to 0.01 (Fe: 2.3316 vs 2.32) |
| Fermi level | `fermi_level_ev` of the record | a few meV to tens of meV below or above the DFT one (Fe −16 meV); for an insulator mid-gap |
| closure | `MagnetizationModel.closure(name)` | round-off (10⁻¹²) |
| transverse | `transverse(name)` against the value | ≪ the value; T = 0 noise at near-degeneracies (Fe 64³: 1.2×10⁻³ at most, 300 K 1.3×10⁻⁴) |
| inter-site operator | log line `inter-site L: max |L(S = 1) - Lj|` | 10⁻¹² |
| atom spins | Σ of `atom_spin_sigma` against `spin_sigma` | exact |

## Stage 4: convergence

- Interpolation grids at a fixed nscf grid (32³ → 48³ → 64³), then a denser nscf (16³) at one of them; `convergence_table({label: MagnetizationModel(path)}, 'om_modern', parts=('total', 'aca', 'itinerant'))` and the same for `om_lowdin`.
- At T = 0 the curve of a metal steps from one k-point state to the next: at 32³ the Fe modern M changes by 0.005 μ_B between μ − E_F = −0.02 and −0.01 eV. Converge the value at E_F on denser grids, or compare with a 300 K run (`TEMPERATURE = 300`; it changes Fe by < 1 %).
- bcc Fe, modern / ACA (μ_B): 12³ → 32³ 0.0637 / 0.0513; → 48³ 0.0635 / 0.0516; → 64³ 0.0628 / 0.0515; 16³ → 48³ 0.0638 / 0.0515. Σ f **m** moved from −0.055 to −0.022 over the same grids.

## Stage 5: data

Stage 2 of the thermo-optics playbook for the forms (tables, text, vector PDFs, scans). Canonical quantities:

| quantity | x, x_unit | y, y_unit | conditions keys |
|---|---|---|---|
| `gyromagnetic_ratio` | `temperature`, `K` | g′, `1` | `method` (Einstein-de Haas, Barnett), `sample`, `analysis` (who converted it) |
| `spectroscopic_g` | `temperature`, `K` | g, `1` | `method=FMR`, `frequency_ghz`, `sample` |
| `orbital_to_spin_ratio` | `temperature`, `K` | μ_L/μ_S, `1` | `method` (XMCD sum rules, from g′), `element`, `edge`, `shell` |
| `orbital_moment`, `spin_moment`, `saturation_moment` | `temperature`, `K` | `mu_B/atom` or `mu_B/f.u.` | `method`, `element`, `normalisation` |
| `orbital_magnetization_curve` | `chemical_potential`, `eV` | `mu_B/atom` | `code`, `decomposition` (modern, ACA muffin tin r, LC, IC), `functional`, `sign` |

Published calculations are `provenance='calculated'` with code, functional, decomposition and grid in `conditions`. Experimental numbers keep the source's uncertainty in `y_rel_uncertainty`; a value converted by a later paper (a g′ turned into μ_L) records both papers.

## Stage 6: comparison with baselines

- **Ratios first**: model μ_L/μ_S (modern atomic L, modern Λ, ACA; `ratio`) against the measured ratio ± its uncertainty; the same in the measured variable (`ms.gyromagnetic_from_ratio`, `ms.spectroscopic_g_from_ratio`).
- **Element ratios**: `atom_ratio(name, atom, block)` against XMCD of that element.
- **Absolute μ_L** only with M_t at the temperature of the ratio (`ms.split_total_moment`); the spin moment of PBE is itself off (Fe: 2.32 against 2.08 at 300 K).
- **Curves** of published calculations: `mt.curve_deviation` over ±1.5 and ±3 eV, against the same decomposition.
- One row per comparison in `tables/metrics.csv`: `comparison`, `model_quantity`, `model_value`, `experiment_value`, `experiment_uncertainty`, `relative_deviation`, `baseline`, `baseline_value`, `numerical_error` (convergence + transverse + Löwdin spread), `note`. Write every model value used to `data/model_values.csv`.

## Stage 7: diagnosis and beyond PBE

Cheap checks first (decision tree): the convergence and the Fermi level, the sign, the decomposition (Λ vs atomic L, sphere vs whole orbital), the quantity compared. Then the physics outside semilocal DFT:

- **Orbital polarization.** PBE misses Hund's second rule; in 3d ferromagnets μ_L comes out at 50–70 % of the measurement, whatever the code. The cheapest remedy is PBE+U with Hund's J in the Liechtenstein form (`HUBBARD {ortho-atomic}`, `U` and `J`; FLL double counting): Fe with U = 1.15, J = 0.97 eV gives μ_L/μ_S 0.042 against 0.044. Treat U and J as parameters: scan J at fixed U − J (μ_L of Fe changes by ~0.04 μ_B per eV of J) and report the scan, not a tuned value. Dudarev's U_eff alone (no J) has no orbital dependence.
- **Meta-GGA**: r2SCAN overmagnetizes Fe (2.72 μ_B) and lowers μ_L by 25 %; at the PBE spin moment (fixed spin moment) the reduction is about a third of that. It does not fix μ_L.
- **Alloys**: a rigid band does not follow the Slater–Pauling spin moment; compute the ordered alloy.
- **Outside the model**: spin waves and thermal disorder (experiments at 300 K, calculations at T = 0: compare ratios), the core orbital moment, the lattice constant.

Propose runs as `SETTINGS` + `NFFT` + inputs, with their cost.

## Stage 8: figures and report

- `templates/plot_template.py`: (a) M(μ) along the spin moment for the decompositions, E_F marked, the experimental μ_L as a band; (b) μ_L/μ_S of every decomposition and functional against the measured ratios with their error bars; (c) convergence. One axis per panel, sign convention in the caption, per atom or per formula unit stated.
- `templates/report_template.md`: caveat box (functional, U/J, direction, grids, level, sign, decomposition), bottom line, inventory, runs, checks, convergence, comparison per measurement, diagnosis, reproduce.

---

## Decision tree for a discrepancy

```
model - experiment discrepancy
 ├─ same quantity?           -> g' / FMR g go with the modern total ratio; XMCD with the element's ACA ratio;
 │                              mu_L needs M_t at the same T; muffin-tin vs whole-orbital ACA (~10 % in Fe)
 ├─ sign / normalisation?    -> parallel to -mu_B <sigma>; per atom vs per cell vs per formula unit
 ├─ numerics?                -> the level of the run's bands (charge_neutral_fermi_level after pao_eigh), not the DFT level; NFFT and nscf
 │                              convergence on the total; transverse noise; closure; projectability; wedge k weights
 ├─ decomposition?           -> modern with atomic L vs Loewdin Lambda (Fe: 10 %); no position dipoles in 'modern'
 ├─ ground state?            -> spin moment vs experiment; magnetization direction; another magnetic order
 ├─ physics beyond PBE?      -> orbital polarization: PBE+U with J (scan), report the scan
 └─ none                     -> report unexplained, with what was excluded and the run or measurement that would decide
```

## Ask the user at the start

1. The system, its magnetic order and direction, and the question (which number, for whom).
2. Existing runs (scf, nscf, PAOFLOW outputs) and their settings.
3. The sources, with temperature, method, sample and uncertainty.
4. Pseudopotentials and functionals allowed (FR norm-conserving; PBE+U with which U, J range).
5. The machine and the compute budget.
6. The deliverable and its audience.

## Worked example: bcc Fe

`validation/orbital_magnetization_Fe_2026-12-05/README.md` and the tutorial `validation/orbital_magnetization_tutorial/om_tutorial.pdf` (run kit `fe_campaign/`). FR PBE, PseudoDojo `nc-fr-04`, a = 5.4235 bohr, m ∥ z, scf 24³, nscf 12³ wedge, 38 spinor orbitals, 12³ → 64³, at the charge-neutral level (−16 meV):

| μ_B per atom, parallel to the spin | PBE | PBE+U (U 1.15, J 0.97 eV) | experiment |
|---|---|---|---|
| spin moment (PAO) | 2.324 | 2.196 | M_s 2.083 ± 0.023 (300 K) |
| modern, atomic L | 0.0628 | 0.0922 | μ_L 0.0918 ± 0.0033 (Einstein–de Haas, 300 K) |
| ACA (whole orbitals) / in 2.2 bohr spheres | 0.0515 / 0.0470 | 0.0824 / 0.0751 | |
| modern, Löwdin Λ (inter-site part) | 0.0564 (−0.0060) | 0.0835 (−0.0081) | |
| μ_L/μ_S modern | 0.0270 | 0.0420 | 0.0441 ± 0.0012 (g′ = 1.919 ± 0.002) |
| μ_L/μ_S ACA | 0.0222 | 0.0375 | 0.043 (XMCD) |

Experimental values: Reck and Fry, Phys. Rev. 184, 492 (1969) (g′ of Scott; M_t = 2.175 μ_B at 300 K); XMCD of Chen et al., Phys. Rev. Lett. 75, 152 (1995), as quoted by Hajduček et al. (2026). Baselines on the same QE run: Wannier90 `postw90` morb 0.0725; FLEUR (Hanke et al., Phys. Rev. B 94, 121114(R) (2016)) modern 0.0693, muffin-tin ACA 0.0451. The driver template reproduces the 12³ → 32³ values of the campaign (8 Dec 2026): modern 0.063727 (campaign 0.063734), ACA 0.051336, Λ 0.057297 (0.057304), ⟨σ_z⟩ 2.3315 (2.3316), level −16.007 meV (−15.995, the campaign's T = 0 bisection; `charge_neutral_fermi_level` evaluates 0 K at 1 K).
