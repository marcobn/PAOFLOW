# SKEAF agentic workflow: playbook for the agent

This is the operating manual for an AI agent (or a person) interpreting **PAOFLOW pyskeaf / SKEAF** extremal-orbit calculations against **experimental quantum-oscillation data** (dHvA, SdH, torque) for *any* compound. It distils a complete analysis (NbSn2, October–December 2026: first a digitised slide map, then the raw torque sweeps) into stages, decision rules and checks.

The tooling is `PAOFLOW.agentic.qo_analysis`, driven from a PAOFLOW-style analysis script. Paths below are relative to this folder (`PAOFLOW/agentic/skeaf/`). A template is in `templates/analysis_template.py`; a worked example is `../../examples/cases/nbsn2_qo_analysis/main.py`. Each study lives in its own folder `projects/<system>/` (analysis script, canonical CSVs, outputs, reports); calculation folders stay where they are and are only read.

```python
from PAOFLOW.agentic.qo_analysis import QuantumOscillationAnalysis
qo = QuantumOscillationAnalysis(skeaf_dir='output', primitive_cell=..., ...)
qo.fermi_surface_inventory()
...
```

Every method writes its tables, figures and a short report to `output_dir/<step>/` and returns a summary. Read `LESSONS_LEARNED.md` once before starting.

---

## 0. Operating rules (always)

1. **Never overwrite calculation output.** pyskeaf writes fixed file names. New runs go to new folders: `skeaf_rotation(...)` refuses non-empty destinations. If an `output/` folder changes under you, record which run your numbers came from.
2. **Ask before heavy compute.** Ask before new pyskeaf runs, `breakdown_network` (minutes per angle and core), or anything above ~10 min of CPU, and give an estimate. Smoke-test one angle at low `num_interpolation` first.
3. **Every claim is backed by a file.** Quote numbers from method outputs and name the file. Distinguish *measured* (from raw sweeps), *transcribed*, *digitised* and *calculated* numbers. Ask for the raw field sweeps at the start: a digitised map is a fallback, and what was concluded from it is re-checked when the raw data arrive.
4. **A match rate needs a chance baseline; a comparison need not be a match rate.** The methods return log-uniform and angle-shuffled baselines; the latter is stricter. A rate within ~2σ of chance is not evidence, and a rate is never quoted without its baselines. When the angle calibration or the resolution of the measurement cannot support statistics (an uncalibrated angle offset, one rotation plane, no temperature series), the comparison can instead be **qualitative**: the measured peaks over the calculated orbits (direct and network) at the nominal angles, what follows the calculation and what does not, with the limits stated (offset range, plane misorientation, amplitudes). The statistical tests are then kept as internal records. Which kind of comparison a deliverable makes is the user's decision: ask, and say it in the deliverable.
5. **Assign from shape, not from single-angle coincidences.** On a dense multi-sheet Fermi surface a ±5 % window contains a calculated orbit 30–40 % of the time.
6. **Verify before calling something new, missing or fixed.** Compare with the archived previous run before saying "new orbit". Run `single_angle_check` before saying "this band has no orbits".
7. **Correct yourself explicitly.** Add dated correction notes to affected reports; say it in the next message.
8. **Units.** BXSF energies are in Ry. pyskeaf's `fermi_energy` is in eV. BXSF reciprocal vectors are in a.u.⁻¹ without 2π; pyskeaf orbit outlines are in Cartesian Å⁻¹ with 2π. SKEAF frequencies are in kT. F[T] = 10 476 × A[Å⁻²].
9. **Do not tune thresholds to improve agreement.** Justify each from the data, then show the conclusions survive a stricter value (e.g. `min_copies=100`). For a targeted test, write the criteria down before running it.
10. **Mind the audience.** Collaborator deliverables need a provenance caveat box, a how-to-read section per figure, and a request list.
11. **PAOFLOW conventions.** Inputs are Python arguments in the analysis script (no config files). Parallel work goes through `resolve_n_jobs` (the methods already do this). New code comes with fast tests.

---

## Stage overview

| Stage | Goal | Method(s) | Key output |
|---|---|---|---|
| 0 | Intake: inputs, run parameters | `fermi_surface_inventory()` | `inventory/inventory.md` |
| 1 | Geometry: measured directions → SKEAF angles | `field_directions(directions)` | `geometry/geometry.md` |
| 2 | Bands, multiplets, Fermi-surface topology | `fermi_surface_inventory()`, `band_groups()` | groups, missing bands, pieces |
| 3 | Experiment → canonical tables | raw sweeps: project script; `read_experiment(...)`, `digitize_fft_map(...)`, `experiment_data.parse_text_peaks`, `experiment_data.extract_slide_deck` | canonical CSVs, harmonics, validation |
| 4 | Robustness cut | `fermi_surface_inventory()['copy_histogram']` | justified `min_copies` |
| 5 | Single-direction candidates | `direction_analysis()` | candidate tables |
| 6 | Continuous sweep comparison and assignments | `sweep_comparison(...)`; qualitative overlay | overlays, per-angle listing, chance tests |
| 7 | Anisotropy, masses, spin factors | `direction_analysis()`, `mass_enhancement.enhanced_masses`, `spin_splitting(tables)` | verdicts, 1 + λ (measured and calculated), g*, R_s |
| 8 | Validation | `add_reference_run`, `compare_runs`, `fermi_level_scan`, `single_angle_check`, `skeaf_runs.skeaf_rotation` | numerical vs physical |
| 9 | Magnetic breakdown and weak peaks | `breakdown_gaps`, `open_orbit_contacts`, `breakdown_network`, `network_comparison`, `weak_peak_analysis` | contacts, network orbits, mixing tests |
| 10 | Reporting and collaborator package | `collaborator_package(...)` | figures, data, scripts, README |

---

## Stage 0: intake

1. Find the pyskeaf driver (or the call to `paoflow.pyskeaf(...)`). Record `fermi_energy` (eV), `num_interpolation`, `azimuthal`, `polar`, `num_angles`, the tolerances, `allow_wall_orbits`, `verbose` (orbit outlines, needed in Stage 7) and `bands`, plus the BXSF grid (file header).
2. Write the analysis script `projects/<system>/analysis.py` from `templates/analysis_template.py` and run `fermi_surface_inventory()`. Check:
   - **Empty frequency files.** A red flag: run `single_angle_check` (Stage 8) before interpreting.
   - **Angular coverage and grid step.** The grid may not contain exactly 45°.
   - **Other Fermi tokens.** They belong to Fermi-level scans.
   - **Older runs.** Register them with `add_reference_run(...)`.
3. Experimental inputs: list each file and its form (raw sweeps, table, text, image, deck). For decks, use `experiment_data.extract_slide_deck(deck, folder)` and read `slides.md`. If only processed data exist, ask whether the raw sweeps can be had.
4. Report the run parameters and open questions (current run? rotation plane? labels? how was the angle calibrated? statistical or qualitative comparison?).

## Stage 1: geometry

- SKEAF: polar is measured from +z; azimuthal is in the xy-plane from +x, in the BXSF Cartesian frame.
- **Real vs reciprocal.** A field normal to (hkl) uses the reciprocal convention; a field along [hkl] uses the real one. They differ for mixed indices in non-cubic cells (NbSn2 [110]: 29.95° vs 60.05°).
- Give `primitive_cell` (or `scf_file`) and `conventional_from_primitive` for centred cells. The row order matters; check the conventional lengths.
- `field_directions(...)` prints both conventions and flags mismatches. `field_geometry.field_angles_to_direction` converts a rotation angle back to indices. Use it to check labels in the experimental source (NbSn2: "[11y], y ≈ 2.4" at 45° is really [1 1 3.90]).
- Map the measured rotation angle onto the calculation angle with `read_experiment(angle_scale=..., angle_offset=...)`, and confirm the rotation plane with the user.
- **Angle calibration.** A nominal rotation angle can be off by several degrees, and the rotation plane can be tilted. Do not fit the offset to the calculated branches: offset and branch assignment are degenerate, and on a dense spectrum every offset matches at about the chance rate (NbSn2: from −12 to +6° no offset stood out, the largest excess being 2.9σ over ten correlated trials). Bound it from the measurement itself, e.g. the symmetry of the measured map about a high-symmetry axis, and compare at the nominal angles with the bracket stated. Ask the experimentalists for a calibration (a rotation through the axis, or a known reference direction).

## Stage 2: bands, multiplets, topology

- **Bands crossing E_F** that were not computed mean missing sheets; ask for them.
- **Degenerate groups** (`degenerate_groups='auto'`; `band_groups()` returns the band → group map every method uses). With SOC in a centrosymmetric, non-magnetic crystal every band is a Kramers pair: one Fermi surface. Count one band per pair. The residual frequency difference (0.3–4 %) is a numerical error bar. The partners are pseudospin states, not "spin up/down".
- **Fermi-surface pieces** per group (periodic connectivity). The number of frequency rows is the number of **extremal orbits**, not of surfaces. Repeated equal frequencies within one band are symmetry-equivalent orbits at different k.
- With SOC and non-SOC runs, set `parent_bands` (SOC band → SR band).

## Stage 3: experimental data

Everything downstream reads two canonical CSV files (`templates/exp_*_template.csv`). Put the provenance in their `#` header lines.

| Form | Procedure |
|---|---|
| **Raw field sweeps (preferred)** | The library has no reader yet: convert them in a project script and record every choice in the CSV header. Subtract a smooth background in B inside a stated window, interpolate on a uniform 1/B grid, apply a window function (Hann) and FFT. Characterise each sweep first: field step, gaps pruned inside the window (analyse the longest gap-free stretch when gaps cover more than a few % of the 1/B window), and the low-pass limit F ≈ B²/(2ΔB) of the field sampling. Keep peaks above a local-contrast and an amplitude threshold; give `rel_mag` and say whether it is normalised per angle or over the data set. Repeat the FFT in two or three field windows (NbSn2: 5–10, 10–20, 20–41.5 T): the growth with field separates harmonics, breakdown and Dingle damping. |
| Table (CSV, XLSX, paper) | Rename the columns into the schema. Record `observed = no` for peaks looked for but absent. |
| Free text (notes, slide text) | `experiment_data.parse_text_peaks(text)` as a first pass; **check every row** against the source and keep the source line. |
| Image (FFT magnitude vs angle) | Calibrate (two frequency ticks, two angle ticks, colour bar, data range). `digitize_fft_map(...)` samples **only the measured angles**, masks contour lines, validates against the LK rows of the configured directions (aim for a median deviation ≲ 1–2 %), and reports evenly spaced runs (striping). Magnitudes are semi-quantitative. |
| Deck (pptx; PDF via any extractor) | `extract_slide_deck`; LK tables from the slide text, maps from the images. |

**Harmonics before matching.** Flag every peak within ~1.5 % of twice another peak of the same sweep, compare the count with chance, and check in the field windows that the candidates grow with field faster than their parent. Take them out of the matching (they land on calculated orbits by chance) and report them separately.

The continuity of labels across angles is the experimentalists' interpretation. Record inconsistencies (masses differing between measurement days, two datasets for one direction) as questions.

## Stage 4: robustness cut

- Inspect `copy_histogram`. Genuine orbits appear in many supercell copies; wall artefacts in 1–10. At `num_interpolation` ≈ 200–320 the distribution may not be bimodal: paired, smoothly tracking genuine orbits can have 50–90 copies. Justify the cut (NbSn2: 50) and repeat the key steps at 100.
- `merge_fraction` (sheets within a group). Each candidate is compared with the cluster anchor. Use ~0.015 when symmetry-equivalent orbits are close but distinct; a large `spread_pct` means over-merging.
- The `extremum` column marks maxima (curvature < 0) and **minima** (necks); both are extremal orbits. The tips of pockets are not.

## Stage 5: single-direction candidates

`direction_analysis()` gives the sheet table per direction (nearest grid angle), dF/dE (Onsager) and candidates within 5 %. **They are candidates, not results.**

## Stage 6: continuous sweep comparison (decisive)

`sweep_comparison(min_copies=..., assignments=..., colors=..., labels=..., axis_label=...)` writes:
- the overlay;
- the overlay on the experimental image (if digitised);
- `per_angle_listing.txt`, the main reasoning tool;
- the summary with chance baselines.

Procedure:
1. Follow each measured branch across angles. Find a calculated branch of one group with the **same frequency and slope** over several angles, and note the deviation range.
2. Check carrier type, curvature (amplitude) and mass enhancement (Stage 7).
3. Classify: secure / medium / tentative / unexplained. An isolated calculated point that matches at one or two angles is not a branch.
4. Write the assignments CSV (`templates/branch_assignments_template.csv`), including unassigned measured branches, and re-run to label the overlay.
5. If the rate is within ~2σ of chance, say that frequency coincidences prove nothing.

**Qualitative comparison (rule 4).** When the user chooses it, the deliverable is one figure and its discussion, without match rates:
- the measured peaks (marker size ∝ `rel_mag`, harmonics marked apart) over the direct orbits coloured by sheet and over **all** network orbits, drawn light and in tiers of their breakdown amplitude at a reference field (NbSn2: R < 0.005, 0.005–0.05, ≥ 0.05), so that the network does not hide the peaks;
- at the nominal angles, with the offset bracket of Stage 1 in the caption; zoom panels by frequency range; an interactive version if the audience will explore it;
- the discussion: which measured branches follow a calculated one and over which angles, which have no counterpart, what the network adds and what is an artefact (ladders, Stage 9), and the limits (offset, plane, amplitudes, resolution).
`qo_plots.plot_sweep_overlay` and `qo_plots.plot_network_orbits` are the starting points; the tiered figure is built in the project script.

## Stage 7: anisotropy, masses and spin factors

**Anisotropy ratios.** From `direction_analysis()`: same-group candidate pairs ranked by

score = |F₂/F₁ (calc) − F₂/F₁ (exp)| + mean |ΔF|/F + w · mean |ln(m_exp/m_band)|

with the verdicts `anisotropy reproduced`, `uniform offset`, `right sign, wrong magnitude` and `WRONG SIGN`.
- An empty result means no common label; it is not an error.
- A ratio "reproduced" by an isolated calculated point is not a confirmation.
- The measured 1 + λ = m_LK/m_band should be > 1 and cluster for secure branches (NbSn2, October LK masses: 2.1–2.9). LK masses need a temperature series; without it there are no measured masses.

**Calculated mass enhancement.** `mass_enhancement.enhanced_masses(skeaf_dir, fs_coupling, alat_bohr, sym_rots=..., weight='cyclotron')` averages the state-resolved coupling λ_nk along every pyskeaf orbit, m*_LK = m_b (1 + λ_orbit); `write_mass_table` writes it. It needs:
- the orbit outlines (pyskeaf with `verbose=True`);
- `fs_coupling.npz` of a dense-q Eliashberg run with the Fermi-surface coupling (k- and q-grids equal; a Fermi window wider than the smearing widths, which matters with adaptive smearing);
- the crystal rotations (`PAOFLOW.elphon.elph_bloch.read_nscf(save)['s_cryst']`) to unfold the irreducible states.
`weight='cyclotron'` (1/|v⊥|, exact) also gives a band mass to check against pyskeaf's ∂A/∂ε; `'arclength'` is the quick default. Compare 1 + λ_orbit with the measured m_LK/m_band branch by branch, and λ_orbit with the isotropic λ of the same run.

**Spin factors.** The PAOFLOW method `paoflow.orbit_spin_splitting(outline_file, band, g_s=...)` gives g* and the spin reduction factor R_s of every orbit from the zero-field Hamiltonian (spin, atomic and itinerant orbital moments; adiabatic and with the non-Abelian Berry transport). `spin_splitting(tables)` attaches sheet, carrier and copies, matches the measured peaks and LK branches, and rank-tests the measured strength against |R_s| with a permutation baseline. Read it with care:
- spin zeros (R_s → 0) predict angles where a branch fades: a test that does not depend on the amplitude calibration;
- the measured strength also carries R_T, R_D and the curvature, and torque amplitudes carry dF/dθ (zero at branch extrema and on the axes) and a per-angle normalisation: a null rank test is not evidence against the calculation;
- the exchange enhancement of g_s rescales g*; run more than one g_s (NbSn2: S = 1, 1.18, 1.40).

## Stage 8: validation

| Check | How | Reading |
|---|---|---|
| Grid / interpolation convergence | new run with `skeaf_rotation(..., destination=new_folder)`; `add_reference_run(old)`; `compare_runs()` | Large sheets < 0.2 %; small pockets (< 50 T) often 1–30 % (provisional). Verify "new" orbits against the old raw data. NbSn2 (December): 801 of 808 robust orbits within 5 % from `num_interpolation` 320 to 480. |
| Branch refinement | single band, angular window, higher interpolation; `compare_runs(frequency_windows=[(fmin, fmax)])` | Unchanged coverage means a physical gap at this E_F. |
| Fermi level | shifted runs (eV); `fermi_level_scan(dir, bands, tokens, energy_step_meV)` | Median measured/Onsager ≈ 1 confirms units and a rigid response. Check orbits that appear or disappear. Reject global shifts that break any good match or differ between directions, and a shift that must drift along one branch to follow it. |
| Rotation plane | rotations in slightly misoriented planes (a few degrees about the two in-plane axes), compared with all peaks against chance | A tilt that helps one branch and hurts the others is not a calibration. |
| SOC | SOC run plus SR reference with `parent_bands`; `compare_runs()` | Report what improves **and** what worsens. |
| Empty / missing band | `single_angle_check(band, az, pol)` | Orbits found locally mean the production job died; re-run that band. |
| Sorted-band artefacts | `breakdown_gaps` without SOC | Gaps ≈ 0 with ΔE of a few meV mean crossing bands; sorted-band orbits there are not physical. |

Many angles, bands or planes: one pyskeaf rotation spreads its angles over MPI ranks and holds a full slice set per process. A farm of single-band, single-angle runs (a fresh process per task, skipping outputs that exist, so it can restart) spreads over several machines; merge the outputs per band into the rotation layout before analysing. The library has no farm yet.

## Stage 9: magnetic breakdown and weak peaks

1. `breakdown_gaps(bands=one per group)`: k-gap, B₀ ≈ (π/2)(ħ/e)k_g² ≈ 1.03 × 10⁵ T Å² · k_g², and splitting. Contacts with B₀ below the maximum field are active. Gaps below the voxel size are resolution-limited. The grid is upsampled periodically (`fermi_sheets.periodic_upsample`); gap maps made with the library before 10 Dec 2026 used a misaligned upsampling and must be recomputed (Lesson 33).
2. `open_orbit_contacts(open_band, other_bands, angles)`: whether open trajectories meet other sheets where orbits are missing.
3. `breakdown_network(bands, open_band, ...)`: **heavy**. Ask first and smoke-test with `angles=[one]`. Then `network_comparison(network)` compares the robust network orbits with the significant peaks that no direct orbit explains, against chance.
   - Extended near-contacts produce dense ladders (point-junction artefact): judge them statistically, and say in figures that they are artefacts.
   - A family in the right F/mass range with tiny R is "viable but unconfirmed"; state its gap sensitivity (R ∝ P^(n/2), P = e^(−B₀/B)).
   - Before saying the network has no orbit in an angular window, run it on a fine grid (~1°) there: a network evaluated at the measured angles only misses families that live between them.
4. `weak_peak_analysis(network=...)`:
   - weak peaks vs network orbits;
   - the model-independent combination test (2F, F_i ± F_j of strong peaks at the same angle) vs chance;
   - the parent check (breakdown needs **touching** sheets; same or non-touching sheets point to mixing);
   - striping.
5. "Expected" (small B₀) ≠ "demonstrated". The experimental discriminant is the field dependence: breakdown has an extra exp(−nB₀/2B), while mixing scales with the product of the parents' amplitudes. With raw sweeps, measure it in the field windows of Stage 3.

## Stage 10: reporting

- **Internal report.** Inputs and parameters, the robustness justification, the assignment table, tests with chance baselines, rejected template verdicts and why, corrections, and open items.
- **Deliverables state the kind of comparison** (statistical or qualitative, rule 4) and its limits. A qualitative one keeps the tests out of the text and in the records.
- **Collaborator package.** Run `collaborator_package(destination, ...)`, then `plot_figures.py` and `weak_peak_tests.py` inside it. Fill `README.md` from the template:
  - a provenance caveat box;
  - how to read each figure;
  - assignments, tests, bottom line;
  - requests to the experimentalists;
  - an FAQ on the orbit table (Kramers pairs, symmetry duplicates, extremum, copies).
- If the user renames or archives a delivered folder, update that copy and ask them to re-send.

---

## Decision tree for an unexplained branch

```
unexplained branch
 ├─ harmonic? (twice a strong branch of the same sweep, growing faster with field)  -> report as harmonic
 ├─ sheet present? (inventory: bands crossing E_F, empty files)  -> single_angle_check, re-run band
 ├─ branch at neighbouring angles? (per-angle listing)            -> marginal extremum near an axis?
 ├─ angles right? (offset bracket from the map's symmetry; misoriented planes)
 ├─ converged? (denser run, compare_runs, coverage windows)
 ├─ Fermi level? (fermi_level_scan: window opening within a few meV? same shift for all, and along the branch?)
 ├─ SOC? (compare_runs against the SR reference)
 ├─ breakdown? breakdown_gaps -> open_orbit_contacts -> breakdown_network on a fine grid -> network_comparison
 ├─ mixing? weak_peak_analysis (combination test + parent contact check)
 └─ none -> report unexplained, with what was excluded and which measurement would decide
```

## Ask the user at the start

1. The current calculation (and archived older runs), BXSF files, orbit outlines, the pyskeaf driver, and the cell.
2. Experimental data in any form, with provenance; the raw field sweeps if they exist.
3. Measured directions, the rotation plane, the angle convention and calibration, measurement days, temperatures.
4. The deliverable, its audience, and whether it compares statistically or qualitatively.
5. The compute budget (cores; may new runs or the network be launched?).
