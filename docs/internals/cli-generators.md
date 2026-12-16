# CLI Input and Script Generators

Setting up a PAOFLOW calculation involves quite a bit of boilerplate — QE input files, driver scripts, plotting routines. These command-line tools handle that for you, letting you focus on the science rather than the setup. Two further console commands are documented elsewhere: `paoflow-genbasis-ps`, which generates the atomic-orbital basis tables from the pseudopotentials, UPF files or VASP POTCARs (`--pseudo <POTCAR>`, `--potcar-dir <PAW library>`; [Internal basis](internal-basis.md)), and `pyskeaf` / `fermi-plotter` for the quantum-oscillation analysis. Both rely primarily on Python's standard library and produce static, well-commented scripts that are easy to read and modify.

## `paoflow-gen-qe`

Converts an AFLOW database entry into a ready-to-run Quantum ESPRESSO `scf` input file, with sensible defaults for smearing, magnetism, spin-orbit coupling, and the band count needed for PAOFLOW's extended-basis projections.

**Accepted input formats:**
- AFLOWDATA URLs
- Material-page URLs
- Bare AUID tokens (e.g., `aflow:0a66d228d896a855`)

**What it figures out for you:**
- Lattice type (`ibrav` and `celldm` parameters)
- Kinetic energy cutoffs from reference data
- Whether the material is a metal or insulator (via band-gap analysis)
- Spin polarization when needed
- Spin-orbit coupling setup
- Band count optimized for extended PAO basis calculations
- Recommended intersite-V cutoffs for follow-up U+V runs

**Main options:** pseudopotential directory (required), spin-orbit coupling flag, output path, smearing width, and symmetry tolerance.

## `paoflow-gen`

Generates a PAOFLOW property-calculation driver (`main.py`) from a completed QE run, along with an optional plotting script (`plot.py`) that visualizes the properties you selected.

`paoflow-gen --example <name>` starts from an example case instead (`examples/cases/<name>`, listed by
`paoflow-gen --example list`): it copies the QE inputs, the README and the pseudopotentials of the case into
`./<name>` (or `-d/--workdir`), writes the drivers from the answers in its `case.json` without a prompt and
prints the QE steps. Files that differ are kept unless `--force`. A case whose drivers come with it
(`"workflow": "scripts"` in `case.json`: model Hamiltonians, analyses, electron–phonon system folders, recipes)
is copied as it is and its `steps` are printed in order, each with its folder. The cases are tested in
`tests/unit/gen/test_cases.py`: their pseudopotentials exist and the copy puts them where the QE inputs look
for them, their answers resolve to a complete form and the drivers they give compile, and the scripts of a
`scripts` case exist and compile.

The questions of every workflow are data: the `Question` and `Note` lists of `PAOFLOW.gen.questions` (one module
per workflow), plus an `assemble` function that turns the answers into the configuration the script builders
read. The terminal prompts (`paoflow-gen`) and the browser form (`paoflow-gen --gui`, or the Setup tab of
`paoflow-studio`) both read them, so a new option needs one `Question`. Mark it `cli=False` for a GUI-only refinement
that the CLI leaves at the builder default.

The tests in `tests/unit/gen/` keep the two routes identical:

- `test_questions_parity.py` runs the frozen pre-refactor prompts (`legacy_collect.py`) and the declarative ones
  on the same answers, and requires the same prompts, configuration and files;
- the builder-coverage test fails when a builder reads a key that no question sets.

`PAOFLOW.gen.outputs` lists the files of a workflow before writing (`workflow_outputs`) and its commands
(`run_plan`). Some defaults come from the QE save and the `pw.x` template (`PAOFLOW.gen.system_summary`):
`ibrav`, spin-orbit and 2D; for the electron–phonon workflow, metal, `nelec`, `nbnd` and the coupling source.
See [the browser interface](../studio/browser-gui.md).

**Errors under MPI.** Every driver (`main.py`, `main.acbn0.py`, `main.phonon.py`, `main.raman.py`,
`main.sscha.py` and the electron–phonon drivers that run under `mpirun`) ends with
`run_main(main)` from `PAOFLOW.utils.mpi_guard`. An exception on one rank otherwise ends that rank only, and the
others wait for ever in the next collective operation, keeping their cores busy. `run_main` prints the
traceback of the failing rank and calls `MPI_Abort`, so the job stops with a non-zero status; on one rank, or
without MPI, it just calls `main()`. The plot scripts run as one process and do not need it.

**Launch settings.** Every generated script that starts Quantum ESPRESSO itself keeps its launch commands
(the CLI answers) as defaults and reads the variables of `PAOFLOW.utils.qe_launch` first:
- the scripts: `main.acbn0.py`, the `run` phases of `main.phonon.py` and `main.raman.py`, `main.sscha.py` with
  the local launcher, and `qe/run_qe.sh`, `run_zg.sh` and `run_fd.sh` of the electron–phonon workflows;
- the variables:
  - `PAOFLOW_MPI_QE`: the MPI prefix, empty for a serial run;
  - `PAOFLOW_QE_BIN`: the QE bin folder;
  - `PAOFLOW_QE_OPTIONS`: options of `pw.x`/`ph.x` such as `-nk 4`;
  - for ACBN0 also `PAOFLOW_MPI_HARTREE` (default: `PAOFLOW_MPI_QE`), `PAOFLOW_MPI_PY` and
    `PAOFLOW_PYTHON_BIN`.

The Runs tab of `paoflow-studio` sets them from the ranks, the QE build and the options of the step
(`RunStep.qe_launch`). Its forms hide these questions: `Question(gui=False)` is asked by the CLI, and the GUI
form keeps the default. The SSCHA `pw.x` command uses `gui=<predicate>` and is shown for the Slurm launcher
only. In a terminal: `PAOFLOW_MPI_QE='mpirun -np 8' PAOFLOW_QE_OPTIONS='-nk 4' python main.phonon.py run`.

**Projectability.** Every generated driver that projects a QE save calls
`projectability(pthr=..., k_weights=True)` (since 7 December 2026). The weights of the k-points of the save make
the band count and the 'auto' shift those of the full grid when the nscf stores only the irreducible wedge, which
`pao_hamiltonian()` unfolds by default (`expand_wedge=True`); on a full grid the weights are equal and nothing
changes. With the plain mean (`k_weights=False`, the default of the method) a wedge nscf gives another shift: for
bcc Fe with spin–orbit coupling (163 of 1728 points) the orbital magnetization moved by up to 1e-3 μB within 0.5 eV
of E_F. `tests/unit/gen/test_projectability_weights.py` checks the generator sources and the drivers of the
example cases.

**Supported workflows** (chosen at the first prompt):

**Workflow A — ACBN0/eACBN0:** Self-consistent Hubbard U calculations, with or without intersite V terms. See [ACBN0 Module](acbn0.md) for details on the underlying implementation.
The launch commands asked by the CLI (MPI commands of `pw.x`, python and the Hartree step, the QE and Python
bin paths) are the defaults of `main.acbn0.py`; the launch variables below override them, with
`PAOFLOW_QE_OPTIONS` passed to `ACBN0(qe_options=...)`.

With the projector `projwfc`, the run and Landauer workflows also write `proj.in` (`lwrite_overlaps = .true.`)
and put `projwfc.x -in proj.in` before the driver in the Runs plan; the default is the internal projections.

**Workflow B — Property runs:** Pick from band structure, DOS, transport, Fermi surface, spin texture, spin Hall conductivity, orbital Hall conductivity, anomalous Hall effects, topology, optical properties, and more. The generated `plot.py` includes only the visualization routines for the properties you chose.

The property `linear_response` (appended last to the menu, 14 November 2026) is one Kubo hook for the linear
responses. It is defined at the question level (`PAOFLOW.gen.questions.linear_response`) and writes one
`PAOFLOW.kubo_response` call (since the Kubo–Bastin campaign, the same night; see
[Kubo–Bastin response](kubo-bastin.md)).
- **Questions:**
  - the observable: charge current, spin current, orbital current, spin density, orbital density or spin torque.
    The spin observables need a spin-orbit run; the orbital ones come from the PAO shells (property runs only);
  - the term: Fermi sea (intrinsic), Fermi surface (∝ τ), both, or total;
  - the variant, under *advanced*: Γ → 0 (Berry curvature) or finite Γ (exact) for the sea; total, intraband or
    interband for the surface;
  - the components, as letters: polarization, current, field (e.g. `zxy`) for the currents, response and field
    (e.g. `xy`) otherwise;
  - Γ = ħ/2τ for the Γ-dependent terms, and the temperature (*advanced*).

  A note prints the time-reversal parity of the chosen term(s).
- **Mapping:** `kubo_response(observable, components, terms, eta=Γ, temperature, twoD)`.
  - sea → `intrinsic` or `sea`;
  - surface → `surface`, `surface_intraband` or `surface_interband`;
  - both → `total` plus the two;
  - total → `total`.

  The file `kubo_<observable>_<component>.dat` has one column per term.
- **Sign:** the Kubo formula with the electron charge (Yao 2004 for the charge current, Guo 2008 for spin
  currents). The spin Hall values agree with `spin_Hall`. `anomalous_Hall` reports the reversed magnetization
  and is opposite (see the developer note).
- **2D:** `twoD` follows the 2D answer. Sheet values are in units of e²/ħ: for an insulator 2π σ_xy is the Chern
  number, twice it for spin-degenerate bands. The Haldane model gives C = +1
  (`tests/unit/gen/test_linear_response_hook.py`).
- **Results:** kind `kubo_response` (and the older `SHC|REE|AHC|Cond`, `shc/ohc/ahcEf`, `SCD/OCD/MCD` files).
- **TB models:** workflow G offers the same property without the orbital observables; spinless models get the
  charge current only.

Added on 15 November 2026, in both workflow B and workflow G (and so in the Studio, which renders the same
questions). Each is off by default and leaves the generated files byte-identical until it is chosen.
- **Optical response** (`lr_frequency`, *Frequency-dependent (optical) response, Kubo-Greenwood?*).
  - The linear-response property then writes one `kubo_optical_response` call: the same observable and
    components, the terms total, interband and intraband, Γ, the photon energies (`lr_omega_max`, 0 for the
    band range; `lr_nomega`) and `twoD`.
  - The static term questions are hidden.
  - Results kind `kubo_optical`.
- **Fourier interpolation** (`interpolation`: standard, wigner_seitz, wigner_seitz_pairs; advanced).
  - It sets `interpolation=` of `bands` and of every `interpolated_hamiltonian` call (the property run and the
    optical run). It is asked when the run has a band path or a dense grid.
  - See [Wigner–Seitz interpolation](wigner-seitz-interpolation.md).
- **Hall and Nernst** (`do_hall`, asked with Boltzmann transport).
  - The property run then calls `gradient_and_momenta(band_curvature=True)` and `transport(..., do_hall=True)`.
  - `plot.py` gets "Nernst coefficient" next to "Hall coefficient".
  - Results kinds `hall_coefficient` and `nernst` (N_xyz/τ). R_H carries the electron charge since the same day.

Added on 16 November 2026, menu entries 15–23 of workflow B (`PAOFLOW.gen.questions.run_extras`,
`PAOFLOW.gen.run_extras_driver`). Each block is asked only when its entry is chosen, so earlier prompts and files
are unchanged (the parity tests run as before; coverage scenarios `extras_everything`, `extras_spin_orbit`).
- **Site-projected bands** (`site_projected_bands`): the atoms to project on, a menu of the atoms of the save (or
  of the `pw.x` input); the band path questions follow, and `bands` is added. `p.site_projected_bands(site_proj=SITE_ATOMS)`
  after `bands`; `plot.py` "Site-projected bands" (`GPAO.plot_weighted_bands`).
- **Joint density of states** (`jdos`): `p.jdos(...)` (photon energies 0..`JDOS_EMAX`), from the DFT
  eigenvalues and k-points of the save, all its bands; the interpolation does not change it.
- **Rashba–Edelstein** (`rashba_edelstein`): `p.rashba_edelstein(emin=EMIN, emax=EMAX, ne=NE)`; needs spin-orbit.
- **Weyl points** (`weyl_points`): `write_Hamiltonian()` (read by Z2Pack for the chirality) and
  `find_weyl_points(search_grid=WEYL_GRID, symmetrize=...)` on the DFT-grid Hamiltonian; `weyl_points.dat`.
- **Z2 invariant** (`z2_invariant`): `PAOFLOW.z2_invariant(k3_planes=Z2_PLANES)` (Wannier charge centres, Z2Pack;
  planes `0` for a layer, `0, 0.5` for a crystal); `z2_wcc_k3_<k3>.dat`, results kind `z2_wcc`.
- **Mirror Chern number** (`mirror_chern`): `mirror_chern_number()`, the summary in `mirror_chern.json`.
- **Doped semiconductor** (`doped_transport`): a separate `run_doped_transport()` with `smearing=None` (the carrier
  count on 0.01 eV Gaussians, the transport on the Fermi–Dirac derivative) that calls `PAOFLOW.doped_transport`:
  `doping` gives μ(T), `transport` runs at each (T, μ) with the built-in relaxation-time models chosen
  (`SCATTERING`) and their material parameters (`TAU_PARAMETERS`, only those of the chosen models). The window of
  the carrier count starts 1 eV under the lowest band of the save; `doped_transport_<n|p><conc>.dat` holds T, μ,
  σ, ρ and S; results kind `doped_transport`.
- **Hamiltonian changes** (`hamiltonian_changes`): `def modify_hamiltonian(p)`, called after every
  `pao_hamiltonian()` of `main.py` (property, optical, non-linear, doped runs): Hubbard shifts by manifold
  (`HUBBARD_U = {'Al-3p': 0.1}`, resolved on the basis of each run, so the standard and the extended basis shift
  the same shells; internal projections only), a uniform electric field, ad hoc spin-orbit
  (species, λ_p, λ_d, axis), a Zeeman field after it, and `doubling_Hamiltonian`. Every `pao_eigh()` then gets
  `bval=TOP_VALENCE_BAND` (from the save): with Hubbard shifts `pao_eigh` puts the top of band `bval` at zero, and
  its default 0 is the lowest band.
- **Restart point** (`restart`): `run_properties` builds everything up to `gradient_and_momenta`, then
  `restart_dump`; a later run with the same number of MPI ranks finds `paoflow_dump_0.json` and starts from
  `restart_load`.
- **Sparse backend** (`sparse`): `sparse=True, sparse_config=SPARSE_CONFIG` in every `PAOFLOW.PAOFLOW(` of
  `main.py` (property, optical, doped runs); `SPARSE_CONFIG = None` takes the defaults. The file names are those
  of the dense run, so `plot.py` is unchanged. The form refuses it together with the dense-only entries
  (`SPARSE_DENSE_ONLY`: non-linear optics, spin susceptibility, Z2, mirror Chern, restart), hides the
  Wigner–Seitz interpolation routes, and `main.py` drops `suggest_energy_window` (a sparse run solves only the
  bands its properties ask for) and puts the mesh properties (DOS, Hall terms, linear response, transport) in
  one `with p.sparse.fused():` block, a single mesh pass.
- **Spin Hall on atoms** (`shc_atoms`, GUI only): `spin_Hall(..., shc_proj=SHC_ATOMS)`.
- For 2D runs the dense grid is `NFFT = (n, n, 1)`: nothing to interpolate across the vacuum.

Added on 7 December 2026, menu entry 25 of workflow B (`PAOFLOW.gen.questions.orbital_magnetization`), after the
extras so the other numbers stay: **orbital magnetization** (`orbital_magnetization`).
- **Questions:**
  - the method: `modern` (atom-centred moment plus the itinerant part, the default), `aca` or `itinerant`;
  - the temperature;
  - under *advanced*, the radius of the muffin-tin ACA and the Löwdin inter-site terms (whole orbitals, saves
    without US/PAW).

  With `projwfc.x` projections or the sparse backend only `itinerant` is offered: the atom-centred moment needs the
  projection basis and the eigenvectors of every k-point. A note warns when the save gives M = 0 by symmetry:
  spin-degenerate, noncollinear without magnetization, or a magnet without spin-orbit.
- **Window:** EMIN, EMAX, NE; their defaults become those of the method (−1, 1, 201) when no other property reads
  them.
- **Mapping:** `orbital_magnetization(emin=EMIN, emax=EMAX, ne=NE, temperature=OM_TEMPERATURE, method=OM_METHOD,
  sphere_radius=OM_SPHERE_RADIUS, inter_site=OM_INTER_SITE)`, last in `run_properties`. The itinerant part needs
  the velocity of the orbital centres, so the gradients become `gradient_and_momenta(position_dipoles=False)`.
- **Separate run:** with a property that reads the interband velocity with the default dipoles (transport, the
  Hall terms, linear response, Rashba–Edelstein) and the internal projections, it runs instead in
  `run_orbital_magnetization()` on its own instance. `pao_eigh` and the gradients delete the Hamiltonians they
  consume, so the gradients cannot be recomputed in place.
- **plot.py:** "Orbital magnetization M_z" plots the total and its parts against μ − E_F.
- **Results:**
  - kinds `orbital_magnetization` (quantity selector: M_z first, then M_z with its parts, then every part's x, y,
    z; μB per cell against μ − E_F) and `orbital_magnetization_shells` (one curve per block of the header, e.g.
    `Fe1:3D z`);
  - files with a custom `fname` are recognised by their first header line (`HEADER_KINDS`).

Added on 16 December 2026 (`PAOFLOW.gen.questions.orbital_currents`): the PDOS partition and the orbital
currents. The three questions are under *advanced*, the CLI asks them too, and their defaults are the defaults of
the API, so a driver generated without them is unchanged.
- **PDOS partition** (`pdos_method`: atomic, sphere, both; asked with the projected DOS).
  - `sphere` writes `dos(..., pdos_method='sphere', radii=SPHERE_RADII)`: the charge of every state inside an
    atomic sphere, by atom and l, and the interstitial, which add up to the DOS.
  - `both` adds a second call, `dos(do_dos=False, ..., pdos_method='sphere')`, to the atomic one.
  - `SPHERE_RADII = None` gives the touching spheres that split every bond where the free-atom
    densities cross (half the bond between equal atoms).
- **Orbital operator** (`orbital_operator`: atomic, sphere; asked with `orbital_Hall` or an orbital observable of
  the linear response).
  - `sphere` writes `orbital_operator(method='sphere', radii=SPHERE_RADII)` after `adaptive_smearing`, before the
    orbital currents and outside the `sparse.fused()` block.
  - With ad hoc spin-orbit the call gets `adhoc_SO=bool(ADHOC_SOC)`.
- **States of the orbital sums** (`filtered_states`: keep, window; with the window, `window_margin`, 0.3 eV).
  - `window` writes `pao_hamiltonian(filtered_states='window', window_margin=WINDOW_MARGIN)`.
  - The window is a setting of the instance: it also changes the spin Hall conductivity, the circular dichroism of
    the anomalous Hall run, the Rashba–Edelstein response and a linear response of another observable.
  - With one of them in the run, the orbital currents move to `run_orbital_currents()`, their own instance on
    `STD_BASIS` (a note in the form says so). Otherwise the window goes into `run_properties()`.
- **When the sphere questions are hidden:**
  - with `projwfc.x` projections;
  - with ultrasoft pseudopotentials (no all-electron partial waves);
  - with PAW datasets and spin-orbit coupling from the save (no spinor version of the one-centre term); ad hoc
    spin-orbit is fine.

  The save summary gives `ultrasoft` and `paw` for this. A supercell doubling is refused with a sphere route: the
  spheres are built from the basis of the DFT cell.
- **plot.py:** "DOS / projected DOS" draws the atomic PDOS grouped by atom and shell (Si1 3p) and the sphere PDOS by
  atom and l with the interstitial (`_pdos_groups`). Beyond 8 groups the 7 largest are kept and the rest summed in
  "other". Before this change the panel matched only the PDOS sum.
- **Results:** the sphere PDOS groups by element and l, element, site or channel; its total is the DOS.
- **Tests:** `tests/unit/gen/test_orbital_currents.py`; coverage scenarios `orbital_currents_window` and
  `orbital_kubo_sphere`. `legacy_collect.py` asks the questions where the frozen prompts reach them (dated, as on
  15 November).

**Workflow H — Landauer** (`landauer`, 15 November 2026; `PAOFLOW.gen.questions.landauer`): bulk transmission or a
conductor whose first and last atomic layers are the leads, the transverse k mesh, the energy grid, the current
from the zero-bias transmission and the self-consistent finite-bias current. Since 16 November also the principal
layer of a bulk cell longer than it (`principal_layers` → `define_partition(central_layers=...)`), the basis
of the internal projections (`basis`: minimal, standard, extended; the Green functions scale as its cube) and the
eigenchannels of a conductor (`eigenchannels`, and an energy for their wavefunctions →
`configure_eigenchannels`). The outputs are in the results catalogue, so the Studio shows them from any run
folder:
- `conductance`, `doscond` and `current` (unit 2e/h·eV per cell; positive for μ_L > μ_R since 15 November 2026);
- the finite-bias files of `compute_current_self_consistent`:
  - `finite_bias_current`;
  - `finite_bias_potential` and `finite_bias_charge` (per layer; per atom they show as a table);
  - `finite_bias_planar_average`;
  - `finite_bias_transmission`, grouped by bias.

The property `nonlinear` (non-linear optics) adds a separate `run_nonlinear()` to `main.py`: a PAOFLOW instance on the **extended** basis of the run's pseudopotentials (the BASIS_PS tables that `main.py` generates) that calls `nonlinear_optics(...)` right after `pao_hamiltonian()` (it needs `HRs`, so it never interpolates). Every option is an editable constant: `NLO_NK`, `NLO_EMIN/NLO_EMAX/NLO_NE`, `NLO_ETA`, `NLO_SCISSOR`, `NLO_COMPONENTS`, `NLO_RESPONSES` (shift, injection, shg), `NLO_DIPOLES` (default `True`, the validated setting; `False` with projwfc projections, which have no internal basis), `NLO_SYMMETRY`, `NLO_SHG_TERMS` (the SHG split into interband / intraband terms at ω and 2ω), `NLO_TWOD` and `NLO_SLAB_HEIGHT` (sheet units; on for 2D systems), `NLO_MOLECULE`, `NLO_COUPLING` and `NLO_COMPLEMENT_SHIFT` (molecules: Γ point, the coupled response of the molecule, default `hartree+alda`), and, for metals and semimetals (question *metal or semimetal*), `NLO_FERMI_SURFACE` (`True`, else `'auto'`, which detects a metallic channel), `NLO_TEMPERATURE` (K), `NLO_TAU` (intraband relaxation time, fs) and `NLO_COHERENCE_DAMPING` (second-order coherences damped with 1 × η, or 2 × η, the velocity-gauge Kubo limit). The metal engine also writes the zero-frequency photocurrent `pcr_/pci_<abc>.dat` (linear and circular polarisation) and its split by channel `pc{r,i}_<channel>_<abc>.dat`. For a metal the coupled kernels default to `none, hartree, hartree+alda` (no bootstrap). For 3D crystals with internal projections the prompts also offer the coupled optical response: `run_nonlinear()` then calls `coupled_optical_response(...)` with `COUPLED_NK`, `COUPLED_KERNELS`, `COUPLED_EMIN/EMAX/NE`, `COUPLED_SHG_ENERGIES` (empty skips the coupled SHG), `COUPLED_COMPONENTS`, `COUPLED_ETA` and `COUPLED_LRC_ALPHA`. The prompts (`collect_nonlinear`) ask for the system type (crystal, 2D from the common question, molecule), the photon window, the broadening, the scissor, the components, the responses, the dipoles, the SHG terms, the molecular coupling and the coupled-response block. `plot.py` gets "Shift current", "Injection current" and "SHG susceptibility" (`GPAO.plot_nonlinear`, units of the run, 3D or sheet), and when they apply "SHG by term" (`GPAO.plot_shg_terms`), "Photocurrent of a metal by channel" (`GPAO.plot_photocurrent_channels`), "Dielectric function at the kernel levels" and "SHG at the kernel levels" (`GPAO.plot_coupled_response`) and "Molecular hyperpolarizability" (`GPAO.plot_molecular_beta`). See [Non-linear optics](nonlinear-optics.md) and the cases `examples/cases/gaas_nlo` (with the validation report), `ges_nlo` and `graphene_nlo_model`.

**Workflow C — Harmonic phonons** (`main.phonon.py`): finite-displacement phonons via phonopy.

**Workflow D — Electron–phonon** (`paoflow-gen`, workflow `elphon`): writes a *system folder* in the layout of an electron–phonon system folder (the cases `examples/cases/<system>_elphon`) instead of a single script (see [Electron–Phonon Coupling](Electron-Phonon-Coupling.md), "Electron-phonon system folders: the examples and `paoflow-gen elphon`"):
- **Prompts:** a `pw.x` input of the system (default: `scf.in` or `*.scf.in` in the working directory), the prefix and a display name, the `pseudo_dir` of the run directories, the coupling source (`dfpt`, PAOFLOW's native vertex from the `ph.x` `dvscf` files, the default; `epw`, EPW `epbwrite`, for ultrasoft/PAW pseudopotentials; `fd`, finite differences of an ideal supercell, see below), the coarse k- and q-grids (re-prompted until q divides k), the nscf sampling (irreducible wedge, unfolded by symmetry, or the explicit full list that EPW needs), `nbnd`, the bands to exclude (EPW source), masses (default from `ATOMIC_SPECIES`), `nelec`, whether the system is a metal, the basis directory and `pthr`, then a **multi-select of workflows** (`phonons`, `coupling`, `superconductivity`, `optics`, `transport`, `arpes`, `thermal`; default `superconductivity, transport, arpes` for metals and `optics, transport, arpes` for semiconductors) and the settings of each: dense grids (re-prompted until `nk % nq == 0`), smearing, μ*, the Migdal–Eliashberg temperatures (`Tmin, Tmax, nstemp`), the transport Eliashberg function and the Fermi-surface coupling (superconductivity); photon energies, temperatures, `degaussw`, `fsthick`, the refractive index, the position dipoles, an eACBN0 electrons save or a scissor (target gap, reference save, Varshni), the Poncé screening correction and the slab emissivity with its extended-basis dielectric function (optics); temperatures, doping, window, smearing, electrons save, scissor and screening (mobility of a semiconductor) or temperatures, residual resistivity, Fermi-liquid coefficient and the interband dielectric function (resistivity of a metal); photon energy, work function and the k-path (ARPES); temperatures, the ZG supercell, its k-grid, the bands per atom and the number of configurations per temperature (thermal: the special displacement method, see [Special displacement method](special-displacement.md)).
- **Output:** `system.py` (the only file with values: an `ElphonSystem` plus the `SUPERCONDUCTIVITY`, `OPTICS`, `TRANSPORT`, `ARPES`, `THERMAL`, `PHONONS`, `COUPLING` default dictionaries), `qe/phonon/{scf.in, ph.in}` (`ph.in` with `fildvscf` and, for non-metals, `epsil = .true.`), `qe/nscf/nscf.in` (plus `epw.in` and `write_ukk.py` for the EPW source), `qe/optics/nscf.in` when the dielectric function is wanted, `qe/run_qe.sh` (the QE steps in order), `qe/kmesh.py` (coarse-mesh editor) and the selected workflow folders, each holding copies of the drivers of `src/PAOFLOW/gen/elphon_templates/` — the same files as the examples. Without a `pw.x` input only `qe/nscf/nscf.kpoints` and `qe/phonon/ph.in` are written. `-o/--out` is the system folder (default: the working directory); existing files are kept unless `--force`.
- **Running:** `cd qe && NP=8 bash run_qe.sh`, `paoflow-genbasis-ps --pseudo-dir qe --out BASIS_PS --preset standard`, then `mpirun -np N python <workflow>/<driver>.py`; every driver reads `system.py` and writes `<workflow>/output/`, the coarse vertex is cached in `cache/` and shared. The READMEs of the cases `examples/cases/{si,pb,mgb2,sic}_elphon` document each workflow.
- **Finite-difference source** (`fd`):
  - Questions: the supercell `n` (the coarse k-grid must be a multiple of it; the supercell runs use k/n), `cartesian` (6N cells, the default up to 300 runs) or `random` displacements (`M` configurations, default 3N, with an optional locality cutoff and a seed), and the amplitude (0.06 bohr). The q-grid, `tr2_ph`, the anisotropic Fermi-surface coupling and the dense q-grid are not asked: q is Γ of the supercell.
  - Workflows: superconductivity, and transport for metals (the resistivity reads α²F_tr). Other workflows are refused, because the other dense drivers zero every mode at Γ. An insulator gets none and a note.
  - Output: `qe/phonon/scf.in` and a `run_qe.sh` with the scf only, `qe/finite_differences.py` (`--write`, `--status`), and `system.py` with `coupling_source='fd'`, `fd_dir='qe/fd'`, `save_dir` the reference save `qe/fd/tmp_<prefix>_sc_ref/<prefix>_sc_ref.save`, `prefix` `<prefix>_sc_ref`, the supercell k-grid, `qgrid=(1, 1, 1)`, `nelec` times n³, `long_range=False`, `fd_options`, plus a `FINITE_DIFFERENCES` dictionary (supercell, mode, distance, nconfig, seed, nbnd, primitive save, pseudo_dir, prefix).
  - Plan: scf of the primitive cell, `python qe/finite_differences.py --write`, `bash run_fd.sh` in `qe/fd` (QE launch variables, finished runs skipped), the basis, then `eliashberg.py` on one rank.
  - `--write` calls `PAOFLOW.elphon.workflows.finite_differences.write_supercell_displacements`. It builds the n×n×n supercell from the primitive save and treats it as its own unit cell (`supercell_matrix = 1`). It then writes the reference and displaced inputs with the `electron_phonon` writers, without an extra scf of the ideal supercell.

**Workflow E — Anharmonic phonons (SSCHA)** (`main.sscha.py`, `PAOFLOW.gen.sscha_driver`): the stochastic self-consistent harmonic approximation at a list of temperatures (see [Anharmonic phonons at temperature](sscha.md)).
- **Prompts:** the scf save and prefix, the pseudopotential directory, the temperatures, the supercell, the `ph.x` matrices of the harmonic start (a `<prefix>.dyn0` found under the working directory is proposed; otherwise the `harmonic` phase writes and runs `ph.in`) and the q-grid of that run (a multiple of the supercell), the k-grid of the supercell force runs (blank: the scf grid divided by the supercell), the electrons (`parent` occupations, `ionic` = Fermi–Dirac at each temperature, `fixed` = Fermi–Dirac at one temperature), the configurations per population and of the Hessian population, the launcher (`local`, `slurm`, `manual`) with the `pw.x` command, and for Slurm the partition, nodes, tasks and wall time of one configuration, the account, the cores and wall time of the step job, the concurrency of the arrays, the environment line of the jobs and their python.
- **Output:** `main.sscha.py` (default name; `-o` to change, `--force` to overwrite), every setting an editable constant (`TEMPERATURES`, `SUPERCELL`, `KGRID`, `ELECTRONIC_TEMPERATURE`, `POPULATION_SIZES`, `HESSIAN_SIZE`, `START_FROM`, `HARMONIC_DYN`, `HARMONIC_QGRID`, `FINE_GRID`, `LAUNCHER`, `MPI_QE`, `QE_PW`, `QE_PH`, `SLURM_*`, `ENV_SETUP`, `PYTHON`, ...).
- **Running:** `python main.sscha.py harmonic` (only without harmonic matrices), `python main.sscha.py run` (all temperatures, or `--temperature T`), `python main.sscha.py status`. `local` runs pw.x to the exported force constants; `slurm` submits one job array per population and a step job (afterany) that minimises and submits the next one, to the end; `manual` writes the inputs and stops until `run` is called again. The state of each temperature is in `output/sscha_T<T>/state.json`, so every phase is resumable; `run` resubmits the missing configurations of an incomplete population. Non-interactive generation: `build_sscha_script(cfg)` (used by `agentic/sscha/templates/campaign_template.py`).

**Workflow F — Quantum oscillations (pyskeaf)** (`main.pyskeaf.py`, `PAOFLOW.gen.pyskeaf_driver`, questions in
`PAOFLOW.gen.questions.pyskeaf`): de Haas–van Alphen frequencies from the single-band
`Fermi_surf_band_<n>.bxsf` files that `PAOFLOW.fermi_surface()` writes (workflow B with the Fermi surface).
- **Prompts:**
  - the folder of the BXSF files (default: `output`, or the first `*/output` that has them; a note lists the
    bands found, or says that none exists yet);
  - the bands (`all` or numbers) and the energy (one value or a scan, eV from E_F);
  - the interpolation per reciprocal-cell side;
  - the field direction:
    - `rotation`: θ and φ at the start and the end, and the number of directions (default φ 0→90°, 37
      directions);
    - `non_principal`: one θ, φ;
    - `b1`, `b2`, `b3`: a reciprocal vector;

    θ is the azimuth in the xy plane and φ the polar angle from +z, the `azimuthal` and `polar` of
    `PAOFLOW.pyskeaf`;
  - the minimum frequency, the frequency and orbit tolerances, the wall orbits and the verbose files.
- **Output:** `main.pyskeaf.py`. It initialises PAOFLOW with the output folder only (no QE save) and calls
  `pyskeaf(...)`, which writes `qo_EF_<energy>_freqvsangle_<band>.out` there.
- **Running:** `mpirun -np N python main.pyskeaf.py`; the field directions are spread over the ranks.
  `plot.pyskeaf.py` (asked, default yes) saves the dHvA figures as PDF files in `<folder>/figures`.

**Workflow G — Property run from a TB model** (`main.py` and `plot.py`, `PAOFLOW.gen.tb_model_driver`,
questions in `PAOFLOW.gen.questions.tb_model`): the properties of workflow B on a tight-binding model of
`PAOFLOW.models.models`. There is no DFT run, so no save, projection or basis; the parameters of the model come
instead. Slater–Koster models come later.
- **Models** (`TB_MODELS`): `honeycomb` (gapped graphene, Haldane; 2D), `kane_mele` (spin–orbit and Rashba
  honeycomb; 2D, spinful), `tmd` (MX₂, three d bands; 2D), `rice_mele` (1D chain), `weyl` (two-band Weyl
  semimetal; 3D, spinful), `parabolic` (2, 3 or 4 bands: chain, square, cubic).
- **Parameters:** one question per keyword argument of the model function, from its signature (kind and
  default) and its docstring (prompt, unit, Studio help), so new arguments in `models.py` appear by themselves.
  `SPECIAL_PARAMETERS` turns the TMD material and functional and the number of parabolic bands into choices.
  A note gives the orbitals, the spin, the filling, the dimension and the band range of the model, or the error
  of the model function.
- **Properties:** the menu of workflow B without what needs a PAO basis (orbital Hall, emissivity). Spin texture,
  spin Hall and anomalous Hall are offered for spinful models only, because the Hall routines require
  spin–orbit. Boltzmann transport is offered for 3D models only, because it inverts the 3×3 conductivity, which
  is singular along a direction without hoppings.
- **Defaults from the model:**
  - the band path from its lattice: Γ-X for a chain; Γ-M-K-Γ for a hexagonal 2D lattice, with K computed as a
    corner of its zone; Γ-X-M-Γ for other 2D lattices; Γ-X-M-Γ-R-X|M-R in 3D;
  - the energy window from its band range;
  - the dense grid per periodic direction (400, 96 or 32; 1 along the others), and the non-linear grid
    (2000, 200 or 40).

  The non-linear block leaves out the molecule, the Löwdin dipoles and the coupled response.
- **Output:** `main.py` imports the model function and builds `PAOFLOW.PAOFLOW(model=<function>(**MODEL_PARAMETERS))`
  in `new_paoflow()`. `run_properties()`, `run_optical()` (`gradient_and_momenta()` and `dielectric_tensor`) and
  `run_nonlinear()` each start their own instance. The property calls are those of workflow B
  (`_emit_standard_properties`, `_nonlinear_call_lines`), `IBRAV = 0` with the explicit band path, and `NFFT`
  and `NLO_NK` have 1 along the directions without hoppings. `plot.py` is the one of workflow B.
- **Running:** `python main.py` or `mpirun -np N python main.py`. The plan has one MPI step plus the plot step.

**Workflow H — Electron–phonon run from a model crystal** (`main.ep_model.py` and `plot.ep_model.py`,
`PAOFLOW.gen.ep_model_driver`, questions in `PAOFLOW.gen.questions.ep_model`): the electron–phonon properties of a
crystal of `PAOFLOW.models.electron_phonon` (14 November 2026). The crystal has tight-binding electrons whose
Slater–Koster hoppings depend on the bond length and springs as force constants, so the vertex ∂H/∂u comes from
the model itself; there is no DFT run, save or coupling source.
- **Crystals** (`EP_MODELS`, the models of the electron–phonon lecture notes in the PAOFLOW wiki):
  - `cubic_metal`: one s band, simple cubic;
  - `light_atom_metal`: a heavy and a light atom, 2D or 3D, with optical phonons;
  - `indirect_semiconductor`: s + p, 2 to 4 bands, 1D to 3D, gap from Γ to the zone edge.
- **Parameters:** one question per keyword argument of the model function (signature and docstring), as in
  workflow G. `SPECIAL_PARAMETERS` turns the number of bands and the dimension into choices. A note gives the
  atoms, the dimension, the filling, metal or gap, and the phonon range (and warns of imaginary modes).
- **Properties:** bands and phonons for every crystal; for a metal, the coupling (λ, α²F, T_c), the
  Migdal–Eliashberg gap, the resistivity and the self-energy; for a semiconductor, the mobility and the
  phonon-assisted absorption. The three that read `eliashberg.npz` add the coupling step.
- **Defaults from the model:**
  - the band path of workflow G;
  - the coupling grids: 40/8 in 3D, 48/12 in 2D (NQ must divide NK);
  - the mobility grid: 1200, 120 or 40 points;
  - the absorption grid: 400, 60 or 28 points;
  - the mobility carriers: electrons. The heavy holes of the 3D model take about 90 s at 40³.
- **Output:** `main.ep_model.py` builds the crystal with its function and calls one step of
  `PAOFLOW.models.electron_phonon.workflows` per property. The files have the formats of the ab initio
  electron–phonon workflows, so the Results tab reads them:
  - `bands_0.dat` with `kpath_points.txt`;
  - `<model>_band.dat`, `_band.labels` and `_dos.dat`;
  - `alpha2F.dat`, `alpha2F_tr.dat`, `eliashberg.npz` and `lambda_summary.dat`;
  - `migdal_eliashberg/` in EPW formats;
  - `resistivity.dat` with the Drude emissivity;
  - `self_energy_<T>K.dat`;
  - `mobility.dat` and `rates_<T>K.dat`;
  - `epsilon2_indabs_<T>K.dat` and `alpha_<T>K.dat`.

  `plot.ep_model.py` is the Results-layer plot script (`results_plot`): it saves the figures and the Runs tab
  runs it.
- **Running:** `python main.ep_model.py`, serial, in seconds to a minute on the defaults.

**Workflow I — Landauer transport** (`main.landauer.py` and `plot.landauer.py`, `PAOFLOW.gen.landauer_driver`,
questions in `PAOFLOW.gen.questions.landauer`; 15 November 2026). Coherent transport with
`PAOFLOW.Transport.Transport` from the QE save of a crystal or a supercell junction (the common questions of
workflow B: save, pseudopotentials, basis, projector). It is appended last to the CLI menu, so the other numbers
stay.
- **Calculation:**
  - `bulk`: the cell is the principal layer of the crystal along the transport direction; T(E) counts the
    channels;
  - `conductor`: the supercell is the conductor, and its first and last `LEAD_LAYERS` atomic layers are the
    principal layers of the leads. They must be bulk-like: both leads take the block of the first ones.
- **Partition and grid:** the transport direction; the doublings of the cell for diffuse orbitals
  (`doubling_Hamiltonian`, advanced); the transverse k mesh (blank: the DFT mesh; 1 1 for wires and molecules);
  the energy window, number of points and broadening.
- **Current:** from the zero-bias transmission (rigid shift, `compute_current` with μ_{L,R} = ±V/2). Symmetric
  bias scan up to `BIAS_MAX`, Fermi smearing k_BT of `TEMPERATURE`. Unit 2e/h·eV per transverse cell, positive
  for μ_L > μ_R.
- **Finite bias** (conductor only): the self-consistent scan of `compute_current_self_consistent`:
  - the biases;
  - the electrostatics, planar or 3d; for 3d the Gaussian widths per species (blank: from the pseudopotentials)
    and the XSF grid of U(r) at the largest bias;
  - optionally the linear ramp for comparison;
  - window spacing, mixing, tolerance and iteration limit (advanced).
  See [Finite bias](negf-finite-bias.md) and [3D electrostatics](negf-3d-electrostatics.md).
- **Output:** `main.landauer.py` builds the orthonormal PAO Hamiltonian (projectability 0.95, the extended
  pseudo-atomic basis) and calls `define_partition`, `configure_energy_grid`, `build_hamiltonian_blocks`,
  `compute_transmission`, `compute_dos`, `compute_current` and the finite-bias scan. The files are
  `conductance_<calculation>.dat`, `doscond_<calculation>.dat`, `current.dat` and the finite-bias
  `current_`, `potential_`, `charge_`, `transmission_<profile>_conductor.dat` (with the planar average and the
  XSF grid in 3D).
- **Plot script:** `plot.landauer.py` is the Results-layer plot script of these kinds (`outputs.LANDAUER_KINDS`).
- **Running:** `mpirun -np N python main.landauer.py` (one MPI step in the Runs tab). The energies and the bias
  window are shared out over the ranks.
- **Studio:** suggested whenever the folder has a save.

**Plot scripts.** `outputs.PLOT_DEFAULTS` records which plot scripts each workflow writes by default:
- the Property run, phonons and pyskeaf ask "Also generate a plotting script?" (default yes);
- ACBN0 and the electron–phonon folder write theirs;
- SSCHA writes `plot.sscha.py` only with `--plot`.

`cfg['plot'] = False` drops them, including the `plot_*.py` of an electron–phonon folder and its Figures
steps. `plot.sscha.py` and `plot.pyskeaf.py` (`gen/results_plot.py`) render the datasets of the Results layer
with matplotlib and save them, with no display needed. The Studio hides the plot questions and shows one
*Write the plot scripts* switch per workflow, which starts from these defaults.

## A Complete Workflow

Here's what a typical end-to-end session looks like:

```bash
# Generate a QE input file from an AFLOW entry
paoflow-gen-qe --pseudo /path/to/pseudos aflow:0a66d228d896a855

# Run the QE SCF calculation
pw.x < scf.in > scf.out

# Generate the PAOFLOW driver script interactively
paoflow-gen

# Run the property calculation
python main.py

# Visualize the results
python plot.py
```
