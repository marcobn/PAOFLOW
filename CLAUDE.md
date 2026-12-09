---
name: CLAUDE.md
description: "General description of the PAOFLOW codebase and high level instructions for claude code"
user-invocable: true
---

1. **Python environment**
    Run all python code in the "conda -n work" environment

2. **Existing instructions**
    Follow the instructions in the folder .agents/skills when working on docstrings, feature-design and the Learn pages of the website:
    - `.agents/skills/docstring/SKILL.md`: NumPy-style docstrings, type hints on every new or edited function, RST `.. math::` equations in `Notes`
    - `.agents/skills/learn/SKILL.md`: writing and reviewing the Learn section (`docs/learn/tutorials/tutorialNN.ipynb`, `docs/learn/howtos/<task>.md`, `docs/learn/theory/<topic>.md`) ; every tutorial and how-to is built on one case of `examples/cases`, whose inputs and data it starts from, and never edits it (terms in `CONTEXT.md`)
    - `.agents/skills/feature-design/SKILL.md`: API and module design rules (summarized in section 5)
    - `.agents/skills/sparse-backend/SKILL.md`: the sparse role every public `PAOFLOW.py` method needs, design notes and memory contract for `src/PAOFLOW/sparse/`. Read it before adding or changing a public `PAOFLOW.py` method or touching the sparse backend
    - `.agents/skills/benchmarks/SKILL.md`: adding or rerunning a benchmark of PAOFLOW against another code (`docs/benchmarks/<benchmark>/`, data in the release `benchmarks`) and writing its page for users comparing the codes; how the runs are made goes in `docs/internals/benchmarks.md`
    - `.agents/skills/fair-records/SKILL.md`: what a change owes the run record (`paoflow_outputs.json`) and `paoflow-pack`. Read it before adding or renaming an output file, adding a workflow function that writes files, reading a new kind of input file, or touching the recorder, the record schema, the results catalogue or `records/` (`recorder.py`, `pack.py`)

    Several developers share these skills. When a request would break a rule in one of them, or the task cannot be done without breaking one, stop before doing that part. Name the skill and the rule, say why the rule exists, and offer the version that follows it. Go ahead with the exception only if the developer explicitly overrides that rule in their reply. An earlier override, one given for another file, or a general "go ahead" does not count. Record the override only in the commit message, never in the file itself: give it in the final report so it can go into the commit message (the learn skill defines the `Override:` trailer its checks read from `git log`).

3. **What PAOFLOW is**
    PAOFLOW (version 4.0.0, GPL-3.0-or-later) is a Python package for post-processing DFT calculations. It projects Kohn–Sham states from Quantum ESPRESSO (or VASP) onto a Projected Atomic Orbital (PAO) basis to build *ab initio* tight-binding Hamiltonians. From these it computes bands, DOS/PDOS, Fermi surfaces, Boltzmann transport, Berry-phase/topology, spin/anomalous Hall, dielectric response, Green's-function (Landauer) transport, phonons, electron–phonon coupling and ACBN0 Hubbard U/V.
    - Build: `flit_core` (`pyproject.toml`), Python >= 3.10, core dependencies are numpy, scipy, mpi4py and pandas
    - Optional extras: `graphics`, `fermisurface`, `transport`, `pyskeaf`, `qo_analysis`, `phonon`, `weyl_search`, `pythtb`, `fast` (numba), `dev`, `docs`
    - Parallelism: MPI via `mpi4py`, with k-points split across ranks and pools. Scripts are run as `mpirun -np N python main.py`
    - Console scripts: `pyskeaf`, `paoflow-genbasis-ps`, `paoflow-gen-qe`, `paoflow-gen`, `paoflow-pack`, `paoflow-unpack`, `fermi-plotter`

4. **Folder tree**
    ```
    src/PAOFLOW/
      PAOFLOW.py          Main orchestrator class PAOFLOW (user-facing physics methods); sparse=True routes each
                          method to the sparse backend (sparse/dispatch.py)
      Transport.py        Green's-function / Landauer transport orchestrator (class Transport)
      DataController.py   Central store: data_arrays / data_attributes dicts, MPI bcast/scatter, file I/O
      ACBN0.py            ACBN0 / eACBN0 self-consistent Hubbard U and intersite V
      GPAO.py             Plotting helper class (bands, DOS, Berry, transport, optics, phonons)
      ErrorHandler.py     Error reporting
      inputs/             QE XML, VASP (vasprun.xml), UPF and POTCAR readers (read_potcar.py: PAW datasets with
                          the UPF attributes; pseudopotentials.py: one loader for QE/VASP), basis presets
      projection/         Atomic-wfc projections, projectability, ortho/non-ortho, minimal basis,
                          augmentation (ultrasoft/PAW metric S = 1 + q|beta><beta| of the projections, spinor q_so with SOC),
                          radial_shell_basis (basis generated at run time from the pseudopotentials: the VASP route)
      hamiltonian/        H(k)/H(R) construction, doubling, SOC, external fields, gradients, momenta,
                          bloch_derivatives (H, dH, d2H at arbitrary k from HRs for the non-linear optics),
                          nonlocal velocity, symmetry expansion (pao_sym), two-center integrals
      spectrum/           Bands, eigh, DOS/PDOS, Fermi energy, adaptive smearing, effective mass
      topology/           Berry phase, Fermi surface, Weyl search, spin texture, Z2/pfaffian
      response/           Dielectric tensor, (spin/anomalous) Hall, Rashba–Edelstein, IPR, linear response,
                          nonlinear_optics (shift/injection currents, SHG from HRs; docs/internals/nonlinear-optics.md)
      boltzmann/          Boltzmann transport tensors, doping, relaxation-time (tau) models
      transport/          Backend for Transport.py: calculators/ (Green's functions, leads, transmittance,
                          current), grid/, hamiltonian/, partition/, parsers/, io/, smearing/, workspace/
      sparse/             Sparse bond-list Hamiltonian, iterative solver, bands, DOS/PDOS, doubling
      phonon/             Phonopy interface, Born charges, IR/Raman, vibrational dielectric, QHA
      elphon/             Electron–phonon coupling: native coarse vertex from ph.x dvscf (dfpt_io, plane_waves,
                          pseudopotential_terms, dfpt_vertex, coupling_cache; wavefunction_symmetry unfolds an
                          irreducible-wedge nscf to the full grid), EPW/QE elph I/O, dense-q drivers,
                          Migdal–Eliashberg, absorption, mobility, self-energies; finite-difference route;
                          workflows/ = ElphonSystem + one function per property, the layer the example drivers
                          and paoflow-gen elphon call (system.py per crystal)
      models/             Tight-binding models, Slater–Koster fitting, band unfolding, surface projection
      pyskeaf/            Python SKEAF: de Haas–van Alphen extremal Fermi-surface orbits (CLI + adapter)
      arpes/              ARPES simulation: photoemission matrix elements of the PAO states (chinook formalism,
                          re-implemented), spectral functions with band-resolved self-energies (elphon/self_energy)
      agentic/            Library code of the agentic workflows (agentic/ folder below): qo_analysis/ (pyskeaf
                          orbits vs quantum oscillations; PAOFLOW.qo_analysis is a back-compat shim),
                          thermo_optics/ (T-dependent optics vs experimental data of any form: datasets with
                          provenance, PDF/raster digitising, metrics, plots: the shared toolkit),
                          transport/ (MobilityModel, ResistivityModel, Bloch-Gruneisen/Matthiessen baselines,
                          Boltzmann channel bridge), superconductivity/ (EliashbergModel, GapModel,
                          AnisotropicGapModel, Allen-Dynes/BCS baselines), arpes/ (ArpesModel, MDC curve
                          analysis, band-map images), nlo/ (NonlinearModel, point-group symmetry audit of
                          second-order tensors), campaign/ (Machine, Campaign, pw.x output and log parsing,
                          preflight checks, findings with an authority, background watcher); the elphon
                          adapters open a system folder via from_system
      basis_gen/          Generates atomic-orbital basis from pseudopotentials, UPF or POTCAR (paoflow-genbasis-ps,
                          generate_basis_shells in memory)
      gen/                Generators: QE input from AFLOW/C2DB (paoflow-gen-qe), main.py driver (paoflow-gen),
                          elphon_system.py + elphon_templates/ (paoflow-gen elphon writes a system folder; the
                          templates are the thin drivers copied into the cases examples/cases/<system>_elphon),
                          fermi_plotter
      graphics/           Color and plotting utilities
      writers/            BXSF / XSF / BoltzTraP2 writers
      records/            Run records and packages: recorder.py (@recorded, record_function_call, writes
                          paoflow_outputs.json; run_record.schema.json beside it), pack.py (paoflow-pack /
                          paoflow-unpack, RO-Crate zip). writers/output_manifest.py is a back-compat alias
      utils/              Constants, MPI communication, FFT grids, smearing, pyints (Gaussian integrals),
                          point_groups (crystal classes, rank-3 tensor symmetrisation, k-grid reduction)
      acbn0_native/, epsilon_native/, elphon_native/   Optional bridges to the Rust extension, with pure-Python fallback
      defs/               Back-compat shim that aliases legacy PAOFLOW.defs.* imports and emits FutureWarning
    rust/paoflow_rs/      Optional Rust (PyO3 + rayon) kernels for ACBN0 ERIs, epsilon/JDOS and the e-ph absorption
                          kernel; one pool tied to the MPI core budget. Parity < 1e-12
    tests/unit/           Fast unit tests, organized by subpackage; they read only tests/data and PSEUDOS/library
    tests/data/           Tracked unit-test fixtures (Si save + outputs, Pt BXSF, ...; README lists each)
    tests/integration/    qe/, transport/, TBmodel/: example-driven runs compared against Reference data; the qe/ and
                          transport/ job folders hold the QE inputs of the published asset saves; docs/: the page
                          test (runs the Learn pages on their base cases, checks tutorials against the case drivers)
    examples/             cases/: every example, one folder per calculation (inputs, README, case.json; Studio
                          'Examples…', `paoflow-gen --example`). Generator cases: the workflow + answers of
                          paoflow-gen (QE property runs, Landauer, ACBN0). Scripts cases ("workflow": "scripts",
                          their drivers and steps in case.json): <system>_elphon system folders (system.py, qe/,
                          phonons/ coupling/ superconductivity/ optics/ transport/ arpes/), NLO (gaas_nlo with
                          REPORT.md, ges_nlo, *_nlo_model), TB models (*_tb_model, si_slater_koster_model),
                          unfolding, bi_pyskeaf, nbsn2_qo_analysis, vasp_*, *_basis_presets, si_sparse_backend,
                          al_transport_defect. README lists them; clean_runs.py cleans runs made in place.
                          The Learn pages never edit the cases: a page names its base case in its tip and keeps
                          its own workflow (notebook, or docs/learn/howtos/<task>/<name>.py with figures.py) and
                          extra inputs beside it; src/PAOFLOW/gen/case_data.json pins the archive of a case in the
                          release case-data (`paoflow-gen --example <case> --with-data`)
    BASIS/                Per-element radial orbital tables (e.g. BASIS/Si/3P.dat) for internal projections
    PSEUDOS/              Norm-conserving pseudopotential sets (nc-sr-05, nc-fr-04 PBE standard); library/: one
                          copy of every UPF the cases and the tests use
    agentic/              Agentic workflows run on top of the library (not installed). skeaf/: playbook,
                          prompts, templates, git-ignored projects/; has its own AGENTS.md / CLAUDE.md
                          thermo_optics/: same layout, optics-vs-experiment playbook (PAOFLOW.agentic.*)
                          transport/, superconductivity/, arpes/: same layout, one playbook each over the
                          elphon system folders (mobility/resistivity, alpha2F/Tc/gaps, band maps/kinks)
                          nlo/: same layout for the non-linear optics outputs (SHG, shift current)
                          campaign/: same layout, orchestrating and watching campaigns on several machines
                          (plan, preflight, pilot, watcher, interventions within report/act/ask)
    docs/                 Sphinx + MyST site (Read the Docs): learn/ (tutorials/, howtos/, theory/; each tutorial
                          and how-to names its base case in its opening tip; examples.md, the catalogue of the
                          cases, is written by conf.py from case.json), studio/ (PAOFLOW Studio), api/,
                          benchmarks/ (PAOFLOW against other codes: one folder per
                          benchmark with its run script, data in the release benchmarks), internals/ (developer notes)
    .github/              CI workflows; assets_generation/: the integration-test tarballs, and cases/ (build and
                          upload the case data, release case-data)
    ```

5. **Architecture and design rules**
    - Standard workflow in `main.py` (see `tests/integration/qe/example01/main.py`, or the driver
      `paoflow-gen --example si_bands_transport` writes):
      `PAOFLOW(savedir=...)` → `read_atomic_proj_QE()` → `projectability()` → `pao_hamiltonian()` → `bands()` / `interpolated_hamiltonian()` → `pao_eigh()` → `gradient_and_momenta()` → `adaptive_smearing()` → `dos()` / `transport()` / ... → `finish_execution()`
    - Transport workflow: after building the PAO Hamiltonian, run `Transport(paoflow.data_controller)` → `define_partition` → `build_hamiltonian_blocks` → `configure_*` → `compute_leads_self_energy` → `compute_greens_functions` → `compute_transmission` / `compute_dos` / `compute_current`
    - Orchestrators (`PAOFLOW.py`, `Transport.py`) expose physics-named methods and call procedural backend functions in the subpackages. `main.py` must read as a physics workflow and must not reach into internal arrays
    - Shared state goes through `DataController` (`arrays, attr = self.data_controller.data_dicts()`). Store data there only when a later step reuses it; keep scratch arrays local
    - Do not rename existing `do_*` modules. Do not use the `do_*` prefix for new modules; give them descriptive names
    - Pass inputs as Python arguments. Do not add YAML/JSON config files for runtime configuration
    - Refactors must not change numerical output
    - joblib/loky parallelism (`sk_fitting`, `band_unfold`, `sparse_bands`, `pyskeaf`) must stay within the MPI rank's core budget. Pass every `n_jobs`/`n_workers` through `resolve_n_jobs` (and cap thread pools with `core_budget()`) from `src/PAOFLOW/utils/parallel_resources.py`. Importing `PAOFLOW` exports `LOKY_MAX_CPU_COUNT` under `mpirun`
    - Sparse backend: never materialize dense `(nk, nawf, nawf)` or `(nawf, nawf, nR)` tensors. Unsupported methods must raise loudly, with no silent fallback to dense
    - A new public `PAOFLOW.py` method or argument ships with its sparse side in the same change; if it stays dense-only, the specific obstacle goes in `DENSE_ONLY_REASONS` (`src/PAOFLOW/sparse/dispatch.py`)
    - FAIR records: a new output file ships with its catalogue term, definition and units in the same change (`src/PAOFLOW/results/catalogue.py`, `vocabulary.py`); a workflow function outside the orchestrators that writes files ships with its `record_function_call`. The record holds relative paths only, and no host, user or job names

6. **Testing**
    - Run all tests with `pytest`, or select with `pytest -m unit`, `pytest -m integration`, `pytest -q tests/unit/<pkg>`, `pytest tests/... -k exampleNN`. Integration tests that take minutes on a 4-core runner carry `@pytest.mark.slow`; CI runs `-m "integration and not slow"` and splits the electron-phonon suite into three parallel groups (core, workflows, arpes)
    - Integration tests only run PAOFLOW; they do not run QE. The `*.save/` and `Reference/` inputs are downloaded as release-asset tarballs (see `tests/integration/qe/README.md` and `tests/integration/transport/README.md`). The generators live in `.github/assets_generation/`
    - New features ship with tests. Keep them fast by using reduced grids and k-points
    - Unit tests never read `examples/`: small data go to `tests/data/` (with a line in its README), UPFs to
      `PSEUDOS/library/`. CI runs `tests/unit` in the `unit-tests` job (groups solvers, response, core)

7. **Style, CI and branches**
    - Ruff lint and format run through pre-commit: line length 100, single quotes. Run `pre-commit run --all-files` before committing. `BASIS/` and `examples/` are excluded
    - CI (`.github/workflows/ci.yaml`) runs on PRs into `develop`: pre-commit, then the QE and transport integration matrices under MPI
    - `develop` is the integration branch, and PRs into `main` are only accepted from `develop`. Feature work happens on branches such as `develop-marco`
    - Never commit autonomously. Stage nothing and run no `git commit` unless the user asks for a commit in the current message; a request to commit in an earlier message does not carry over to later work
    - Docs: `./docs/serve_docs.sh` gives a live preview, and `--full` builds with source links. Developer notes are in `docs/internals/`

8. **Task Estimation Rules**
    - When estimating completion times for a task, you must assume an AI agentic execution speed, NOT human developer hours.
    - Base your velocity on immediate code generation, automated file reading, and syntax checking.
    - Unless a task requires heavy architectural rewrites, enforce a maximum estimate cap of 15–30 minutes per file modification.
    - If a task is trivial (e.g., reading a file or mapping a configuration), estimate it in seconds or minutes, not hours.
