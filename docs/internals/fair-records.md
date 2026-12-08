# Run records and packages for sharing

Every PAOFLOW run writes a run record, `paoflow_outputs.json`, into its output folder. The aim is
that a user gets FAIR data (findable, accessible, interoperable, reusable) for any calculation
without doing anything for it, and can share a calculation with one command. The drivers are the
data-availability statements of journals and funders, and the user's own reproducibility.

What a code change owes this mechanism (a new output file, a new workflow function, a new input
file type) is the checklist of `.agents/skills/fair-records/SKILL.md`; this page is the design.

There is no flag: the record is always written. Nothing is uploaded anywhere; the mechanism ends at
a zip file a user deposits by hand.

**What "complete" means here.** PAOFLOW's part is done when every run is *FAIR-ready*: its record
and its package carry everything a repository needs, and a person deposits the package. The
principles that need a running service stay with the repository (Zenodo, `docs/studio/run-records.md`):
the persistent identifier and its registration in a searchable index (F1, F4; the package carries
a DOI reserved before packing), retrieval by identifier over HTTPS (A1), and metadata that outlives
the data (A2). PAOFLOW answers for the metadata (F2, F3), the open formats and vocabularies (I1–I3),
and the licence and provenance (R1). Decided on 2026-12-07.

| Word | Meaning |
|---|---|
| Run record | `paoflow_outputs.json`, one per output folder, one entry per run |
| Case | One calculation as a folder: DFT inputs, driver script, output folders, `case.json` |
| Package | The zip that `paoflow-pack` makes from a case |
| Term | One entry of the results catalogue (`bands`, `dos`, ...): the name of an output type |

## What touches the orchestrators

This is the part a maintainer of `PAOFLOW.py` and `Transport.py` needs to know.

- One class decorator, `@recorded` (`src/PAOFLOW/records/recorder.py`), sits above
  `@sparse_aware` on `PAOFLOW` and on `Transport`. It wraps the constructor and every public
  method. No method body changes, and no method or argument is added, so no sparse role changes.
- The wrapper only observes. It passes arguments and results through unchanged, keeps name,
  docstring, signature and the sparse role of each method (`functools.wraps`), and re-raises any
  exception of the method. Output files are not touched: units travel in the record, not in file
  headers.
- Only rank 0 records, and only the calls the script makes. A public method called from another
  one (the constructor's `memory_check`, `report_module_time`, the sparse engine calling the
  host) is not recorded.
- Because the decorator is the outermost one, a call is recorded once, before it is routed to
  the dense or the sparse engine. `call_dense` (`src/PAOFLOW/sparse/dispatch.py`) now unwraps
  with `inspect.unwrap` to reach the dense body through both wrappers.
- After each recorded call rank 0 rewrites the record (read, replace the entry of this run,
  write to a temporary file, rename). The cost is one walk of the output folder; hashing happens
  once for the inputs and once at the end for the outputs.
- A failure while writing the record prints one line and never stops the run.
- `finish_execution()` no longer writes the record itself; its wrapper marks the run finished.
- The state of a run (identifier, calls) lives on the `DataController`, so a `Transport` built
  on the data controller of a `PAOFLOW` object continues the same entry.

## The record, version 2

Version 2 only adds keys to version 1; Studio reads the keys generically.

| Key | Content |
|---|---|
| `run_id` | UUID of the run |
| `status` | `unfinished` until `finish_execution()` returns, then `finished`. A killed or crashed script leaves `unfinished` |
| `started_utc`, `finished_utc` | UTC times (the local-time `started`, `finished` remain) |
| `inputs` | DFT engine, its full version string, the functional, cell and positions (bohr), species with pseudopotential names, and size and sha256 of the XML files and pseudopotentials of the save folder. Since 2026-12-07 also the settings of the run that wrote the save, read from its XML (`dft_settings`): `ecutwfc_ev`, `ecutrho_ev`, `conv_thr_ev`, `smearing_type`, `smearing_width_ev`, `kmesh`, `kmesh_offset` (shift from Γ in mesh steps). Since 2026-12-08, for QE, also its parallel layout and duration: `mpi_ranks`, `threads_per_rank` (`<parallel_info>`) and `wall_seconds` (`<timing_info>`, PWSCF total); `vasprun.xml` states neither. They describe that run, usually the nscf run, not the scf run before it |
| `script` | Path and sha256 of the driver script |
| `calls` | The method calls in order: name, resolved arguments (defaults included), seconds, peak memory of rank 0, `ok` or `failed` |
| `replayable` | False when an argument could only be described (below) |
| `environment` | Versions of Python, numpy, scipy, mpi4py; whether the Rust kernels load |
| `infrastructure` | MPI ranks, threads per rank, nodes and cores (Slurm or PBS variables when set), CPU model, total memory, BLAS library of numpy |
| `files[*]` | As before (path, size, term, labels), listed recursively, plus `axes` (quantity and unit from the catalogue) and, once the run finished, `sha256` |

Rules:

- Arguments: scalars, lists and dicts are stored as they are; an array as shape, dtype and
  sha256; an object (a `TauModel`) as class name and `repr`; a callable as its qualified name.
  The last three make the run "described, not replayable from the record alone".
- Hashing: files up to 50 MB (`HASH_LIMIT`, a first guess) are hashed by the run. Larger files
  are recorded by size and modification time and hashed by `paoflow-pack`.
- Privacy: paths are relative (inputs to the working folder, outputs to the output folder). The
  record holds no hostname, user name, cluster or partition name, or scheduler job ID. An
  absolute path given as an argument is made relative to the current folder, or cut to its last
  name when it lies outside. The same holds for `savedir`.
- Other inputs: the plain-function paths pass their input files or folders to
  `record_function_call(..., inputs=[...])`; `stamp_inputs` hashes the phonon files (`*.dyn*`,
  `*.fc`, `dvscf`, `phonopy*.yaml`, `*.epb*`) and the XML of a save, under `input_files`, and
  reads a version only where a file states it (`input_versions`: phonopy from `phonopy.yaml`,
  QE from `data-file-schema.xml`). The `ph.x` and EPW files PAOFLOW reads state no version.
- Parent runs: the files `restart_load` and `load_sparse_hamiltonian` read back (`_loaded_files`)
  go to `input_files` with their sha256. The run that wrote them is the one whose record lists
  the same sha256 among its files; no `parents` key is needed.
- The record is an output. Nothing reads it back as the configuration of a run.
- There is no cap on the number of runs in one record.

## Vocabulary

The results catalogue (`src/PAOFLOW/results/catalogue.py`) is PAOFLOW's controlled vocabulary.
Each `Kind` gains a one-sentence definition, real units where they are empty today, and optional
links to shared terms. A published term keeps its meaning; a changed definition gets a new term.

A local term identifies a file layout (columns, units, energy reference, how spin and tensor
components split across files). A shared term identifies the physical concept. Both are kept.

| Role | Vocabulary | Address pattern |
|---|---|---|
| Quantity and unit on each axis | QUDT | `https://qudt.org/vocab/quantitykind/<Name>` |
| What the dataset is about | APS physics subject headings | `https://doi.org/10.29172/<uuid>` |
| Crystal structure | OPTIMADE property definitions | `https://schemas.optimade.org/defs/v1.2/properties/optimade/structures/<name>` |

Licences (read on 2026-11-20): QUDT and OPTIMADE are CC BY 4.0. The physics subject headings of
the American Physical Society are CC0 1.0 (concepts, relationships and identifiers free for any
use), but the society reserves the short name of that vocabulary: no permission was asked, so
the name is not written anywhere in the code, the docs or the packages; only the concept
addresses are used. PAOFLOW links to the terms of all three and writes its own definitions:
never copy a definition, a unit table or a UCUM code from them. All 92 definitions were compared
with every text of the QUDT quantity-kind vocabulary on 2026-11-20: the longest shared run is
four ordinary words ("in units of the"). The credits are on the user page
(`docs/studio/run-records.md`).

Terms with no shared counterpart stay local with their definition. NOMAD's dataset-level terms
are added when their addresses resolve (they did not on 2026-11-19). On 2026-12-07 the address of
NOMAD's `HoppingMatrix` (`http://fairmat-nfdi.eu/taxonomy/HoppingMatrix`, the counterpart of the
two Hamiltonian terms) still returned 404, and QUDT has no unit for the bohr (only the constant
`BohrRadius`), so lengths in bohr carry the quantity kind `Length` and no unit address.

## `paoflow-pack` and `paoflow-unpack`

- `paoflow-pack` works in any folder that holds a run record and needs no arguments. It asks,
  in plain words, what only a person knows: title, authors (with ORCID), licence (CC-BY-4.0 on
  Enter), and optionally the name of the machine and a DOI reserved on Zenodo. The answers go to
  `case.json` (new keys `authors`, `license`, `doi`) and can be given as command-line arguments.
- For the Zenodo route through `rocrate-inveniordm` (its `mapping.json`, read 2026-12-07): the
  DOI is the crate root's `identifier` (`https://doi.org/...`), `keywords` is a list (the tool
  makes one subject per element and does not split a string), and the SPDX licence entity
  carries `identifier` (the tool takes the licence link from it, not from `@id`). The tool types
  a record whose `mainEntity` is a `ComputationalWorkflow` as a workflow; the user page tells
  the person to set *Dataset* in the draft, since changing `mainEntity` breaks the profile.
- It computes the hashes the runs deferred and writes, at the top of the package,
  `ro-crate-metadata.json` (Workflow Run Crate when a driver script exists, Process Run Crate
  otherwise; each term a `DefinedTerm` with `sameAs` links) and a `README.md` for people.
- The package holds outputs, driver script, DFT inputs, pseudopotentials, `figures.json`, the
  coupling-cache records and the campaign journal. Wavefunctions are referenced by hash and not
  included. Studio's `jobs.json` is excluded.
- A checklist in ordinary words reports what is missing. It never blocks; the zip is always
  written.
- `paoflow-unpack <zip>` checks every hash, lays out the case folder and prints the steps to
  reproduce. It does not re-run anything.

As built (`src/PAOFLOW/records/pack.py`; `pack()` and `unpack()` are the functions Studio will
call):

- The folder to pack is the one the script ran in. Records are searched below it; a path a
  record names (inputs, script) is looked up from the record's folder upwards, since a record
  does not know where the packed folder starts.
- Files are taken by an allow-list: what the records name, plus `EXTRA_FILES` (`*.py`, `*.in`,
  `INCAR`/`KPOINTS`/`POSCAR`, UPFs, `case.json`, `README.md`, `figures.json`, `g_ReRp_*.json`,
  `JOURNAL.md`, `STATUS.md`). Job logs and shell scripts stay out (they name machines).
- Re-runs: the last run that lists a file describes it; earlier entries keep their history in
  the record but lose the file in the crate. A file whose content differs from the checksum of
  that run is reported as changed.
- Not packed, listed by sha256 in the README: the other files of a DFT save (wavefunctions,
  charge density) and `POTCAR` (VASP licence).
- Every hash, deferred or not, is computed at pack time and written to the crate (`sha256` on
  each `File`); the run records are not rewritten. `paoflow-unpack` verifies against the crate.
- Profiles: Process Run Crate 0.6 and Workflow Run Crate 0.6 on RO-Crate 1.3 (the versions
  current on 2026-11-20). One `CreateAction` per run with results; an unfinished run is a
  `FailedActionStatus`. Formal parameters are optional in the profile and not written.
- Resources (2026-12-08): each `CreateAction` has `resourceUsage` (Workflow Run Crate term) pointing to `PropertyValue`s: wall time of the PAOFLOW steps (the sum of `calls[].seconds`, so time between steps is not counted; `unitCode` QUDT `SEC`), MPI ranks, threads per rank. Peak memory is left out while only rank 0 is measured. The README gives the same time under each run's steps, and the DFT wall time and layout in its *DFT calculation* section; the DFT run has no `CreateAction`.
- The README of the folder itself is packed as `README.case.md`; the generated one is
  `README.md`.
- Several workflows, one DOI (a paper): pack their parent folder. Each run has a workflow
  folder, the folder of its driver script (of its record when the script is not found). With
  two or more, the crate adds one `Dataset` per folder (`@id` `<folder>/`, its files in
  `hasPart`, its runs in `mentions`, name and summary from its own `case.json` when it has one,
  the folder name and a generated summary otherwise); the root `hasPart` keeps every file as
  well. The README writes one *Material and DFT calculation* section per distinct setup (inputs,
  k grid, Fermi energy) with the folders that used it. One folder gives the same package as
  before. Symlinked folders are not followed: the workflows must be real folders below the
  parent; a DFT save they share can sit once in the parent.
- Neither command contains network code.

## Studio

A richer "Run information" entry, a "from this run" line under each plot, and a "Package for
sharing" button that calls the code of `paoflow-pack`. The record never depends on Studio.

## Status

| Part | State |
|---|---|
| Recorder, incremental writes, record version 2 for `PAOFLOW` and `Transport` | Done |
| Records for the electron-phonon writers and the `pyskeaf` command line (`record_function_call`, one explicit call each) | Done |
| Library tight-binding runs (`models/_paoflow_runner.py`) | Covered by the recorder; they stay `unfinished` because they return the object without `finish_execution()`. Known limit, kept: the caller owns the object and may go on with it |
| DFT numerical settings, parent links, reserved DOI in the package, Zenodo mapping | Done (2026-12-07) |
| Several workflow folders in one package (one `Dataset` per folder, materials per folder) | Done (2026-12-08) |
| JSON Schema (`records/run_record.schema.json`), definitions and shared-term links (`results/vocabulary.py`), user page (`docs/studio/run-records.md`) | Done |
| Units that are empty in the catalogue | Not a catalogue matter: most are dimensionless (ε, n, k, reflectivity, emissivity, α²F, transmission) or a point index (k path); the frequency axis of the phonon and IR/Raman files takes the `units` argument of the call that wrote the file (`run_record`). With `twoD=True` the conductivities become sheet values: `run_record` applies `sheet_unit` (S/cm to e²/ħ), as the file headers do; the Rashba–Edelstein `twoD` only rescales by `lt/st` and keeps its unit. Done |
| Versions and hashes of the phonon and electron-phonon inputs (ph.x, phonopy, EPW) | Done (`stamp_inputs`); `phonon_dispersion` and the writers that carry the saves pass them |
| Structure terms (QUDT, OPTIMADE) | Done (`STRUCTURE` in `results/vocabulary.py`) |
| `paoflow-pack`, `paoflow-unpack` | Done; the crate passes `roc-validator` 0.14 at the required level (the test skips without the validator). At the recommended level the remaining findings are deliberate: no `publisher` (the repository is not known when packing), the driver script has no address, version or Bioschemas profile (it is a file of the package, not a registered workflow), and `actionStatus` is written as a link, as in the profile's examples, where the validator expects text |
| Studio: readable *Run information* (`load_manifest`), the *From this run* line under each plot (`run_note`, from the `call` index the record keeps per file), the *Package for sharing* button (`/api/results/package`, the code of `paoflow-pack`) | Done |
| Opening an unpacked folder as a case in Studio | Done: a folder with a `case.json` gives the Runs tab its steps when it is opened (`/api/cases/here`), unless a plan is already stored for it; its results open in the Results tab |

Out of scope: upload to any repository (a person deposits; `rocrate-inveniordm` is documented,
not called), `CITATION.cff` and a DOI for the code, a flag to switch the record off, headers in
`.dat` files or new output formats, a command that re-runs a case and compares numbers (provenance
suffices for R1; the integration tests compare against reference data), a NOMAD parser
(`nomad-simulations` plugin; no NOMAD user has asked, and the crate carries the metadata), an
OPTIMADE endpoint (PAOFLOW keeps no results database to serve) and an
OPTIMADE client (`paoflow-gen-qe` already reads AFLOW and C2DB).
