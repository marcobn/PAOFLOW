# The run record

Every PAOFLOW run writes a run record, `paoflow_outputs.json`, into its output folder. You do
not switch it on and there is nothing to configure. It answers, months later, the questions a
data-availability statement or a referee asks: which calculation produced this file, with which
code, from which inputs, in which units.

## What it holds

One entry per run of the folder:

- an identifier, and when the run started and finished (UTC);
- the PAOFLOW version, and the commit when PAOFLOW runs from a git checkout;
- the DFT calculation it started from: code and version, functional, cell, atoms,
  pseudopotentials, a checksum (sha256) of the input files, and the numerical settings of the run
  that wrote the save (cutoffs, convergence threshold, smearing and k mesh, energies in eV);
- your script, with its checksum, and every PAOFLOW call it made, in order, with the arguments
  (defaults included), the time and the memory each took;
- the versions of Python, numpy, scipy and mpi4py;
- the machine as far as it matters: MPI ranks, threads, CPU model, memory, BLAS library;
- every file the run wrote: what it is (its *term*, below), the quantity and unit of its axes,
  its size and its checksum.

The record is rewritten after every call. If the job is killed, the record is there, marked
`unfinished`, and shows the last call that completed. `finish_execution()` marks it `finished`.

It never holds the name of the machine, your user name, a job number or an absolute path.

The output files themselves do not change: units and meaning travel in the record, not in file
headers.

A run that starts from a file of an earlier run (`restart_load`, `load_sparse_hamiltonian`)
lists that file with its checksum: the earlier run is the one whose record has a file with the
same checksum.

For the electron-phonon steps the record also lists the phonon inputs (dynamical matrices,
force constants, `dvscf` files, `phonopy.yaml`) with their checksums, and the phonopy version
when `phonopy.yaml` states it.

In PAOFLOW Studio the record is the *Run information* entry of the Results tab: the facts of the
run in a table, then the steps in order with the time and memory of each, the structure, the
input files, and every file written with its quantities, units and the step that wrote it.
Under each plot a line starting with *From this run* names the run that wrote the file: when it
started, its identifier, the PAOFLOW version and commit, and the call of your script.

## Sharing a calculation

In the folder where you ran your script:

```bash
paoflow-pack
```

It asks five things (title, authors, licence, and optionally the name of the machine and a DOI
reserved on Zenodo; Enter accepts the value in brackets; an author is a name, then an ORCID if
you have one, then a comma and the affiliation:
`Ada Lovelace 0000-0002-1825-0097, University of London`) and writes `<folder>-package.zip`.
That one file is what you deposit on Zenodo (below) to get a DOI for a data-availability
statement.

The package holds the output files, your scripts, the DFT input files and pseudopotentials, the
run records, and two files written for it:

- `README.md`: the calculation for a person to read: material and structure, DFT settings,
  PAOFLOW version, the steps in order, and a table of every file with its quantities and units;
- `ro-crate-metadata.json`: the same for programs (a
  [Workflow Run Crate](https://www.researchobject.org/workflow-run-crate/)), with the checksum
  of every file.

It ends with a checklist of what a reader will look for:

```text
  [x] Run record found: 1 run(s), 22 output file(s)
  [x] DFT inputs found (3 files)
  [ ] No Quantum ESPRESSO input files (*.in) here: add them so others can redo the DFT steps
  [x] Authors: Ada Lovelace
```

In PAOFLOW Studio the **Package for sharing** button of the Results tab does the same: it asks
the same four things in a dialog, writes the same zip and shows the same checklist.

A line marked `[ ]` is advice: the package is written in every case, and you can run
`paoflow-pack` again after fixing it. Your answers are kept in `case.json`, so the second time
Enter is enough.

Good to know:

- Wavefunctions and charge densities are not packed (they are large and can be recomputed);
  the README lists them with their checksums. A VASP `POTCAR` is never packed (its licence
  does not allow it).
- Only files PAOFLOW knows are packed: job logs and anything else in the folder stay out.
- When a script ran several times, each file is described by the last run that wrote it.
- Several workflows behind one paper, one DOI: put their folders (real folders, not links)
  in one parent folder and run `paoflow-pack` there. The package lists each folder as a part of
  its own, named by the folder's `case.json` title when it has one, and the README gives each
  material and DFT setup with the folders that used it. A DFT save they all use can sit once in
  the parent folder.
- For scripts and batch jobs: `paoflow-pack --no-questions --title "..." --author "Name ORCID, Affiliation" --doi 10.5281/zenodo.<n>`.
- The DOI question is not in the Studio dialog yet: give it once on the command line, and
  `case.json` keeps it for the button.
- Nothing is uploaded. Neither command uses the network.

## Deposit on Zenodo

PAOFLOW makes the package; a person publishes it. Zenodo gives the DOI, keeps the record
findable and keeps its metadata available even if the files are withdrawn. Two routes:

**By hand, with the DOI inside the package** (recommended):

1. On [zenodo.org](https://zenodo.org) start a new upload, reserve a DOI (*Get a DOI now!*)
   and save the draft. A reserved DOI is lost if the draft is deleted.
2. Pack with it: `paoflow-pack --doi 10.5281/zenodo.<n>` (or answer the question). The DOI
   goes into `case.json`, the README and the `identifier` of `ro-crate-metadata.json`.
3. Upload the zip into that draft and fill in the form from the package's `README.md`: title,
   description, authors with ORCID, licence, keywords. *Resource type*: **Dataset**.
4. Review and publish. Cite the DOI in the data-availability statement.

**With [rocrate-inveniordm](https://github.com/ResearchObject/ro-crate-inveniordm)**, which
fills in the form from `ro-crate-metadata.json`:

```bash
pip install rocrate-inveniordm
paoflow-pack
paoflow-unpack si_bands-package.zip          # the tool reads a crate folder
export INVENIORDM_BASE_URL=https://zenodo.org/   # try https://sandbox.zenodo.org/ first
export INVENIORDM_API_KEY=<token with the deposit:write and deposit:actions scopes>
rocrate_inveniordm si_bands-package
```

It creates a draft; nothing is published. In the draft set *Resource type* to **Dataset** (the
tool proposes *Workflow*, since the package's main entity is your driver script), check the
authors and the licence, and publish. Then run `paoflow-pack --doi <the DOI>` once more, so
your own copy records the DOI (the deposited package does not carry it on this route).

## Opening a package

To open a package someone gave you:

```bash
paoflow-unpack si_bands-package.zip
```

It checks every file against its checksum, lays the calculation out as a folder (open it in the Results
tab of PAOFLOW Studio: the results, and under *Inputs* the scripts, the DFT input files, the
README and `case.json`; the Runs tab lists its steps) and prints the steps to reproduce it, in
order. It runs nothing.

The scripts in a package are someone else's code: read them before you run them. The checksums
show that the files are the ones that were packed, not who packed them, so take packages from a
source you trust (the repository record cited in the paper). A package that would unpack to more
than 20 GB is refused; if you expect one that large, pass `--max-size <GB>` (`0` for no limit).

## Format

The record is JSON. Its schema ships with the package
(`PAOFLOW/records/run_record.schema.json`); later versions only add keys.

```{literalinclude} ../../../src/PAOFLOW/records/run_record.schema.json
:language: json
```

## Terms

Each output file is labelled with a term: the name of its file layout (columns, units, energy
reference, how spin and tensor components split across files). A term keeps its meaning across
versions. Where a shared vocabulary has the physical concept, the term links to it: a quantity
kind of QUDT, a subject heading (the links named *subject*), or a structure property of OPTIMADE.
The definitions in the tables are PAOFLOW's own; only the links point to the shared vocabularies.

Credits and licences of the linked vocabularies:

- Quantity kinds: [QUDT](https://qudt.org/), by QUDT.org, licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Structure properties: the [OPTIMADE](https://www.optimade.org/) specification, by the Materials
  Consortia, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Subject headings: the physics subject headings published by the American Physical Society,
  whose concepts and identifiers are released under
  [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). PAOFLOW is not affiliated with
  or endorsed by the American Physical Society.

<!-- vocabulary: python -m PAOFLOW.results.vocabulary -->
| Term | Category | Definition | Shared terms |
|---|---|---|---|
| `manifest` | Run information | The run record: what the runs of this folder did and wrote. |  |
| `script` | Inputs | A Python script of the calculation: a PAOFLOW driver or a plotting script. |  |
| `dft_input` | Inputs | An input file of the DFT code: a Quantum ESPRESSO namelist input (pw.x, projwfc.x, ph.x, ...) or a VASP INCAR, KPOINTS or POSCAR. |  |
| `readme` | Inputs | The description of the calculation for people, in Markdown. |  |
| `case` | Inputs | The description of the calculation for PAOFLOW: title, summary, authors, licence and the steps that reproduce it. |  |
| `berry_bands` | Topology and Hall | Berry curvature (or its spin or orbital counterpart) of one tensor component along the band path, one column per k-point index. | [subject](https://doi.org/10.29172/8abddf0b-ea8e-4c03-af96-883903427079) |
| `bands` | Electronic structure | Band energies along a k-path: the k-point index, then one column per band, one file per spin channel. Energies are relative to the Fermi level. |  |
| `site_projected_bands` | Electronic structure | Band energies along a k-path with the weight of each band on the atomic sites. Energies are relative to the Fermi level. |  |
| `velocity` | Electronic structure | Band velocity along one Cartesian direction on the k-path, one column per band. |  |
| `sphere_pdos` | Electronic structure | Density of states projected on the angular momentum l inside the sphere about one atom (the one-centre expansion of the states), per spin channel; the channel interstitial is the rest of the density of states, outside the spheres and above the largest l inside them. It does not depend on the orbital basis. Energies are relative to the Fermi level. | [EnergyDensityOfStates](https://qudt.org/vocab/quantitykind/EnergyDensityOfStates), [subject](https://doi.org/10.29172/aaff2519-9891-4d4e-a067-1ea36b6b08d4) |
| `sphere_pdos_sum` | Electronic structure | Density of states inside the atomic spheres: the sphere-projected densities of states summed over the atoms and l, per spin channel. Energies are relative to the Fermi level. | [EnergyDensityOfStates](https://qudt.org/vocab/quantitykind/EnergyDensityOfStates), [subject](https://doi.org/10.29172/aaff2519-9891-4d4e-a067-1ea36b6b08d4) |
| `pdos` | Electronic structure | Density of states projected on one atomic orbital, per spin channel. Energies are relative to the Fermi level. | [EnergyDensityOfStates](https://qudt.org/vocab/quantitykind/EnergyDensityOfStates), [subject](https://doi.org/10.29172/aaff2519-9891-4d4e-a067-1ea36b6b08d4) |
| `dos` | Electronic structure | Density of states of the PAO Hamiltonian, or the sum of its projections, per spin channel. Energies are relative to the Fermi level. | [EnergyDensityOfStates](https://qudt.org/vocab/quantitykind/EnergyDensityOfStates), [subject](https://doi.org/10.29172/aaff2519-9891-4d4e-a067-1ea36b6b08d4) |
| `spin_texture` | Electronic structure | Expectation value of the spin (or orbital) operator on each band along a k-path. |  |
| `fermi_surface` | Electronic structure | Band energies on the full k-grid in XCrySDen BXSF format, all bands that cross the chosen window in one file. | [subject](https://doi.org/10.29172/78d12677-c7dc-427e-acd7-cbff78a1713f) |
| `hamiltonian` | Electronic structure | Real-space PAO Hamiltonian in the Wannier90 hr.dat text layout: every matrix element between two orbitals on every lattice vector of the k-grid, real and imaginary part in eV, one file per spin channel. Energies are on the scale of the Hamiltonian of the run. The cell, the atoms and the orbitals are in the Wannier90 files of the same seedname (terms hamiltonian_win and hamiltonian_centres). | [Energy](https://qudt.org/vocab/quantitykind/Energy), [subject](https://doi.org/10.29172/5e2e9bde-5b3f-4239-80bf-378c5e279976) |
| `hamiltonian_bonds` | Electronic structure | Real-space PAO Hamiltonian of the base cell as a list of bonds in NumPy format: orbital pair, lattice vector, complex matrix element in eV, bond vector and length in bohr, with the cell, the atomic positions, the label of each orbital and the truncation that was applied. | [Energy](https://qudt.org/vocab/quantitykind/Energy), [Length](https://qudt.org/vocab/quantitykind/Length), [subject](https://doi.org/10.29172/5e2e9bde-5b3f-4239-80bf-378c5e279976) |
| `hamiltonian_win` | Electronic structure | Wannier90 input file of a PAO Hamiltonian: the number of orbitals, whether they are spinors, the cell and the atoms in bohr, and one projection per orbital (site, l and the real spherical harmonic) in the order of the Hamiltonian. | [LatticeVector](https://qudt.org/vocab/quantitykind/LatticeVector), [ParticlePositionVector](https://qudt.org/vocab/quantitykind/ParticlePositionVector), [subject](https://doi.org/10.29172/5e2e9bde-5b3f-4239-80bf-378c5e279976) |
| `hamiltonian_centres` | Electronic structure | Wannier90 centres file of a PAO Hamiltonian: the centre of each orbital, which is its atom, then the atoms, in angstrom. | [ParticlePositionVector](https://qudt.org/vocab/quantitykind/ParticlePositionVector), [subject](https://doi.org/10.29172/5e2e9bde-5b3f-4239-80bf-378c5e279976) |
| `fermi_sheet` | Quantum oscillations | Energies of a single band on the k-grid in BXSF format, the input of pyskeaf. | [subject](https://doi.org/10.29172/78d12677-c7dc-427e-acd7-cbff78a1713f) |
| `effective_mass` | Electronic structure | Effective-mass tensors of the band extrema, in units of the electron mass. | [EffectiveMass](https://qudt.org/vocab/quantitykind/EffectiveMass) |
| `projectability` | Electronic structure | Projectability of each Kohn-Sham state on the atomic-orbital basis against its energy. |  |
| `boltzmann` | Boltzmann transport | A Boltzmann transport tensor in the constant relaxation-time form (conductivity, Seebeck coefficient, electronic thermal conductivity or power factor) against the chemical potential, for each temperature. | [ElectricConductivity](https://qudt.org/vocab/quantitykind/ElectricConductivity), [SeebeckCoefficient](https://qudt.org/vocab/quantitykind/SeebeckCoefficient), [ThermalConductivity](https://qudt.org/vocab/quantitykind/ThermalConductivity) |
| `hall_coefficient` | Boltzmann transport | Hall coefficient from Boltzmann transport against the chemical potential, grouped by temperature. | [HallCoefficient](https://qudt.org/vocab/quantitykind/HallCoefficient) |
| `nernst` | Boltzmann transport | Nernst coefficient per relaxation time from Boltzmann transport against the chemical potential, grouped by temperature. |  |
| `doping` | Boltzmann transport | Chemical potential against temperature at a fixed n- or p-type carrier concentration. |  |
| `doped_transport` | Boltzmann transport | Resistivity, conductivity, Seebeck coefficient and chemical potential of a doped semiconductor against temperature. | [ElectricConductivity](https://qudt.org/vocab/quantitykind/ElectricConductivity), [SeebeckCoefficient](https://qudt.org/vocab/quantitykind/SeebeckCoefficient) |
| `conductivity_component` | Boltzmann transport | One Cartesian component of the conductivity against energy, per spin channel. | [ElectricConductivity](https://qudt.org/vocab/quantitykind/ElectricConductivity) |
| `hall_dc` | Topology and Hall | Static anomalous, spin or orbital Hall conductivity of one tensor component against the position of the Fermi level. | [subject](https://doi.org/10.29172/8adc9a72-2460-4d3d-ad53-a44092c6a198), [subject](https://doi.org/10.29172/bb4a3b78-a738-4e19-abd6-1feea6226ea1) |
| `hall_ac` | Topology and Hall | Frequency-dependent Hall response (magnetic, spin or orbital circular dichroism), real or imaginary part, against photon energy. |  |
| `berry_curvature` | Topology and Hall | Berry curvature (or its spin or orbital counterpart) of one tensor component summed over the occupied bands along the k-path. | [subject](https://doi.org/10.29172/8abddf0b-ea8e-4c03-af96-883903427079) |
| `kubo_optical` | Topology and Hall | Kubo-Greenwood optical response of one observable and tensor component against photon energy. |  |
| `kubo_response` | Topology and Hall | Kubo-Bastin static response of one observable and tensor component against the position of the Fermi level. |  |
| `linear_response` | Topology and Hall | Linear-response coefficient (conductivity, anomalous or spin Hall, Rashba-Edelstein), time-reversal even or odd part, against energy. |  |
| `rashba_edelstein` | Topology and Hall | Rashba-Edelstein response: spin or orbital density induced by an electric field, against the position of the Fermi level. |  |
| `weyl_points` | Topology and Hall | Positions, energies and chiralities of the Weyl points found. |  |
| `z2_wcc` | Topology and Hall | Wannier charge centres against k2 on one k3 plane, the data behind the Z2 invariant. |  |
| `mirror_chern` | Topology and Hall | Mirror Chern number of each mirror sector. |  |
| `spin_susceptibility` | Electronic structure | Static spin susceptibility of the self-consistent spin model. |  |
| `orbital_magnetization` | Electronic structure | Orbital magnetic moment per cell against the chemical potential: the total of the chosen method (itinerant Berry-phase part of the modern theory, atom-centred moment −μ_B ⟨L⟩ of the on-site blocks, or their sum) and its parts, x, y and z each. | [MagneticMoment](https://qudt.org/vocab/quantitykind/MagneticMoment) |
| `orbital_magnetization_shells` | Electronic structure | Atom-centred orbital moment −μ_B ⟨L⟩ of each atom and shell against the chemical potential, x, y and z each. | [MagneticMoment](https://qudt.org/vocab/quantitykind/MagneticMoment) |
| `z2` | Topology and Hall | The Z2 topological invariants of the occupied bands. |  |
| `berry_phase` | Topology and Hall | Berry phase of the occupied bands along strings of k-points. |  |
| `berry_bxsf` | Topology and Hall | Berry curvature (or its spin or orbital counterpart) on the full k-grid in BXSF format. | [subject](https://doi.org/10.29172/8abddf0b-ea8e-4c03-af96-883903427079) |
| `emissivity_spectral` | Optics | Hemispherical spectral emissivity of one tensor component against photon energy. |  |
| `emissivity_directional` | Optics | Reflectivity or emissivity at one angle of incidence against photon energy. | [Reflectivity](https://qudt.org/vocab/quantitykind/Reflectivity) |
| `emissivity_total` | Optics | Total hemispherical emissivity (Planck average) against temperature. |  |
| `optics` | Optics | A linear optical function of one tensor component against photon energy: real or imaginary dielectric function, optical conductivity, energy-loss function, refractive index, extinction coefficient, absorption coefficient or reflectivity. | [PermittivityRatio](https://qudt.org/vocab/quantitykind/PermittivityRatio), [RefractiveIndex](https://qudt.org/vocab/quantitykind/RefractiveIndex), [LinearAbsorptionCoefficient](https://qudt.org/vocab/quantitykind/LinearAbsorptionCoefficient), [Reflectivity](https://qudt.org/vocab/quantitykind/Reflectivity), [subject](https://doi.org/10.29172/05ff9faf-4943-45b0-b627-49eb8a9404c6) |
| `jdos` | Optics | Joint density of states against photon energy. |  |
| `nlo` | Non-linear optics | A second-order optical response of one tensor component against photon energy: shift current, injection current, second-harmonic susceptibility or photocurrent. | [subject](https://doi.org/10.29172/9fffec69-8e96-42d0-b6bf-42d1234858eb) |
| `shg_terms` | Non-linear optics | One term of the second-harmonic susceptibility of one tensor component against photon energy. |  |
| `photocurrent_channels` | Non-linear optics | One Fermi-sea or Fermi-surface channel of the photocurrent conductivity of one tensor component against photon energy. |  |
| `coupled_dielectric` | Non-linear optics | Dielectric function at one level of the response kernel (independent particles, local fields, exchange-correlation kernels) against photon energy. | [PermittivityRatio](https://qudt.org/vocab/quantitykind/PermittivityRatio) |
| `coupled_shg` | Non-linear optics | Second-harmonic susceptibility at one level of the response kernel against photon energy. |  |
| `molecular_beta` | Non-linear optics | First hyperpolarizability of a molecule, one tensor component, against photon energy. |  |
| `nlo_summary` | Non-linear optics | Text summary of a non-linear optics run. |  |
| `phonon_bands` | Phonons | Phonon frequencies along a q-path, one column per branch. |  |
| `phonon_dos` | Phonons | Phonon density of states against frequency. | [VibrationalDensityOfStates](https://qudt.org/vocab/quantitykind/VibrationalDensityOfStates) |
| `phonon_thermal` | Phonons | Harmonic free energy, entropy and heat capacity of the phonons against temperature. |  |
| `ir_spectrum` | Phonons | Infrared absorption spectrum of the zone-centre phonons. |  |
| `raman_spectrum` | Phonons | Raman spectrum of the zone-centre phonons. |  |
| `phonon_modes` | Phonons | Zone-centre phonon modes with their infrared or Raman activity. |  |
| `qha` | Phonons | A quasi-harmonic quantity (energy-volume curve, volume, thermal expansion, bulk modulus, Gibbs energy, heat capacity) against temperature or volume. |  |
| `alpha2f` | Electron–phonon | Eliashberg spectral function (or its transport counterpart) against phonon energy. | [subject](https://doi.org/10.29172/2cb8570a-bc2f-41ab-a3f1-1467b288c3f0), [subject](https://doi.org/10.29172/c6f039f8-0580-4488-a6e0-b8bf5455a86d) |
| `gap_vs_t` | Electron–phonon | Superconducting gap and mass renormalisation from the Migdal-Eliashberg equations against temperature. | [SuperconductorEnergyGap](https://qudt.org/vocab/quantitykind/SuperconductorEnergyGap), [subject](https://doi.org/10.29172/c6f039f8-0580-4488-a6e0-b8bf5455a86d) |
| `max_eigenvalue` | Electron–phonon | Largest eigenvalue of the linearised Migdal-Eliashberg kernel against temperature; it reaches one at the critical temperature. | [SuperconductionTransitionTemperature](https://qudt.org/vocab/quantitykind/SuperconductionTransitionTemperature), [subject](https://doi.org/10.29172/c6f039f8-0580-4488-a6e0-b8bf5455a86d) |
| `mobility` | Electron–phonon | Phonon-limited carrier mobilities, carrier densities, conductivity and Seebeck coefficient against temperature. | [Mobility](https://qudt.org/vocab/quantitykind/Mobility), [ElectronDensity](https://qudt.org/vocab/quantitykind/ElectronDensity), [HoleDensity](https://qudt.org/vocab/quantitykind/HoleDensity), [subject](https://doi.org/10.29172/2cb8570a-bc2f-41ab-a3f1-1467b288c3f0) |
| `resistivity` | Electron–phonon | Phonon-limited resistivity of a metal against temperature, total and per scattering channel. | [subject](https://doi.org/10.29172/2cb8570a-bc2f-41ab-a3f1-1467b288c3f0) |
| `phonon_assisted_absorption` | Electron–phonon | Phonon-assisted optical absorption coefficient against photon energy at one temperature. | [LinearAbsorptionCoefficient](https://qudt.org/vocab/quantitykind/LinearAbsorptionCoefficient), [subject](https://doi.org/10.29172/2cb8570a-bc2f-41ab-a3f1-1467b288c3f0) |
| `indirect_eps2` | Electron–phonon | Imaginary dielectric function from indirect (phonon-assisted) or direct transitions against photon energy at one temperature. | [PermittivityRatio](https://qudt.org/vocab/quantitykind/PermittivityRatio) |
| `thermal_emissivity` | Electron–phonon | Spectral emissivity or dielectric function against photon energy at one temperature. |  |
| `thermal_emissivity_total` | Electron–phonon | Total hemispherical emissivity of a slab and of an opaque half-space against temperature. |  |
| `scattering_rates` | Electron–phonon | Electron-phonon scattering rates of the states against their energy at one temperature. | [subject](https://doi.org/10.29172/2cb8570a-bc2f-41ab-a3f1-1467b288c3f0) |
| `eliashberg_self_energy` | Electron–phonon | Real and imaginary parts of the electron self-energy from the Eliashberg function against energy at one temperature. | [subject](https://doi.org/10.29172/2cb8570a-bc2f-41ab-a3f1-1467b288c3f0) |
| `coupling_path` | Electron–phonon | Magnitude of the electron-phonon matrix element along a path of phonon wavevectors. | [subject](https://doi.org/10.29172/2cb8570a-bc2f-41ab-a3f1-1467b288c3f0) |
| `thermal_summary` | Electron–phonon | Summary table of the temperature renormalisation of the bands or of the coupling. |  |
| `eliashberg_iso` | Electron–phonon | Isotropic Migdal-Eliashberg solution at one temperature in the file formats of EPW (imaginary axis, Pade, analytic continuation, quasiparticle density of states). | [subject](https://doi.org/10.29172/c6f039f8-0580-4488-a6e0-b8bf5455a86d) |
| `arpes_map` | Electron–phonon | Simulated angle-resolved photoemission intensity on a momentum-energy map. | [subject](https://doi.org/10.29172/a4074854-ac2f-4771-9451-0ce9bbad43ce) |
| `thermal_spectral` | Electron–phonon | Electron spectral function on a momentum-energy map at a finite temperature. |  |
| `elphon_npz` | Electron–phonon | Arrays of an electron-phonon workflow in NumPy format. | [subject](https://doi.org/10.29172/2cb8570a-bc2f-41ab-a3f1-1467b288c3f0) |
| `conductance` | Green's-function transport | Landauer transmission of the conductor against energy, in units of the conductance quantum. | [ElectricalConductance](https://qudt.org/vocab/quantitykind/ElectricalConductance), [subject](https://doi.org/10.29172/9c19d585-8eec-411b-af4c-0412fb91e670) |
| `doscond` | Green's-function transport | Density of states of the conductor region against energy. | [EnergyDensityOfStates](https://qudt.org/vocab/quantitykind/EnergyDensityOfStates), [subject](https://doi.org/10.29172/aaff2519-9891-4d4e-a067-1ea36b6b08d4) |
| `surface_bands_axis` | Green's-function transport | An axis of a surface spectral function map: the energies relative to the Fermi level in eV, or the k-points of the path. |  |
| `surface_bands` | Green's-function transport | Surface spectral function from the surface Green function on an energy and k-path map: one row per energy, one column per k-point. The two axes are in the companion files of the term surface_bands_axis. |  |
| `current` | Green's-function transport | Current against bias voltage from the zero-bias transmission. | [ElectricCurrent](https://qudt.org/vocab/quantitykind/ElectricCurrent), [Voltage](https://qudt.org/vocab/quantitykind/Voltage), [subject](https://doi.org/10.29172/9c19d585-8eec-411b-af4c-0412fb91e670) |
| `finite_bias_current` | Green's-function transport | Current against bias voltage with the potential profile under bias (self-consistent or linear). | [ElectricCurrent](https://qudt.org/vocab/quantitykind/ElectricCurrent), [Voltage](https://qudt.org/vocab/quantitykind/Voltage), [subject](https://doi.org/10.29172/9c19d585-8eec-411b-af4c-0412fb91e670) |
| `finite_bias_planar_average` | Green's-function transport | Planar average of the potential energy under bias along the transport axis. |  |
| `finite_bias_potential` | Green's-function transport | Potential energy under bias along the transport axis. |  |
| `finite_bias_charge` | Green's-function transport | Charge induced by the bias along the transport axis. |  |
| `finite_bias_transmission` | Green's-function transport | Transmission against energy for each bias voltage. | [subject](https://doi.org/10.29172/9c19d585-8eec-411b-af4c-0412fb91e670) |
| `acbn0_u` | ACBN0 | Hubbard U and J of one orbital from ACBN0. | [subject](https://doi.org/10.29172/ffcb7c9c-2fd2-4caa-ac0e-9832b20fc351) |
| `acbn0_v` | ACBN0 | Intersite Hubbard V of one pair of orbitals from extended ACBN0. | [subject](https://doi.org/10.29172/ffcb7c9c-2fd2-4caa-ac0e-9832b20fc351) |
| `sscha` | Anharmonic phonons (SSCHA) | State of a stochastic self-consistent harmonic approximation run at one temperature. |  |
| `dhva` | Quantum oscillations | de Haas-van Alphen frequencies of the extremal Fermi-surface orbits against the field angle. | [subject](https://doi.org/10.29172/2f031f28-5911-407e-8bce-149e70acf79b) |
| `table` | Other files | A column file that no other term describes. |  |
| `grid_arrays` | Electronic structure | Band energies or spin or orbital texture of one band on the k-grid in NumPy format. |  |
| `npz` | Other files | NumPy arrays that no other term describes. |  |
| `json` | Other files | A JSON file that no other term describes. |  |
<!-- end vocabulary -->

The structure in the record (`inputs`) uses these names:

| Key | Definition | Shared terms |
|---|---|---|
| `cell_bohr` | The three lattice vectors of the cell, one per row, in bohr. | [LatticeVector](https://qudt.org/vocab/quantitykind/LatticeVector), [OPTIMADE lattice_vectors](https://schemas.optimade.org/defs/v1.2/properties/optimade/structures/lattice_vectors) |
| `positions_bohr` | Cartesian position of each atom, in bohr, in the order of `atoms`. | [ParticlePositionVector](https://qudt.org/vocab/quantitykind/ParticlePositionVector), [OPTIMADE cartesian_site_positions](https://schemas.optimade.org/defs/v1.2/properties/optimade/structures/cartesian_site_positions) |
| `atoms` | Chemical symbol of each atom of the cell. | [OPTIMADE species_at_sites](https://schemas.optimade.org/defs/v1.2/properties/optimade/structures/species_at_sites) |
| `species` | The distinct elements of the cell, each with the name of its pseudopotential file. | [OPTIMADE species](https://schemas.optimade.org/defs/v1.2/properties/optimade/structures/species) |
