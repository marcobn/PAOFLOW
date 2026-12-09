# Orbital magnetization agentic workflow

This workflow computes the orbital magnetization of magnetic crystals with PAOFLOW and compares it with experiment.
- Systems: ferromagnets, ferrimagnets, antiferromagnets with a net moment, and Chern insulators and tight-binding
  models.
- Steps: the fully relativistic DFT runs, the PAO Hamiltonian, the modern-theory magnetization and its
  decompositions, their convergence, the comparison with experiment.
- Decompositions: the atom-centred moment −μ_B⟨**L**⟩ (ACA, also in muffin-tin spheres), the itinerant Berry-phase
  part, and the inter-site angular momentum of the Löwdin orbitals.
- Measurements: the gyromagnetic ratio g′ (Einstein–de Haas, Barnett), the ferromagnetic-resonance g, the XMCD sum
  rules, the saturation magnetization, and for Chern insulators the Středa slope dM/dμ.
- Baselines: published calculations (Wannier90 `postw90` morb, all-electron codes).

The model is an output folder of the driver `templates/om_driver_template.py`. It holds:
- the files of `PAOFLOW.orbital_magnetization`: `om_modern.dat`, `om_aca_R<r>.dat`, `om_lowdin.dat` and their
  `_aca_shells.dat`;
- the run record `om_run.json`: the charge-neutral Fermi level of the run's own bands, the spin of the cell and of
  every atom, the cell, the settings.

The adapter `MagnetizationModel` of `PAOFLOW.agentic.orbital_magnetization` opens the folder read-only. It gives:
- every part at the Fermi level, oriented along the physical spin moment;
- the ratios μ_L/μ_S, also per element against XMCD (`atom_ratio`);
- the shells;
- the checks: the closure of the parts and the components the symmetry forbids;
- the Středa slope;
- `convergence_table` over several runs.

`measurements` converts g′, g and the saturation moment to μ_L/μ_S and back. Experimental data in any form go
through the shared toolkit of the thermo-optics workflow (`PAOFLOW.agentic.thermo_optics`: `datasets`, `units`,
`ingest`, `digitize`, `metrics`, `plotting`).

An AI agent does the following:
- checks that the magnetic point group allows a magnetization;
- maps every measurement to its computed counterpart;
- plans and runs the calculations (asking before anything long);
- checks the ground state and the PAO Hamiltonian;
- converges the total, not the separate terms;
- turns each source into a dataset with provenance;
- quotes the agreement against explicit baselines;
- diagnoses the discrepancies: numerics, the decomposition, the quantity compared, and the orbital polarization that
  semilocal functionals miss (PBE+U with Hund's J);
- writes figures and a report.

You steer it with the prompts.

## Before you start

- **Install PAOFLOW with the extra:** `pip install -e ".[thermo_optics]"` (matplotlib, pillow, PyMuPDF for PDF
  sources), plus Quantum ESPRESSO `pw.x` (7.5 for noncollinear DFT+U with U and J) and MPI.
- **Pseudopotentials:** fully relativistic, norm-conserving, with the semicore states (PseudoDojo `nc-fr-04`). The
  inter-site angular momentum needs norm conservation; with ultrasoft / PAW the driver runs with
  `INTER_SITE = False`.
- **A basis** for every element: `paoflow-genbasis-ps --pseudo <upf> --out BASIS_PS`.
- **The experimental sources**, with temperature, method, sample and uncertainty, and the saturation moment at the
  same temperature if μ_L itself is compared.
- **Existing runs** stay read-only: new runs go to new `output_<label>` folders.

## Start a study

```bash
cd PAOFLOW/agentic/orbital_magnetization
mkdir -p projects/<study>/sources
claude
```

Then paste `prompts/00_kickoff.md` with its `<...>` fields filled in. Continue with `prompts/README.md`; resume
with `prompts/11_resume_session.md`.

## Contents

| Path | What |
|---|---|
| `AGENTS.md`, `CLAUDE.md` | instructions the agent loads when opened here |
| `AGENT_WORKFLOW.md` | the playbook: what is computed and what it goes with, the pipeline, operating rules, Stages 0–8, decision tree |
| `LESSONS_LEARNED.md` | pitfalls (symptom → cause → fix) from the bcc Fe campaign and the Haldane model |
| `prompts/` | kickoff; plan; DFT runs; PAOFLOW run and checks; convergence; data; comparison; diagnosis and beyond PBE; figures; report; review; resume |
| `templates/` | `om_driver_template.py`, `analysis_template.py`, `plot_template.py`, a dataset CSV, a report outline |
| `projects/` | your studies (ignored by git) |

## Worked example

bcc Fe with fully relativistic PBE and PBE+U, against the Einstein–de Haas and XMCD data
(`validation/orbital_magnetization_Fe_2026-12-05`, the tutorial `validation/orbital_magnetization_tutorial` and its
run kit `fe_campaign/`).
- Modern orbital moment: 0.0628 μ_B (PBE), 0.0922 μ_B (U = 1.15, J = 0.97 eV); measured 0.0918 ± 0.0033 at 300 K.
- μ_L/μ_S: 0.027 and 0.042 against 0.0441 ± 0.0012 from g′.

The table is at the end of `AGENT_WORKFLOW.md`. The driver template reproduces the campaign's 12³ → 32³ values to
10⁻⁵ μ_B.
