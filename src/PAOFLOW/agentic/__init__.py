"""Library code of the agentic workflows.

Each subpackage serves the workflow of the same name in the repository folder
``agentic/`` (playbook, lessons learned, prompts, templates; not installed):

* :mod:`PAOFLOW.agentic.qo_analysis` -- ``agentic/skeaf/``: pyskeaf / SKEAF
  extremal orbits vs measured quantum oscillations
  (:class:`~PAOFLOW.agentic.qo_analysis.QuantumOscillationAnalysis`);
* :mod:`PAOFLOW.agentic.thermo_optics` -- ``agentic/thermo_optics/``:
  temperature-dependent optical response (absorption, refractive index,
  emissivity, free carriers) vs experimental data of any form.
* :mod:`PAOFLOW.agentic.transport` -- ``agentic/transport/``: phonon-limited
  mobilities, carrier densities, conductivity and Seebeck of semiconductors;
  resistivity, infrared optics and emissivity of metals; the Boltzmann bridge
  with impurity and residual channels (adapters ``MobilityModel``,
  ``ResistivityModel``; ``baselines``; ``channels``).
* :mod:`PAOFLOW.agentic.superconductivity` -- ``agentic/superconductivity/``:
  the Eliashberg function and its moments, McMillan / Allen-Dynes /
  Migdal-Eliashberg Tc, gaps versus temperature, multi-gap distributions
  (adapters ``EliashbergModel``, ``GapModel``, ``AnisotropicGapModel``;
  ``baselines``).
* :mod:`PAOFLOW.agentic.arpes` -- ``agentic/arpes/``: simulated ARPES band
  maps, kinks, self-energies and phonon linewidths vs measured spectra and
  band-map images (``ArpesModel``, ``curves``, ``images``).
* :mod:`PAOFLOW.agentic.nlo` -- ``agentic/nlo/``: second-order optical
  responses (SHG, shift and injection currents) vs experiments and published
  calculations, with the point-group audit of the run (``NonlinearModel``,
  ``symmetry``).
* :mod:`PAOFLOW.agentic.sscha` -- ``agentic/sscha/``: running, monitoring and
  interpreting SSCHA campaigns (anharmonic phonons at temperature, stability
  verdicts, the stability temperature; ``SSCHARun``, ``scan``, ``dispersion``,
  ``plotting``).
* :mod:`PAOFLOW.agentic.campaign` -- ``agentic/campaign/``: orchestrating and
  watching computational campaigns on several machines (``Machine``,
  ``Campaign``, pw.x output and log parsing, preflight checks, findings with
  an authority, the background watcher).
* :mod:`PAOFLOW.agentic.orbital_magnetization` -- ``agentic/orbital_magnetization/``:
  the orbital magnetization of magnetic crystals and Chern insulators (modern
  theory, atom-centred and inter-site parts) vs the gyromagnetic ratio, FMR,
  XMCD and the Středa slope (``MagnetizationModel``, ``measurements``, the run
  helpers ``occupied_spin_moment``, ``atom_spin_moments``, ``write_run_record``).

The transport, superconductivity, ARPES and non-linear optics packages reuse the
data toolkit of :mod:`PAOFLOW.agentic.thermo_optics` (datasets with provenance,
units, PDF/raster ingestion and digitising, metrics, publication plots) and open
electron-phonon system folders (``examples/cases/<system>_elphon`` layout)
through ``from_system``; the orbital-magnetization workflow reuses the toolkit.

The modules are ordinary library code and can be used without an agent.
"""
