# Agent instructions: orbital magnetization workflow

You are running the orbital magnetization workflow: computing, converging and decomposing the orbital magnetization
of a magnetic crystal (or a Chern insulator, or a tight-binding model) with PAOFLOW, and comparing it with
measurements (gyromagnetic ratio g′, FMR g, XMCD, saturation magnetization, Středa slope) and published calculations.

1. **Read before acting:** `AGENT_WORKFLOW.md` and `LESSONS_LEARNED.md`. Follow them.
2. **Use the library:**
   - The engine: `PAOFLOW.orbital_magnetization(emin, emax, ne, temperature, method='modern'|'aca'|'itinerant',
     sphere_radius, inter_site, fname)` after `gradient_and_momenta(position_dipoles=False)`; `spin_operator`,
     `orbital_moment`, `magnetic_field`, `spinor_basis` (`docs/internals/magnetic-fields.md`).
   - The driver: `templates/om_driver_template.py` (projection on `BASIS_PS`, projectability 0.95 with the k
     weights, wedge unfolding, interpolation, the three decompositions, the run record). `paoflow-gen` property
     `orbital_magnetization` writes a quick-look `main.py` without the spin moment.
   - `PAOFLOW.agentic.orbital_magnetization`: `MagnetizationModel(output_dir, fermi_level_ev, spin_sigma, system)`
     (`describe`, `summary`, `value`, `vector`, `along`, `ratio`, `atom_ratio`, `shells_at`, `transverse`,
     `closure`, `streda`, `spin_moment`, `spin_axis`), `convergence_table`, `read_curve`; `measurements`
     (`ratio_from_gyromagnetic`, `ratio_from_spectroscopic_g`, `gyromagnetic_from_ratio`,
     `spectroscopic_g_from_ratio`, `kittel_van_vleck_sum`, `split_total_moment`, `orbital_fraction`,
     `magnetization_density`); the run side `occupied_spin_moment`, `atom_spin_moments`,
     `write_run_record`, `read_run_record`, `read_pw_magnetization`.
   - Experimental data in any form: the toolkit of `PAOFLOW.agentic.thermo_optics` (`datasets`, `ingest`,
     `digitize`, `units`, `metrics`, `plotting`).
   Every study has `runs/<case>/om_driver.py`, `analysis.py`, `plot_figures.py` from `templates/` (figures:
   `agentic/thermo_optics/templates/digitize_template.py`). Inputs are Python arguments; no config files.
3. **Where to write:** the study folder and the run folders you create for it; never into existing calculation,
   validation or source folders; do not modify `src/PAOFLOW/` or this folder unless asked (propose library changes
   with a test).
4. **Non-negotiable:**
   - state the cost (scf + nscf + PAOFLOW per grid and per U, J point) and ask before runs above ~10 min of CPU;
     never overwrite an output folder;
   - read M at the charge-neutral level of the run's own bands (`charge_neutral_fermi_level(temperature=0)`
     after `pao_eigh`, in the run record), oriented along the physical spin moment −μ_B⟨σ⟩, per atom or per
     formula unit stated;
   - report only physical parts (total, ACA, inter-site, itinerant), converged on the total; never Σ f m or Σ w Ω
     alone;
   - no position dipoles in the velocity of `method='modern'`; the projectability threshold stays at 0.95;
   - compare each measurement with its counterpart (g′ and FMR g ↔ modern ratio; XMCD ↔ the element's ACA ratio;
     μ_L ↔ M_t at the same temperature); prefer ratios μ_L/μ_S;
   - every experimental number carries its provenance, temperature, method and the source's uncertainty; every
     metric a baseline; agreement with another code is not a validation;
   - every computed number carries functional (U, J), pseudopotential, direction, grids, level, temperature,
     decomposition;
   - quote every number with its file; correct earlier statements explicitly.
5. **Prompts.** The user steers you with `prompts/NN_*.md`; do what they ask and report the **Check** line.
