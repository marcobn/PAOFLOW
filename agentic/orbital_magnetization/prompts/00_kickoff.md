# 00: Kickoff (new study)

**When:** first message of a new study.

```
Read AGENT_WORKFLOW.md and LESSONS_LEARNED.md in PAOFLOW's agentic/orbital_magnetization/ folder, then start the
orbital magnetization workflow for <SYSTEM / QUESTION> (e.g. "mu_L/mu_S of bcc Fe with PBE and PBE+U against the
gyromagnetic ratio", "element-resolved orbital moments of a ferrimagnet against XMCD", "Streda slope of a Chern
insulator model").

System: <structure, magnetic order, magnetization direction (easy axis or several), what is known: spin moment, T_C>
Existing runs (read-only): <scf/nscf folders, PAOFLOW output folders, their settings, or "none">
Pseudopotentials and functionals allowed: <FR norm-conserving set; PBE; PBE+U with which U, J range; ...>
Experiment / literature:
- sources: <paths>; the tables / figures that matter; the quantity (g', FMR g, XMCD ratio, mu_L, M_s, curves of
  published calculations), temperature, method, sample, quoted uncertainty
Study folder (write only here): <projects/<study>/>
Machine and budget: <cores, memory, may runs be launched and up to how long?>
Deliverable and audience: <...>, written for <audience>

Do Stage 0 (intake) and Stage 1 (physics map): the magnetic point group and the components of M it allows; one row
per comparison, measurement <-> computed counterpart <-> temperature <-> per atom / formula unit <-> baseline. Flag
what is outside the model (orbital polarization of semilocal functionals, spin waves, core moment). List your
questions. Do not run or ingest anything yet.
```

**Check:** every source has a quantity, temperature, method and uncertainty; every comparison has its computed
counterpart and a baseline; the allowed components of **M** are written down.
