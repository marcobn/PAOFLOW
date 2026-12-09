# Prompts to start and steer the orbital magnetization workflow

Copy a prompt, replace the `<...>` placeholders, and paste it to the agent opened in `agentic/orbital_magnetization/`.
For tables, vector PDF figures, scans and decks the ingestion prompts of `agentic/thermo_optics/prompts/` (02–06)
apply unchanged.

| # | File | When |
|---|---|---|
| 00 | `00_kickoff.md` | start a new study (intake + physics map, no runs) |
| 01 | `01_plan.md` | the run plan: pseudopotentials, basis, grids, U and J, direction, cost |
| 02 | `02_dft_runs.md` | pw.x scf and nscf, the magnetic ground state |
| 03 | `03_paoflow_run_and_checks.md` | the driver from the template, its checks |
| 04 | `04_convergence.md` | nscf and interpolation grids, temperature |
| 05 | `05_data.md` | g′, g, XMCD ratios, moments, published curves → canonical datasets |
| 06 | `06_comparison.md` | metrics with baselines, ratios, the measured variable |
| 07 | `07_diagnosis_beyond_pbe.md` | causes of discrepancies; PBE+U with a J scan and other runs proposed |
| 08 | `08_figures.md` | publication figures |
| 09 | `09_report.md` | the report |
| 10 | `10_challenge_and_review.md` | make the agent re-test its claims |
| 11 | `11_resume_session.md` | continue in a new session |

**Control phrases**: "Ask before any run longer than <N> minutes.", "Write only to <folder>.", "Quote every number
with the file it comes from.", "Give the baseline next to every metric.", "Show me the overlay before writing the
dataset.", "Per atom, parallel to the spin moment.", "Written for <audience>."
