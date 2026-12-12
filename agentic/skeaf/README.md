# SKEAF agentic workflow

This workflow compares PAOFLOW pyskeaf / SKEAF extremal-orbit calculations with measured quantum oscillations (dHvA, SdH, torque). The experimental data can be raw field sweeps, tables, free text or images, such as FFT-vs-angle maps or slide decks. An AI agent drives the analysis through the `PAOFLOW.agentic.qo_analysis` library and follows the playbook in this folder. You steer it with the prompts.

## Before you start

- **Install PAOFLOW with the extra:** `pip install -e ".[qo_analysis]"` from the repository root.
- **Have a finished pyskeaf rotation:** a folder with `qo_EF_*_freqvsangle_*.out` files, its BXSF files, and the pyskeaf driver script. Spin factors and orbit-resolved masses also need the orbit outlines (pyskeaf with `verbose=True`).
- **Have the experimental data** in any form, and know its provenance (raw, transcribed or digitised). Ask for the raw field sweeps: a digitised map is a fallback.
- **Decide the kind of comparison** with whoever receives the result: statistical (match rates against chance) or qualitative (an overlay at the nominal angles with its limits). See rule 4 of the playbook.

## Start a study

```bash
cd PAOFLOW/agentic/skeaf
mkdir -p projects/<system>/data      # put (copies of) the experimental files here
claude                               # or another agent; AGENTS.md / CLAUDE.md load automatically
```

Then paste `prompts/00_kickoff.md` with its `<...>` fields filled in. The agent will:
1. write `projects/<system>/analysis.py` from `templates/analysis_template.py`;
2. run the first stages;
3. report back with questions.

Continue with the prompts listed in `prompts/README.md`. To resume in a later session, use `prompts/15_resume_session.md`.

The calculation folders are only read: outputs go to `projects/<system>/`, and new pyskeaf runs go to new folders.

## Contents

| Path | What |
|---|---|
| `AGENTS.md`, `CLAUDE.md` | instructions the agent loads when opened here |
| `AGENT_WORKFLOW.md` | the playbook: operating rules, Stages 0–10, decision tree |
| `LESSONS_LEARNED.md` | 42 pitfalls (symptom → cause → fix) from the NbSn2 analysis, October–December 2026 |
| `prompts/` | 21 prompts: kickoff; experimental data as raw sweeps, table, text or image; sweep and assignments; qualitative overlay; convergence; E_F scan; SOC; breakdown; weak peaks; spin factors; electron-phonon masses; collaborator package; review; resume; collaborator questions |
| `templates/` | analysis script and canonical CSVs (LK table, sweep peaks, branch assignments) |
| `projects/` | your studies, one folder per system (ignored by git) |

## Worked example

`../../examples/cases/nbsn2_qo_analysis/` is the October 2026 NbSn2 analysis on bundled data (a digitised torque map; the raw sweeps are not public):
- `main.py` (SOC) and `main_sr.py` (scalar-relativistic);
- `expected_results.json`, the numbers `main.py` gives on arm64 macOS. They are not a test: on the x86-64 Linux CI runner the digitisation finds 348 peaks instead of 352 and the weak-combination rate is 0.492 instead of 0.484. The workflow is tested on a model metal (`tests/unit/agentic/qo_analysis/test_model_metal.py`).

Run `python main.py` there to see every stage end to end without an agent.
