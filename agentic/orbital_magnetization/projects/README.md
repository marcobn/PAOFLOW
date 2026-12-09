# Studies

One folder per study, e.g. `projects/Fe_PBEU_gprime/`. Each holds `sources/`, `runs/<case>/` (QE inputs, the
`om_driver.py` copied from `templates/`, the `output_<label>/` folders), `data/` (canonical datasets with provenance
and `model_values.csv`), `checks/`, `tables/`, `figures/`, the scripts `analysis.py`, `plot_figures.py`
(`digitize_sources.py` when figures are digitised), and `REPORT.md`. Existing calculation folders stay where they are
and are referenced by path, read-only. Everything here except this README is ignored by git.
