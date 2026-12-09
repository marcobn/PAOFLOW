# <System>: orbital magnetization — PAOFLOW vs experiment

*Study `<projects/<study>>`, <date>. Every number comes from `tables/` (written by `analysis.py`) or the output folders
(`om_run.json`, `om_*.dat`) unless stated. Written for <audience>.*

> **Settings and conventions.** <Functional (U, J, projectors, double counting), pseudopotentials (FR, norm-conserving),
> magnetization direction, scf / nscf / interpolation grids, basis and projectability threshold, temperature. Values
> per atom (or formula unit), at the charge-neutral level of the run's own bands (<ΔE_F> meV from the DFT one),
> positive = parallel to the physical spin moment −μ_B⟨σ⟩. Decompositions: modern with the atomic L, modern with the
> Löwdin Λ (inter-site part), ACA (whole orbitals, and in spheres of <r> bohr). Numerical error bar <value> μ_B
> (convergence + transverse components), `tables/convergence.csv`, `tables/checks.csv`.>

## Bottom line

| Observable | Measured | Model (decomposition, functional) | Deviation | Baseline | Main cause |
|---|---|---|---|---|---|

## 1. Data inventory

| Dataset (file) | Source | Quantity, temperature, method | Form → method | Uncertainty (the source's) |
|---|---|---|---|---|

## 2. Runs

<Ground state (pw.x total and absolute magnetization, site moments, direction), the PAOFLOW runs (`describe()` of each
output folder), cost.>

## 3. Checks and convergence

| check | value | pass |
|---|---|---|

<`tables/convergence.csv`: the total, the ACA and the inter-site part against the grids; the error bar.>

## 4. Comparison

<Per measurement: the counterpart (g′ / FMR g ↔ the modern ratio, also as the predicted g′; XMCD ↔ the element's ACA
ratio; μ_L ↔ M_t at the same temperature), deviation with the numerical error bar and the baseline; curves of
published calculations with the same decomposition; the figures.>

## 5. Diagnosis and next steps

<Ranked causes with evidence (decision tree of AGENT_WORKFLOW.md); beyond-PBE runs proposed (PBE+U J scan, fixed spin
moment, ordered alloy) with cost and the discrepancy each would settle; physics outside the model (spin waves,
temperature, core orbital moment).>

## 6. Reproduce

```bash
mpirun -np <N> python runs/<case>/om_driver.py      # each output_<label>
python analysis.py && python plot_figures.py
```
