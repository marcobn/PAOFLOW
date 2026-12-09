#!/usr/bin/env python3
"""Orbital magnetization: checks, convergence, model vs experiment (template: copy to <study>/analysis.py).

    python analysis.py   # -> tables/checks.csv, tables/convergence.csv, tables/summary.csv,
                         #    data/model_values.csv, tables/metrics.csv, tables/summary.md

Reads the output folders of om_driver.py (read-only, through MagnetizationModel) and data/*.csv (canonical
datasets: gyromagnetic_ratio, spectroscopic_g, orbital_to_spin_ratio, orbital_moment, saturation_moment, ...).
Every value is per atom (PER), at the charge-neutral level of the run's own bands, parallel to the physical spin
moment when positive. Playbook stages 3, 4, 6: PAOFLOW/agentic/orbital_magnetization/AGENT_WORKFLOW.md.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from PAOFLOW.agentic.orbital_magnetization import (
    MagnetizationModel,
    convergence_table,
    read_pw_magnetization,
)
from PAOFLOW.agentic.orbital_magnetization import measurements as ms
from PAOFLOW.agentic.thermo_optics.datasets import (
    make_dataset,
    parse_conditions,
    read_dataset,
    write_dataset,
)

HERE = Path(__file__).resolve().parent
RUNS = {  # convergence series of one functional: label -> output folder (read-only), coarse to dense
    '12^3 -> 32^3': HERE / '<runs/pbe/output_nk12_nfft32>',
    '12^3 -> 64^3': HERE / '<runs/pbe/output_nk12_nfft64>',
}
FINAL = {  # functional -> converged output folder
    'PBE': RUNS['12^3 -> 64^3'],
    # 'PBE+U (U 1.15, J 0.97 eV)': HERE / '<runs/pbe_u/output_nk12_nfft64>',
}
SCF_OUTPUTS = {'PBE': HERE / '<runs/pbe/scf.out>'}  # pw.x outputs of the spin check (optional)
DECOMPOSITIONS = {  # name -> (file stem, part); the measurement map of AGENT_WORKFLOW.md, Stage 1
    'modern, atomic L': ('om_modern', 'total'),
    'modern, Lowdin Lambda': ('om_lowdin', 'total'),
    'ACA': ('om_modern', 'aca'),
    'ACA, spheres': ('om_aca_R2.20', 'total'),
}
TOTAL_DECOMPOSITIONS = ('modern, atomic L', 'modern, Lowdin Lambda')  # go with g', FMR g, mu_L
XMCD_BLOCK = ('<Fe1>', '<Fe1:3D>')  # atom and shell of the XMCD edge (atom_ratio)
BASELINES = {  # decomposition -> (published calculation, its mu_L/mu_S); otherwise the first functional of FINAL
    # 'modern, atomic L': ('<Wannier90 postw90 morb on the same QE run>', <0.031>),
}
PER = 1  # atoms (or formula units) per cell
DATA, TABLES = HERE / 'data', HERE / 'tables'
SOURCE_MODEL = 'PAOFLOW orbital_magnetization (this work)'


def models_of(folders: dict[str, Path]) -> dict[str, MagnetizationModel]:
    return {label: MagnetizationModel(path) for label, path in folders.items() if path.is_dir()}


def checks(models: dict[str, MagnetizationModel]) -> pd.DataFrame:
    rows = []
    for label, model in models.items():
        row = {'run': label, 'fermi_level_ev': model.fermi_level_ev, 'spin_moment': model.spin_moment() / PER,
               'closure_max': max(model.closure(n) for n in model.names),
               'transverse_max': max(model.transverse(n) for n in model.names) / PER}  # fmt: skip
        if model.atom_spin_sigma:
            row['atom_spin_sum_minus_total'] = float(
                np.abs(sum(model.atom_spin_sigma.values()) - model.spin_sigma).max()
            )
        if label in SCF_OUTPUTS and SCF_OUTPUTS[label].is_file():
            pw = read_pw_magnetization(SCF_OUTPUTS[label])
            row['spin_moment_pw'] = float(np.linalg.norm(pw['total'])) / PER
        rows.append(row)
    return pd.DataFrame(rows)


def convergence(models: dict[str, MagnetizationModel]) -> pd.DataFrame:
    tables = []
    for name, parts in (
        ('om_modern', ('total', 'aca', 'itinerant')),
        ('om_lowdin', ('total', 'inter_site')),
    ):
        if all(name in model.curves for model in models.values()):
            table = convergence_table(models, name, parts)
            table.insert(0, 'curve', name)
            tables.append(table)
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=['curve'])


def numerical_error(conv: pd.DataFrame, name: str, part: str) -> float:
    """Change between the two densest runs plus the transverse noise of the densest."""
    rows = conv[conv.curve == name]
    if part not in rows or len(rows) < 2:
        return np.nan
    return float(abs(rows[part].iloc[-1] - rows[part].iloc[-2])) / PER


def summary(
    finals: dict[str, MagnetizationModel], conv: pd.DataFrame, transverse: float
) -> pd.DataFrame:
    rows = []
    for functional, model in finals.items():
        spin = model.spin_moment() / PER
        for decomposition, (name, part) in DECOMPOSITIONS.items():
            if name not in model.curves:
                continue
            value = model.value(name, part) / PER
            error = numerical_error(conv, name, 'total' if part == 'total' else part)
            rows.append({'functional': functional, 'decomposition': decomposition, 'mu_L': value,
                         'mu_S': spin, 'ratio': value / spin, 'numerical_error': error + transverse,
                         'file': str(model.curves[name].path)})  # fmt: skip
        if model.atom_spin_sigma and XMCD_BLOCK[1] in model.curves['om_modern'].shells:
            rows.append({'functional': functional, 'decomposition': 'ACA, %s' % XMCD_BLOCK[1],
                         'ratio': model.atom_ratio('om_modern', *XMCD_BLOCK),
                         'file': str(model.curves['om_modern'].path)})  # fmt: skip
    return pd.DataFrame(rows)


def measured_ratios(experiments: pd.DataFrame) -> pd.DataFrame:
    """Every experimental row turned into mu_L/mu_S (with its absolute uncertainty) where possible."""
    rows = []
    for _, row in experiments.iterrows():
        sigma = abs(row.y * row.y_rel_uncertainty)  # NaN when the source gives none
        if row.quantity == 'gyromagnetic_ratio':
            ratio, error = ms.ratio_from_gyromagnetic(row.y, sigma)
            counterpart = TOTAL_DECOMPOSITIONS
        elif row.quantity == 'spectroscopic_g':
            ratio, error = ms.ratio_from_spectroscopic_g(row.y, sigma)
            counterpart = TOTAL_DECOMPOSITIONS
        elif row.quantity == 'orbital_to_spin_ratio':
            ratio, error = row.y, sigma
            method = parse_conditions(row.conditions).get('method', '')
            counterpart = (
                ('ACA, %s' % XMCD_BLOCK[1],) if 'XMCD' in str(method) else TOTAL_DECOMPOSITIONS
            )
        else:
            continue
        rows.append({'dataset': row.dataset, 'provenance': row.provenance, 'quantity': row.quantity,
                     'measured': row.y, 'ratio': ratio, 'ratio_uncertainty': error,
                     'temperature_k': row.temperature_k, 'counterpart': counterpart})  # fmt: skip
    return pd.DataFrame(rows)


def metrics(table: pd.DataFrame, measured: pd.DataFrame, experiments: pd.DataFrame) -> pd.DataFrame:
    rows, first = [], table[table.functional == next(iter(FINAL))]
    for _, exp in measured[measured.provenance != 'calculated'].iterrows():
        for decomposition in exp.counterpart:
            for _, model in table[table.decomposition == decomposition].iterrows():
                reference = first[first.decomposition == decomposition].ratio
                baseline, baseline_value = BASELINES.get(decomposition, (
                    next(iter(FINAL)) if model.functional != next(iter(FINAL)) else 'none',
                    float(reference.iloc[0]) if len(reference) and model.functional != next(iter(FINAL)) else np.nan,
                ))  # fmt: skip
                rows.append({
                    'comparison': '%s vs %s' % (exp.dataset, decomposition), 'functional': model.functional,
                    'model_quantity': 'mu_L/mu_S, ' + decomposition, 'model_value': model.ratio,
                    'experiment_value': exp.ratio, 'experiment_uncertainty': exp.ratio_uncertainty,
                    'relative_deviation': model.ratio / exp.ratio - 1.0,
                    'model_in_measured_variable': ms.gyromagnetic_from_ratio(model.ratio)
                    if exp.quantity == 'gyromagnetic_ratio' else np.nan,
                    'baseline': baseline, 'baseline_value': baseline_value,
                    'numerical_error': model.get('numerical_error', np.nan), 'temperature_k': exp.temperature_k,
                })  # fmt: skip
    published = experiments[
        (experiments.quantity == 'orbital_moment') & (experiments.provenance == 'calculated')
    ]
    modern = [
        r
        for r in published.itertuples()
        if parse_conditions(r.conditions).get('decomposition') == 'modern'
    ]
    for _, exp in experiments[
        (experiments.quantity == 'orbital_moment') & (experiments.provenance != 'calculated')
    ].iterrows():
        for _, model in table[table.decomposition.isin(TOTAL_DECOMPOSITIONS)].iterrows():
            rows.append({'comparison': '%s vs %s' % (exp.dataset, model.decomposition), 'functional': model.functional,
                         'model_quantity': 'mu_L (mu_B/atom), ' + model.decomposition, 'model_value': model.mu_L,
                         'experiment_value': exp.y, 'experiment_uncertainty': exp.y * exp.y_rel_uncertainty,
                         'relative_deviation': model.mu_L / exp.y - 1.0,
                         'baseline': modern[0].dataset if modern else 'none',
                         'baseline_value': modern[0].y if modern else np.nan,
                         'numerical_error': model.numerical_error,
                         'temperature_k': exp.temperature_k})  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    TABLES.mkdir(exist_ok=True)
    series, finals = models_of(RUNS), models_of(FINAL)
    check_table = checks({**series, **finals})
    check_table.to_csv(TABLES / 'checks.csv', index=False)
    conv = convergence(series)
    conv.to_csv(TABLES / 'convergence.csv', index=False)
    transverse = float(check_table.transverse_max.max())
    table = summary(finals, conv, transverse)
    table.to_csv(TABLES / 'summary.csv', index=False)
    model_rows = [make_dataset('model_%s_%s' % (r.functional, r.decomposition), 'orbital_to_spin_ratio', [0.0],
                               [r.ratio], 'K', '1', 'calculated', SOURCE_MODEL, r.file, 0.0,
                               note='per atom, T = 0, parallel to the spin moment')
                  for r in table.itertuples()]  # fmt: skip
    write_dataset(DATA / 'model_values.csv', pd.concat(model_rows, ignore_index=True),
                  ['Model ratios mu_L/mu_S of %s (analysis.py).' % SOURCE_MODEL])  # fmt: skip
    paths = [p for p in sorted(DATA.glob('*.csv')) if not p.name.startswith('model_')]
    experiments = pd.concat([read_dataset(p) for p in paths], ignore_index=True) if paths else None
    metric_table = pd.DataFrame()
    if experiments is not None:
        metric_table = metrics(table, measured_ratios(experiments), experiments)
        metric_table.to_csv(TABLES / 'metrics.csv', index=False)
    text = ['# Checks', check_table.to_string(index=False), '# Convergence', conv.to_string(index=False),
            '# Converged values (per atom, parallel to the spin moment)', table.to_string(index=False),
            '# Metrics', metric_table.to_string(index=False)]  # fmt: skip
    text += ['# Model (%s)' % label + '\n\n' + model.describe() for label, model in finals.items()]
    (TABLES / 'summary.md').write_text('\n\n'.join(text) + '\n')
    print('\n\n'.join(text[:8]))


if __name__ == '__main__':
    main()
