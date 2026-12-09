#!/usr/bin/env python3
"""Publication figures (template: copy to <study>/plot_figures.py); reads the output folders and CSV files only.

    python plot_figures.py   # after analysis.py -> figures/fig1_om_curves, fig2_ratios, fig3_convergence (.pdf, .png)

fig1: M(mu) along the spin moment for the decompositions of the converged run, E_F marked, the measured mu_L as a
band. fig2: mu_L/mu_S of every decomposition and functional (points, numerical error bars) against the measured ratios
(bands). fig3: the total and the ACA against the grid. The colour follows the decomposition in every figure; the four
colours pass the colour-vision and normal-vision checks on all pairs, and the light blue (2.99:1 on white) is why
every curve also carries a direct label. Look at every PNG.
"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402

from PAOFLOW.agentic.orbital_magnetization import MagnetizationModel  # noqa: E402
from PAOFLOW.agentic.orbital_magnetization import measurements as ms  # noqa: E402
from PAOFLOW.agentic.thermo_optics.datasets import read_dataset  # noqa: E402
from PAOFLOW.agentic.thermo_optics.plotting import (  # noqa: E402
    INK,
    panel_label,
    provenance_note,
    publication_style,
    save_figure,
)

HERE = Path(__file__).resolve().parent
RUN = HERE / '<runs/pbe/output_nk12_nfft64>'  # the converged run of fig. 1 (read-only)
PER = 1  # atoms (or formula units) per cell
WINDOW = (-1.5, 1.5)  # chemical potentials of fig. 1 (eV, relative to the DFT Fermi level)
DATA, TABLES, FIGURES = HERE / 'data', HERE / 'tables', HERE / 'figures'
CURVES = {  # decomposition -> (file stem, part), as in analysis.py
    'modern, atomic L': ('om_modern', 'total'),
    'modern, Lowdin Lambda': ('om_lowdin', 'total'),
    'ACA': ('om_modern', 'aca'),
    'ACA, spheres': ('om_aca_R2.20', 'total'),
}
COLORS = {  # fixed order, never cycled
    'modern, atomic L': '#1c5cab',
    'modern, Lowdin Lambda': '#cf5a26',
    'ACA': '#5598e7',
    'ACA, spheres': '#823513',
}
MODEL_LINE = dict(lw=1.2, solid_capstyle='round')
BAND = dict(color=INK['grid'], lw=0, zorder=0)
NOTE = "<functional, pseudopotential, m || [001], nscf 12^3 -> 64^3, T = 0, level of the run's own bands>"


def direct_labels(
    axis: Axes, entries: list[tuple[float, float, str]], gap: float, outside: bool = False
) -> None:
    """Label each curve at its right end in ink; labels at least ``gap`` apart, the stack centred on the ends."""
    entries = sorted(entries, key=lambda entry: entry[1])
    placed = []
    for _, y, _ in entries:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    shift = np.mean(placed) - np.mean([entry[1] for entry in entries])
    for (x, _, text), y in zip(entries, placed):
        where = (
            dict(xy=(1.0, y - shift), xycoords=('axes fraction', 'data'))
            if outside
            else dict(xy=(x, y - shift))
        )
        axis.annotate(text, **where, xytext=(3, 0), textcoords='offset points', va='center', fontsize=6,
                      color=INK['primary'], annotation_clip=False)  # fmt: skip


def color_of(decomposition: str) -> str:
    """The decomposition's colour; an element block (``'ACA, Fe1:3D'``) takes the ACA colour."""
    return COLORS.get(decomposition, COLORS['ACA'])


def figure_curves(
    model: MagnetizationModel, measured_mu_l: tuple[float, float, str] | None
) -> list[Path]:
    with publication_style(3.4, 2.8):
        fig, axis = plt.subplots()
        if measured_mu_l is not None:
            value, error, label = measured_mu_l
            if np.isfinite(error):
                axis.axhspan(value - error, value + error, **BAND)
            else:
                axis.axhline(value, color=INK['grid'], lw=1.5, zorder=0)
            axis.text(0.02, value, label, transform=axis.get_yaxis_transform(), va='center', fontsize=5.5,
                      color=INK['secondary'])  # fmt: skip
        axis.axhline(0.0, color=INK['grid'], lw=0.6, zorder=0)
        axis.axvline(model.fermi_level_ev, color=INK['muted'], lw=0.6, ls=':', zorder=0)
        ends = []
        for decomposition, (stem, part) in CURVES.items():
            if stem not in model.curves:
                continue
            mu = model.curve(stem).mu_ev
            inside = (mu >= WINDOW[0]) & (mu <= WINDOW[1])
            values = model.along(stem, part)[inside] / PER
            axis.plot(
                mu[inside], values, color=COLORS[decomposition], label=decomposition, **MODEL_LINE
            )
            ends.append((mu[inside][-1], values[-1], decomposition))
        axis.set(
            xlim=WINDOW,
            xlabel=r'$\mu - E_F^{\rm DFT}$ (eV)',
            ylabel=r'orbital moment ($\mu_B$/atom)',
        )
        direct_labels(axis, ends, gap=0.05 * np.ptp(axis.get_ylim()), outside=True)
        axis.legend(
            loc='best',
            fontsize=5.5,
            handlelength=1.4,
            frameon=True,
            facecolor='white',
            edgecolor='none',
            framealpha=1.0,
        )
        panel_label(axis, '(a)')
        fig.tight_layout()
        provenance_note(
            fig,
            NOTE + '; positive = parallel to the spin moment; band: the measured orbital moment',
        )
        return save_figure(fig, FIGURES / 'fig1_om_curves')


def figure_ratios(summary: pd.DataFrame, measured: pd.DataFrame) -> list[Path]:
    model_rows = summary[
        summary.decomposition.isin(CURVES) | summary.decomposition.str.startswith('ACA, ')
    ]
    model_rows = model_rows.reset_index(drop=True)
    count = len(measured) + len(model_rows)
    with publication_style(3.4, 0.9 + 0.2 * count):
        fig, axis = plt.subplots()
        if len(measured) and np.isfinite(measured.ratio_uncertainty.iloc[0]):
            first = measured.iloc[0]
            axis.axvspan(
                first.ratio - first.ratio_uncertainty, first.ratio + first.ratio_uncertainty, **BAND
            )
        labels = []
        for index, exp in enumerate(measured.itertuples()):
            error = exp.ratio_uncertainty if np.isfinite(exp.ratio_uncertainty) else 0.0
            axis.errorbar(exp.ratio, index, xerr=error, fmt='s', ms=4.0, mew=0.6, mec='white',
                          color=INK['secondary'], ecolor=INK['secondary'], elinewidth=0.8)  # fmt: skip
            labels.append('measured: %s' % exp.label)
        for offset, row in enumerate(model_rows.itertuples()):
            error = row.numerical_error / row.mu_S if np.isfinite(row.numerical_error) else 0.0
            marker = 'o' if row.decomposition in COLORS else 'D'
            axis.errorbar(row.ratio, len(measured) + offset, xerr=error, fmt=marker, ms=4.5, mew=0.6, mec='white',
                          color=color_of(row.decomposition), ecolor=color_of(row.decomposition), elinewidth=0.8)  # fmt: skip
            labels.append('%s, %s' % (row.functional, row.decomposition))
        axis.set_yticks(range(count), labels)
        axis.set(ylim=(-0.6, count - 0.4), xlabel=r'$\mu_L/\mu_S$')
        axis.invert_yaxis()
        panel_label(axis, '(b)')
        fig.tight_layout()
        provenance_note(
            fig,
            "measured: the sources' uncertainties (band: the first); model: numerical error bars",
        )
        return save_figure(fig, FIGURES / 'fig2_ratios')


def figure_convergence(convergence: pd.DataFrame) -> list[Path]:
    series = (('om_modern', 'total', 'modern, atomic L'), ('om_modern', 'aca', 'ACA'),
              ('om_lowdin', 'total', 'modern, Lowdin Lambda'))  # fmt: skip
    with publication_style(3.4, 2.4):
        fig, axis = plt.subplots()
        ends = []
        for curve, part, decomposition in series:
            rows = convergence[convergence.curve == curve]
            if rows.empty or part not in rows:
                continue
            x = np.arange(len(rows))
            axis.plot(x, rows[part] / PER, marker='o', ms=4.5, mew=0.6, mec='white', color=COLORS[decomposition],
                      label=decomposition, **MODEL_LINE)  # fmt: skip
            ends.append((x[-1], float(rows[part].iloc[-1]) / PER, decomposition))
            labels = list(rows.run)
        direct_labels(axis, ends, gap=0.06 * np.ptp(axis.get_ylim()))
        axis.set_xticks(range(len(labels)), labels)
        axis.set(xlim=(-0.3, len(labels) - 0.3 + 0.9), ylabel=r'orbital moment ($\mu_B$/atom)')
        axis.legend(loc='best', frameon=False, fontsize=6)
        panel_label(axis, '(c)')
        return save_figure(fig, FIGURES / 'fig3_convergence')


def measured_values(
    experiments: pd.DataFrame,
) -> tuple[pd.DataFrame, tuple[float, float, str] | None]:
    """Measured ratios (fig. 2) and the measured mu_L with its uncertainty (fig. 1)."""
    rows, mu_l = [], None
    for _, row in experiments[experiments.provenance != 'calculated'].iterrows():
        sigma = abs(row.y * row.y_rel_uncertainty)  # NaN when the source gives none
        if row.quantity == 'gyromagnetic_ratio':
            ratio, error = ms.ratio_from_gyromagnetic(row.y, sigma)
            rows.append(
                {'label': "g' %s" % row.dataset, 'ratio': ratio, 'ratio_uncertainty': error}
            )
        elif row.quantity == 'spectroscopic_g':
            ratio, error = ms.ratio_from_spectroscopic_g(row.y, sigma)
            rows.append({'label': 'g %s' % row.dataset, 'ratio': ratio, 'ratio_uncertainty': error})
        elif row.quantity == 'orbital_to_spin_ratio':
            rows.append({'label': row.dataset, 'ratio': row.y, 'ratio_uncertainty': sigma})
        elif row.quantity == 'orbital_moment':
            mu_l = (row.y, sigma, r'measured $\mu_L$, %s' % row.dataset)
    return pd.DataFrame(rows, columns=['label', 'ratio', 'ratio_uncertainty']), mu_l


if __name__ == '__main__':
    FIGURES.mkdir(exist_ok=True)
    paths = [p for p in sorted(DATA.glob('*.csv')) if not p.name.startswith('model_')]
    experiments = pd.concat([read_dataset(p) for p in paths], ignore_index=True)
    measured, mu_l = measured_values(experiments)
    print('wrote', figure_curves(MagnetizationModel(RUN), mu_l))
    print('wrote', figure_ratios(pd.read_csv(TABLES / 'summary.csv'), measured))
    print('wrote', figure_convergence(pd.read_csv(TABLES / 'convergence.csv')))
