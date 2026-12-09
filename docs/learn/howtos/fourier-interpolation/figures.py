"""Figures and checks of the how-to on the lattice vectors of the Fourier interpolation.

Run it in the copy of the case ``si_bands_transport`` where ``interpolation.py``, the workflow kept
beside this script, ran, by the path of this script
(``python <PAOFLOW>/docs/learn/howtos/fourier-interpolation/figures.py``). It reads
``output_<route>/bands_0.dat``, ``kpath_points.txt``, ``sigmagauss_0.dat`` and
``Seebeckgauss_0.dat`` of the three routes, ``bands.out`` (the DFT band run of the case data,
made from ``../projections/bands.in``) and the Fermi energy of ``silicon.save``, writes
``bands.png``, ``band_errors.png`` and ``transport.png``, and asserts the numbers the page quotes.
"""

import re

import matplotlib.pyplot as plt
import numpy as np

from PAOFLOW import GPAO

ROUTES = ['default', 'wigner_seitz', 'wigner_seitz_pairs']
LABELS = {
    'default': "'fft_grid' / 'zero_padding' (default)",
    'wigner_seitz': "'wigner_seitz'",
    'wigner_seitz_pairs': "'wigner_seitz_pairs'",
}
COLORS = {'default': '#004488', 'wigner_seitz': '#56B4E9', 'wigner_seitz_pairs': '#009E73'}
DFT = '#D55E00'
HARTREE = 27.211386245988  # eV
NB = 8  # the four valence bands and the four lowest conduction bands
ON_GRID = 12  # the DFT grid of the case, 12 x 12 x 12

# DFT bands: k in units of 2 pi / a (as kpath_points.txt), energies in eV relative to E_F
xml = open('silicon.save/data-file-schema.xml').read()
efermi = HARTREE * float(re.search(r'<fermi_energy>([^<]+)<', xml).group(1))
out = open('bands.out').read().split('End of band structure calculation')[1]
blocks = re.findall(r'k =(.*?)\(\s*\d+ PWs\)\s+bands \(ev\):\s+(.*?)\n\s*\n', out, re.S)
k_dft = np.array([re.findall(r'-?\d+\.\d+', k) for k, _ in blocks], dtype=float)
e_dft = np.array([e.split() for _, e in blocks], dtype=float)[:, :NB] - efermi

# PAO bands of each route on the same path, at the points of the DFT run
bands = {r: np.loadtxt(f'output_{r}/bands_0.dat')[:, 1 : NB + 1] for r in ROUTES}
points = [line.split() for line in open('output_default/kpath_points.txt')]
path = np.array([p for p in points if len(p) == 3], dtype=float)
on_path = np.array([np.linalg.norm(path - k, axis=1).argmin() for k in k_dft])
order = np.argsort(on_path, kind='stable')  # bands.in lists the points in another order
k_dft, e_dft, on_path = k_dft[order], e_dft[order], on_path[order]
assert np.linalg.norm(path[on_path] - k_dft, axis=1).max() < 1e-3, 'bands.in follows the path'
error = {r: 1e3 * np.abs(bands[r][on_path] - e_dft) for r in ROUTES}  # meV, (k, band)

# DFT points that lie on the 12x12x12 grid: crystal coordinates k.a_i (a_i in units of a) times 12
a_vectors = 0.5 * np.array([[-1, 0, 1], [0, 1, 1], [-1, 1, 0]])
crystal = ON_GRID * k_dft @ a_vectors.T
on_grid = np.all(np.abs(crystal - np.round(crystal)) < 1e-3, axis=1)

# High-symmetry labels: kpath_points.txt lists each label with the number of points to the next
names = [p for p in points if len(p) == 2]
ticks, labels, position = [], [], 0
for (name, count), previous in zip(names, [None] + names[:-1]):
    name = r'$\Gamma$' if name == 'gG' else name
    if previous is not None and int(previous[1]) == 0:  # a jump: one tick for both labels
        labels[-1] += '|' + name
    else:
        ticks.append(position)
        labels.append(name)
    position += int(count)

# Bands of the three choices and of DFT, and below them the deviation from DFT at the points of the
# DFT band run, as on the band benchmark page (whose reference has a DFT point at every k)
grid = {'height_ratios': [2.2, 1, 1], 'hspace': 0.08}
fig, axes = plt.subplots(3, 1, figsize=(7.0, 7.4), sharex=True, gridspec_kw=grid)
GPAO.GPAO().plot_bands(
    [f'output_{r}/bands_0.dat' for r in ROUTES],
    sym_points='output_default/kpath_points.txt',
    title='',
    label=r'$E - E_\mathrm{VBM}$ (eV)',
    labels=[LABELS[r] for r in ROUTES],
    y_lim=(-12.5, 6.5),
    cols=[COLORS[r] for r in ROUTES],
    legend=False,
    show=False,
    ax=axes[0],
)
for lines in axes[0].collections:  # the high-symmetry lines of GPAO, as thin as below
    lines.set_linewidth(0.3)
axes[0].plot(on_path, e_dft, 'o', color=DFT, ms=2.5)
axes[0].plot([], [], 'o', color=DFT, ms=2.5, label='DFT band run')
for ax, (name, group) in zip(axes[1:], (('valence', slice(0, 4)), ('conduction', slice(4, NB)))):
    for route in ROUTES:
        difference = 1e3 * (bands[route][on_path, group] - e_dft[:, group])
        ax.plot(on_path, difference, 'o-', color=COLORS[route], ms=2, lw=0.9)
    ax.axhline(0.0, color='#000000', lw=0.5)
    for tick in ticks:
        ax.axvline(tick, color='#000000', lw=0.3)
    ax.set_ylabel(f'{name} bands\n' + r'$E - E_\mathrm{DFT}$ (meV)')
axes[2].set_xticks(ticks, labels)
axes[2].set_xlim(0, len(path) - 1)
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc='upper center', ncol=4, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, 0.95))  # fmt: skip
fig.savefig('bands.png', dpi=110, bbox_inches='tight')  # many lines: 110 dpi keeps it below 200 kB

# Error of each route against DFT along the path, largest over the valence and over the conduction
# bands
fig, axes = plt.subplots(2, 1, figsize=(6.4, 5.2), sharex=True)
for ax, group, title in ((axes[0], slice(0, 4), 'valence bands'),
                         (axes[1], slice(4, NB), 'four lowest conduction bands')):  # fmt: skip
    for route in ROUTES:
        ax.semilogy(on_path, error[route][:, group].max(axis=1), 'o-', color=COLORS[route], ms=3,
                    lw=1, label=LABELS[route])  # fmt: skip
    ax.plot(on_path[on_grid], np.full(on_grid.sum(), 0.02), 'v', color='#000000', ms=6,
            label='point of the DFT grid')  # fmt: skip
    for tick in ticks:
        ax.axvline(tick, color='#000000', lw=0.5)
    ax.set_ylim(1e-2, 3e2)
    ax.set_ylabel('largest error (meV)')
    ax.text(0.01, 0.95, title, transform=ax.transAxes, va='top')
axes[1].set_xticks(ticks, labels)
axes[1].set_xlim(0, len(path) - 1)
fig.tight_layout()
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc='lower center', ncol=2, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, 1.0))  # fmt: skip
fig.savefig('band_errors.png', dpi=150, bbox_inches='tight')


def tensor(route, name):
    """Chemical potential (eV) and the xx, yy, zz components of one transport file at 300 K."""
    data = np.loadtxt(f'output_{route}/{name}gauss_0.dat')
    return data[:, 1], data[:, 2:5]


mu, _ = tensor('default', 'sigma')
sigma = {r: tensor(r, 'sigma')[1] for r in ROUTES}  # 1/(Ohm m s)
seebeck = {r: 1e6 * tensor(r, 'Seebeck')[1] for r in ROUTES}  # uV/K
vbm, cbm = 0.0, bands['wigner_seitz_pairs'][:, 4].min()

# Transport of the three choices, as on the transport benchmark page. Top row: sigma_xx/tau and
# S_xx. Bottom row: each kind of image relative to the box, the default, as a ratio for sigma and
# as a difference for S, which changes sign.
grid = {'height_ratios': [2, 1], 'hspace': 0.08, 'wspace': 0.36}
fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), sharex=True, gridspec_kw=grid)
WIDTH = {'default': 2.0, 'wigner_seitz': 1.4, 'wigner_seitz_pairs': 1.0}
shown = (mu > -1.0) & (mu < 1.6)  # the window of the figure; the files reach -12 eV
m = mu[shown]
for route in ROUTES:
    axes[0, 0].semilogy(m, sigma[route][shown, 0], color=COLORS[route], lw=WIDTH[route],
                        label=LABELS[route])  # fmt: skip
    axes[0, 1].plot(m, 1e-3 * seebeck[route][shown, 0], color=COLORS[route], lw=WIDTH[route])
    if route != 'default':
        axes[1, 0].plot(
            m, sigma[route][shown, 0] / sigma['default'][shown, 0], color=COLORS[route], lw=1.2
        )
        axes[1, 1].plot(
            m, seebeck[route][shown, 0] - seebeck['default'][shown, 0], color=COLORS[route], lw=1.2
        )
axes[0, 0].set_ylabel(r'$\sigma_{xx}/\tau$ (S m$^{-1}$ s$^{-1}$)')
axes[0, 1].set_ylabel(r'$S_{xx}$ (mV K$^{-1}$)')
axes[1, 0].set_ylabel(r'$\sigma_{xx}$ ratio')
axes[1, 1].set_ylabel(r'$S_{xx}$ difference ($\mu$V K$^{-1}$)', fontsize=8)
for ax, relation in zip(axes[1], ('/', '$-$')):  # what each lower panel compares
    ax.text(0.03, 0.08, f'image {relation} default', transform=ax.transAxes, fontsize=7)
for ax, level in zip(axes[1], (1.0, 0.0)):
    ax.axhline(level, color=COLORS['default'], lw=1.0)
    ax.set_xlabel(r'$\mu - E_\mathrm{VBM}$ (eV)')
for ax in axes.flat:
    ax.axvspan(vbm, cbm, color='#000000', alpha=0.08, lw=0)  # the gap of the bands on the path
    ax.set_xlim(-1.0, 1.6)
fig.legend(loc='upper center', ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.99))
fig.savefig('transport.png', dpi=150, bbox_inches='tight')

# Numbers quoted on the page
valence = {r: error[r][:, :4].max() for r in ROUTES}
high = e_dft[:, 4:] >= 6.0  # conduction states 6 eV or more above the valence band maximum
upper = {r: (error[r][:, 4:][~high].max(), error[r][:, 4:][high].max()) for r in ROUTES}
edges = (np.abs(e_dft) < 0.5) | (np.abs(e_dft - e_dft[:, 4].min()) < 0.5)
at_edges = {r: error[r][edges].max() for r in ROUTES}
gap = {r: bands[r][:, 4].min() - bands[r][:, 3].max() for r in ROUTES}
gap_dft = e_dft[:, 4].min() - e_dft[:, 3].max()
print('largest error, valence / conduction below and above 6 eV / within 0.5 eV of an edge (meV)')
for r in ROUTES:
    print(f'  {r:20s} {valence[r]:5.1f} / {upper[r][0]:5.1f} {upper[r][1]:5.1f} / '
          f'{at_edges[r]:4.1f}'
          f'   gap {gap[r]:.4f} eV')  # fmt: skip
print(f'  DFT gap on the path {gap_dft:.4f} eV; largest error on the DFT grid points '
      f'{max(error[r][on_grid].max() for r in ROUTES):.2f} meV')  # fmt: skip
ratio, spread = {}, {}
for name, point in (('VBM', 0.0), ('CBM', cbm)):
    i = np.abs(mu - point).argmin()
    for r in ROUTES:
        s = sigma[r][i]
        ratio[name, r] = s[0] / sigma['default'][i, 0]
        spread[name, r] = 100 * np.ptp(s) / s.mean()
        print(f'  mu {mu[i]:.3f} ({name}) {r:20s} sigma_xx/tau {s[0]:.3e}'
              f' ({ratio[name, r]:.2f} of default)'
              f' spread {spread[name, r]:.2f} %  S_xx {seebeck[r][i, 0]:.1f} uV/K')  # fmt: skip

quoted = {'default': 77, 'wigner_seitz': 25, 'wigner_seitz_pairs': 23}
assert all(abs(valence[r] - v) < 1 for r, v in quoted.items()), f'valence errors (meV) {valence}'
quoted = {'default': 23, 'wigner_seitz': 6, 'wigner_seitz_pairs': 7}
assert all(abs(at_edges[r] - v) < 1 for r, v in quoted.items()), f'edge errors (meV) {at_edges}'
quoted = {'default': 0.746, 'wigner_seitz': 0.756, 'wigner_seitz_pairs': 0.756}
assert all(abs(gap[r] - v) < 1e-3 for r, v in quoted.items()), f'gaps (eV) {gap}, DFT {gap_dft:.4f}'
quoted = {('VBM', 'wigner_seitz'): 1.08, ('VBM', 'wigner_seitz_pairs'): 1.11,
          ('CBM', 'wigner_seitz'): 0.89, ('CBM', 'wigner_seitz_pairs'): 0.92}  # fmt: skip
assert all(abs(ratio[k] - v) < 0.01 for k, v in quoted.items()), f'sigma ratios {ratio}'
quoted = {'default': 1.9, 'wigner_seitz': 0.8, 'wigner_seitz_pairs': 0.0}
assert all(abs(spread['VBM', r] - v) < 0.1 for r, v in quoted.items()), f'spreads (%) {spread}'
