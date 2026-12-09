"""Figures and quoted numbers of the Landauer transmission page, from the files in data/.

Usage: python docs/benchmarks/al/figures.py   (writes docs/_static/images/benchmarks/*.png)

The data are written by collect.py from the runs of run.sh, run_lead_blocks.sh, or
downloaded from the release benchmarks (see ../common.py). The numbers that the pages quote are
printed, so that a new set of runs shows which sentences to revise.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from common import BLACK, BLUE, SKY, VERMILLION, data_folder, save  # noqa: E402,F401

DATA = data_folder('al')


# ---------------------------------------------------------------------------------------------
# Landauer transmission: PAOFLOW and pwcond.x
# ---------------------------------------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.6), sharex=True, gridspec_kw={'hspace': 0.08})
print('Landauer transmission per spin')
for ax, name, title in zip(axes, ('al5', 'alh'), ('Perfect Al wire', 'Al-H-Al junction')):
    paoflow = np.loadtxt(DATA / f'{name}_transmission_paoflow.dat')
    pwcond = np.loadtxt(DATA / f'{name}_transmission_pwcond.dat')
    tight = np.loadtxt(DATA / f'{name}_transmission_pwcond_tight.dat')
    longer = np.loadtxt(DATA / f'{name}_transmission_paoflow_longer_blocks.dat')
    blocks = ('5-atom', '10-atom') if name == 'al5' else ('3-atom', '4-atom')
    ax.plot(pwcond[:, 0], pwcond[:, 1], color=VERMILLION, lw=2.4, label='Quantum ESPRESSO')
    ax.plot(longer[:, 0], longer[:, 1], color=SKY, lw=1.0, label=f'PAOFLOW, {blocks[1]} blocks')
    ax.plot(paoflow[:, 0], paoflow[:, 1], color=BLUE, lw=1.0, label=f'PAOFLOW, {blocks[0]} blocks')
    ax.set_ylabel(r'$T(E)$ per spin')
    ax.text(0.02, 0.9, title, transform=ax.transAxes)
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.88), frameon=False, fontsize=8)
    ax.set_ylim(-0.1, 3.3)

    reference_t = np.interp(paoflow[:, 0], pwcond[:, 0], pwcond[:, 1])
    difference = paoflow[:, 1] - reference_t
    # energies further than 50 meV from a step of the perfect wire: there a shift of the band edge
    # does not enter the difference
    wire = np.loadtxt(DATA / 'al5_transmission_pwcond.dat')
    edges = wire[:-1, 0][np.abs(np.diff(wire[:, 1])) > 0.5]
    away = np.all(np.abs(paoflow[:, 0][:, None] - edges[None, :]) > 0.05, axis=1)
    open_channels = away & (np.interp(paoflow[:, 0], wire[:, 0], wire[:, 1]) > 0.5)
    print(
        f'  {name}: |T_PAOFLOW - T_pwcond| away from the band edges, where a channel is open: '
        f'mean {np.abs(difference[open_channels]).mean():.3f}, '
        f'median {np.median(np.abs(difference[open_channels])):.3f}, '
        f'above 0.1 at {np.count_nonzero(np.abs(difference[open_channels]) > 0.1)} of '
        f'{np.count_nonzero(open_channels)} energies'
    )
    at_fermi = np.abs(paoflow[:, 0]).argmin()
    print(
        f'    T(E_F): PAOFLOW {paoflow[at_fermi, 1]:.3f}, with longer blocks '
        f'{longer[at_fermi, 1]:.3f}, pwcond.x {reference_t[at_fermi]:.3f}'
    )
    for label, curve in ((blocks[0], paoflow), (blocks[1], longer)):
        d = np.abs(curve[:, 1] - reference_t)[open_channels]
        print(
            f'    {label} blocks: mean |dT| {d.mean():.3f}, median {np.median(d):.3f}, above 0.1 at '
            f'{np.count_nonzero(d > 0.1)} of {d.size} energies'
        )
        low = (curve[:, 1] < 0.5 * reference_t) & open_channels
        print(f'      T below half of pwcond.x at E = {np.round(curve[low, 0], 2)}')
    for label, curve in (('PAOFLOW', paoflow), ('pwcond.x', pwcond)):
        steps_at = curve[:-1, 0][np.abs(np.diff(np.round(curve[:, 1]))) > 0.5]
        if name == 'al5':
            print(f'    {label} integer steps at E = {np.round(steps_at, 3)}')
    tight_reference = np.interp(tight[:, 0], pwcond[:, 0], pwcond[:, 1])
    print(
        f'    pwcond.x, larger basis: largest change {np.abs(tight[:, 1] - tight_reference).max():.3f}'
        f' at E = {tight[np.abs(tight[:, 1] - tight_reference).argmax(), 0]:.3f}'
    )
axes[1].set_xlabel(r'$E - E_F$ (eV)')
axes[1].set_xlim(-7.0, 2.0)
save(fig, 'al-landauer.png')

# ---------------------------------------------------------------------------------------------
# Landauer transmission: what the cell and the lead blocks are in the device
# ---------------------------------------------------------------------------------------------
AMBER, GREY = '#FFC20A', '0.62'


def draw_wire(ax: plt.Axes, m: int, n: int, device: bool, size: float) -> None:
    """Junction cell with ``m`` ideal Al atoms on each side of the H, in units of the Al spacing.

    With ``device`` the leads are added: copies of the block of the first ``n`` atoms of the cell
    on both sides. Without it the periodic images of the cell are drawn instead.
    """
    n_al = 2 * m + 2
    cell = np.arange(n_al, dtype=float)
    colors = [BLUE if i < n else AMBER if i in (m, m + 1) else GREY for i in range(n_al)]
    ax.plot([-3 * n_al, 4 * n_al], [0, 0], color='0.8', lw=1.0, zorder=0)
    ax.scatter(cell, 0 * cell, s=size, c=colors, edgecolors='k', linewidths=0.4, zorder=2)
    ax.scatter([m + 0.5], [0.55], s=0.45 * size, c=VERMILLION, edgecolors='k', linewidths=0.4)
    ax.add_patch(plt.Rectangle((-0.5, -0.8), n_al, 1.9, fill=False, lw=1.0, ls=(0, (4, 2))))
    if device:
        for copy in (-2, -1, 1, 2):  # two blocks of each lead; the chain goes on
            start = copy * n if copy < 0 else n_al + (copy - 1) * n
            block = start + np.arange(n)
            ax.scatter(block, 0 * block, s=size, c=BLUE, edgecolors='k', linewidths=0.4, zorder=2)
            ax.add_patch(
                plt.Rectangle((start - 0.5, -0.6), n, 1.2, fill=False, lw=1.0, edgecolor=BLUE)
            )
        ax.set_xlim(-2 * n - 2.5, n_al + 2 * n + 1.5)
        ax.text(-2 * n - 1.5, 0, r'$\cdots$', ha='center', va='center')
        ax.text(n_al + 2 * n + 0.5, 0, r'$\cdots$', ha='center', va='center')
        ax.text(-n - 0.5, -1.0, 'left lead', ha='center', va='top', color=BLUE)
        ax.text(n_al + n - 0.5, -1.0, 'right lead', ha='center', va='top', color=BLUE)
        ax.text((n_al - 1) / 2, -1.0, 'conductor: the whole cell', ha='center', va='top')
    else:
        for image in (-1, 1):  # periodic images of the DFT calculation
            x_image = np.concatenate([cell, [m + 0.5]]) + image * n_al
            y_image = np.concatenate([0 * cell, [0.55]])
            ax.scatter(x_image, y_image, s=0.7 * size, c='0.9', edgecolors='0.7', linewidths=0.4)
        ax.set_xlim(-0.6 * n_al, 1.6 * n_al - 1)
        ax.text((n_al - 1) / 2, -1.0, 'cell of the DFT calculation', ha='center', va='top')
        ax.text(-0.3 * n_al, -1.0, 'periodic image', ha='center', va='top', color='0.5')
        ax.text(1.3 * n_al - 1, -1.0, 'periodic image', ha='center', va='top', color='0.5')
    ax.set_ylim(-1.9, 1.5)
    ax.axis('off')


fig, axes = plt.subplots(3, 1, figsize=(7.0, 4.6), gridspec_kw={'hspace': 0.25})
draw_wire(axes[0], 4, 3, False, 90)
draw_wire(axes[1], 4, 3, True, 90)
draw_wire(axes[2], 14, 8, True, 26)
for ax, title in zip(
    axes,
    (
        'Case alh_junction_landauer: cell of 10 Al atoms and one H',
        'Device built from this cell with 3-atom blocks: each lead is the block, repeated',
        'Device built from a cell of 30 Al atoms and one H with 8-atom blocks',
    ),
):
    ax.set_title(title, loc='left', fontsize=9)
axes[2].annotate(
    '', (13.6, 0.42), (7.4, 0.42), arrowprops={'arrowstyle': '<->', 'lw': 0.8, 'shrinkA': 0, 'shrinkB': 0}
)  # fmt: skip
axes[2].text(10.5, 0.5, '6 atoms', ha='center', va='bottom', fontsize=7)
handles = [
    plt.Line2D([], [], marker='o', ls='', color=color, markeredgecolor='k', label=label)
    for color, label in (
        (BLUE, 'Al of the lead block'),
        (GREY, 'other Al'),
        (AMBER, 'Al displaced by the H'),
        (VERMILLION, 'H'),
    )
]
fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8)
save(fig, 'al-landauer-device.png')

# ---------------------------------------------------------------------------------------------
# Landauer transmission: test of the lead blocks in longer cells
# ---------------------------------------------------------------------------------------------
blocks = np.load(DATA / 'al_lead_blocks.npz')
energy = blocks['energy'].astype(float)
wire = np.loadtxt(DATA / 'al5_transmission_pwcond.dat')
wire_t = np.interp(energy, wire[:, 0], wire[:, 1])
pwcond_22 = np.interp(energy, *blocks['pwcond_alh22'].astype(float))
case = np.loadtxt(DATA / 'alh_transmission_paoflow.dat')[:, 1]
median_30 = np.median([blocks[f'alh30_{n}'] for n in (6, 8, 9)], axis=0)
# the energies of the comparison, as above: a channel open, more than 50 meV from a band edge
edges = wire[:-1, 0][np.abs(np.diff(wire[:, 1])) > 0.5]
compared = np.all(np.abs(energy[:, None] - edges[None, :]) > 0.05, axis=1) & (wire_t > 0.5)


def draw_strip(
    ax: plt.Axes, m: int, n: int, hydrogen: bool, color: str, text: str, letter: str
) -> None:
    """One device of the figure below, centred on the cell, in units of the Al spacing.

    The cell (dashed) has ``m`` ideal Al atoms on each side of its two central atoms. The atoms of
    the ``n``-atom lead block, in the cell and in one copy of the block on each side, have the
    colour of the curve of this device. ``letter`` names the device in the legend, and ``text``
    describes it above the drawing.
    """
    n_al = 2 * m + 2
    cell = np.arange(n_al) - (n_al - 1) / 2
    middle = AMBER if hydrogen else GREY
    colors = [color if i < n else middle if i in (m, m + 1) else GREY for i in range(n_al)]
    ax.plot([-26.5, 26.5], [0, 0], color='0.8', lw=0.8, zorder=0)
    ax.scatter(cell, 0 * cell, s=11, c=colors, edgecolors='k', linewidths=0.25, zorder=2)
    if hydrogen:
        ax.scatter([0], [0.75], s=6, c=VERMILLION, edgecolors='k', linewidths=0.25, zorder=2)
    ax.add_patch(
        plt.Rectangle((cell[0] - 0.5, -1.0), n_al, 2.3, fill=False, lw=0.7, ls=(0, (3, 2)))
    )
    for start in (cell[0] - n, cell[-1] + 1):  # one block of each lead; the chain goes on
        block = start + np.arange(n)
        ax.scatter(block, 0 * block, s=11, c=color, edgecolors='k', linewidths=0.25, zorder=2)
        ax.add_patch(
            plt.Rectangle((start - 0.5, -0.7), n, 1.4, fill=False, lw=0.8, edgecolor=color)
        )
    ax.text(cell[0] - n - 1.3, 0, r'$\cdots$', ha='center', va='center', fontsize=6)
    ax.text(cell[-1] + n + 1.3, 0, r'$\cdots$', ha='center', va='center', fontsize=6)
    ax.text(-27.5, 0, letter, ha='right', va='center', color=color, fontsize=9, fontweight='bold')
    ax.set_xlim(-29.0, 26.5)
    ax.text(-26.5, 2.0, text, ha='left', va='bottom', color=color, fontsize=7.5)
    ax.set_ylim(-1.8, 3.8)
    ax.axis('off')


# Each panel: its title, the reference curve, the devices it compares and the PAOFLOW curves.
# A device is (ideal atoms on each side of the H, block length, with the H, colour, description);
# the devices are lettered A, B, ... through the figure, and the legend names the curves by letter.
PANELS = (
    ('Perfect wire: length of the block', wire_t,
     ((10, 5, False, SKY, 'perfect wire, cell of 22 Al, 5-atom blocks'),
      (10, 10, False, BLUE, 'perfect wire, cell of 22 Al, 10-atom blocks')),
     ((SKY, blocks['al22_5'], 'device {0}'), (BLUE, blocks['al22_10'], 'device {1}'))),
    ('Junction: position of the block', pwcond_22,
     ((10, 10, True, SKY, 'cell of 22 Al, 10-atom blocks touching displaced Al'),
      (10, 6, True, BLUE, 'cell of 22 Al, 6-atom blocks, 4 atoms from displaced Al')),
     ((SKY, blocks['alh22_10'], 'device {0}'), (BLUE, blocks['alh22_6'], 'device {1}'))),
    ('Junction: short and long cell', pwcond_22,
     ((4, 3, True, SKY, 'cell of 10 Al, 3-atom blocks'),
      (14, 8, True, BLUE, 'cell of 30 Al, 8-atom blocks, 6 atoms from displaced Al')),
     ((SKY, case, 'device {0}'), (BLUE, blocks['alh30_8'], 'device {1}'))),
    ('Junction: median of three block lengths', pwcond_22,
     ((14, 6, True, BLUE, 'cell of 30 Al, 6-atom blocks'),
      (14, 8, True, BLUE, 'cell of 30 Al, 8-atom blocks'),
      (14, 9, True, BLUE, 'cell of 30 Al, 9-atom blocks')),
     ((BLUE, median_30, 'median of devices {0}, {1} and {2}'),)),
)  # fmt: skip
fig = plt.figure(figsize=(10.5, 10.0))
grid = fig.add_gridspec(len(PANELS), 2, width_ratios=[1.5, 1], hspace=0.12, wspace=0.04)
plots, letters = [], iter('ABCDEFGHIJ')
for i, (title, reference_t, devices, curves) in enumerate(PANELS):
    names = [next(letters) for _ in devices]
    strips = grid[i, 1].subgridspec(3, 1, hspace=0.0)
    rows = range(3) if len(devices) == 3 else (0, 2)  # two devices: the top and bottom rows
    for row, device, name in zip(rows, devices, names):
        draw_strip(fig.add_subplot(strips[row]), *device, name)
    ax = fig.add_subplot(grid[i, 0], sharex=plots[0] if plots else None)
    plots.append(ax)
    ax.plot(energy, reference_t, color=VERMILLION, lw=2.4, label='Quantum ESPRESSO')
    for color, curve, label in curves:
        ax.plot(energy, curve, color=color, lw=1.0, label='PAOFLOW, ' + label.format(*names))
    ax.set_ylabel(r'$T(E)$ per spin')
    ax.text(0.02, 0.89, title, transform=ax.transAxes)
    ax.legend(loc='upper left', bbox_to_anchor=(0.0, 0.88), frameon=False, fontsize=7.5)
    ax.set_ylim(-0.1, 3.3)
for ax in plots[:-1]:
    ax.tick_params(labelbottom=False)
plots[-1].set_xlabel(r'$E - E_F$ (eV)')
plots[-1].set_xlim(-7.0, 2.0)
handles = [
    plt.Line2D([], [], marker='o', ls='', color=color, markeredgecolor='k', label=label)
    for color, label in ((GREY, 'Al'), (AMBER, 'Al displaced by the H'), (VERMILLION, 'H'))
] + [
    plt.Line2D([], [], marker='s', ls='', markersize=9, color='none', markeredgecolor=BLUE,
               label='lead block (coloured atoms), repeated'),
    plt.Line2D([], [], color='k', lw=0.8, ls=(0, (3, 2)), label='cell = conductor'),
]  # fmt: skip
fig.legend(handles=handles, loc='upper center', ncol=5, frameon=False, fontsize=8,
           bbox_to_anchor=(0.5, 0.06), handletextpad=0.3, columnspacing=1.4)  # fmt: skip
save(fig, 'al-landauer-lead-blocks.png')


def deviation(curve: np.ndarray, reference_t: np.ndarray) -> str:
    d = np.abs(curve - reference_t)[compared]
    low = np.count_nonzero((curve < 0.5 * reference_t) & compared & (reference_t > 0.05))
    return (
        f'median {np.median(d):.3f}, mean {d.mean():.3f}, largest {d.max():.3f}, '
        f'T below half of the reference at {low} of {d.size} energies'
    )


print('Lead-block test: |T_PAOFLOW - T_reference| at the energies of the comparison')
at_fermi = np.abs(energy).argmin()
for key in sorted((k for k in blocks.files if k.startswith('al')), key=lambda k: (k.split('_')[0], len(k), k)):  # fmt: skip
    reference_t = pwcond_22 if key.startswith('alh') else wire_t
    print(f'  {key:14s} {deviation(blocks[key], reference_t)}, T(E_F) {blocks[key][at_fermi]:.3f}')
print(f'  case (alh, 3)  {deviation(case, pwcond_22)}')
print(f'  alh30 median   {deviation(median_30, pwcond_22)}, T(E_F) {median_30[at_fermi]:.3f}')
pwcond_11 = np.loadtxt(DATA / 'alh_transmission_pwcond.dat')
for label, curve in (
    ('pwcond.x 10 Al', np.interp(energy, pwcond_11[:, 0], pwcond_11[:, 1])),
    ('pwcond.x 16 Al', np.interp(energy, *blocks['pwcond_alh16'].astype(float))),
):
    print(f'  {label} against 22 Al: {deviation(curve, pwcond_22)}, T(E_F) {curve[at_fermi]:.3f}')
print(f'  pwcond.x 22 Al T(E_F) {pwcond_22[at_fermi]:.3f}')
for key in ('al22_10', 'al30_10', 'al30_10_delta'):
    plateaus = [np.median(blocks[key][(energy > lo) & (energy < hi)]) for lo, hi in ((-6, -2), (-0.2, 0.8), (1.1, 1.9))]  # fmt: skip
    print(f'  {key}: plateaus {np.round(plateaus, 3)}')
for key in ('alh30_8', 'alh30_8_delta'):
    low = energy[(blocks[key] < 0.75 * pwcond_22) & compared]
    print(f'  {key}: T below 3/4 of pwcond.x at E = {np.round(low, 2)}')
