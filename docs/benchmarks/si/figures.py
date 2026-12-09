"""Figures and quoted numbers of the Si benchmark pages (bands, Boltzmann transport), from the files in data/.

Usage: python docs/benchmarks/si/figures.py   (writes docs/_static/images/benchmarks/*.png)

The data are written by collect.py from the runs of run.sh, or
downloaded from the release benchmarks (see ../common.py). The numbers that the pages quote are
printed, so that a new set of runs shows which sentences to revise.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from common import BLACK, BLUE, SKY, VERMILLION, data_folder, save  # noqa: E402,F401

DATA = data_folder('si')

# Every curve of the Si figures starts from the 24x24x24 DFT mesh; the runs from the 12x12x12
# mesh of the case are only printed.

# ---------------------------------------------------------------------------------------------
# Si bands: pw.x, PAOFLOW and BoltzTraP2 on one path
# ---------------------------------------------------------------------------------------------
bands = dict(np.load(DATA / 'si_bands.npz'))
tokens = (DATA / 'si_path_labels.txt').read_text().split()
labels, counts = tokens[::2], np.array(tokens[1::2], dtype=int)
# The path jumps from K to U (a segment of zero points): remove the jump from the abscissa and
# break the lines there with a row of NaN.
steps = np.diff(bands.pop('distance'))
jump = int(np.argmax(steps))
steps[jump] = 0.0
x = np.insert(np.concatenate([[0.0], np.cumsum(steps)]), jump + 1, np.nan)
bands = {key: np.insert(value, jump + 1, np.nan, axis=0) for key, value in bands.items()}
qe = bands['qe']
# high-symmetry points: index on the full path, then abscissa (the stored points are every third)
starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
distance_full = np.interp(
    np.arange(counts.sum() + 2), 3 * np.arange(x.size - 1), np.delete(x, jump + 1)
)
ticks, labels = distance_full[starts], [r'$\Gamma$' if label == 'gG' else label for label in labels]
merged = {}
for tick, label in zip(ticks, labels):  # K and U share an abscissa: one tick, 'K|U'
    key = next((t for t in merged if abs(t - tick) < 1e-3), tick)
    merged[key] = f'{merged[key]}|{label}' if key in merged else label
ticks, labels = list(merged), list(merged.values())
SETS = {'valence': slice(0, 4), 'conduction': slice(4, 8)}
CODES = {
    'boltztrap2_24_m5': ('BoltzTraP2', VERMILLION),
    'paoflow_from_24': ('PAOFLOW', BLUE),
}

fig, axes = plt.subplots(
    3,
    1,
    figsize=(7.0, 7.4),
    sharex=True,
    gridspec_kw={'height_ratios': [2.2, 1, 1], 'hspace': 0.08},
)
axes[0].plot(x, qe[:, :8], color=BLACK, lw=1.6)
axes[0].plot(x, bands['boltztrap2_24_m5'][:, :8], color=VERMILLION, lw=1.0)
axes[0].plot(x, bands['paoflow_from_24'][:, :8], color=BLUE, lw=1.0, ls=(0, (4, 2)))
axes[0].set_ylabel(r'$E - E_\mathrm{VBM}$ (eV)')
axes[0].set_ylim(-12.5, 6.5)
for ax, (name, band_set) in zip(axes[1:], SETS.items()):
    for key, (label, color) in CODES.items():
        difference = 1e3 * (bands[key][:, band_set] - qe[:, band_set])
        ax.plot(x, difference, color=color, lw=0.9)
    ax.axhline(0.0, color=BLACK, lw=0.5)
    ax.set_ylabel(f'{name} bands\n' + r'$E - E_\mathrm{QE}$ (meV)')
handles = [plt.Line2D([], [], color=BLACK, lw=1.6, label='Quantum ESPRESSO at every k point')] + [
    plt.Line2D([], [], color=color, label=label) for label, color in CODES.values()
]
fig.legend(
    handles=handles,
    loc='upper center',
    ncol=3,
    frameon=False,
    fontsize=8,
    bbox_to_anchor=(0.5, 0.95),
)
for ax in axes:
    for tick in ticks:
        ax.axvline(tick, color='0.75', lw=0.5, zorder=0)
axes[2].set_xticks(ticks, labels)
axes[2].set_xlim(0.0, np.nanmax(x))
save(fig, 'si-bands.png', dpi=110)  # many overlapping lines: 110 dpi keeps the file below 200 kB

print('Si bands: deviation from pw.x on the path, meV (rms / largest)')
for key in [k for k in bands if k != 'qe']:
    row = []
    for name, band_set in SETS.items():
        difference = 1e3 * (bands[key][:, band_set] - qe[:, band_set])
        rms, largest = np.sqrt(np.nanmean(difference**2)), np.nanmax(np.abs(difference))
        row.append(f'{name} {rms:6.1f} / {largest:6.1f}')
    print(f'  {key:22s}', '   '.join(row))
gap = np.nanmin(qe[:, 4]) - np.nanmax(qe[:, 3])
print(f'  pw.x indirect gap on the path {gap:.3f} eV')
for key in [k for k in bands if k != 'qe']:
    print(f'  {key} gap {np.nanmin(bands[key][:, 4]) - np.nanmax(bands[key][:, 3]):.3f} eV')


# ---------------------------------------------------------------------------------------------
# Si transport at 300 K with a constant relaxation time: PAOFLOW and BoltzTraP2
# ---------------------------------------------------------------------------------------------
transport = np.load(DATA / 'si_transport.npz')
TEMPERATURE = 300.0


def paoflow_xx(key: str) -> tuple[np.ndarray, ...]:
    """mu, sigma_xx/tau, S_xx and the zero-current kappa_xx/tau of a PAOFLOW run.

    The kappa file of PAOFLOW holds kappa_0 = kappa + T S sigma S (zero field); see the theory page.
    """
    t = transport[key].astype(float)
    mu, sigma, seebeck, kappa_0 = t[:, 0], t[:, 1], t[:, 4], t[:, 7]
    return mu, sigma, seebeck, kappa_0 - TEMPERATURE * seebeck**2 * sigma


def boltztrap2(key: str) -> tuple[np.ndarray, ...]:
    t = transport[key].astype(float)
    return t[:, 0], t[:, 1], t[:, 2], t[:, 3]


REFERENCE = 'paoflow_from_24'
BOLTZTRAP2 = 'boltztrap2_24_m60'
reference_mu, *reference = paoflow_xx(REFERENCE)
bt_mu, *bt = boltztrap2(BOLTZTRAP2)


def reference_at(i: int) -> np.ndarray:
    """Quantity i of PAOFLOW (sigma, S, kappa) at the chemical potentials of BoltzTraP2.

    sigma and kappa vary exponentially in the gap, so their logarithm is interpolated.
    """
    if i == 1:
        return np.interp(bt_mu, reference_mu, reference[1])
    return np.exp(np.interp(bt_mu, reference_mu, np.log(reference[i])))


# Top row: the three coefficients. Bottom row: BoltzTraP2 relative to PAOFLOW, as a ratio for
# sigma and kappa and as a difference for S, which changes sign.
fig, axes = plt.subplots(
    2,
    3,
    figsize=(9.6, 4.8),
    sharex=True,
    gridspec_kw={'height_ratios': [2, 1], 'hspace': 0.08, 'wspace': 0.36},
)
for label, color, width, x_mu, values in (
    ('BoltzTraP2', VERMILLION, 2.0, bt_mu, bt),
    ('PAOFLOW', BLUE, 1.0, reference_mu, reference),
):
    axes[0, 0].semilogy(x_mu, values[0], color=color, lw=width, label=label)
    axes[0, 1].plot(x_mu, 1e3 * values[1], color=color, lw=width)
    axes[0, 2].semilogy(x_mu, values[2], color=color, lw=width)
axes[1, 0].plot(bt_mu, bt[0] / reference_at(0), color=VERMILLION, lw=1.2)
axes[1, 1].plot(bt_mu, 1e6 * (bt[1] - reference_at(1)), color=VERMILLION, lw=1.2)
axes[1, 2].plot(bt_mu, bt[2] / reference_at(2), color=VERMILLION, lw=1.2)
axes[0, 0].set_ylabel(r'$\sigma_{xx}/\tau$ (S m$^{-1}$ s$^{-1}$)')
axes[0, 1].set_ylabel(r'$S_{xx}$ (mV K$^{-1}$)')
axes[0, 2].set_ylabel(r'$\kappa_{xx}/\tau$ (W m$^{-1}$ K$^{-1}$ s$^{-1}$)')
axes[1, 0].set_ylabel(r'$\sigma_{xx}$ ratio')
axes[1, 1].set_ylabel(r'$S_{xx}$ difference ($\mu$V K$^{-1}$)', fontsize=8)
axes[1, 2].set_ylabel(r'$\kappa_{xx}$ ratio')
for ax, relation in zip(axes[1], ('/', '$-$', '/')):  # what each lower panel compares
    ax.text(0.03, 0.08, f'BoltzTraP2 {relation} PAOFLOW', transform=ax.transAxes, fontsize=7)
axes[0, 0].set_ylim(1e12, 3e21)
axes[0, 2].set_ylim(1e7, 3e16)
axes[1, 0].set_ylim(0.0, 1.2)
axes[1, 2].set_ylim(0.0, 1.2)
for ax, level in zip(axes[1], (1.0, 0.0, 1.0)):
    ax.axhline(level, color=BLUE, lw=1.0)
    ax.set_xlabel(r'$\mu - E_\mathrm{VBM}$ (eV)')
for ax in axes.flat:
    ax.axvspan(0.0, 0.755, color='0.92', zorder=0)  # the gap of pw.x on the band path
    ax.set_xlim(-1.0, 1.6)
fig.legend(loc='upper center', ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.96))
save(fig, 'si-transport.png')

print('Si transport at 300 K, xx: sigma/tau (S/m/s), S (mV/K), kappa/tau (W/m/K/s)')
POINTS = (-0.5, -0.1, 0.0, 0.2, 0.375, 0.6, 0.755, 0.9, 1.3)
for key, reader in [(k, paoflow_xx) for k in sorted(transport.files) if k.startswith('paoflow')] + [
    (k, boltztrap2) for k in sorted(transport.files) if k.startswith('boltztrap2')
]:
    mu, sigma, seebeck, kappa = reader(key)
    print(f'  {key}')
    for point in POINTS:
        i = np.abs(mu - point).argmin()
        ratio = sigma[i] / np.interp(mu[i], reference_mu, reference[0])
        ratio_kappa = kappa[i] / np.interp(mu[i], reference_mu, reference[2])
        print(
            f'    mu {mu[i]:6.3f}  sigma {sigma[i]:9.3e} ({ratio:5.2f} of reference)'
            f'  S {1e3 * seebeck[i]:7.4f}  kappa {kappa[i]:9.3e} ({ratio_kappa:5.2f})'
        )
for key in ('paoflow_fermi_64', 'paoflow_wigner_seitz_64', REFERENCE):
    t = transport[key].astype(float)
    inside = (t[:, 0] > -1.0) & (t[:, 0] < 1.6)
    anisotropy = t[inside, 2] / t[inside, 1]
    print(f'  {key}: sigma_yy/sigma_xx between {anisotropy.min():.3f} and {anisotropy.max():.3f}')
# largest relative deviations of BoltzTraP2 (24^3) from PAOFLOW (24^3) inside the bands
mu, sigma, seebeck, kappa = boltztrap2('boltztrap2_24_m60')
for name, lo, hi in (('valence band', -1.0, -0.1), ('conduction band', 0.9, 1.6)):
    m = (mu > lo) & (mu < hi)
    ratio = sigma[m] / np.interp(mu[m], reference_mu, reference[0])
    ds = 1e6 * (seebeck[m] - np.interp(mu[m], reference_mu, reference[1]))
    print(
        f'  BoltzTraP2 24^3 / PAOFLOW 24^3, {name} ({lo} to {hi} eV): sigma ratio '
        f'{ratio.min():.3f} to {ratio.max():.3f}, S difference {ds.min():.1f} to {ds.max():.1f} uV/K'
    )
in_gap = (bt_mu > 0.0) & (bt_mu < 0.755)
for i, name in ((0, 'sigma'), (2, 'kappa')):
    ratio = (bt[i] / reference_at(i))[in_gap]
    print(
        f'  BoltzTraP2 / PAOFLOW in the gap, {name}: lowest {ratio.min():.2f} at mu = '
        f'{bt_mu[in_gap][ratio.argmin()]:.3f} eV'
    )
ds = 1e6 * (bt[1] - reference_at(1))[in_gap]
print(
    f'  S difference in the gap: largest {np.abs(ds).max():.0f} uV/K at mu = '
    f'{bt_mu[in_gap][np.abs(ds).argmax()]:.3f} eV'
)

# Which code is right near mid-gap: each code against a two-carrier model built from its own
# band-edge values. Deep in the gap both carriers are non-degenerate, so sigma_h ~ exp(-mu/kT),
# sigma_e ~ exp(mu/kT), S_h and S_e are linear in mu with slope 1/(eT), kappa/sigma is constant for
# each carrier, and kappa = kappa_h + kappa_e + T sigma_h sigma_e/(sigma_h + sigma_e) (S_h - S_e)^2.
KT = 8.617333e-5 * TEMPERATURE  # eV
CUTOFF = np.log(1e8 - 1)  # BoltzTraP2 sets -df/de to zero beyond this |e - mu|/kT (fd.py)
print(
    f'  two-carrier model from the values at mu = 0.15 and 0.60 eV; the Fermi window of '
    f'BoltzTraP2 ends at {CUTOFF:.2f} kT = {CUTOFF * KT:.3f} eV'
)
for name, (m, sigma, seebeck, kappa) in (
    ('PAOFLOW', paoflow_xx(REFERENCE)),
    ('BoltzTraP2', boltztrap2(BOLTZTRAP2)),
):
    h, e = np.abs(m - 0.15).argmin(), np.abs(m - 0.60).argmin()
    sigma_h, sigma_e = sigma[h] * np.exp(-(m - m[h]) / KT), sigma[e] * np.exp((m - m[e]) / KT)
    s_h, s_e = seebeck[h] + (m - m[h]) / TEMPERATURE, seebeck[e] + (m - m[e]) / TEMPERATURE
    model = kappa[h] / sigma[h] * sigma_h + kappa[e] / sigma[e] * sigma_e
    model += TEMPERATURE * sigma_h * sigma_e / (sigma_h + sigma_e) * (s_h - s_e) ** 2
    for point in (0.25, 0.30, 0.375, 0.45, 0.50):
        i = np.abs(m - point).argmin()
        print(
            f'    {name:10s} mu {m[i]:5.3f}: sigma / model {sigma[i] / (sigma_h + sigma_e)[i]:.2f}, '
            f'kappa / model {kappa[i] / model[i]:.2f}'
        )
