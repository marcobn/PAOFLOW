"""Collect the results of run.sh into data/ beside this script.

Usage: python docs/benchmarks/si/collect.py <work folder of run.sh>

Energies are written in eV on one absolute scale and then referred to the zero that PAOFLOW
uses: the highest occupied level of the nscf run.
"""

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import eigenvalues, reference_energy  # noqa: E402

run = Path(sys.argv[1])
data = Path(__file__).resolve().parent / 'data'
data.mkdir(exist_ok=True)
shutil.copy(run / 'cost.tsv', data / 'cost.tsv')

BT2_RUNS = ('12_m5', '12_m60', '24_m5', '24_m20', '24_m60')  # <k mesh>_m<multiplier>

# ---- Si: bands on the path (every third point) and transport at 300 K ----
si = run
zero = reference_energy(si / 'silicon.save/data-file-schema.xml')
path = np.loadtxt(si / 'output/kpath.pwscf', skiprows=2)[:, :3]  # Cartesian, 2 pi / alat
distance = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
NB, STEP = 12, 3
band_data = dict(
    distance=distance[::STEP],
    qe=eigenvalues(si / 'qe_bands/silicon.save/data-file-schema.xml')[::STEP, :NB] - zero,
    paoflow=np.loadtxt(si / 'output/bands_0.dat')[::STEP, 1 : NB + 1],
    paoflow_wigner_seitz=np.loadtxt(si / 'output_wigner_seitz/bands_0.dat')[::STEP, 1 : NB + 1],
    paoflow_from_24=np.loadtxt(si / 'output_from_24/bands_0.dat')[::STEP, 1 : NB + 1],
    **{
        f'boltztrap2_{label}': np.loadtxt(si / f'bt2_{label}_bands.dat')[::STEP, :NB] - zero
        for label in BT2_RUNS
    },
)
np.savez_compressed(
    data / 'si_bands.npz', **{k: v.astype(np.float32) for k, v in band_data.items()}
)
labels = (si / 'output/kpath_points.txt').read_text().split('\n\n')[0]
(data / 'si_path_labels.txt').write_text(labels)

# Transport at 300 K, in one file. PAOFLOW columns: T, mu, xx, yy, zz, xy, xz, yz; the stored
# arrays are mu, then xx, yy, zz of sigma/tau (S/m/s), S (V/K) and the kappa file (W/m/K/s).
# BoltzTraP2: mu, sigma_xx/tau, S_xx, kappa_xx/tau. mu is in eV from the valence band maximum.
transport = {}
for smearing in ('gauss', 'None'):
    for grid in (24, 48, 64):
        suffix = 'gauss' if smearing == 'gauss' else ''
        columns = [
            np.loadtxt(si / f'output_{smearing}_{grid}/{q}{suffix}_0.dat')
            for q in ('sigma', 'Seebeck', 'kappa')
        ]
        key = f'paoflow_{"smearing" if suffix else "fermi"}_{grid}'
        transport[key] = np.column_stack([columns[0][:, 1]] + [c[:, 2:5] for c in columns])
for key, folder in (('wigner_seitz_64', 'output_wigner_seitz_64'), ('from_24', 'output_from_24')):
    columns = [np.loadtxt(si / f'{folder}/{q}_0.dat') for q in ('sigma', 'Seebeck', 'kappa')]
    transport[f'paoflow_{key}'] = np.column_stack([columns[0][:, 1]] + [c[:, 2:5] for c in columns])
for label in BT2_RUNS:
    table = np.loadtxt(si / f'bt2_{label}_transport.dat')
    table[:, 0] -= zero
    transport[f'boltztrap2_{label}'] = table[np.abs(table[:, 0] + 0.4) < 2.6]
# single precision (7 digits) and every second PAOFLOW chemical potential keep the file small
np.savez_compressed(
    data / 'si_transport.npz',
    **{
        k: v[:: 2 if k.startswith('paoflow') else 1].astype(np.float32)
        for k, v in transport.items()
    },
)
