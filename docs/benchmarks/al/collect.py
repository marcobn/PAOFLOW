"""Collect the results of run.sh and run_lead_blocks.sh into data/ beside this script.

Usage: python docs/benchmarks/al/collect.py <work folder of run.sh>

Energies are written in eV on one absolute scale per system and then referred to the zero that
PAOFLOW uses: the Fermi energy of the nscf run.
"""

import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import reference_energy  # noqa: E402

run = Path(sys.argv[1])
data = Path(__file__).resolve().parent / 'data'
data.mkdir(exist_ok=True)
shutil.copy(run / 'cost.tsv', data / 'cost.tsv')

# ---- Al wire and Al-H-Al junction: T(E) per spin ----
pwcond = run / 'pwcond'
if (pwcond / 'trans.alh').exists():
    for name, kind in (('al5', 'bulk'), ('alh', 'conductor')):
        # PAOFLOW: E from the Fermi energy of the nscf run. pwcond.x: E from the Fermi energy of
        # its own scf run, T summed over the two spins. Both go to the PAOFLOW zero.
        nscf_fermi = reference_energy(run / name / f'{name}.save/data-file-schema.xml')
        scf_out = (pwcond / f'{name}.scf.out').read_text().split('\n')
        scf_fermi = float([x for x in scf_out if 'Fermi energy' in x][-1].split()[-2])
        np.savetxt(
            data / f'{name}_transmission_paoflow.dat',
            np.loadtxt(run / name / f'output/conductance_{kind}.dat', usecols=(0, 1)),
            fmt='%.6f',
            header='E - E_F (eV)  T(E) per spin',
        )
        # PAOFLOW with longer blocks: four-atom lead blocks (junction), doubled cell (wire)
        longer = 'output_doubled' if name == 'al5' else 'output_4_layers'
        np.savetxt(
            data / f'{name}_transmission_paoflow_longer_blocks.dat',
            np.loadtxt(run / name / longer / f'conductance_{kind}.dat', usecols=(0, 1)),
            fmt='%.6f',
            header='E - E_F (eV)  T(E) per spin',
        )
        for tag in ('', '_tight'):
            table = np.loadtxt(pwcond / f'trans.{name}{tag}')[::-1]
            table[:, 0] += scf_fermi - nscf_fermi
            table[:, 1] /= 2.0
            np.savetxt(
                data / f'{name}_transmission_pwcond{tag}.dat',
                table,
                fmt='%.6f',
                header=f'E - E_F (eV), shifted by {scf_fermi - nscf_fermi:+.4f} eV to the Fermi '
                'energy of the nscf run  T(E) per spin',
            )

# ---- Lead-block test: longer junctions and pristine wires, T(E) per spin ----
leads = run / 'lead_blocks'
if leads.exists():
    # PAOFLOW: one energy grid for every run; key <cell>_<block length>[_delta]
    curves = {}
    for folder in sorted(leads.glob('al*/output_*')):
        table = np.loadtxt(folder / 'conductance_conductor.dat', usecols=(0, 1))
        curves['energy'] = table[:, 0]
        curves[f'{folder.parent.name}_{folder.name.removeprefix("output_")}'] = table[:, 1]
    # pwcond.x: the four energy ranges joined, on the PAOFLOW zero (see above), shape (2, 901)
    for cell in sorted(p.name for p in (leads / 'pwcond').glob('alh*')):
        parts = [np.loadtxt(f) for f in sorted((leads / 'pwcond' / cell).glob(f'trans.{cell}.?'))]
        table = np.concatenate(parts)[::-1]
        scf_out = (leads / 'pwcond' / cell / 'scf.out').read_text().split('\n')
        scf_fermi = float([x for x in scf_out if 'Fermi energy' in x][-1].split()[-2])
        table[:, 0] += scf_fermi - reference_energy(
            leads / cell / f'{cell}.save/data-file-schema.xml'
        )
        table[:, 1] /= 2.0
        curves[f'pwcond_{cell}'] = table.T
    np.savez_compressed(
        data / 'al_lead_blocks.npz', **{k: v.astype(np.float32) for k, v in curves.items()}
    )
