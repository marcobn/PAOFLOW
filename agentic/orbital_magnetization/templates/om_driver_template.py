#!/usr/bin/env python3
"""Orbital magnetization of one magnetic crystal (template: copy to <study>/runs/<label>/om_driver.py).

    mpirun -np <N> python om_driver.py

From a fully relativistic pw.x nscf save (irreducible wedge or full grid; read-only) to OUTPUT/:
  om_modern.dat (+ _aca_shells)   modern theory: atom-centred -mu_B <L> of the atomic orbitals + itinerant part
  om_aca_R<r>.dat (+ _aca_shells) the atom-centred part inside spheres of SPHERE_RADIUS (muffin-tin ACA)
  om_lowdin.dat (+ _aca_shells)   modern theory with the angular momentum of the Loewdin orbitals (on-site +
                                  inter-site), norm-conserving pseudopotentials only
  om_run.json                     charge-neutral Fermi level, <sigma> (cell and atoms), spin factor, cell,
                                  SETTINGS
Columns: mu - E_F(DFT) in eV, then x y z of the total, ACA, sum f m, sum w Omega (and inter-site); electron
convention (PAOFLOW.agentic.orbital_magnetization.MagnetizationModel orients them along the spin moment).
Steps and pitfalls: PAOFLOW/agentic/orbital_magnetization/AGENT_WORKFLOW.md ("The model pipeline") and
LESSONS_LEARNED.md. Every run goes to a new OUTPUT folder; never overwrite one.
"""

import os

from PAOFLOW import PAOFLOW
from PAOFLOW.agentic.orbital_magnetization import (
    atom_spin_moments,
    occupied_spin_moment,
    write_run_record,
)

HERE = os.path.dirname(os.path.abspath(__file__))
SAVEDIR = '<path/to/nscf/<prefix>.save>'  # read-only; fully relativistic, SOC in the scf
BASISPATH = '<path/to/BASIS_PS>' + os.sep  # paoflow-genbasis-ps --pseudo <upf> --out BASIS_PS
CONFIGURATION = (
    'standard'  # semicore + valence + the empty shells that project the conduction bands
)
OUTPUT = os.path.join(HERE, 'output_<label>')  # a new folder for every run
PTHR = 0.95  # never lower it: extend the basis instead (LESSONS_LEARNED.md)
NFFT = (
    32,
    32,
    32,
)  # interpolation grid; converge the total and the ACA, not the two itinerant terms
EMIN, EMAX, NE = (
    -3.0,
    3.0,
    601,
)  # chemical potentials relative to the DFT Fermi level (0.01 eV steps)
TEMPERATURE = 0.0  # K; 0 = step occupations (300 K changes bcc Fe by < 1 %)
SPHERE_RADIUS = (
    2.2  # bohr, below the touching-sphere radius (bcc Fe 2.348); None: no muffin-tin ACA
)
INTER_SITE = True  # Loewdin angular momentum; False with ultrasoft / PAW pseudopotentials
NELEC = None  # electrons the PAO bands hold (None: the DFT valence; pass it if the basis drops semicore)
SETTINGS = {  # written to om_run.json as given: everything a reader needs to reproduce the numbers
    'system': '<bcc Fe>',
    'functional': '<PBE | PBE+U (U, J, projectors) | ...>',
    'pseudopotentials': '<nc-fr-04_pbe_standard Fe.upf (md5 ...)>',
    'magnetization_direction': '<001>',
    'scf_grid': '<24^3>',
    'nscf_grid': '<12^3, irreducible wedge>',
    'nfft': NFFT,
    'basis': CONFIGURATION,
    'pthr': PTHR,
    'temperature_K': TEMPERATURE,
    'sphere_radius_bohr': SPHERE_RADIUS,
}


def main() -> None:
    p = PAOFLOW.PAOFLOW(savedir=SAVEDIR, outputdir=OUTPUT, verbose=False)

    # PAO Hamiltonian: projections on the pseudo-atomic orbitals, H(k) unfolded from the wedge, H(R)
    p.projections(basispath=BASISPATH, configuration=CONFIGURATION)
    p.projectability(
        pthr=PTHR, k_weights=True
    )  # k weights of a wedge nscf (plain mean on a full grid)
    p.pao_hamiltonian(expand_wedge=True)

    p.spin_operator()

    # bands and velocities on the dense grid; the velocity of the orbital centres (no dipoles)
    p.interpolated_hamiltonian(nfft1=NFFT[0], nfft2=NFFT[1], nfft3=NFFT[2])
    p.pao_eigh()
    p.gradient_and_momenta(position_dipoles=False)

    # the level at which these bands hold the electrons of the crystal (T = 0), and the spin there
    fermi_level = p.charge_neutral_fermi_level(temperature=0.0, nelec=NELEC)
    spin = occupied_spin_moment(p, fermi_level)
    atom_spins = atom_spin_moments(p, fermi_level)  # Loewdin spin of every atom (XMCD ratios)

    # orbital magnetization against the chemical potential: three decompositions
    window = dict(emin=EMIN, emax=EMAX, ne=NE, temperature=TEMPERATURE)
    p.orbital_magnetization(**window, method='modern', fname='om_modern')
    if SPHERE_RADIUS is not None:
        p.orbital_magnetization(
            **window,
            method='aca',
            sphere_radius=SPHERE_RADIUS,
            fname='om_aca_R%.2f' % SPHERE_RADIUS,
        )
    if INTER_SITE:
        p.orbital_magnetization(**window, method='modern', inter_site=True, fname='om_lowdin')

    write_run_record(p, OUTPUT, fermi_level, spin, SETTINGS, atom_spin_sigma=atom_spins)
    p.finish_execution()


if __name__ == '__main__':
    main()
