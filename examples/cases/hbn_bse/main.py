#!/usr/bin/env python3

from pathlib import Path
from pprint import pprint

from PAOFLOW.spectrum.bse_solver import hamiltonian_from_file
from PAOFLOW.spectrum.bse_solver import bands_bse, save_bands_bse

from dataclasses import replace
from numpy import array, pi

from PAOFLOW.PAOFLOW import PAOFLOW
from PAOFLOW.hamiltonian.bloch_derivatives import bloch_terms_from_HRs
from PAOFLOW.hamiltonian.bloch_derivatives import hamiltonian_block
from PAOFLOW.models.models import honeycomb_model
from PAOFLOW.utils.constants import ANGSTROM_AU, BOHR_RADIUS_ANGS


if __name__ == '__main__':

    script_dir = Path(__file__).resolve().parent
    outfile = script_dir.joinpath('out/bands_bse.dat')
    params_file = script_dir.joinpath('h-BN_hr.dat')

    kpath_bse = {
        'nkpts': 2,
        'ks': [(0e0, 0e0, 0e0), (2/3, 1/3, 0e0)]}

    parameters = {
        'kpath_bse': kpath_bse,
        'lc': 8e0,
        'mesh_type': 'rk2d',
        'mshift': [0.0, 0.0, 0.0],
        'nbandsc': 1,
        'nbandsv': 1,
        'params_file': params_file,
        'rk': 120 }

    pprint(parameters, compact=True)

    rlatv, blat, efermi, hamiltonian = hamiltonian_from_file(params_file)

    qpath, exk = bands_bse(parameters, rlatv, blat, efermi, hamiltonian)
    save_bands_bse(qpath, exk, outfile)
