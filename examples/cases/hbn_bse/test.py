#!/usr/bin/env python3

from PAOFLOW.PAOFLOW import PAOFLOW
from PAOFLOW.hamiltonian.bloch_derivatives import bloch_terms_from_HRs
from PAOFLOW.hamiltonian.bloch_derivatives import hamiltonian_block
from PAOFLOW.models.models import honeycomb_model
from PAOFLOW.spectrum.bse_solver import bands_bse
from PAOFLOW.spectrum.bse_solver import save_bands_bse
from PAOFLOW.spectrum.bse_solver import read_hamiltonian
from PAOFLOW.spectrum.bse_solver import recvec
from PAOFLOW.utils.constants import ANGSTROM_AU, BOHR_RADIUS_ANGS

from dataclasses import replace

from numpy import array, einsum, exp, pi
from numpy.testing import assert_allclose

from pathlib import Path

if __name__ == '__main__':

    script_dir = Path(__file__).resolve().parent
    outfile = script_dir.joinpath('out/bands_bse_native.dat')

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
        'rk': 120 }

    model = honeycomb_model(delta=4., t=2.15, alat=2.46*ANGSTROM_AU)
    
    lettuce = array([
        [2.46,         0.0,  0.0],
        [1.43, 2.130422493,  0.0],
        [ 0.0,         0.0, 20.0]])/2.46
    
    model = replace(model, lattice_vectors=lettuce, real_space_grid=(3, 3, 1))
    
    pao = PAOFLOW(model=model, outputdir='./out')

    arrays, attributes = pao.data_controller.data_dicts()

    alat = attributes['alat']*BOHR_RADIUS_ANGS
    rlatv = arrays['a_vectors']*alat
    blat = arrays['b_vectors']*(2*pi/alat)
    efermi = 0.
    
    terms = bloch_terms_from_HRs(
        arrays['HRs'],
        arrays['a_vectors'],
        attributes['alat'],
        interpolation='zero_padding')
    
    def hamiltonian(kpts):
        return hamiltonian_block(terms, kpts@rlatv.T/(2*pi))

    qpath, exk = bands_bse(parameters, rlatv, blat, efermi, hamiltonian)

    save_bands_bse(qpath, exk, outfile)
