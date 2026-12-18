#!/usr/bin/env python3

from dataclasses import replace
from numpy import array

from PAOFLOW import PAOFLOW
from PAOFLOW.models.models import honeycomb_model
from PAOFLOW.utils.constants import ANGSTROM_AU
from PAOFLOW.utils.constants import BOHR_RADIUS_ANGS
from PAOFLOW.spectrum.bse_solver import read_hamiltonian
from PAOFLOW.spectrum.bse_solver import recvec
from PAOFLOW.hamiltonian.bloch_derivatives import bloch_terms_from_HRs
from PAOFLOW.hamiltonian.bloch_derivatives import hamiltonian_block


from numpy import exp, einsum, pi
from numpy.testing import assert_allclose

from pathlib import Path

if __name__ == '__main__':

    model = honeycomb_model(delta=4., t=2.15, alat=2.46*ANGSTROM_AU)
    
    lettuce = array([
        [2.46,         0.0,  0.0],
        [1.43, 2.130422493,  0.0],
        [ 0.0,         0.0, 20.0]])/2.46
    
    model = replace(model, lattice_vectors=lettuce, real_space_grid=(3, 3, 1))
    
    pao = PAOFLOW.PAOFLOW(model=model, outputdir='./out')

    # Original Bantiwexos data
    efermi, rlatv, ffactor, hopmatrices, rvec = \
        read_hamiltonian(Path('h-BN_hr.dat'))
    
    # Native PAOFLOW data
    arrays, attributes = pao.data_controller.data_dicts()
    
    alat = attributes['alat']*BOHR_RADIUS_ANGS
    
    assert_allclose(arrays['a_vectors']*alat, rlatv)

    kfrac = array([
    [0.0, 0.0, 0.0],
    [0.1, 0.2, 0.0],
    [0.3, 0.4, 0.0],
    [2/3, 1/3, 0.0]])

    kpt = kfrac @ (arrays['b_vectors']*(2*pi/alat))
    
    # Bantiwexos calculation
    phase = exp(1j*(kpt@rvec.T))/ffactor[None, :]
    old = einsum('kn,nab->kab', phase, hopmatrices)
    
    # PAOFLOW calculation
    terms = bloch_terms_from_HRs(
        arrays['HRs'],
        arrays['a_vectors'],
        attributes['alat'],
        interpolation='zero_padding')
    
    new = hamiltonian_block(terms, kfrac)
    
    assert_allclose(old, new, atol=1e-12)
    

    #rec vec
    
    blat = arrays['b_vectors']*(2*pi/alat)
    
    assert_allclose(blat, recvec(rlatv), atol=1e-12)

    print('Same shit.')

    pao.write_Hamiltonian('paoflow.hbn_hr.dat')
    pao.finish_execution()

