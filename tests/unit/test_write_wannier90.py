"""The Wannier90 files beside ``hamiltonian.dat`` describe the same Si model to tbmodels."""

import os

import numpy as np
import pytest

from PAOFLOW.utils.constants import BOHR_RADIUS_ANGS

EXAMPLE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'silicon'))

pytestmark = pytest.mark.skipif(
    not os.path.isdir(os.path.join(EXAMPLE, 'silicon.save')),
    reason='silicon test data not available',
)


@pytest.fixture(scope='module')
def written(tmp_path_factory):
    from PAOFLOW.PAOFLOW import PAOFLOW

    out = str(tmp_path_factory.mktemp('wannier90'))
    cwd = os.getcwd()
    os.chdir(EXAMPLE)
    try:
        p = PAOFLOW(savedir='silicon.save', outputdir=out, smearing='gauss', verbose=False)
        p.read_atomic_proj_QE()
        p.projectability()
        p.pao_hamiltonian()
        p.write_Hamiltonian()
    finally:
        os.chdir(cwd)
    return p, out


def test_win_lists_every_orbital_in_order(written):
    from PAOFLOW.sparse.io import build_orbital_basis_table

    p, out = written
    text = open(os.path.join(out, 'hamiltonian.win')).read()
    nawf = p.data_controller.data_attributes['nawf']
    assert 'num_wann = %d' % nawf in text and 'spinors = .false.' in text
    block = text.split('begin projections\n')[1].split('\nend projections')[0].splitlines()
    table = build_orbital_basis_table(p.data_controller)
    assert [line.split(':')[1] for line in block] == [
        'l=%d,mr=%d' % (l, m) for l, m in zip(table['orbital_l'], table['orbital_m'])
    ]


def test_tbmodels_reads_cell_centres_and_hamiltonian(written):
    tbmodels = pytest.importorskip('tbmodels')
    p, out = written
    arrays, attributes = p.data_controller.data_dicts()
    model = tbmodels.Model.from_wannier_files(
        hr_file=os.path.join(out, 'hamiltonian.dat'),
        win_file=os.path.join(out, 'hamiltonian.win'),
        xyz_file=os.path.join(out, 'hamiltonian_centres.xyz'),
    )
    cell = np.asarray(arrays['a_vectors']) * attributes['alat'] * BOHR_RADIUS_ANGS
    np.testing.assert_allclose(model.uc, cell, atol=1e-8)
    # each orbital sits on its atom (reduced coordinates, modulo a lattice vector)
    atom_reduced = np.linalg.solve(cell.T, (np.asarray(arrays['tau']) * BOHR_RADIUS_ANGS).T).T
    from PAOFLOW.sparse.io import build_orbital_basis_table

    expected = atom_reduced[build_orbital_basis_table(p.data_controller)['orbital_atom']]
    shift = model.pos - expected
    np.testing.assert_allclose(shift - np.round(shift), 0.0, atol=1e-6)
    # H(k=0) = sum_R H(R): the eigenvalues tbmodels gets are those of the PAO Hamiltonian
    H_gamma = np.asarray(arrays['HRs'])[..., 0].sum(axis=(2, 3, 4))
    np.testing.assert_allclose(
        model.eigenval([0.0, 0.0, 0.0]), np.linalg.eigvalsh(H_gamma), atol=1e-8
    )
