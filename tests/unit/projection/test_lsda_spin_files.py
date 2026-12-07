"""nspin = 2: spin index 0 must read ``wfcup`` (QE ispin 1), the spin of the first eigenvalue block.

Until 6 Dec 2026 the projection reader (and the elphon block reader) took spin 0 from ``wfcdw``,
so every collinear spin-polarised PAO Hamiltonian paired the up eigenvalues with the down
eigenvectors.  The on-grid spectra stay exact under that swap; it showed up as a broken
time-reversal symmetry H(-k) != H(k)* where the band order differs between the two spins
(r2SCAN bcc Fe, Lambda line, validation/orbital_magnetization_Fe_2026-12-05).
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import FortranFile

from PAOFLOW.elphon.plane_waves import read_plane_wave_block
from PAOFLOW.projection.do_atwfc_proj import read_QE_wfc


def _write(path, ik, qe_spin, mill, c):
    nbnd, igwx = c.shape
    with FortranFile(path, 'w') as f:
        head = np.zeros(11, dtype=np.int32)
        head[0] = ik
        head[1:7] = np.frombuffer(np.zeros(3, dtype=np.float64).tobytes(), dtype=np.int32)
        head[7] = qe_spin
        head[8] = 0
        head[9:11] = np.frombuffer(np.array([1.0], dtype=np.float64).tobytes(), dtype=np.int32)
        f.write_record(head)
        f.write_record(np.array([igwx, igwx, 1, nbnd], dtype=np.int32))
        f.write_record(np.eye(3, dtype=np.float64))
        f.write_record(np.asarray(mill, dtype=np.int32).T.copy(order='C'))
        for ib in range(nbnd):
            f.write_record(np.ascontiguousarray(c[ib], dtype=np.complex128))


@pytest.fixture
def lsda_save(tmp_path):
    rng = np.random.default_rng(11)
    mill = np.array([[0, 1, -1, 0, 0], [0, 0, 0, 1, -1], [0, 0, 0, 0, 0]])
    up = rng.normal(size=(2, 5)) + 1j * rng.normal(size=(2, 5))
    dw = rng.normal(size=(2, 5)) + 1j * rng.normal(size=(2, 5))
    _write(os.path.join(tmp_path, 'wfcup1.dat'), 1, 1, mill, up)
    _write(os.path.join(tmp_path, 'wfcdw1.dat'), 1, 2, mill, dw)
    return str(tmp_path), up, dw


def _controller(path):
    return SimpleNamespace(data_dicts=lambda: ({}, {'nspin': 2, 'fpath': path}))


def test_projection_reader_spin0_is_up(lsda_save):
    path, up, dw = lsda_save
    _, w0 = read_QE_wfc(_controller(path), 0, 0, orthonormalize=False)
    _, w1 = read_QE_wfc(_controller(path), 0, 1, orthonormalize=False)
    assert np.allclose(w0['wfc'], up)
    assert np.allclose(w1['wfc'], dw)


def test_projection_reader_checks_the_header_spin(lsda_save):
    path, up, _ = lsda_save
    mill = np.array([[0, 1, -1, 0, 0], [0, 0, 0, 1, -1], [0, 0, 0, 0, 0]])
    _write(os.path.join(path, 'wfcup1.dat'), 1, 2, mill, up)  # a down block under the up name
    with pytest.raises(ValueError):
        read_QE_wfc(_controller(path), 0, 0, orthonormalize=False)


def test_plane_wave_block_spin0_is_up(lsda_save):
    path, up, dw = lsda_save
    b0 = read_plane_wave_block(path, 0, 1.0, nspin=2, ispin=0)
    b1 = read_plane_wave_block(path, 0, 1.0, nspin=2, ispin=1)
    assert np.allclose(b0.coefficients, up)
    assert np.allclose(b1.coefficients, dw)
