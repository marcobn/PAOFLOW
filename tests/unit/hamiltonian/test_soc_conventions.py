"""Convention tests for the spin-orbit routines.

The orbital basis of PAOFLOW Hamiltonians (projwfc.x projections or PAOFLOW's own
``calc_ylmg``) is the QE real-harmonic basis, which carries the Condon-Shortley sign
(p_x ~ -x, p_y ~ -y, ...).  These tests tie the L matrices of ``do_spin_orbit`` and
the J -> lm matrices of ``do_j_to_lm`` to that basis directly:

* L generates rotations of the ``calc_ylmg`` harmonics:
  Y_n(R^-1 r) = sum_m Y_m(r) [exp(-i a n.L)]_mn;
* ``U_l_QE`` reproduces PAOFLOW's spinor harmonics ``calc_ylmg_so`` (the same
  construction as QE's ``atomic_wfc_so``);
* in the J basis, L.S is diagonal with l/2 (j = l+1/2) and -(l+1)/2 (j = l-1/2),
  and J_z is diagonal with m_j ascending inside each j block.
"""

import numpy as np
import pytest
from scipy.linalg import expm

from PAOFLOW.hamiltonian.do_j_to_lm import U_l_QE, build_U_spd
from PAOFLOW.hamiltonian.do_spin_orbit import _angular_momentum_matrices, _shell_soc_block
from PAOFLOW.projection.do_atwfc_proj import calc_ylmg, calc_ylmg_complex_0, calc_ylmg_so

YLM_OFFSET = {0: 0, 1: 1, 2: 4, 3: 9}  # first column of each l in calc_ylmg
JM_OFFSET = {0: 0, 1: 2, 2: 8, 3: 18}  # first column of each l in calc_ylmg_so


def _points(n=300, seed=0):
    g = np.random.default_rng(seed).normal(size=(n, 3))
    return g, np.linalg.norm(g, axis=1)


def _rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    return {
        'x': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        'y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        'z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


@pytest.mark.parametrize('l', [1, 2, 3])
def test_L_algebra(l):
    Lx, Ly, Lz = _angular_momentum_matrices(l)
    for L in (Lx, Ly, Lz):
        assert np.allclose(L, L.conj().T)
    assert np.allclose(Lx @ Ly - Ly @ Lx, 1j * Lz)
    assert np.allclose(Lx @ Lx + Ly @ Ly + Lz @ Lz, l * (l + 1) * np.eye(2 * l + 1))


@pytest.mark.parametrize('l', [1, 2, 3])
@pytest.mark.parametrize('axis', ['x', 'y', 'z'])
def test_L_generates_rotations_of_paoflow_harmonics(l, axis):
    """Fixes the sign of Lx, Ly (and Lz) against the actual real harmonics."""
    g, q = _points()
    n = 2 * l + 1
    a = 0.37
    R = _rot(axis, a)
    Y = calc_ylmg(g, q)[:, YLM_OFFSET[l] : YLM_OFFSET[l] + n]
    gr = g @ R  # rows: R^-1 r = R^T r
    Yr = calc_ylmg(gr, np.linalg.norm(gr, axis=1))[:, YLM_OFFSET[l] : YLM_OFFSET[l] + n]
    D = np.linalg.lstsq(Y, Yr, rcond=None)[0]  # Y_n(R^-1 r) = sum_m Y_m(r) D_mn
    L = dict(zip('xyz', _angular_momentum_matrices(l)))[axis]
    assert np.allclose(D, expm(-1j * a * L), atol=1e-10)


@pytest.mark.parametrize('l', [0, 1, 2, 3])
def test_U_matches_paoflow_spinor_harmonics(l):
    g, q = _points()
    npw, n = len(q), 2 * l + 1
    Y = calc_ylmg(g, q)
    so = calc_ylmg_so(calc_ylmg_complex_0(Y))
    B = np.zeros((2 * npw, 2 * n), complex)  # [up real][down real] basis functions
    B[:npw, :n] = B[npw:, n:] = Y[:, YLM_OFFSET[l] : YLM_OFFSET[l] + n]
    S = so[:, JM_OFFSET[l] : JM_OFFSET[l] + 2 * n]
    C = np.linalg.lstsq(B, S, rcond=None)[0]
    assert np.allclose(B @ C, S, atol=1e-12)
    U = U_l_QE(l)
    assert np.allclose(U.conj().T @ U, np.eye(2 * n))
    assert np.allclose(C, U, atol=1e-12)


@pytest.mark.parametrize('l', [1, 2])
def test_LS_diagonal_in_J_basis(l):
    n = 2 * l + 1
    U = U_l_QE(l)
    LS = _shell_soc_block(0.0, 0.0, l)  # L.sigma/2, spin along z
    LS_J = U.conj().T @ LS @ U
    expected = np.r_[np.full(2 * l, -(l + 1) / 2.0), np.full(2 * l + 2, l / 2.0)]
    assert np.allclose(LS_J, np.diag(expected), atol=1e-12)
    Lz = _angular_momentum_matrices(l)[2]
    Jz = np.kron(np.diag([0.5, -0.5]), np.eye(n)) + np.kron(np.eye(2), Lz)
    mj = np.r_[np.arange(-(l - 0.5), l), np.arange(-(l + 0.5), l + 1)]
    assert np.allclose(U.conj().T @ Jz @ U, np.diag(mj), atol=1e-12)


@pytest.mark.parametrize('theta,phi', [(0.0, 0.0), (0.7, 1.1), (np.pi / 2, 0.3)])
def test_LS_rotation_invariant(theta, phi):
    """The quantisation-axis-dependent blocks are L.S written in the rotated spin frame:
    spectrum identical for every axis."""
    for l in (1, 2):
        e0 = np.linalg.eigvalsh(_shell_soc_block(0.0, 0.0, l))
        e1 = np.linalg.eigvalsh(_shell_soc_block(theta, phi, l))
        assert np.allclose(e0, e1)


def test_build_U_spd_global_spin_block():
    shells = [0, 1, 2]
    U = build_U_spd(shells)
    N = 9
    assert U.shape == (2 * N, 2 * N)
    assert np.allclose(U.conj().T @ U, np.eye(2 * N))
    # d block of atom: rows (4..8 up, 13..17 down), columns 8..17 (J order)
    d = U[np.r_[4:9, N + 4 : N + 9]][:, 8:18]
    assert np.allclose(d, U_l_QE(2))
