"""The orbital angular momentum operator ``Lj`` of scalar and ad-hoc spin-orbit bases.

Until 4 Dec 2026 ``build_L_from_orb`` was a hand-written table with Lx, Ly of the opposite sign
(real harmonics without the Condon-Shortley sign), so the in-plane components of every orbital
observable (orbital Hall with in-plane polarisation, orbital texture, orbital Rashba-Edelstein,
the orbital Zeeman term of an in-plane field) had the wrong sign. These tests tie it to the
``calc_ylmg`` harmonics of the PAO basis and to the spin-orbit term of ``adhoc_spin_orbit``.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import expm

from PAOFLOW.DataController import DataController
from PAOFLOW.hamiltonian.do_spin_orbit import _shell_soc_block, build_generic_soc
from PAOFLOW.projection.do_atwfc_proj import calc_ylmg
from PAOFLOW.topology.j_matrix import (
    REAL_HARMONIC_LABELS,
    build_L_from_orb,
    orbital_angular_momentum_matrices,
    orbital_labels,
)

pytestmark = pytest.mark.unit

YLM_OFFSET = {0: 0, 1: 1, 2: 4, 3: 9}  # first column of each l in calc_ylmg
PAULI_HALF = 0.5 * np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])


def _rotation(axis: str, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return {
        'x': np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        'y': np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        'z': np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def _shell_operator(angular_momentum: int) -> np.ndarray:
    labels = list(REAL_HARMONIC_LABELS[angular_momentum])
    return np.stack([build_L_from_orb([('X', labels)], component)[0] for component in range(3)])


@pytest.mark.parametrize('angular_momentum', [1, 2, 3])
@pytest.mark.parametrize('axis', ['x', 'y', 'z'])
def test_L_generates_rotations_of_the_pao_harmonics(angular_momentum, axis):
    """Y_n(R^-1 r) = sum_m Y_m(r) [exp(-i a L)]_mn for the real harmonics of calc_ylmg."""
    points = np.random.default_rng(0).normal(size=(300, 3))
    size = 2 * angular_momentum + 1
    columns = slice(YLM_OFFSET[angular_momentum], YLM_OFFSET[angular_momentum] + size)
    angle = 0.37
    harmonics = calc_ylmg(points, np.linalg.norm(points, axis=1))[:, columns]
    rotated_points = points @ _rotation(axis, angle)
    rotated = calc_ylmg(rotated_points, np.linalg.norm(rotated_points, axis=1))[:, columns]
    rotation_matrix = np.linalg.lstsq(harmonics, rotated, rcond=None)[0]
    operator = _shell_operator(angular_momentum)['xyz'.index(axis)]
    np.testing.assert_allclose(rotation_matrix, expm(-1j * angle * operator), atol=1e-10)


@pytest.mark.parametrize('angular_momentum', [1, 2, 3])
def test_L_dot_S_is_the_adhoc_spin_orbit_term(angular_momentum):
    """sum_a S_a L_a in the block spinor order equals the kernel adhoc_spin_orbit adds."""
    operator = _shell_operator(angular_momentum)
    l_dot_s = sum(np.kron(PAULI_HALF[a], operator[a]) for a in range(3))
    np.testing.assert_allclose(l_dot_s, _shell_soc_block(0.0, 0.0, angular_momentum), atol=1e-14)


def test_old_table_sign():
    """Lz is unchanged; Lx and Ly change sign (p_y ~ -y, p_z ~ z: <p_y|Lx|p_z> = +i)."""
    lx, ly, lz = _shell_operator(1)  # p_z, p_x, p_y
    assert lx[2, 0] == pytest.approx(1j)  # old table: -1j
    assert ly[1, 0] == pytest.approx(-1j)  # old table: +1j
    assert lz[1, 2] == pytest.approx(-1j)  # old table: -1j


def test_ad_hoc_basis_lj_matches_generic_spin_orbit():
    """The spinor Lj of orbital_operator, (L (x) 1) in global spin blocks, reproduces the
    spin-orbit matrix of build_generic_soc for a multi-shell atom with an f shell."""
    shells = [0, 1, 2, 3]
    operator = orbital_angular_momentum_matrices(['X'], {'X': shells})
    norb = operator.shape[1]
    lj = np.stack([np.kron(np.eye(2), operator[a]) for a in range(3)])
    sj = np.stack([np.kron(PAULI_HALF[a], np.eye(norb)) for a in range(3)])
    l_dot_s = sum(lj[a] @ sj[a] for a in range(3))
    expected = sum(build_generic_soc(0.0, 0.0, shells, norb, active_shells=[0, 1, 1, 1]))
    np.testing.assert_allclose(l_dot_s, expected, atol=1e-14)


def test_operator_is_block_diagonal_in_atoms_and_shells():
    operator = orbital_angular_momentum_matrices(['A', 'B', 'A'], {'A': [0, 1, 2, 0], 'B': [1, 0]})
    sizes = [1, 3, 5, 1, 3, 1, 1, 3, 5, 1]
    assert operator.shape == (3, sum(sizes), sum(sizes))
    labels = [
        ('A', orbital_labels([0, 1, 2, 0])),
        ('B', orbital_labels([1, 0])),
        ('A', orbital_labels([0, 1, 2, 0])),
    ]
    for component in range(3):
        np.testing.assert_allclose(build_L_from_orb(labels, component)[0], operator[component])
    squared = sum(operator[a] @ operator[a] for a in range(3))
    expected = np.diag(
        [l * (l + 1) for l, n in zip([0, 1, 2, 0, 1, 0, 0, 1, 2, 0], sizes) for _ in range(n)]
    )
    np.testing.assert_allclose(squared, expected, atol=1e-12)


def test_labels_that_are_not_whole_shells_raise():
    with pytest.raises(ValueError, match='not whole shells'):
        build_L_from_orb([('X', ['s', 'p_x', 'p_y', 'p_z'])], 0)


def test_orb_atom_has_one_entry_per_atom_for_every_layout():
    """spds and generic layouts (here with an f shell) used to append no orb_atom entry, which
    shifted the labels of the atoms after them."""
    shells = {'A': [0, 1, 2], 'B': [0, 1, 2, 0], 'C': [0, 1, 2, 3], 'D': [1, 0]}
    arrays = {'atoms': ['A', 'B', 'C', 'D'], 'shells': shells}
    attributes = {'dftSO': False}
    stub = SimpleNamespace(data_dicts=lambda: (arrays, attributes))
    DataController.build_arrays_adhoc_soc(stub)
    assert [atom for atom, _ in arrays['orb_atom']] == arrays['atoms']
    assert arrays['orb_pseudo'] == ['spd', 'spds', 'generic', 'ps']
    for (atom, labels), naw in zip(arrays['orb_atom'], arrays['naw']):
        assert labels == orbital_labels(shells[atom])
        assert len(labels) == naw
    # the labels of the hardcoded layouts are the ones of the former per-layout tables
    assert arrays['orb_atom'][0][1] == [
        's',
        'p_z',
        'p_x',
        'p_y',
        'd_3z2_r2',
        'd_zx',
        'd_yz',
        'd_x2_y2',
        'd_xy',
    ]
    assert arrays['orb_atom'][3][1] == ['p_z', 'p_x', 'p_y', 's']
