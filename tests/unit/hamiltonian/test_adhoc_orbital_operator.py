"""Orbital labels and L of the ad-hoc spin-orbit (scalar) basis: every shell layout, one L block per radial shell."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from PAOFLOW.DataController import DataController
from PAOFLOW.topology.j_matrix import build_L_from_orb

FE_EXTENDED = [0, 1, 2, 0, 1, 2, 0]  # 3s 3p 3d 4s 4p 4d 5s, the 'standard' PseudoDojo Fe basis


class _Controller:
    def __init__(self, arrays, attributes):
        self.arrays, self.attributes = arrays, attributes

    def data_dicts(self):
        return self.arrays, self.attributes

    def build_arrays_adhoc_soc(self):
        DataController.build_arrays_adhoc_soc(self)


def _labels(atoms, shells):
    controller = _Controller({'atoms': atoms, 'shells': shells}, {'dftSO': False})
    controller.build_arrays_adhoc_soc()
    return controller.arrays


def _blocks(shells):
    sizes = [2 * l + 1 for l in shells]
    starts = np.cumsum([0] + sizes[:-1])
    return [slice(s, s + n) for s, n in zip(starts, sizes)]


def test_every_layout_gets_labels_aligned_with_its_atom():
    arrays = _labels(['Fe', 'O', 'C'], {'Fe': FE_EXTENDED, 'O': [0, 1], 'C': [0, 1, 2, 0]})
    assert arrays['orb_pseudo'] == ['generic', 'sp', 'spds']
    fe, o, c = arrays['orb_atom']
    assert fe[0] == 'Fe' and len(fe[1]) == 19 == arrays['naw'][0]
    assert fe[1][:9] == ['s', 'p_z', 'p_x', 'p_y', 'd_3z2_r2', 'd_zx', 'd_yz', 'd_x2_y2', 'd_xy']
    assert o == ('O', ['s', 'p_z', 'p_x', 'p_y'])
    assert c[0] == 'C' and len(c[1]) == 10 and c[1][-1] == 's'
    # the layouts that had hard-coded labels keep them
    assert _labels(['X'], {'X': [0, 0, 1, 1, 2]})['orb_atom'][0][1] == (
        ['s', 's'] + ['p_z', 'p_x', 'p_y'] * 2 + ['d_3z2_r2', 'd_zx', 'd_yz', 'd_x2_y2', 'd_xy']
    )


def test_L_is_one_block_per_radial_shell():
    orb = _labels(['Fe'], {'Fe': FE_EXTENDED})['orb_atom']
    L = np.array([build_L_from_orb(orb, pol)[0] for pol in range(3)])
    blocks = _blocks(FE_EXTENDED)
    single = {
        l: np.array([build_L_from_orb(_labels(['X'], {'X': [l]})['orb_atom'], pol)[0] for pol in range(3)])
        for l in (0, 1, 2)
    }  # fmt: skip
    for a, la in zip(blocks, FE_EXTENDED):
        for b, lb in zip(blocks, FE_EXTENDED):
            expected = single[la] if a == b else np.zeros((3, la * 2 + 1, lb * 2 + 1))
            np.testing.assert_array_equal(L[:, a, b], expected)
    np.testing.assert_allclose(L[0] @ L[1] - L[1] @ L[0], 1j * L[2], atol=1e-14)
    squared = np.einsum('aij,ajk->ik', L, L)
    np.testing.assert_allclose(
        np.diag(squared), [l * (l + 1) for l in FE_EXTENDED for _ in range(2 * l + 1)]
    )
    np.testing.assert_allclose(squared, np.diag(np.diag(squared)), atol=1e-14)


def test_shells_without_an_L_table_raise():
    orb = _labels(['Ce'], {'Ce': [0, 1, 2, 3]})['orb_atom']
    with pytest.raises(NotImplementedError, match='f_0'):
        build_L_from_orb(orb, 2)


def test_adhoc_orbital_operator_builds_L_for_the_extended_basis():
    from PAOFLOW.PAOFLOW import PAOFLOW

    def report(_name):
        raise  # noqa: PLE0704 (re-raise the exception orbital_operator is handling)

    arrays = _labels(['Fe'], {'Fe': FE_EXTENDED})
    controller = _Controller(
        arrays, {'dftSO': True, 'adhoc_SO': True, 'nawf': 38, 'abort_on_exception': True}
    )
    fake = SimpleNamespace(
        data_controller=controller, _engine=None, report_exception=report, comm=None, rank=0
    )
    fake._atomic_orbital_operator = lambda adhoc: PAOFLOW._atomic_orbital_operator(fake, adhoc)
    PAOFLOW.orbital_operator(fake, adhoc_SO=True)
    lj = arrays['Lj']
    up = np.array([build_L_from_orb(arrays['orb_atom'], pol)[0] for pol in range(3)])
    np.testing.assert_array_equal(lj[:, :19, :19], up)
    np.testing.assert_array_equal(lj[:, 19:, 19:], up)
    np.testing.assert_array_equal(lj[:, :19, 19:], 0)
    d3 = _blocks(FE_EXTENDED)[2]
    np.testing.assert_allclose(np.linalg.eigvalsh(lj[2][d3, d3]), [-2, -1, 0, 1, 2], atol=1e-14)

    controller.attributes['nawf'] = 36  # a basis the labels do not describe
    with pytest.raises(ValueError, match='19 orbital labels'):
        PAOFLOW.orbital_operator(fake, adhoc_SO=True)
