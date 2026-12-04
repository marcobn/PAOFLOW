"""Spin and orbital operators of a block-spinor basis after doubling or a supercell.

``adhoc_spin_orbit`` and ``spinor_basis`` order the spinor orbitals of a cell as [up, down];
``doubling_Hamiltonian`` and ``supercell_Hamiltonian`` then repeat that whole block. Until
4 Dec 2026 ``orbital_operator`` and ``spin_operator`` called after a doubling split the replicated
cell as one [up, down] block, which put spin up and down on the wrong orbitals. The reference here
is the operator of the base cell repeated block-diagonally, which is how ``HRs`` is doubled.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.linalg import block_diag

from PAOFLOW.hamiltonian.do_doubling import doubling_attr_arry
from PAOFLOW.hamiltonian.supercell import update_supercell_metadata
from PAOFLOW.PAOFLOW import PAOFLOW
from PAOFLOW.topology.j_matrix import (
    orbital_labels,
    spinor_orbital_operator,
    spinor_spin_operator,
)

pytestmark = pytest.mark.unit

SHELLS = {'A': [0, 1], 'B': [0, 1, 2]}


class _Controller:
    def __init__(self, arrays: dict, attributes: dict) -> None:
        self.data_arrays, self.data_attributes = arrays, attributes

    def data_dicts(self) -> tuple[dict, dict]:
        return self.data_arrays, self.data_attributes


def _reraise(_name: str) -> None:
    raise  # noqa: PLE0704  (called inside the method's except block)


def _orchestrator(controller: _Controller) -> SimpleNamespace:
    return SimpleNamespace(data_controller=controller, _engine=None, report_exception=_reraise)


def _ad_hoc_cell() -> _Controller:
    """Two atoms (sp, spd) in a block-spinor basis, as adhoc_spin_orbit leaves them."""
    atoms = ['A', 'B']
    norb = sum(len(orbital_labels(SHELLS[atom])) for atom in atoms)
    arrays = {
        'atoms': np.array(atoms),
        'shells': SHELLS,
        'orb_atom': [(atom, orbital_labels(SHELLS[atom])) for atom in atoms],
        'a_vectors': np.eye(3),
        'tau': np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]),
    }
    attributes = {
        'nawf': 2 * norb,
        'alat': 5.0,
        'adhoc_SO': True,
        'dftSO': True,
        'spinor_cell_copies': 1,
        'abort_on_exception': False,
    }
    return _Controller(arrays, attributes)


def _operators(controller: _Controller) -> tuple[np.ndarray, np.ndarray]:
    arrays = controller.data_arrays
    arrays.pop('Lj', None)
    arrays.pop('Sj', None)
    PAOFLOW.orbital_operator(_orchestrator(controller))
    PAOFLOW.spin_operator(_orchestrator(controller))
    return arrays['Lj'], arrays['Sj']


def _replicated(operator: np.ndarray, copies: int) -> np.ndarray:
    return np.stack([block_diag(*([component] * copies)) for component in operator])


def test_block_spinor_builders():
    cell = np.random.default_rng(1).normal(size=(3, 4, 4))
    expected = np.stack([block_diag(c, c, c, c, c, c) for c in cell])
    np.testing.assert_allclose(spinor_orbital_operator(cell, 3), expected)
    spin = spinor_spin_operator(4, 3)
    np.testing.assert_allclose(spin, _replicated(spinor_spin_operator(4), 3))
    np.testing.assert_allclose(spin[0] @ spin[1] - spin[1] @ spin[0], 1j * spin[2])


@pytest.mark.parametrize('steps', [1, 2])
def test_operators_after_doubling_are_the_base_cell_ones_repeated(steps):
    controller = _ad_hoc_cell()
    base_l, base_s = _operators(controller)
    for _ in range(steps):
        doubling_attr_arry(controller)
    assert controller.data_attributes['spinor_cell_copies'] == 2**steps
    assert len(controller.data_arrays['orb_atom']) == len(controller.data_arrays['atoms'])
    orbital, spin = _operators(controller)
    np.testing.assert_allclose(orbital, _replicated(base_l, 2**steps), atol=0)
    np.testing.assert_allclose(spin, _replicated(base_s, 2**steps), atol=0)


def test_operators_after_a_supercell_are_the_base_cell_ones_repeated():
    controller = _ad_hoc_cell()
    base_l, base_s = _operators(controller)
    update_supercell_metadata(controller, (3, 1, 2))
    assert controller.data_attributes['spinor_cell_copies'] == 6
    orbital, spin = _operators(controller)
    np.testing.assert_allclose(orbital, _replicated(base_l, 6), atol=0)
    np.testing.assert_allclose(spin, _replicated(base_s, 6), atol=0)


def test_operators_doubled_with_the_hamiltonian_match_the_ones_built_after():
    controller = _ad_hoc_cell()
    _operators(controller)  # Lj, Sj present: doubling_attr_arry doubles them
    doubling_attr_arry(controller)
    doubled_l = controller.data_arrays['Lj'].copy()
    doubled_s = controller.data_arrays['Sj'].copy()
    orbital, spin = _operators(controller)
    np.testing.assert_allclose(orbital, doubled_l, atol=0)
    np.testing.assert_allclose(spin, doubled_s, atol=0)


def test_spinor_basis_made_after_doubling_is_one_block():
    """A spinor basis made on the doubled cell ([up, down] over all of it) keeps one block."""
    controller = _ad_hoc_cell()
    attributes = controller.data_attributes
    del attributes['spinor_cell_copies']
    attributes['adhoc_SO'] = attributes['dftSO'] = False
    attributes['nawf'] //= 2
    doubling_attr_arry(controller)  # scalar cell doubled, then made spinor
    arrays = controller.data_arrays
    assert 'spinor_cell_copies' not in attributes
    arrays['orb_atom'] = [(atom, orbital_labels(SHELLS[atom])) for atom in arrays['atoms']]
    attributes.update(nawf=2 * attributes['nawf'], adhoc_SO=True, dftSO=True)
    attributes['spinor_cell_copies'] = 1
    orbital, spin = _operators(controller)
    norb = attributes['nawf'] // 2
    np.testing.assert_allclose(spin, spinor_spin_operator(norb), atol=0)
    assert np.allclose(orbital[2][:norb, norb:], 0.0)  # no spin flip in L


def test_fully_relativistic_spin_operator_after_doubling():
    """sh_l and sh_j are doubled with the cell, as supercell_Hamiltonian does."""
    arrays = {'atoms': np.array(['A']), 'shells': {'A': [0, 1, 1]}, 'a_vectors': np.eye(3)}
    attributes = {'nawf': 8, 'alat': 5.0, 'adhoc_SO': False, 'dftSO': True}
    controller = _Controller(arrays, attributes)
    PAOFLOW.spin_operator(_orchestrator(controller))
    base_s = arrays.pop('Sj')
    doubling_attr_arry(controller)
    PAOFLOW.spin_operator(_orchestrator(controller))
    np.testing.assert_allclose(arrays['Sj'], _replicated(base_s, 2), atol=0)
