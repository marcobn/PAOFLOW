#
# PAOFLOW
#
# Utility to construct and operate on Hamiltonians from the Projections of DFT wfc on Atomic Orbital bases (PAO)
#
# Copyright (C) 2016-2018 ERMES group (http://ermes.unt.edu, mbn@unt.edu)
#
# Reference:
# M. Buongiorno Nardelli, F. T. Cerasoli, M. Costa, S Curtarolo,R. De Gennaro, M. Fornari, L. Liyanage, A. Supka and H. Wang,
# PAOFLOW: A utility to construct and operate on ab initio Hamiltonians from the Projections of electronic wavefunctions on
# Atomic Orbital bases, including characterization of topological materials, Comp. Mat. Sci. vol. 143, 462 (2018).
#
# This file is distributed under the terms of the
# GNU General Public License. See the file `License'
# in the root directory of the present distribution,
# or http://www.gnu.org/copyleft/gpl.txt .
#
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

# Real-harmonic labels of a scalar PAO shell, in QE order (m = 0, then cos/sin pairs).
REAL_HARMONIC_LABELS = {
    0: ('s',),
    1: ('p_z', 'p_x', 'p_y'),
    2: ('d_3z2_r2', 'd_zx', 'd_yz', 'd_x2_y2', 'd_xy'),
    3: ('f_z3', 'f_xz2', 'f_yz2', 'f_z_x2_y2', 'f_xyz', 'f_x_x2_3y2', 'f_y_3x2_y2'),
}


# Contructs the Total Angular Momentum Matrices
def j_matrix(data_controller, spol):
    import numpy as np

    arry = data_controller.data_arrays
    attr = data_controller.data_attributes

    atom = np.zeros(attr['nawf'], dtype=int)
    wfc = np.zeros(attr['nawf'], dtype=int)
    l = np.zeros(attr['nawf'], dtype=int)
    j = np.zeros(attr['nawf'], dtype=float)
    mj = np.zeros(attr['nawf'], dtype=float)

    natom = 0
    nwfc = 0
    nnwfc = 0

    arry['lchia'] = arry['shells']

    for a in arry['atoms']:
        for p in range(len(arry['jchia'][a])):
            mj_max = float(arry['jchia'][a][p])
            mj_aux = 0.0
            n = 0
            while mj_aux < mj_max:
                wfc[nwfc] = nnwfc

                mj_aux = -arry['jchia'][a][p] + n
                mj[nwfc] = mj_aux

                n += 1
                atom[nwfc] = natom
                l[nwfc] = arry['lchia'][a][p]
                j[nwfc] = arry['jchia'][a][p]
                nwfc += 1

            nnwfc += 1
        natom += 1

    Tj = np.zeros((attr['nawf'], attr['nawf']), dtype=complex)

    # Building Jx matrix
    if spol == 0:
        for i in range(attr['nawf']):
            for k in range(attr['nawf']):
                if atom[i] == atom[k]:  # Delta on atoms
                    if wfc[i] == wfc[k]:  # Delta on orbitails
                        if l[i] == l[k]:  # Delta on l-l'
                            if j[i] == j[k]:  # Delta on j-j'
                                if mj[i] == (mj[k] - 1):  # Delta mj'-(mj-1)
                                    Tj[i, k] += 0.5 * np.sqrt(
                                        j[k] * (j[k] + 1) - mj[k] * (mj[k] - 1)
                                    )

                                if mj[i] == (mj[k] + 1):  # Delta  mj'-(mj+1)
                                    Tj[i, k] += 0.5 * np.sqrt(
                                        j[k] * (j[k] + 1) - mj[k] * (mj[k] + 1)
                                    )

    # Building Jy matrix
    if spol == 1:
        for i in range(attr['nawf']):
            for k in range(attr['nawf']):
                if atom[i] == atom[k]:  # Delta on atoms
                    if wfc[i] == wfc[k]:  # Delta on orbitails
                        if l[i] == l[k]:  # Delta on l-l'
                            if j[i] == j[k]:  # Delta on j-j'
                                if mj[i] == (mj[k] - 1):  # Delta mj'-(mj-1)
                                    Tj[i, k] += 0.5j * np.sqrt(
                                        j[i] * (j[i] + 1) - mj[k] * (mj[k] - 1)
                                    )

                                if mj[i] == (mj[k] + 1):  # Delta  mj'-(mj+1)
                                    Tj[i, k] -= 0.5j * np.sqrt(
                                        j[i] * (j[i] + 1) - mj[k] * (mj[k] + 1)
                                    )

    # Building Jz matrix
    if spol == 2:
        for i in range(attr['nawf']):
            Tj[i, i] = mj[i]

    return Tj


def build_orb_list_and_indices(orb):
    orb_list = []
    atom_indices = []
    offset = 0
    for atom, orb_at in orb:
        orb_list.extend(orb_at)
        atom_indices.append((offset, offset + len(orb_at)))
        offset += len(orb_at)
    return orb_list, atom_indices


def orbital_labels(shells: Sequence[int]) -> list[str]:
    """Real-harmonic labels of one atom's scalar PAO orbitals, shell by shell.

    Parameters
    ----------
    shells : sequence of int
        Angular momentum of each shell of the atom, in basis order.

    Returns
    -------
    list of str
        ``2l + 1`` labels per shell in the QE order of :data:`REAL_HARMONIC_LABELS`; a shell with
        ``l > 3`` gets ``'l<l>_<index>'``.
    """
    labels = []
    for angular_momentum in shells:
        angular_momentum = int(angular_momentum)
        labels.extend(
            REAL_HARMONIC_LABELS.get(
                angular_momentum,
                tuple(f'l{angular_momentum}_{k}' for k in range(2 * angular_momentum + 1)),
            )
        )
    return labels


def orbital_angular_momentum_matrices(
    atoms: Sequence[str], shells: Mapping[str, Sequence[int]]
) -> NDArray[np.complex128]:
    """Orbital angular momentum :math:`(L_x, L_y, L_z)` of a scalar PAO basis (units of hbar).

    Parameters
    ----------
    atoms : sequence of str
        Species of every atom, in basis order.
    shells : mapping of str to sequence of int
        Angular momentum of each shell of every species, in basis order.

    Returns
    -------
    NDArray[np.complex128], shape ``(3, norb, norb)``
        Block diagonal in atom and shell; ``norb`` is :math:`\sum (2l + 1)` over all shells.

    Raises
    ------
    NotImplementedError
        For a shell with ``l > 3``.

    Notes
    -----
    Each shell block is :func:`~PAOFLOW.hamiltonian.do_spin_orbit._angular_momentum_matrices`,
    the matrices of the real harmonics of ``calc_ylmg`` (and QE's ``ylmr2``), which carry the
    Condon-Shortley sign (:math:`p_x \propto -x`, :math:`d_{zx} \propto -zx`, ...), so that

    .. math::

        H_{\rm SOC} = \lambda\, \mathbf L \cdot \mathbf S

    is the term ``adhoc_spin_orbit`` adds. See ``docs/internals/soc-conventions.md``.
    """
    from ..hamiltonian.do_spin_orbit import _angular_momentum_matrices

    blocks = [
        _angular_momentum_matrices(int(angular_momentum))
        for species in atoms
        for angular_momentum in shells[species]
    ]
    norb = sum(block[0].shape[0] for block in blocks)
    angular_momentum_operator = np.zeros((3, norb, norb), dtype=complex)
    start = 0
    for block in blocks:
        size = block[0].shape[0]
        for component in range(3):
            angular_momentum_operator[component, start : start + size, start : start + size] = (
                block[component]
            )
        start += size
    return angular_momentum_operator


def _shells_from_labels(labels: Sequence[str]) -> list[int]:
    """Split one atom's orbital labels into shells (QE order within each shell)."""
    shells, position = [], 0
    while position < len(labels):
        for angular_momentum, shell_labels in REAL_HARMONIC_LABELS.items():
            if tuple(labels[position : position + len(shell_labels)]) == shell_labels:
                shells.append(angular_momentum)
                position += len(shell_labels)
                break
        else:
            raise ValueError(
                'orbital labels %s are not whole shells in the order %s'
                % (list(labels), list(REAL_HARMONIC_LABELS.values()))
            )
    return shells


def build_L_from_orb(
    orb: Sequence[tuple[str, Sequence[str]]], pol: int
) -> tuple[NDArray[np.complex128], int]:
    """One Cartesian component of :math:`\mathbf L` from per-atom orbital labels (``orb_atom``).

    Parameters
    ----------
    orb : sequence of (str, sequence of str)
        ``(species, labels)`` of every atom, the labels of :func:`orbital_labels`.
    pol : int
        Component: ``0``, ``1``, ``2`` for x, y, z.

    Returns
    -------
    L : NDArray[np.complex128], shape ``(norb, norb)``
        The component, as :func:`orbital_angular_momentum_matrices`.
    norb : int
        Number of orbitals.

    Raises
    ------
    ValueError
        If the labels of an atom are not whole shells in QE order.

    Notes
    -----
    Until 4 Dec 2026 this was a hand-written table with :math:`L_x, L_y` of the opposite sign
    (real harmonics without the Condon-Shortley sign) and no f shells.
    """
    atoms = [str(index) for index in range(len(orb))]
    shells = {str(index): _shells_from_labels(labels) for index, (_, labels) in enumerate(orb)}
    angular_momentum_operator = orbital_angular_momentum_matrices(atoms, shells)
    return angular_momentum_operator[pol], angular_momentum_operator.shape[1]


def spinor_orbital_operator(
    cell_operator: NDArray[np.complex128], cell_copies: int = 1
) -> NDArray[np.complex128]:
    """Orbital angular momentum in a block-spinor basis replicated over cells.

    Parameters
    ----------
    cell_operator : NDArray[np.complex128], shape ``(3, norb, norb)``
        :math:`\\mathbf L` of the scalar orbitals of the cell in which the spinor basis was made.
    cell_copies : int, optional
        Number of copies of that cell made afterwards (``spinor_cell_copies``).

    Returns
    -------
    NDArray[np.complex128], shape ``(3, 2 norb c, 2 norb c)``
        :math:`\\mathbb 1_c \\otimes \\mathbb 1_2 \\otimes \\mathbf L`, with ``c = cell_copies``.

    Notes
    -----
    ``adhoc_spin_orbit`` and ``spinor_basis`` order the spinor orbitals of the cell as all spin
    up, then all spin down. ``doubling_Hamiltonian`` and ``supercell_Hamiltonian`` then append
    whole copies of that block, so the order is ``[up, down]`` per copy, not over the
    replicated cell.
    """
    identity = np.eye(2 * int(cell_copies))
    return np.stack([np.kron(identity, component) for component in cell_operator])


def spinor_spin_operator(cell_orbitals: int, cell_copies: int = 1) -> NDArray[np.complex128]:
    """Spin operator :math:`\\mathbf S` of a block-spinor basis replicated over cells.

    Parameters
    ----------
    cell_orbitals : int
        Scalar orbitals of the cell in which the spinor basis was made.
    cell_copies : int, optional
        Number of copies of that cell made afterwards (``spinor_cell_copies``).

    Returns
    -------
    NDArray[np.complex128], shape ``(3, 2 n c, 2 n c)``
        :math:`\\mathbb 1_c \\otimes \\boldsymbol\\sigma/2 \\otimes \\mathbb 1_n`, with
        ``n = cell_orbitals`` and ``c = cell_copies`` (see :func:`spinor_orbital_operator`).
    """
    pauli = (
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    )
    identity_cells, identity_orbitals = np.eye(int(cell_copies)), np.eye(int(cell_orbitals))
    return np.stack(
        [np.kron(identity_cells, np.kron(0.5 * sigma, identity_orbitals)) for sigma in pauli]
    )
