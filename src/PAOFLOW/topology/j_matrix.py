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


_L_LABELS = ('s', 'p_z', 'p_x', 'p_y', 'd_3z2_r2', 'd_zx', 'd_yz', 'd_x2_y2', 'd_xy')
_SHELL_FIRST_LABELS = ('s', 'p_z', 'd_3z2_r2')


def _radial_shells(orb_at):
    """Shell index of each orbital label (the labels of an atom come shell by shell, each in the QE order)."""
    shells, current = [], -1
    for label in orb_at:
        if label in _SHELL_FIRST_LABELS:
            current += 1
        shells.append(current)
    return shells


def build_L_from_orb(orb, pol):
    """Component pol of L in the real-harmonic basis labelled by orb ([(atom, labels), ...]).

    L couples orbitals of the same radial shell only: two shells of the same l on one atom (3p and 4p) have no L
    block between them (until 6 Dec 2026 they had one, as if their radial overlap were 1). Labels without an L
    table (f) raise instead of giving zero rows.
    """
    import numpy as np

    orb_list, atom_indices = build_orb_list_and_indices(orb)
    unknown = sorted(set(orb_list) - set(_L_LABELS))
    if unknown:
        raise NotImplementedError(f'build_L_from_orb: no L table for the orbitals {unknown}')
    n = len(orb_list)
    L = np.zeros((n, n), dtype=complex)

    for idx, (atom, orb_at) in enumerate(orb):
        start, _ = atom_indices[idx]
        shell = _radial_shells(orb_at)
        for i in range(len(orb_at)):
            for j in range(len(orb_at)):
                if shell[i] != shell[j]:
                    continue
                ii = start + i
                jj = start + j

                if pol == 0:  # Lx
                    if orb_at[i] == 'p_y' and orb_at[j] == 'p_z':
                        L[ii, jj] = -1.0j
                    if orb_at[i] == 'p_z' and orb_at[j] == 'p_y':
                        L[ii, jj] = 1.0j
                    if orb_at[i] == 'd_xy' and orb_at[j] == 'd_zx':
                        L[ii, jj] = -1.0j
                    if orb_at[i] == 'd_zx' and orb_at[j] == 'd_xy':
                        L[ii, jj] = 1.0j
                    if orb_at[i] == 'd_yz' and orb_at[j] == 'd_x2_y2':
                        L[ii, jj] = -1.0j
                    if orb_at[i] == 'd_x2_y2' and orb_at[j] == 'd_yz':
                        L[ii, jj] = 1.0j
                    if orb_at[i] == 'd_yz' and orb_at[j] == 'd_3z2_r2':
                        L[ii, jj] = -np.sqrt(3) * 1.0j
                    if orb_at[i] == 'd_3z2_r2' and orb_at[j] == 'd_yz':
                        L[ii, jj] = np.sqrt(3) * 1.0j

                elif pol == 1:  # Ly
                    if orb_at[i] == 'p_x' and orb_at[j] == 'p_z':
                        L[ii, jj] = 1.0j
                    if orb_at[i] == 'p_z' and orb_at[j] == 'p_x':
                        L[ii, jj] = -1.0j
                    if orb_at[i] == 'd_yz' and orb_at[j] == 'd_xy':
                        L[ii, jj] = -1.0j
                    if orb_at[i] == 'd_xy' and orb_at[j] == 'd_yz':
                        L[ii, jj] = 1.0j
                    if orb_at[i] == 'd_x2_y2' and orb_at[j] == 'd_zx':
                        L[ii, jj] = 1.0j
                    if orb_at[i] == 'd_zx' and orb_at[j] == 'd_x2_y2':
                        L[ii, jj] = -1.0j
                    if orb_at[i] == 'd_3z2_r2' and orb_at[j] == 'd_zx':
                        L[ii, jj] = -np.sqrt(3) * 1.0j
                    if orb_at[i] == 'd_zx' and orb_at[j] == 'd_3z2_r2':
                        L[ii, jj] = np.sqrt(3) * 1.0j

                elif pol == 2:  # Lz
                    if orb_at[i] == 'p_x' and orb_at[j] == 'p_y':
                        L[ii, jj] = -1.0j
                    if orb_at[i] == 'p_y' and orb_at[j] == 'p_x':
                        L[ii, jj] = 1.0j
                    if orb_at[i] == 'd_xy' and orb_at[j] == 'd_x2_y2':
                        L[ii, jj] = 2.0j
                    if orb_at[i] == 'd_x2_y2' and orb_at[j] == 'd_xy':
                        L[ii, jj] = -2.0j
                    if orb_at[i] == 'd_yz' and orb_at[j] == 'd_zx':
                        L[ii, jj] = 1.0j
                    if orb_at[i] == 'd_zx' and orb_at[j] == 'd_yz':
                        L[ii, jj] = -1.0j

    return L, len(orb_list)
