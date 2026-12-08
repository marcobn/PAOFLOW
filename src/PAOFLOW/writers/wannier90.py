"""Wannier90 companion files of the real-space Hamiltonian written by ``write_Hamiltonian``.

The Hamiltonian file follows the Wannier90 ``_hr.dat`` layout but names neither the cell, the
atoms nor the orbitals. Wannier90 keeps those in two other files of the same seedname, and the
tight-binding tools that read ``_hr.dat`` (tbmodels, WannierTools) read them from there:

- ``<seedname>.win``: ``num_wann``, ``spinors``, ``unit_cell_cart`` and ``atoms_cart`` in bohr,
  and a ``projections`` block with one line per orbital, in the order of the Hamiltonian;
- ``<seedname>_centres.xyz``: the centre of every orbital (its atom) and the atoms, in angstrom.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import numpy as np

from ..utils.constants import BOHR_RADIUS_ANGS

if TYPE_CHECKING:
    from ..DataController import DataController


def seedname(fname: str) -> str:
    """The Wannier90 seedname of a Hamiltonian file (``z2pack_hr.dat`` -> ``z2pack``).

    Parameters
    ----------
    fname : str
        Name of the Hamiltonian file.

    Returns
    -------
    str
        ``fname`` without ``_hr.dat`` or, failing that, without ``.dat``.
    """
    for ending in ('_hr.dat', '.dat'):
        if fname.endswith(ending):
            return fname[: -len(ending)]
    return fname


def write_wannier90_companions(data_controller: DataController, fname: str) -> list[str]:
    """Write ``<seedname>.win`` and ``<seedname>_centres.xyz`` beside a Hamiltonian file.

    Parameters
    ----------
    data_controller : DataController
        Needs ``a_vectors`` (rows, in units of ``alat``), ``tau`` (``(natoms, 3)``, bohr),
        ``atoms`` and the attributes ``alat`` (bohr), ``nawf``, ``opath``. The orbitals come from
        :func:`PAOFLOW.sparse.io.build_orbital_basis_table`.
    fname : str
        Name of the Hamiltonian file, in the output directory.

    Returns
    -------
    list of str
        The paths written: none for a model without a crystal structure; only the ``.win``
        (cell and atoms) when the orbitals cannot be labelled or the basis is spinorial.

    Notes
    -----
    Each orbital is one projection ``f=x,y,z:l=L,mr=M`` at the fractional position of its atom.
    PAOFLOW numbers the real spherical harmonics as Quantum ESPRESSO does, which for l = 0..3 is
    the order of ``mr`` in Wannier90 (p: z, x, y; d: z2, xz, yz, x2-y2, xy). The radial part is
    left out: Wannier90's ``r`` labels hydrogenic functions, not the PAO radial functions, so two
    shells of the same l on one atom give two identical lines, in the order of the Hamiltonian.
    The centre of a PAO orbital is its atom, so ``_centres.xyz`` repeats the atomic positions.
    """
    arrays, attributes = data_controller.data_dicts()
    if not all(key in arrays for key in ('a_vectors', 'tau', 'atoms')):
        return []
    cell = np.asarray(arrays['a_vectors'], dtype=float) * float(attributes['alat'])  # bohr
    tau = np.asarray(arrays['tau'], dtype=float)  # bohr
    atoms = [str(atom) for atom in arrays['atoms']]
    spinors = bool(attributes.get('dftSO', False))
    orbitals = None
    # shortcut: no projections or centres for spinors (their PAO order is not mapped onto
    # Wannier90's yet); add them when a SOC Hamiltonian is shared with Wannier90 tools.
    if not spinors:
        from ..sparse.io import build_orbital_basis_table

        try:
            orbitals = build_orbital_basis_table(data_controller)
        except RuntimeError:
            orbitals = None

    seed = os.path.join(attributes['opath'], seedname(fname))
    lines = [
        '! Wannier90 input file written by PAOFLOW beside %s: the cell, the atoms and the' % fname,
        '! orbitals of the PAO Hamiltonian, one projection per orbital in the order of %s.' % fname,
        'num_wann = %d' % int(attributes['nawf']),
        'spinors = %s' % ('.true.' if spinors else '.false.'),
        '',
        'begin unit_cell_cart',
        'bohr',
        *('%18.10f %18.10f %18.10f' % tuple(vector) for vector in cell),
        'end unit_cell_cart',
        '',
        'begin atoms_cart',
        'bohr',
        *('%-4s %18.10f %18.10f %18.10f' % (atom, *position) for atom, position in zip(atoms, tau)),
        'end atoms_cart',
    ]
    if orbitals is not None:
        fractional = np.linalg.solve(cell.T, tau.T).T  # tau = fractional @ cell
        lines += ['', 'begin projections']
        lines += [
            'f=%.10f,%.10f,%.10f:l=%d,mr=%d' % (*fractional[atom], l, m)
            for atom, l, m in zip(
                orbitals['orbital_atom'], orbitals['orbital_l'], orbitals['orbital_m']
            )
        ]
        lines += ['end projections']
    with open(seed + '.win', 'w') as handle:
        handle.write('\n'.join(lines) + '\n')
    written = [seed + '.win']
    if orbitals is None:
        return written

    angstrom = tau * BOHR_RADIUS_ANGS
    centres = angstrom[orbitals['orbital_atom']]
    with open(seed + '_centres.xyz', 'w') as handle:
        handle.write('%d\n' % (len(centres) + len(atoms)))
        handle.write('Orbital centres (X) and atoms of the PAO Hamiltonian %s, angstrom\n' % fname)
        for position in centres:
            handle.write('X    %16.10f %16.10f %16.10f\n' % tuple(position))
        for atom, position in zip(atoms, angstrom):
            handle.write('%-4s %16.10f %16.10f %16.10f\n' % (atom, *position))
    written.append(seed + '_centres.xyz')
    return written
