"""Run-side helpers of the orbital-magnetization workflow: spin moment, run record, pw.x magnetization.

The driver of a study (``agentic/orbital_magnetization/templates/om_driver_template.py``) reads
the charge-neutral level of the bands of the run from ``charge_neutral_fermi_level(temperature=0)``
after ``pao_eigh`` (the bands the magnetization sums over), then calls

* :func:`occupied_spin_moment` -- :math:`\\langle\\boldsymbol\\sigma\\rangle` per cell of the states
  below a chemical potential on the interpolated grid, the spin moment that goes with the orbital
  magnetization of the same run (same grid, same level), and :func:`atom_spin_moments`, the same
  per atom;
* :func:`write_run_record` -- ``om_run.json`` next to the ``orbital_magnetization`` files: the
  charge-neutral Fermi level, the spin, the spin factor, the cell, the settings of the run.

:class:`~PAOFLOW.agentic.orbital_magnetization.model.MagnetizationModel` reads the record back
(:func:`read_run_record`). :func:`read_pw_magnetization` reads the magnetization of a pw.x output,
the independent check of the spin moment.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from ...PAOFLOW import PAOFLOW

#: File name of the run record in the output folder.
RUN_RECORD = 'om_run.json'

_TOTAL = re.compile(r'total magnetization\s*=\s*((?:[-+]?\d+\.\d*\s+){1,3})Bohr mag/cell')
_ABSOLUTE = re.compile(r'absolute magnetization\s*=\s*([-+]?\d+\.\d*)\s+Bohr mag/cell')
_FERMI = re.compile(r'the Fermi energy is\s+([-+]?\d+\.\d*)\s+ev')


def spin_expectation_sum(
    energies: NDArray[np.float64],
    eigenvectors: NDArray[np.complex128],
    spin_matrices: NDArray[np.complex128],
    fermi_level_ev: float,
) -> NDArray[np.float64]:
    """Sum of :math:`\\langle\\psi|\\boldsymbol\\sigma|\\psi\\rangle` over the states below a level.

    Parameters
    ----------
    energies : ndarray, shape ``(nk, nb)``
        Band energies (eV) of the local k-points.
    eigenvectors : ndarray, shape ``(nk, nawf, nb)``, complex
        Column ``n`` holds the orbital coefficients of band ``n`` (PAOFLOW's ``v_k`` of one spin
        channel).
    spin_matrices : ndarray, shape ``(3, nawf, nawf)``, complex
        :math:`\\mathbf S = \\boldsymbol\\sigma/2` in the orbital basis (PAOFLOW's ``Sj``).
    fermi_level_ev : float
        States with :math:`\\varepsilon \\le` this level (eV) are occupied (step occupations).

    Returns
    -------
    ndarray, shape ``(3,)``
        :math:`\\sum_{\\mathbf k}\\sum_{n\\,\\mathrm{occ}}\\langle\\psi_{n\\mathbf k}|\\boldsymbol\\sigma|
        \\psi_{n\\mathbf k}\\rangle` over the given k-points (not divided by their number).
    """
    occupied = energies <= fermi_level_ev
    total = np.zeros(3)
    for axis in range(3):
        expectation = np.einsum(
            'kin,ij,kjn->kn', eigenvectors.conj(), spin_matrices[axis], eigenvectors
        ).real
        total[axis] = 2.0 * float((expectation * occupied).sum())
    return total


def occupied_spin_moment(paoflow: PAOFLOW, fermi_level_ev: float) -> NDArray[np.float64]:
    """Spin :math:`\\langle\\boldsymbol\\sigma\\rangle` per cell of the occupied states of a run.

    Parameters
    ----------
    paoflow : PAOFLOW
        A run after ``pao_eigh`` on the interpolated grid. Spinor bases (fully relativistic,
        ad hoc spin-orbit, ``spinor_basis``) need ``Sj`` (``spin_operator()``); a collinear run
        (``nspin = 2``) counts the electrons of the two channels.
    fermi_level_ev : float
        Chemical potential (eV, relative to the Fermi level of ``E_k``), e.g. the result of
        ``charge_neutral_fermi_level(temperature=0.0)`` after ``pao_eigh``.

    Returns
    -------
    ndarray, shape ``(3,)``
        :math:`\\langle\\boldsymbol\\sigma\\rangle` per cell on every rank, at :math:`T = 0`. The
        physical spin moment is :math:`-\\mu_B\\langle\\boldsymbol\\sigma\\rangle` (QE prints
        :math:`\\langle\\boldsymbol\\sigma\\rangle` as the "total magnetization").

    Raises
    ------
    ValueError
        For a spin-degenerate run (no spin moment) or a spinor run without ``Sj``.
    """
    arrays, attributes = paoflow.data_controller.data_dicts()
    energies = np.asarray(arrays['E_k'])
    nk_local, nbands, nspin = energies.shape
    nk_total = paoflow.comm.allreduce(nk_local)
    local = np.zeros(3)
    if nspin == 2:
        counts = [(energies[:, :, s] <= fermi_level_ev).sum() for s in range(2)]
        local[2] = float(counts[0] - counts[1])
    elif 'Sj' in arrays:
        local = spin_expectation_sum(
            energies[:, :, 0],
            np.asarray(arrays['v_k'])[:, :, :nbands, 0],
            np.asarray(arrays['Sj']),
            fermi_level_ev,
        )
    elif attributes.get('dftSO', False):
        raise ValueError('no spin operator: call spin_operator() before the spin moment')
    else:
        raise ValueError('a spin-degenerate run has no spin moment (and M = 0 by time reversal)')
    total = np.zeros(3)
    for axis in range(3):
        total[axis] = paoflow.comm.allreduce(float(local[axis]))
    return total / nk_total


def atom_spin_moments(paoflow: PAOFLOW, fermi_level_ev: float) -> dict[str, NDArray[np.float64]]:
    """Spin :math:`\\langle\\boldsymbol\\sigma\\rangle` of every atom's orbitals in the occupied states.

    The spin operator does not mix orbitals of different atoms, so the atom values add up to
    :func:`occupied_spin_moment` exactly. They are the spin moments of the Löwdin orbitals of each
    atom (a Löwdin population analysis), the denominators of element-resolved ratios
    :math:`\\mu_L/\\mu_S` (XMCD); a ferrimagnet has antiparallel atoms.

    Parameters
    ----------
    paoflow : PAOFLOW
        A spinor run (``Sj``) with a projection basis, after ``pao_eigh``.
    fermi_level_ev : float
        Chemical potential (eV, relative to the Fermi level of ``E_k``).

    Returns
    -------
    dict of str to ndarray, shape ``(3,)``
        Atom label (``'Fe1'``, as in ``<fname>_aca_shells.dat``) to
        :math:`\\langle\\boldsymbol\\sigma\\rangle` per cell, on every rank.

    Raises
    ------
    ValueError
        Without ``Sj`` (call ``spin_operator()``) or without a projection basis (models).
    """
    from ...hamiltonian.stoner import shell_groups

    arrays, attributes = paoflow.data_controller.data_dicts()
    if 'Sj' not in arrays:
        raise ValueError('no spin operator: call spin_operator() on a spinor run first')
    shells = shell_groups(arrays, attributes)
    energies = np.asarray(arrays['E_k'])[:, :, 0]
    vectors = np.asarray(arrays['v_k'])[:, :, : energies.shape[1], 0]
    spin = np.asarray(arrays['Sj'])
    nk_total = paoflow.comm.allreduce(energies.shape[0])
    atoms = list(dict.fromkeys(shell['atom'] for shell in shells))
    species = {shell['atom']: shell['species'] for shell in shells}
    moments = {}
    for index, atom in enumerate(atoms):
        orbitals = np.concatenate(
            [np.asarray(shell['orbitals']) for shell in shells if shell['atom'] == atom]
        )
        local = spin_expectation_sum(
            energies, vectors[:, orbitals, :], spin[:, orbitals][:, :, orbitals], fermi_level_ev
        )
        moments['%s%d' % (species[atom], index + 1)] = (
            np.array([paoflow.comm.allreduce(float(value)) for value in local]) / nk_total
        )
    return moments


def write_run_record(
    paoflow: PAOFLOW,
    output_dir: str | Path,
    fermi_level_ev: float,
    spin_sigma: ArrayLike | None,
    settings: Mapping[str, Any] | None = None,
    atom_spin_sigma: Mapping[str, ArrayLike] | None = None,
) -> Path:
    """Write ``om_run.json``: what the adapter needs besides the ``orbital_magnetization`` files.

    Parameters
    ----------
    paoflow : PAOFLOW
        The run (read: ``nawf``, ``nspin``, ``dftSO``, ``nelec``, ``alat``, ``omega``,
        ``a_vectors``).
    output_dir : str or Path
        Folder of the ``orbital_magnetization`` files.
    fermi_level_ev : float
        Charge-neutral level (eV, relative to the DFT Fermi level) at which the study reads M.
    spin_sigma : array_like, shape ``(3,)``, or None
        :math:`\\langle\\boldsymbol\\sigma\\rangle` per cell (:func:`occupied_spin_moment`); None for
        models without spin.
    settings : mapping, optional
        The settings of the run (nscf grid, interpolation grid, basis, threshold, temperature,
        pseudopotentials, functional, U and J, ...), written as given.
    atom_spin_sigma : mapping of str to array_like, optional
        :math:`\\langle\\boldsymbol\\sigma\\rangle` of every atom (:func:`atom_spin_moments`).

    Returns
    -------
    Path
        The record (written by rank 0; every rank returns the path).
    """
    arrays, attributes = paoflow.data_controller.data_dicts()
    nspin = int(attributes.get('nspin', 1))
    spinor = bool(attributes.get('dftSO', False)) or 'Sj' in arrays
    alat = float(attributes['alat'])
    lattice = np.asarray(arrays['a_vectors'], dtype=float) * alat
    record = {
        'fermi_level_ev': float(fermi_level_ev),
        'spin_sigma': None if spin_sigma is None else [float(v) for v in np.ravel(spin_sigma)],
        'atom_spin_sigma': {
            label: [float(v) for v in np.ravel(vector)]
            for label, vector in (atom_spin_sigma or {}).items()
        },
        'spin_factor': 2.0 if (nspin == 1 and not spinor) else 1.0,
        'nawf': int(attributes['nawf']),
        'nspin': nspin,
        'spinor': spinor,
        'nelec': float(attributes.get('nelec', np.nan) or np.nan),
        'cell_volume_bohr3': float(abs(np.linalg.det(lattice))),
        'cell_area_bohr2': float(np.linalg.norm(np.cross(lattice[0], lattice[1]))),
        'settings': dict(settings or {}),
    }
    path = Path(output_dir) / RUN_RECORD
    if paoflow.rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1, default=str) + '\n')
    paoflow.comm.Barrier()
    return path


def read_run_record(output_dir: str | Path) -> dict[str, Any]:
    """The ``om_run.json`` of an output folder (an empty dict if there is none).

    Parameters
    ----------
    output_dir : str or Path
        Folder of the ``orbital_magnetization`` files.

    Returns
    -------
    dict
        The record of :func:`write_run_record`.
    """
    path = Path(output_dir) / RUN_RECORD
    return json.loads(path.read_text()) if path.is_file() else {}


def read_pw_magnetization(path: str | Path) -> dict[str, Any]:
    """The last total and absolute magnetization and Fermi energy of a pw.x output.

    Parameters
    ----------
    path : str or Path
        A pw.x scf output.

    Returns
    -------
    dict
        ``total``: ndarray ``(3,)``, :math:`\\langle\\boldsymbol\\sigma\\rangle` per cell (a collinear
        run gives ``(0, 0, m)``); ``absolute``: float or None; ``fermi_energy_ev``: float or None;
        ``iterations``: how many times the total was printed. pw.x prints two decimals.

    Raises
    ------
    ValueError
        If the output prints no total magnetization (a non-magnetic run).
    """
    text = Path(path).read_text(errors='replace')
    totals = _TOTAL.findall(text)
    if not totals:
        raise ValueError('%s prints no total magnetization' % path)
    values = [float(v) for v in totals[-1].split()]
    total = np.array([0.0, 0.0, values[0]]) if len(values) == 1 else np.array(values)
    absolute = _ABSOLUTE.findall(text)
    fermi = _FERMI.findall(text)
    return {
        'total': total,
        'absolute': float(absolute[-1]) if absolute else None,
        'fermi_energy_ev': float(fermi[-1]) if fermi else None,
        'iterations': len(totals),
    }
