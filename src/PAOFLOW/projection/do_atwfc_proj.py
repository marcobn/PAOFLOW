import os
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.fft as FFT
import scipy.integrate
import scipy.interpolate
import scipy.special
from mpi4py import MPI
from scipy.io import FortranFile

if TYPE_CHECKING:
    from ..DataController import DataController

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def _parallel_radialfft(tasks, qmesh, volume):
    """Evaluate :func:`radialfft_simpson` for many shells in MPI parallel.

    ``tasks`` is a sequence of ``(r, f, l)`` tuples — one entry per
    radial shell across all atoms.  Work is distributed round-robin
    across MPI ranks, then the resulting ``wfc_g`` arrays are
    all-gathered so that every rank holds the full list in the original
    order.  This eliminates the redundant per-rank cost of building
    ``build_aewfc_basis`` / ``build_pswfc_basis_all`` (dominated by
    ``scipy.special.spherical_jn`` evaluated on the (n_q, n_r) grid).
    """
    n = len(tasks)
    wfc_g_all = [None] * n
    for i in range(rank, n, size):
        r, f, l = tasks[i]
        wfc_g_all[i] = radialfft_simpson(r, f, l, qmesh, volume)
    if size > 1:
        # Each rank fills its own slice; reduce by summing element-wise
        # with the empty slots represented as zero arrays.  Simpler and
        # more portable than chunked allgather with variable counts.
        gathered = comm.allgather(wfc_g_all)
        for i in range(n):
            if wfc_g_all[i] is None:
                for g in gathered:
                    if g[i] is not None:
                        wfc_g_all[i] = g[i]
                        break
    return wfc_g_all


AUTOA = 0.529177249  # VASP A.U. to Angstrom
# Unitility functions to build atomic wfc from the pseudopotential and build the projections U (and overlaps if needed)


def read_pswfc_from_upf(data_controller, atom):
    """Read pseudopotential wavefunction data from a UPF file for a given atom type.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required arrays: ``species`` (list of ``(label, pseudo_file)`` pairs).
        Required attributes: ``fpath`` (directory containing UPF files).
    atom : str
        Chemical symbol of the atomic species to match.

    Returns
    -------
    r : np.ndarray
        Radial grid of the pseudopotential (Bohr).
    pswfc : list of dict
        Pseudo-orbitals (``label``, ``occ``, ``wfc``) of the UPF (QE) or of the POTCAR
        dataset (VASP, :mod:`PAOFLOW.inputs.pseudopotentials`).
    pseudo : str
        Filename of the UPF pseudopotential (QE) or title of the POTCAR dataset (VASP).

    Raises
    ------
    RuntimeError
        If no species matching ``atom`` is found in ``data_arrays['species']``.
    """
    from ..inputs.pseudopotentials import load_pseudopotential

    arry, attr = data_controller.data_dicts()
    try:
        data, pseudo = load_pseudopotential(data_controller, atom)
    except RuntimeError:
        raise RuntimeError('atom not found') from None
    arry['jchia'][atom] = data.jchia
    return data.r, data.pswfc, pseudo


def radialfft_simpson(r, f, l, qmesh, volume):
    """Compute the radial Fourier transform using the spherical Bessel function and Simpson integration.

    Parameters
    ----------
    r : np.ndarray
        Radial grid (Bohr).
    f : np.ndarray
        Radial function values on ``r``.
    l : int
        Angular momentum quantum number.
    qmesh : np.ndarray
        Reciprocal-space grid on which the transform is evaluated.
    volume : float
        Unit-cell volume (Bohr³).

    Returns
    -------
    np.ndarray, shape ``(len(qmesh),)``
        Spherical Bessel transform of ``f`` evaluated on ``qmesh``,
        :math:`f_l(q) = 4\\pi/\\sqrt{\\Omega}
        \\int_0^\\infty f(r)\\,j_l(qr)\\,r\\,dr`.
    """
    fact = 4.0 * np.pi / np.sqrt(volume)

    # Work on a local copy: previous implementation mutated ``f`` in
    # place (``f[r > 10.0] = 0.0``), which silently corrupted the
    # caller's wavefunction array on repeated calls.
    f_loc = np.asarray(f, dtype=float).copy()
    r = np.asarray(r, dtype=float)
    qmesh = np.asarray(qmesh, dtype=float)
    f_loc[r > 10.0] = 0.0

    # Vectorised spherical Bessel transform.  Build the (n_q, n_r)
    # argument array ``q * r`` once, evaluate ``j_l`` on the whole grid
    # in a single SciPy call, then integrate along the r-axis with
    # Simpson's rule.  Replaces a Python loop over ``qmesh`` that was
    # responsible for >50 % of the projections wall time on GaAs (10 s
    # out of 19 s serial, 22 shells × ~150 q-points × spherical_jn).
    qr = np.multiply.outer(qmesh, r)  # (n_q, n_r)
    bess = scipy.special.spherical_jn(l, qr)  # (n_q, n_r)
    integrand = bess * (f_loc * r)  # broadcast (n_q, n_r)
    fq = scipy.integrate.simpson(integrand, x=r, axis=1) * fact
    return fq


def spinor_record_sources(l: int, j_minus_source: Any, j_plus_source: Any) -> list[Any]:
    r"""Radial source of each of the :math:`2(2l+1)` spin-orbit records of an :math:`l > 0` shell.

    Parameters
    ----------
    l : int
        Orbital angular momentum, ``l > 0``.
    j_minus_source, j_plus_source
        The radial function (table entry, UPF orbital index, ...) of :math:`j = l - 1/2` and of
        :math:`j = l + 1/2`.

    Returns
    -------
    list
        ``2 (2l + 1)`` items: ``j_minus_source`` for the first ``2l`` records, ``j_plus_source``
        for the last ``2l + 2``.

    Notes
    -----
    :func:`assign_jm` labels the records of a shell as the :math:`2l` states
    :math:`|j = l - 1/2, m_j\rangle` followed by the :math:`2l + 2` states
    :math:`|j = l + 1/2, m_j\rangle`, each with increasing :math:`m_j`. A radial function attached
    per block of :math:`2l + 1` records gives :math:`|l + 1/2, -(l + 1/2)\rangle` the
    :math:`j = l - 1/2` radial function: the basis then breaks time reversal (which maps
    :math:`m_j \to -m_j`) and the rotations, by an amount set by the difference of the two
    radial functions (meV in the PAO Hamiltonian of TaAs, 13 Nov 2026).
    """
    if l < 1:
        raise ValueError('spin-orbit split shells have l > 0, got l = %d' % l)
    return [j_minus_source] * (2 * l) + [j_plus_source] * (2 * l + 2)


def assign_jm(basis):
    """Assign total-angular-momentum composite index ``jm`` to spin-orbit basis functions.

    Parameters
    ----------
    basis : list of dict
        Atomic basis function records (as built by :func:`build_pswfc_basis_all`).  Each
        record must contain at least the key ``'l'`` (angular momentum quantum number
        0–3).  The function expects consecutive records for each :math:`(l, m_j)` pair.

    Returns
    -------
    None
        Each dictionary in ``basis`` is modified in place, gaining the key
        ``'jm'`` whose integer value encodes the :math:`(j, m_j)` pair
        used by the spinor spherical-harmonic routines.
    """
    ib = 0
    while ib < len(basis):
        b = basis[ib]
        l = b['l']

        if l == 0:
            for c, jm in enumerate((0, 1)):
                basis[ib + c]['jm'] = jm
            ib += 2

        elif l == 1:
            for c, jm in enumerate(
                (
                    2,
                    3,
                    4,
                    5,
                    6,
                    7,
                )
            ):
                basis[ib + c]['jm'] = jm
            ib += 6

        elif l == 2:
            for c, jm in enumerate((8, 9, 10, 11, 12, 13, 14, 15, 16, 17)):
                basis[ib + c]['jm'] = jm
            ib += 10

        elif l == 3:
            for c, jm in enumerate((18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31)):
                basis[ib + c]['jm'] = jm
            ib += 14

        else:
            raise NotImplementedError('l > 3 not implemented')


def _upf_record_sources(pswfc: list[dict], upf_j: list[float], spin_orbit: bool) -> list[list[int]]:
    """Pseudo-orbital whose radial function each basis record of :func:`build_pswfc_basis_all` takes.

    Parameters
    ----------
    pswfc : list of dict
        Pseudo-orbitals of one UPF, in file order (``label``, ``wfc``).
    upf_j : list of float
        Their ``jchi`` (fully relativistic UPF; empty otherwise).
    spin_orbit : bool

    Returns
    -------
    list of list of int
        For each pseudo-orbital, the indices (into ``pswfc``) of the radial functions of the
        ``2l + 1`` records it emits.

    Notes
    -----
    Without spin-orbit every record takes its own pseudo-orbital. With spin-orbit, the two
    consecutive pseudo-orbitals of an ``l > 0`` shell (same label) emit ``2 (2l + 1)`` records
    that :func:`assign_jm` labels ``j = l - 1/2`` (2l) then ``j = l + 1/2`` (2l + 2): each takes
    the pseudo-orbital of its own ``j`` (:func:`spinor_record_sources`), whatever the order of
    the two in the file (PseudoDojo lists ``j = l + 1/2`` first).
    """
    angular = ['SPDF'.find(pao['label'][1].upper()) for pao in pswfc]
    sources = [[index] * (2 * l + 1) for index, l in enumerate(angular)]
    if not spin_orbit:
        return sources
    index = 0
    while index < len(pswfc) - 1:
        l = angular[index]
        if l > 0 and angular[index + 1] == l and pswfc[index + 1]['label'] == pswfc[index]['label']:
            j_minus, j_plus = index, index + 1
            if len(upf_j) == len(pswfc) and upf_j[index] > upf_j[index + 1]:
                j_minus, j_plus = index + 1, index
            records = spinor_record_sources(l, j_minus, j_plus)
            sources[index], sources[index + 1] = records[: 2 * l + 1], records[2 * l + 1 :]
            index += 2
        else:
            index += 1
    return sources


def build_pswfc_basis_all(data_controller):
    """Construct the pseudopotential wavefunction basis set from UPF files for all atoms.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required arrays: ``atoms``, ``tau``, ``species``.
        Required attributes: ``ecutrho``, ``omega``, ``verbose``, ``dftSO``,
        ``fpath``.

    Returns
    -------
    basis : list of dict
        One record per atomic orbital with keys
        ``atom``, ``tau``, ``l``, ``m``, ``label``, ``r``, ``wfc``,
        ``qmesh``, ``wfc_g`` (and ``jm`` when ``dftSO`` is ``True``).
    shells : dict
        Maps each atomic species label to a list of angular-momentum
        quantum numbers for its pseudopotential shells.

    Notes
    -----
    When ``attr['dftSO']`` is ``True``, an extra spinor entry is appended
    for :math:`l=0` shells and :func:`assign_jm` is called to set the
    ``'jm'`` index on every basis entry.
    """
    arry, attr = data_controller.data_dicts()
    verbose = attr['verbose']

    # build the mesh in q space
    ecutrho = attr['ecutrho']
    dq = 0.01
    qmesh = np.arange(0, np.sqrt(ecutrho) + 4, dq)
    volume = attr['omega']

    # loop over atoms
    basis, shells = [], {}
    arry['jchia'] = {}

    # ----- Pass 1: collect per-atom pswfc lists and the radial-FFT
    # task list.  The heavy ``radialfft_simpson`` work (spherical
    # Bessel transform on the (n_q, n_r) grid) is then dispatched
    # across MPI ranks via ``_parallel_radialfft``.
    per_atom = []  # list of (atom, tau, pswfc, pseudo)
    tasks = []  # flat list of (r, f, l) for all shells
    task_offset = []  # task index of first shell for each atom
    for na in range(len(arry['atoms'])):
        atom = arry['atoms'][na]
        tau = arry['tau'][na]
        r, pswfc, pseudo = read_pswfc_from_upf(data_controller, atom)
        # jchi of each pseudo-orbital (fully relativistic UPF; empty otherwise)
        upf_j = list(arry['jchia'].get(atom, []))
        per_atom.append((atom, tau, pswfc, pseudo, r, upf_j))
        task_offset.append(len(tasks))
        for pao in pswfc:
            l = 'SPDF'.find(pao['label'][1].upper())
            assert l != -1
            tasks.append((r, pao['wfc'], l))
    task_offset.append(len(tasks))

    wfc_g_list = _parallel_radialfft(tasks, qmesh, volume)

    # ----- Pass 2: build the basis dictionaries (cheap, replicated).
    for na, (atom, tau, pswfc, pseudo, r, upf_j) in enumerate(per_atom):
        if verbose and rank == 0:
            print(f'atom: {atom:2s}  pseudo: {pseudo:30s}  tau: {tau}')

        record_sources = _upf_record_sources(pswfc, upf_j, bool(attr['dftSO']))
        a_shells = []
        jchia = []
        s = 0.5
        for ish, pao in enumerate(pswfc):
            l = 'SPDF'.find(pao['label'][1].upper())
            a_shells.append(l)
            if l == 0:
                jchia.append(0.5)
                s = 0.5
            else:
                jchia.append(l - s)
                s = -s

            wfc_g = wfc_g_list[task_offset[na] + ish]

            for m, source in zip(range(1, 2 * l + 2), record_sources[ish]):
                basis.append(
                    {
                        'atom': atom,
                        'tau': tau,
                        'l': l,
                        'm': m,
                        'label': pao['label'],
                        'r': r,
                        'wfc': pswfc[source]['wfc'].copy(),
                        'qmesh': qmesh,
                        'wfc_g': wfc_g_list[task_offset[na] + source],
                    }
                )
                if verbose and rank == 0:
                    print(
                        '      atwfc: {0:3d}  {3}  l={1:d}, m={2:-d}'.format(
                            len(basis), l, m, pao['label']
                        )
                    )

            if attr['dftSO']:
                if l == 0:
                    basis.append(
                        {
                            'atom': atom,
                            'tau': tau,
                            'l': l,
                            'm': m,
                            'label': pao['label'],
                            'r': r,
                            'wfc': pao['wfc'].copy(),
                            'qmesh': qmesh,
                            'wfc_g': wfc_g,
                        }
                    )
                    if verbose and rank == 0:
                        print(
                            '      atwfc: {0:3d}  {3}  l={1:d}, m={2:-d}'.format(
                                len(basis), l, m, pao['label']
                            )
                        )

        if atom not in shells:
            shells[atom] = a_shells
            arry['jchia'][atom] = jchia

    # in case of SO: assign the jm index
    if attr['dftSO']:
        assign_jm(basis)
        # for b in basis:
        #    l,m,jm = b['l'], b['m'], b['jm']
        #    print(l,m,jm)

    return basis, shells


def _resolve_ae_shell_files(elem_dir, shell_label, l, so):
    """Resolve the on-disk radial file(s) for ``<elem_dir>/<shell_label>``.

    Returns a list of ``(j, path)`` entries.  For non-SO calculations
    (or l = 0 under SO) this is always a single scalar entry
    ``[(None, '<shell>.dat')]``.  Under SO with l > 0, if both
    j-resolved companions ``<shell>_j{2(l-1/2)}.dat`` and
    ``<shell>_j{2(l+1/2)}.dat`` are present (as produced by
    ``PAOFLOW.basis_gen.driver``), the two entries
    ``[(l-1/2, fm), (l+1/2, fp)]`` are returned; otherwise the loader
    falls back to the legacy scalar file.  The legacy ``BASIS/`` tree
    (no j-files) is therefore unchanged.
    """
    base = os.path.join(elem_dir, f'{shell_label}.dat')
    if not so or l == 0:
        return [(None, base)]
    fm = os.path.join(elem_dir, f'{shell_label}_j{int(2 * (l - 0.5))}.dat')
    fp = os.path.join(elem_dir, f'{shell_label}_j{int(2 * (l + 0.5))}.dat')
    if os.path.exists(fm) and os.path.exists(fp):
        return [(l - 0.5, fm), (l + 0.5, fp)]
    return [(None, base)]


def build_aewfc_basis(data_controller):
    """Construct the all-electron wavefunction basis set from atomic orbital files.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required arrays: ``atoms``, ``tau``.
        Required attributes: ``ecutrho``, ``omega``, ``verbose``, ``dftSO``,
        ``basispath`` (directory containing per-element ``*.dat`` files).

    Returns
    -------
    basis : list of dict
        One record per atomic orbital with the same structure as returned
        by :func:`build_pswfc_basis_all`.
    shells : dict
        Maps each atomic species label to a list of angular-momentum
        quantum numbers.
    """
    arry, attr = data_controller.data_dicts()
    verbose = attr['verbose']
    so = bool(attr.get('dftSO', False))

    # build the mesh in q space
    ecutrho = attr['ecutrho']
    dq = 0.01
    qmesh = np.arange(0, np.sqrt(ecutrho) + 4, dq)
    volume = attr['omega']

    # loop over atoms
    basis, shells = [], {}
    arry['jchia'] = {}

    # ----- Pass 1: resolve per-shell radial files and build the FFT
    # task list.  When SO is active and the basis directory contains
    # j-resolved companions ``<shell>_j{2J}.dat`` for an l>0 shell, the
    # shell contributes *two* tasks (one per j); otherwise it falls
    # back to the legacy single scalar ``<shell>.dat`` (whose wfc_g is
    # later reused for both j-blocks).  This keeps the basis ordering,
    # size, and ``jchia`` layout identical to the pre-Phase-4 code on
    # any BASIS/ tree that lacks the new files.
    per_atom = []  # list of (atom, tau, shell_records)
    tasks = []  # flat (r, f, l) list
    for na in range(len(arry['atoms'])):
        atom = arry['atoms'][na]
        elem = re.split(r'\d+', atom)[0]
        tau = arry['tau'][na]
        elem_dir = os.path.join(attr['basispath'], elem)
        shell_records = []  # list of dicts: {label, l, entries: [(j, r, wfc, task_idx)]}
        for shell_lbl in arry['configuration'][elem]:
            l = 'SPDF'.find(shell_lbl[1].upper())
            assert l != -1
            files = _resolve_ae_shell_files(elem_dir, shell_lbl, l, so)
            entries = []
            for j_val, path in files:
                data = np.loadtxt(path)
                r_grid = data[:, 0]
                wfc = data[:, 1]
                if verbose and rank == 0:
                    print(f'atom: {atom:2s}  AEWFC: {path:30s}  tau: {tau}')
                entries.append({'j': j_val, 'r': r_grid, 'wfc': wfc, 'task_idx': len(tasks)})
                tasks.append((r_grid, wfc, l))
            shell_records.append({'label': shell_lbl, 'l': l, 'entries': entries})
        per_atom.append((atom, tau, shell_records))

    wfc_g_list = _parallel_radialfft(tasks, qmesh, volume)

    # ----- Pass 2: build the basis dictionaries (cheap, replicated).
    # SO emits 2*(2l+1) records per shell, labelled by ``assign_jm`` as
    # the 2l states j=l-1/2 followed by the 2l+2 states j=l+1/2; each
    # record carries the radial table of its own j (spinor_record_sources).
    for na, (atom, tau, shell_records) in enumerate(per_atom):
        ash = []
        jchia = []
        for sh in shell_records:
            shell_lbl = sh['label']
            l = sh['l']
            entries = sh['entries']
            ash.append(l)

            if so and l > 0:
                ash.append(l)
                jchia.extend([l - 0.5, l + 0.5])
            elif so:
                jchia.append(0.5)

            if so and l > 0:
                # Two j-blocks; use j-resolved wfc_g when present,
                # otherwise reuse the scalar wfc_g for both.
                if len(entries) == 2:
                    block_entries = [entries[0], entries[1]]
                else:
                    block_entries = [entries[0], entries[0]]
            elif so:
                # l = 0 under SO: two identical copies (matches the legacy
                # ``twice = 2`` duplication consumed by ``assign_jm``).
                block_entries = [entries[0], entries[0]]
            else:
                block_entries = [entries[0]]

            if so and l > 0:
                # one radial table per (j, m_j) record, in the order of ``assign_jm``
                record_entries = spinor_record_sources(l, block_entries[0], block_entries[1])
            else:
                record_entries = [be for be in block_entries for _ in range(2 * l + 1)]
            for record, be in enumerate(record_entries):
                wfc_g = wfc_g_list[be['task_idx']]
                m = record % (2 * l + 1) + 1
                basis.append(
                    {
                        'atom': atom,
                        'tau': tau,
                        'l': l,
                        'm': m,
                        'label': shell_lbl,
                        'r': be['r'],
                        'wfc': be['wfc'].copy(),
                        'qmesh': qmesh,
                        'wfc_g': wfc_g,
                    }
                )
                if verbose and rank == 0:
                    print(f'      atwfc: {len(basis):3d}  {shell_lbl}  l={l:d}, m={m:-d}')

        if atom not in shells:
            shells[atom] = ash
            arry['jchia'][atom] = jchia

    # in case of SO: assign the jm index
    if attr['dftSO']:
        assign_jm(basis)
        # for b in basis:
        #    l,m,jm = b['l'], b['m'], b['jm']
        #    print(l,m,jm)

    return basis, shells


def build_basis_from_sources(data_controller, pseudo_labels):
    """Basis with the shells of ``arry['configuration']`` taken from two sources, atom by atom.

    The shells listed in ``pseudo_labels[element]`` come from the ``PP_PSWFC`` pseudo-orbitals
    of the UPF (the pseudo-atom's own solutions, consistent with the augmented metric of
    ultrasoft / PAW pseudopotentials), the others from ``basispath/<elem>/<shell>.dat``. The
    records are ordered atom by atom in the order of ``arry['configuration'][element]``, as the
    symmetry expansion (``pao_sym``) and ``arry['shells']`` require. When a species mixes the
    two sources its pseudo-orbitals are resampled (cubic spline) on the radial mesh of its
    tables, so that every shell of a species shares one mesh (the position-dipole tables of
    ``hamiltonian/position_dipoles.py`` require it).

    Parameters
    ----------
    data_controller : DataController
        Required arrays: ``atoms``, ``tau``, ``species``, ``configuration``; attributes
        ``ecutrho``, ``omega``, ``verbose``, ``dftSO``, ``fpath``, ``basispath``.
    pseudo_labels : dict
        ``{element: [shell labels taken from the UPF]}``.

    Returns
    -------
    basis : list of dict
        Same schema as :func:`build_pswfc_basis_all`.
    shells : dict
        ``{species: [l, ...]}``.

    Raises
    ------
    NotImplementedError
        With spin-orbit coupling (the ``jm`` bookkeeping of a mixed set is not implemented).
    """
    arry, attr = data_controller.data_dicts()
    if attr.get('dftSO'):
        raise NotImplementedError(
            'a basis mixing UPF pseudo-orbitals and tables needs a scalar-relativistic run'
        )
    verbose = attr['verbose']
    qmesh = np.arange(0, np.sqrt(attr['ecutrho']) + 4, 0.01)
    volume = attr['omega']
    from scipy.interpolate import CubicSpline

    arry['jchia'] = {}
    upf_cache = {}
    per_atom, tasks = [], []
    for na in range(len(arry['atoms'])):
        atom = arry['atoms'][na]
        elem = re.split(r'\d+', atom)[0]
        tau = arry['tau'][na]
        wanted = list(arry['configuration'][elem])
        from_upf = {lbl.upper() for lbl in pseudo_labels.get(elem, [])}
        table_mesh = None
        for label in wanted:  # the common mesh of the species: that of its tables, if any
            if label.upper() not in from_upf:
                table_mesh = np.loadtxt(os.path.join(attr['basispath'], elem, '%s.dat' % label))[
                    :, 0
                ]
                break
        records = []
        for label in wanted:
            l = 'SPDF'.find(label[1].upper())
            assert l != -1, label
            if label.upper() in from_upf:
                if elem not in upf_cache:
                    upf_cache[elem] = read_pswfc_from_upf(data_controller, elem)
                r_grid, pswfc, pseudo = upf_cache[elem]
                match = [pao for pao in pswfc if pao['label'].upper() == label.upper()]
                if not match:
                    raise RuntimeError('%s: no pseudo-orbital %s in %s' % (elem, label, pseudo))
                wfc = np.asarray(match[0]['wfc'], dtype=float)
                if table_mesh is not None:
                    spline = CubicSpline(r_grid, wfc, extrapolate=False)
                    wfc = np.nan_to_num(spline(table_mesh), nan=0.0)
                    r_use = np.asarray(table_mesh, dtype=float)
                else:
                    r_use = np.asarray(r_grid, dtype=float)
                source = pseudo
            else:
                path = os.path.join(attr['basispath'], elem, '%s.dat' % label)
                data = np.loadtxt(path)
                r_use, wfc, source = data[:, 0], data[:, 1], path
            if verbose and rank == 0:
                print('atom: %-2s  %s from %s' % (atom, label, source))
            records.append((label, l, r_use, wfc, len(tasks)))
            tasks.append((r_use, wfc, l))
        per_atom.append((atom, tau, records))
    wfc_g_list = _parallel_radialfft(tasks, qmesh, volume)
    basis, shells = [], {}
    for atom, tau, records in per_atom:
        ash = []
        for label, l, r_use, wfc, itask in records:
            ash.append(l)
            for m in range(1, 2 * l + 2):
                basis.append(
                    {
                        'atom': atom,
                        'tau': tau,
                        'l': l,
                        'm': m,
                        'label': label,
                        'r': r_use,
                        'wfc': np.array(wfc, dtype=float),
                        'qmesh': qmesh,
                        'wfc_g': wfc_g_list[itask],
                    }
                )
        if atom not in shells:
            shells[atom] = ash
            arry['jchia'][atom] = []
    return basis, shells


def build_mixed_basis(data_controller):
    """Construct a mixed basis: pseudo-atomic wavefunctions + AE polarization.

    The pseudo-atomic wavefunctions read from the UPF are kept as the
    baseline (they were generated together with the pseudopotential and
    therefore project the QE valence bands faithfully).  On top of that
    baseline, extra all-electron shells listed in
    ``arry['configuration']`` are loaded from ``basispath/<elem>/*.dat``
    and appended.

    ``arry['configuration']`` here lists ONLY the augmenting shells
    (the pseudo shells come from the UPF automatically).  An empty or
    missing entry for a species means "no augmentation for this
    species" and yields a pure pseudo basis for those atoms.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required arrays: ``atoms``, ``tau``, ``species``,
        ``configuration``.  Required attributes: ``ecutrho``, ``omega``,
        ``verbose``, ``dftSO``, ``fpath``, ``basispath``.

    Returns
    -------
    basis : list of dict
        Concatenation of the pseudo and AE basis records (same dict
        schema as :func:`build_pswfc_basis_all`).
    shells : dict
        ``{species: [l, ...]}`` — angular momenta of the pseudo shells
        followed by those of the AE augmentation.

    Raises
    ------
    NotImplementedError
        If ``attr['dftSO']`` is ``True``.  The spin-orbit ``jm`` index
        assignment in :func:`assign_jm` assumes a specific ordering of
        consecutive (l, m_j) entries that the simple concatenation here
        does not preserve.  Use a pure pseudo or pure AE basis under
        spin-orbit.
    """
    arry, attr = data_controller.data_dicts()
    if attr.get('dftSO'):
        raise NotImplementedError(
            'Mixed (pseudo + AE) basis is not supported with spin-orbit. '
            "Use a fully pseudo basis (configuration='minimal') or a "
            'fully AE basis (explicit configuration dict with '
            'internal=True) instead.'
        )

    # Pseudo part: full PSWFC set from UPF.  This populates
    # ``arry['jchia']`` as a side effect.
    basis, shells = build_pswfc_basis_all(data_controller)

    # AE augmentation part.  ``build_aewfc_basis`` is driven by
    # ``arry['configuration']`` which, in the mixed scheme, holds only
    # the *extra* shells per element.  Skip entirely if the
    # augmentation set is empty.
    aug_cfg = arry.get('configuration') or {}
    aug_cfg = {e: list(s) for e, s in aug_cfg.items() if s}
    if not aug_cfg:
        return basis, shells

    saved_cfg = arry.get('configuration')
    saved_jchia = dict(arry.get('jchia', {}))
    try:
        arry['configuration'] = aug_cfg
        ae_basis, ae_shells = build_aewfc_basis(data_controller)
    finally:
        arry['configuration'] = saved_cfg

    # ``build_aewfc_basis`` overwrites ``arry['jchia']``; restore the
    # pseudo entries (the mixed scheme is non-SO so jchia is unused
    # downstream, but keep the bookkeeping consistent).
    arry['jchia'] = saved_jchia

    basis.extend(ae_basis)
    for sp, ls in ae_shells.items():
        if sp in shells:
            shells[sp] = list(shells[sp]) + list(ls)
        else:
            shells[sp] = list(ls)

    return basis, shells


def fft_wfc_G2R_old(wfc, igwx, gamma_only, mill, nr1, nr2, nr3, omega):
    """Transform a wavefunction from G-space to real space (deprecated).

    .. deprecated::
        Use :func:`fft_wfc_G2R` instead.

    Parameters
    ----------
    wfc : np.ndarray, shape ``(igwx,)``, complex
        Plane-wave coefficients in G-space.
    igwx : int
        Number of G-vectors.
    gamma_only : bool
        If ``True``, apply Hermitian symmetry to fill the conjugate
        G-vector automatically.
    mill : np.ndarray, shape ``(3, igwx)``, int
        Miller indices for each G-vector.
    nr1, nr2, nr3 : int
        FFT grid dimensions.
    omega : float
        Unit-cell volume (Bohr³).

    Returns
    -------
    np.ndarray, shape ``(nr1, nr2, nr3)``, complex
        Wavefunction on the real-space FFT grid, normalised by
        :math:`\\sqrt{\\Omega}`.
    """
    wfcg = np.zeros((nr1, nr2, nr3), dtype=complex)

    for ig in range(igwx):
        wfcg[mill[0, ig], mill[1, ig], mill[2, ig]] = wfc[ig]
        if gamma_only:
            wfcg[-mill[0, ig], -mill[1, ig], -mill[2, ig]] = np.conj(wfc[ig])

    wfcr = FFT.ifftn(wfcg) * nr1 * nr2 * nr3 / np.sqrt(omega)
    return wfcr


def fft_wfc_G2R(wfc, gkspace, nr1, nr2, nr3, omega):
    """Transform a wavefunction from G-space to real space via inverse FFT.

    Parameters
    ----------
    wfc : np.ndarray, shape ``(igwx,)``, complex
        Plane-wave coefficients in G-space.
    gkspace : dict
        G-space descriptor with keys ``'igwx'`` (int), ``'gamma_only'`` (bool),
        and ``'mill'`` (ndarray, shape ``(3, igwx)``).
    nr1, nr2, nr3 : int
        FFT grid dimensions.
    omega : float
        Unit-cell volume (Bohr³).

    Returns
    -------
    np.ndarray, shape ``(nr1, nr2, nr3)``, complex
        Wavefunction on the real-space FFT grid, normalised by
        :math:`\\sqrt{\\Omega}`.
    """
    igwx = gkspace['igwx']
    gamma_only = gkspace['gamma_only']
    mill = gkspace['mill']
    wfcg = np.zeros((nr1, nr2, nr3), dtype=complex)

    for ig in range(igwx):
        wfcg[mill[0, ig], mill[1, ig], mill[2, ig]] = wfc[ig]
        if gamma_only:
            wfcg[-mill[0, ig], -mill[1, ig], -mill[2, ig]] = np.conj(wfc[ig])

    wfcr = FFT.ifftn(wfcg) * nr1 * nr2 * nr3 / np.sqrt(omega)
    return wfcr


def fft_allwfc_G2R(wfc, gkspace, nr1, nr2, nr3, omega):
    """Transform multiple wavefunctions from G-space to real space via inverse FFT.

    Parameters
    ----------
    wfc : np.ndarray, complex
        Plane-wave coefficients.  Shape ``(nwx, igwx)`` for a single
        spin-component set, or ``(nox, nwx, igwx)`` for spinor bands.
    gkspace : dict
        G-space descriptor with keys ``'igwx'``, ``'gamma_only'``, ``'mill'``.
    nr1, nr2, nr3 : int
        FFT grid dimensions.
    omega : float
        Unit-cell volume (Bohr³).

    Returns
    -------
    np.ndarray, complex
        Wavefunctions on the real-space FFT grid, shape
        ``(nwx, nr1, nr2, nr3)`` or ``(nox, nr1, nr2, nr3)``.
    """
    igwx = gkspace['igwx']
    gamma_only = gkspace['gamma_only']
    mill = gkspace['mill']
    try:
        nox = wfc.shape[0]
        nwx = wfc.shape[1]
        wfcg = np.zeros((nwx, nr1, nr2, nr3), dtype=complex)
    except:
        nox = 0
        wfcg = np.zeros((nr1, nr2, nr3), dtype=complex)
    if nox == 0:
        for ig in range(igwx):
            wfcg[:, mill[0, ig], mill[1, ig], mill[2, ig]] = wfc[:, ig]
            if gamma_only:
                wfcg[:, -mill[0, ig], -mill[1, ig], -mill[2, ig]] = np.conj(wfc[:, ig])
        wfcr = FFT.ifftn(wfcg) * nr1 * nr2 * nr3 / np.sqrt(omega)
    else:
        wfcr = np.zeros((nox, nr1, nr2, nr3), dtype=complex)
        for no in range(nox):
            for ig in range(igwx):
                wfcg[no, mill[0, ig], mill[1, ig], mill[2, ig]] = wfc[no, ig]
                if gamma_only:
                    wfcg[no, -mill[0, ig], -mill[1, ig], -mill[2, ig]] = np.conj(wfc[no, ig])
            wfcr[no] = FFT.ifftn(wfcg[no]) * nr1 * nr2 * nr3 / np.sqrt(omega)
    return wfcr


def fft_wfc_R2G(wfc, igwx, mill, omega):
    """Transform a wavefunction from real space to G-space via forward FFT.

    Parameters
    ----------
    wfc : np.ndarray, complex
        Wavefunction on the real-space FFT grid.
    igwx : int
        Number of G-vectors.
    mill : np.ndarray, shape ``(3, igwx)``, int
        Miller indices for each G-vector.
    omega : float
        Unit-cell volume (Bohr³).

    Returns
    -------
    np.ndarray, shape ``(igwx,)``, complex
        Plane-wave coefficients normalised by :math:`1/\\sqrt{\\Omega}`.
    """
    tmp = FFT.fftn(wfc) / np.sqrt(omega)

    wfcg = np.zeros((igwx,), dtype=complex)
    for ig in range(igwx):
        wfcg[tmp] = tmp[mill[0, ig], mill[1, ig], mill[2, ig]]

    return wfcg


def unfold_gamma_sphere(wfc, mill):
    """Full-sphere plane-wave coefficients from the half sphere stored by a gamma-tricks run.

    Parameters
    ----------
    wfc : array_like, shape ``(nbnd, igwx)``
        Coefficients :math:`c_n(\\mathbf G)` stored by Quantum ESPRESSO with ``gamma_only``:
        ``G = 0`` once and one member of every ``+G / -G`` pair.
    mill : array_like, shape ``(3, igwx)``, int
        Their Miller indices.

    Returns
    -------
    wfc_full : np.ndarray, shape ``(nbnd, 2 igwx - 1)``, complex
        The coefficients on the full sphere, ``c_n(-G) = c_n(G)^*`` appended for every ``G != 0``.
    mill_full : np.ndarray, shape ``(3, 2 igwx - 1)``, int
        The Miller indices of the full sphere, the stored ones first.

    Raises
    ------
    ValueError
        If ``G = 0`` is not stored exactly once, or if both members of a pair are stored (the
        block is then not a gamma-tricks half sphere).

    Notes
    -----
    With gamma tricks the wavefunctions are real in space, :math:`\\psi(\\mathbf r) =
    \\psi(\\mathbf r)^*`, hence :math:`c(-\\mathbf G) = c(\\mathbf G)^*` and the half sphere
    determines the full one.  Every inner product downstream (Loewdin orthonormalisation,
    atomic-wavefunction overlaps, projections, augmentation) is a plain sum over the stored
    G-vectors, so it is correct only on the unfolded set; the stored normalisation of QE
    (:math:`|c(0)|^2 + 2\\sum_{G>0}|c(G)|^2 = 1`) is the full-sphere norm already.
    """
    wfc = np.asarray(wfc)
    mill = np.asarray(mill, dtype=np.int64)
    nonzero = np.any(mill != 0, axis=0)
    if np.count_nonzero(~nonzero) != 1:
        raise ValueError('gamma-tricks block: G = 0 must be stored exactly once')
    keys = {tuple(g) for g in mill.T}
    if any((-g[0], -g[1], -g[2]) in keys for g in mill[:, nonzero].T):
        raise ValueError('gamma-tricks block: both members of a +G/-G pair are stored')
    mill_full = np.concatenate([mill, -mill[:, nonzero]], axis=1)
    wfc_full = np.concatenate([wfc, np.conj(wfc[:, nonzero])], axis=1)
    return wfc_full, mill_full


def read_QE_wfc(data_controller, ik, ispin, orthonormalize=True):
    """Read Quantum ESPRESSO wavefunction coefficients from a Fortran binary ``wfc*.dat`` file.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required attributes: ``nspin``, ``fpath``.
    ik : int
        Zero-based k-point index.
    ispin : int
        Spin index (0 = down, 1 = up for ``nspin = 2``).
    orthonormalize : bool, optional
        Loewdin-orthonormalise the bands with the plain plane-wave overlap (default). Pass
        ``False`` when the overlap operator of the pseudopotentials is applied explicitly
        (ultrasoft / PAW, :mod:`PAOFLOW.projection.augmentation`): the stored coefficients are
        then used as they are, since they are orthonormal in the augmented metric.

    Returns
    -------
    gkspace : dict
        G-space descriptor with keys ``'xk'``, ``'igwx'``, ``'mill'``,
        ``'bg'``, ``'gamma_only'``.  A gamma-tricks file (``K_POINTS gamma``) is unfolded to
        the full G-sphere by :func:`unfold_gamma_sphere`; ``'gamma_only'`` is then ``False``
        and ``'gamma_unfolded'`` is ``True``.
    wfc : dict
        Wavefunction data with keys ``'wfc'`` (complex array), ``'npol'``,
        ``'nbnd'``, ``'ispin'``.
    """
    arry, attr = data_controller.data_dicts()
    if attr.get('unfold_kpoints', False):
        # nscf on the irreducible wedge: the block at this full-grid k is rotated from its
        # irreducible representative (same Loewdin step below as for a stored block).
        from ..elphon.wavefunction_symmetry import provider_for

        gkspace, wfc = provider_for(attr['fpath'], attr['nspin']).gkspace_wfc(ik, ispin)
        if orthonormalize:
            wfc['wfc'] = loewdin_orthonormalize(wfc['wfc'])
        else:
            wfc['wfc'] = np.asarray(wfc['wfc'])
        return gkspace, wfc
    if attr['nspin'] == 1 or attr['nspin'] == 4:
        wfcfile = f'wfc{ik + 1}'
    elif attr['nspin'] == 2 and ispin == 0:
        wfcfile = f'wfcdw{ik + 1}'
    elif attr['nspin'] == 2 and ispin == 1:
        wfcfile = f'wfcup{ik + 1}'
    else:
        print('no wfc file found')

    try:
        with FortranFile(os.path.join(attr['fpath'], wfcfile + '.dat'), 'r') as f:
            record = f.read_ints(np.int32)
            assert len(record) == 11, 'something wrong reading fortran binary file'

            ik_ = record[0]
            assert ik + 1 == ik_, 'wrong k-point in wfc file???'

            xk = np.frombuffer(record[1:7], np.float64)
            ispin = record[7]
            gamma_only = bool(record[8] != 0)
            # scalef = np.frombuffer(record[9:], np.float64)[0]
            # print('ik =', ik, '  ispin =', ispin, '  gamma_only =', gamma_only, '  scalef =', scalef)
            # print('xk =', xk)

            ngw, igwx, npol, nbnd = f.read_ints(np.int32)
            # print('ngw =', ngw, '  igwx = ', igwx, '  npol = ', npol, '  nbnd = ', nbnd)
            bg = f.read_reals(np.float64).reshape(3, 3, order='F')
            # print('bg = ', bg)
            mill = f.read_ints(np.int32).reshape(3, igwx, order='F')
            # print('mill.shape = ', mill.shape)

            wfc = []
            for i in range(nbnd):
                wfc.append(f.read_reals(np.complex128))

    except:
        try:
            import h5py

            with h5py.File(os.path.join(attr['fpath'], wfcfile + '.hdf5'), 'r') as h5:
                ik_ = int(h5.attrs['ik'])
                assert ik + 1 == ik_, 'wrong k-point in wfc file???'

                xk = np.array(h5.attrs['xk'])
                ispin = int(h5.attrs['ispin'])
                gamma_only = 'TRUE' in h5.attrs['gamma_only'].decode()
                # scalef = float(h5.attrs['scale_factor'])
                igwx = int(h5.attrs['igwx'])
                npol = int(h5.attrs['npol'])
                nbnd = int(h5.attrs['nbnd'])

                miller_dataset = h5['MillerIndices']
                bg = np.transpose(
                    np.array(
                        [
                            miller_dataset.attrs['bg1'],
                            miller_dataset.attrs['bg2'],
                            miller_dataset.attrs['bg3'],
                        ],
                        dtype=np.float64,
                    )
                )
                mill = np.transpose(np.array(miller_dataset, dtype=np.int64))

                evc = np.array(h5['evc'], dtype=np.float64)
                wfc = evc[:, 0::2] + 1j * evc[:, 1::2]
        except:
            raise Exception('no wfc file found')

    wfc = np.asarray(wfc)
    unfolded = False
    if gamma_only:
        # K_POINTS gamma: QE stores half of the G-sphere (real wavefunctions); every inner
        # product below needs the full sphere.
        if npol != 1:
            raise ValueError('gamma-tricks wavefunctions with npol != 1')
        wfc, mill = unfold_gamma_sphere(wfc, mill)
        igwx = int(mill.shape[1])
        gamma_only, unfolded = False, True
    # ``scalef`` is deliberately not applied: Loewdin orthonormalisation makes
    # ``owfc`` independent of any global scale on the input (and QE writes it as 1).
    owfc = loewdin_orthonormalize(wfc) if orthonormalize else wfc
    gkspace = {
        'xk': xk,
        'igwx': igwx,
        'mill': mill,
        'bg': bg,
        'gamma_only': gamma_only,
        'gamma_unfolded': unfolded,
    }
    return gkspace, {'wfc': owfc, 'npol': npol, 'nbnd': nbnd, 'ispin': ispin}


def loewdin_orthonormalize(wfc) -> np.ndarray:
    """Symmetric (Loewdin) orthonormalisation of the DFT bands, ``(S^-1/2)^* wfc``.

    Parameters
    ----------
    wfc : array_like, shape ``(nbnd, npw)``
        Plane-wave coefficients (rows = bands).

    Returns
    -------
    np.ndarray, shape ``(nbnd, npw)``, complex
        Orthonormal rows spanning the same space.

    Notes
    -----
    The overlap is a single Hermitian GEMM rather than an ``nbnd**2`` Python loop, and the
    inverse square root reuses the eigendecomposition instead of calling ``sqrtm`` (~13x
    faster overall at ``nbnd = 400``).  See :func:`ortho_atwfc_k` for the same identity:
    ``solve(sqrtm(ovp).T, wfc) == (ovp^-1/2).conj() @ wfc`` for Hermitian ``ovp``.
    """
    wfc = np.asarray(wfc)
    ovp = wfc.conj() @ wfc.T
    eigs, eigv = np.linalg.eigh(ovp)
    assert np.all(eigs >= -1e-12)
    inv_sqrt = 1.0 / np.sqrt(np.clip(eigs, 1e-30, None))
    return ((eigv.conj() * inv_sqrt) @ eigv.T) @ wfc


def calc_ylmg(k_plus_G, q):
    """Compute real cubic harmonics for the k+G vectors up to :math:`l=3`.

    Parameters
    ----------
    k_plus_G : np.ndarray, shape ``(npw, 3)``
        Cartesian k+G vectors.
    q : np.ndarray, shape ``(npw,)``
        Magnitudes of the k+G vectors (used to normalise the direction).

    Returns
    -------
    np.ndarray, shape ``(npw, 16)``, float
        Cubic harmonics for :math:`l = 0, 1, 2, 3` (1+3+5+7 = 16 components).
    """
    # cubic harmonics: build the angular part, no spin orbit
    kGx = np.zeros_like(q)
    kGy = np.zeros_like(q)
    kGz = np.zeros_like(q)
    for ig in range(len(q)):
        if abs(q[ig]) > 1e-6:
            kGx[ig] = k_plus_G[ig, 0] / q[ig]
            kGy[ig] = k_plus_G[ig, 1] / q[ig]
            kGz[ig] = k_plus_G[ig, 2] / q[ig]

    lmax = 3
    ylmg = np.zeros((len(q), (lmax + 1) * (lmax + 1)))

    # normalization factors for l=0,1,2,3
    n0 = np.sqrt(1.0 / (4.0 * np.pi))
    n1 = np.sqrt(3.0 / (4.0 * np.pi))
    n2 = np.sqrt(15.0 / (4.0 * np.pi))
    n3 = np.sqrt(105.0 / (4.0 * np.pi))

    # l = 0
    ylmg[:, 0] = n0 * np.ones_like(q)

    # l = 1
    ylmg[:, 1] = n1 * kGz
    ylmg[:, 2] = -n1 * kGx  # note the '-' sign, due to the (lack of) Condon–Shortley phase
    ylmg[:, 3] = -n1 * kGy  # the same in the l=2 and l=3 blocks, when |m| is odd

    # l = 2
    ylmg[:, 4] = n2 * (3 * kGz * kGz - 1) / (2 * np.sqrt(3))
    ylmg[:, 5] = -n2 * kGz * kGx
    ylmg[:, 6] = -n2 * kGy * kGz
    ylmg[:, 7] = n2 * (kGx * kGx - kGy * kGy) / 2.0
    ylmg[:, 8] = n2 * kGx * kGy

    # l = 3
    ylmg[:, 9] = n3 * kGz * (2 * kGz * kGz - 3 * kGx * kGx - 3 * kGy * kGy) / (2.0 * np.sqrt(15.0))
    ylmg[:, 10] = -n3 * kGx * (4 * kGz * kGz - kGx * kGx - kGy * kGy) / (2.0 * np.sqrt(10.0))
    ylmg[:, 11] = -n3 * kGy * (4 * kGz * kGz - kGx * kGx - kGy * kGy) / (2.0 * np.sqrt(10.0))
    ylmg[:, 12] = n3 * kGz * (kGx * kGx - kGy * kGy) / 2.0
    ylmg[:, 13] = n3 * kGx * kGy * kGz
    ylmg[:, 14] = -n3 * kGx * (kGx * kGx - 3 * kGy * kGy) / (2.0 * np.sqrt(6.0))
    ylmg[:, 15] = -n3 * kGy * (3 * kGx * kGx - kGy * kGy) / (2.0 * np.sqrt(6.0))

    return ylmg


def calc_ylmg_complex_0(ylmg):
    """Convert real cubic harmonics to complex spherical harmonics.

    Parameters
    ----------
    ylmg : np.ndarray, shape ``(npw, 16)``
        Real cubic harmonics from :func:`calc_ylmg`.

    Returns
    -------
    np.ndarray, shape ``(npw, nylm)``, complex128
        Complex spherical harmonics :math:`Y_l^m` with Condon-Shortley
        phase convention.
    """
    # complex spherical harmonics
    ylmgc = np.zeros_like(ylmg, np.complex128)

    sqrt2 = np.sqrt(2.0)

    # l = 0
    ylmgc[:, 0] = ylmg[:, 0]

    # l = 1
    ylmgc[:, 1] = ylmg[:, 1]
    # ylmgc[:,2] = -(ylmg[:,2] + 1j*ylmg[:,3])/sqrt2   # m=1
    # ylmgc[:,3] =  (ylmg[:,2] - 1j*ylmg[:,3])/sqrt2   # m=-1
    ylmgc[:, 2] = (
        ylmg[:, 2] + 1j * ylmg[:, 3]
    ) / sqrt2  # m=1     # because QE cub. harm. have opposite sign
    ylmgc[:, 3] = -(ylmg[:, 2] - 1j * ylmg[:, 3]) / sqrt2  # m=-1

    # l = 2
    ylmgc[:, 4] = ylmg[:, 4]
    # ylmgc[:,5] = -(ylmg[:,5] + 1j*ylmg[:,6])/sqrt2   # m=1
    # ylmgc[:,6] =  (ylmg[:,5] - 1j*ylmg[:,6])/sqrt2   # m=-1
    ylmgc[:, 5] = (
        ylmg[:, 5] + 1j * ylmg[:, 6]
    ) / sqrt2  # m=1     # because QE cub. harm. have opposite sign
    ylmgc[:, 6] = -(ylmg[:, 5] - 1j * ylmg[:, 6]) / sqrt2  # m=-1
    ylmgc[:, 7] = +(ylmg[:, 7] + 1j * ylmg[:, 8]) / sqrt2  # m=2
    ylmgc[:, 8] = (ylmg[:, 7] - 1j * ylmg[:, 8]) / sqrt2  # m=-2

    # l = 3
    ylmgc[:, 9] = ylmg[:, 9]
    # ylmgc[:,10] = -(ylmg[:,10] + 1j*ylmg[:,11])/sqrt2   # m=1
    # ylmgc[:,11] =  (ylmg[:,10] - 1j*ylmg[:,11])/sqrt2   # m=-1
    ylmgc[:, 10] = (
        ylmg[:, 10] + 1j * ylmg[:, 11]
    ) / sqrt2  # m=1     # because QE cub. harm. have opposite sign
    ylmgc[:, 11] = -(ylmg[:, 10] - 1j * ylmg[:, 11]) / sqrt2  # m=-1
    ylmgc[:, 12] = +(ylmg[:, 12] + 1j * ylmg[:, 13]) / sqrt2  # m=2
    ylmgc[:, 13] = (ylmg[:, 12] - 1j * ylmg[:, 13]) / sqrt2  # m=-2
    # ylmgc[:,14] = -(ylmg[:,14] + 1j*ylmg[:,15])/sqrt2   # m=3
    # ylmgc[:,15] =  (ylmg[:,14] - 1j*ylmg[:,15])/sqrt2   # m=-3
    ylmgc[:, 14] = (
        ylmg[:, 14] + 1j * ylmg[:, 15]
    ) / sqrt2  # m=3     # because QE cub. harm. have opposite sign
    ylmgc[:, 15] = -(ylmg[:, 14] - 1j * ylmg[:, 15]) / sqrt2  # m=-3

    return ylmgc


def calc_ylmg_so(ylmgc):
    """Build spinor spherical harmonics from complex spherical harmonics.

    Parameters
    ----------
    ylmgc : np.ndarray, shape ``(npw, nylm)``, complex128
        Complex spherical harmonics from :func:`calc_ylmg_complex_0`.

    Returns
    -------
    np.ndarray, shape ``(2*npw, 2*nylm)``, complex128
        Spinor spherical harmonics :math:`\\chi_{j,m_j}^{l}` organised as
        upper (indices ``0:npw``) and lower (indices ``npw:2*npw``) spinor
        components for all :math:`(j, m_j)` channels.
    """
    # spinor spherical harmonics
    npw = ylmgc.shape[0]
    nylm = ylmgc.shape[1]
    ylmgso = np.zeros((2 * npw, 2 * nylm), np.complex128)
    sqrt = np.sqrt

    # generated automatically by cb.py
    # l=0, j=0.5 m_j=-0.5 upper=sqrt(0)*Y(0,-1) 	 lower=sqrt(1)*Y(0,0)
    ylmgso[:npw, 0] = 0.0
    ylmgso[npw:, 0] = sqrt(1) * ylmgc[:npw, 0]
    # l=0, j=0.5 m_j= 0.5 upper=sqrt(1)*Y(0,0) 	 lower=sqrt(0)*Y(0,1)
    ylmgso[:npw, 1] = sqrt(1) * ylmgc[:npw, 0]
    ylmgso[npw:, 1] = 0.0
    # l=1, j=0.5 m_j=-0.5 upper=sqrt(2/3)*Y(1,-1) 	 lower=-sqrt(1/3)*Y(1,0))
    ylmgso[:npw, 2] = sqrt(2 / 3) * ylmgc[:npw, 3]
    ylmgso[npw:, 2] = -sqrt(1 / 3) * ylmgc[:npw, 1]
    # l=1, j=0.5 m_j= 0.5 upper=sqrt(1/3)*Y(1,0) 	 lower=-sqrt(2/3)*Y(1,1))
    ylmgso[:npw, 3] = sqrt(1 / 3) * ylmgc[:npw, 1]
    ylmgso[npw:, 3] = -sqrt(2 / 3) * ylmgc[:npw, 2]
    # l=1, j=1.5 m_j=-1.5 upper=sqrt(0)*Y(1,-2) 	 lower=sqrt(1)*Y(1,-1)
    ylmgso[:npw, 4] = 0.0
    ylmgso[npw:, 4] = sqrt(1) * ylmgc[:npw, 3]
    # l=1, j=1.5 m_j=-0.5 upper=sqrt(1/3)*Y(1,-1) 	 lower=sqrt(2/3)*Y(1,0)
    ylmgso[:npw, 5] = sqrt(1 / 3) * ylmgc[:npw, 3]
    ylmgso[npw:, 5] = sqrt(2 / 3) * ylmgc[:npw, 1]
    # l=1, j=1.5 m_j= 0.5 upper=sqrt(2/3)*Y(1,0) 	 lower=sqrt(1/3)*Y(1,1)
    ylmgso[:npw, 6] = sqrt(2 / 3) * ylmgc[:npw, 1]
    ylmgso[npw:, 6] = sqrt(1 / 3) * ylmgc[:npw, 2]
    # l=1, j=1.5 m_j= 1.5 upper=sqrt(1)*Y(1,1) 	 lower=sqrt(0)*Y(1,2)
    ylmgso[:npw, 7] = sqrt(1) * ylmgc[:npw, 2]
    ylmgso[npw:, 7] = 0.0
    # l=2, j=1.5 m_j=-1.5 upper=sqrt(4/5)*Y(2,-2) 	 lower=-sqrt(1/5)*Y(2,-1))
    ylmgso[:npw, 8] = sqrt(4 / 5) * ylmgc[:npw, 8]
    ylmgso[npw:, 8] = -sqrt(1 / 5) * ylmgc[:npw, 6]
    # l=2, j=1.5 m_j=-0.5 upper=sqrt(3/5)*Y(2,-1) 	 lower=-sqrt(2/5)*Y(2,0))
    ylmgso[:npw, 9] = sqrt(3 / 5) * ylmgc[:npw, 6]
    ylmgso[npw:, 9] = -sqrt(2 / 5) * ylmgc[:npw, 4]
    # l=2, j=1.5 m_j= 0.5 upper=sqrt(2/5)*Y(2,0) 	 lower=-sqrt(3/5)*Y(2,1))
    ylmgso[:npw, 10] = sqrt(2 / 5) * ylmgc[:npw, 4]
    ylmgso[npw:, 10] = -sqrt(3 / 5) * ylmgc[:npw, 5]
    # l=2, j=1.5 m_j= 1.5 upper=sqrt(1/5)*Y(2,1) 	 lower=-sqrt(4/5)*Y(2,2))
    ylmgso[:npw, 11] = sqrt(1 / 5) * ylmgc[:npw, 5]
    ylmgso[npw:, 11] = -sqrt(4 / 5) * ylmgc[:npw, 7]
    # l=2, j=2.5 m_j=-2.5 upper=sqrt(0)*Y(2,-3) 	 lower=sqrt(1)*Y(2,-2)
    ylmgso[:npw, 12] = 0.0
    ylmgso[npw:, 12] = sqrt(1) * ylmgc[:npw, 8]
    # l=2, j=2.5 m_j=-1.5 upper=sqrt(1/5)*Y(2,-2) 	 lower=sqrt(4/5)*Y(2,-1)
    ylmgso[:npw, 13] = sqrt(1 / 5) * ylmgc[:npw, 8]
    ylmgso[npw:, 13] = sqrt(4 / 5) * ylmgc[:npw, 6]
    # l=2, j=2.5 m_j=-0.5 upper=sqrt(2/5)*Y(2,-1) 	 lower=sqrt(3/5)*Y(2,0)
    ylmgso[:npw, 14] = sqrt(2 / 5) * ylmgc[:npw, 6]
    ylmgso[npw:, 14] = sqrt(3 / 5) * ylmgc[:npw, 4]
    # l=2, j=2.5 m_j= 0.5 upper=sqrt(3/5)*Y(2,0) 	 lower=sqrt(2/5)*Y(2,1)
    ylmgso[:npw, 15] = sqrt(3 / 5) * ylmgc[:npw, 4]
    ylmgso[npw:, 15] = sqrt(2 / 5) * ylmgc[:npw, 5]
    # l=2, j=2.5 m_j= 1.5 upper=sqrt(4/5)*Y(2,1) 	 lower=sqrt(1/5)*Y(2,2)
    ylmgso[:npw, 16] = sqrt(4 / 5) * ylmgc[:npw, 5]
    ylmgso[npw:, 16] = sqrt(1 / 5) * ylmgc[:npw, 7]
    # l=2, j=2.5 m_j= 2.5 upper=sqrt(1)*Y(2,2) 	 lower=sqrt(0)*Y(2,3)
    ylmgso[:npw, 17] = sqrt(1) * ylmgc[:npw, 7]
    ylmgso[npw:, 17] = 0.0
    # l=3, j=2.5 m_j=-2.5 upper=sqrt(6/7)*Y(3,-3) 	 lower=-sqrt(1/7)*Y(3,-2))
    ylmgso[:npw, 18] = sqrt(6 / 7) * ylmgc[:npw, 15]
    ylmgso[npw:, 18] = -sqrt(1 / 7) * ylmgc[:npw, 13]
    # l=3, j=2.5 m_j=-1.5 upper=sqrt(5/7)*Y(3,-2) 	 lower=-sqrt(2/7)*Y(3,-1))
    ylmgso[:npw, 19] = sqrt(5 / 7) * ylmgc[:npw, 13]
    ylmgso[npw:, 19] = -sqrt(2 / 7) * ylmgc[:npw, 11]
    # l=3, j=2.5 m_j=-0.5 upper=sqrt(4/7)*Y(3,-1) 	 lower=-sqrt(3/7)*Y(3,0))
    ylmgso[:npw, 20] = sqrt(4 / 7) * ylmgc[:npw, 11]
    ylmgso[npw:, 20] = -sqrt(3 / 7) * ylmgc[:npw, 9]
    # l=3, j=2.5 m_j= 0.5 upper=sqrt(3/7)*Y(3,0) 	 lower=-sqrt(4/7)*Y(3,1))
    ylmgso[:npw, 21] = sqrt(3 / 7) * ylmgc[:npw, 9]
    ylmgso[npw:, 21] = -sqrt(4 / 7) * ylmgc[:npw, 10]
    # l=3, j=2.5 m_j= 1.5 upper=sqrt(2/7)*Y(3,1) 	 lower=-sqrt(5/7)*Y(3,2))
    ylmgso[:npw, 22] = sqrt(2 / 7) * ylmgc[:npw, 10]
    ylmgso[npw:, 22] = -sqrt(5 / 7) * ylmgc[:npw, 12]
    # l=3, j=2.5 m_j= 2.5 upper=sqrt(1/7)*Y(3,2) 	 lower=-sqrt(6/7)*Y(3,3))
    ylmgso[:npw, 23] = sqrt(1 / 7) * ylmgc[:npw, 12]
    ylmgso[npw:, 23] = -sqrt(6 / 7) * ylmgc[:npw, 14]
    # l=3, j=3.5 m_j=-3.5 upper=sqrt(0)*Y(3,-4) 	 lower=sqrt(1)*Y(3,-3)
    ylmgso[:npw, 24] = 0.0
    ylmgso[npw:, 24] = sqrt(1) * ylmgc[:npw, 15]
    # l=3, j=3.5 m_j=-2.5 upper=sqrt(1/7)*Y(3,-3) 	 lower=sqrt(6/7)*Y(3,-2)
    ylmgso[:npw, 25] = sqrt(1 / 7) * ylmgc[:npw, 15]
    ylmgso[npw:, 25] = sqrt(6 / 7) * ylmgc[:npw, 13]
    # l=3, j=3.5 m_j=-1.5 upper=sqrt(2/7)*Y(3,-2) 	 lower=sqrt(5/7)*Y(3,-1)
    ylmgso[:npw, 26] = sqrt(2 / 7) * ylmgc[:npw, 13]
    ylmgso[npw:, 26] = sqrt(5 / 7) * ylmgc[:npw, 11]
    # l=3, j=3.5 m_j=-0.5 upper=sqrt(3/7)*Y(3,-1) 	 lower=sqrt(4/7)*Y(3,0)
    ylmgso[:npw, 27] = sqrt(3 / 7) * ylmgc[:npw, 11]
    ylmgso[npw:, 27] = sqrt(4 / 7) * ylmgc[:npw, 9]
    # l=3, j=3.5 m_j= 0.5 upper=sqrt(4/7)*Y(3,0) 	 lower=sqrt(3/7)*Y(3,1)
    ylmgso[:npw, 28] = sqrt(4 / 7) * ylmgc[:npw, 9]
    ylmgso[npw:, 28] = sqrt(3 / 7) * ylmgc[:npw, 10]
    # l=3, j=3.5 m_j= 1.5 upper=sqrt(5/7)*Y(3,1) 	 lower=sqrt(2/7)*Y(3,2)
    ylmgso[:npw, 29] = sqrt(5 / 7) * ylmgc[:npw, 10]
    ylmgso[npw:, 29] = sqrt(2 / 7) * ylmgc[:npw, 12]
    # l=3, j=3.5 m_j= 2.5 upper=sqrt(6/7)*Y(3,2) 	 lower=sqrt(1/7)*Y(3,3)
    ylmgso[:npw, 30] = sqrt(6 / 7) * ylmgc[:npw, 12]
    ylmgso[npw:, 30] = sqrt(1 / 7) * ylmgc[:npw, 14]
    # l=3, j=3.5 m_j= 3.5 upper=sqrt(1)*Y(3,3) 	 lower=sqrt(0)*Y(3,4)
    ylmgso[:npw, 31] = sqrt(1) * ylmgc[:npw, 14]
    ylmgso[npw:, 31] = 0.0
    return ylmgso


def calc_atwfc_k(basis, gkspace, dftSO=False):
    """Evaluate atomic wavefunctions in G-space at a given k-point.

    Parameters
    ----------
    basis : list of dict
        Atomic basis function records (from :func:`build_pswfc_basis_all` or
        :func:`build_aewfc_basis`).  Each record must contain at least
        ``'atom'``, ``'tau'``, ``'l'``, ``'m'``, ``'qmesh'``, ``'wfc_g'``
        (and ``'jm'`` when ``dftSO`` is ``True``).
    gkspace : dict
        G-space descriptor with keys ``'xk'``, ``'igwx'``, ``'mill'``,
        ``'bg'``, ``'gamma_only'``.
    dftSO : bool, optional
        If ``True``, generate spinor atomic wavefunctions (default ``False``).

    Returns
    -------
    np.ndarray, complex
        Atomic wavefunctions at the k-point, shape ``(natwfc, igwx)``
        (scalar) or ``(natwfc, 2*igwx)`` (spinor).
    """
    # construct atomic wfc at k
    atwfc_k = []
    natwfc = len(basis)

    xk, igwx, mill, bg, gamma_only = [
        gkspace[s] for s in ('xk', 'igwx', 'mill', 'bg', 'gamma_only')
    ]
    # print('xk=', xk)

    # build k+G vectors
    hkl = mill.T
    k_plus_G = np.dot(hkl, bg.T)
    for ig in range(igwx):
        k_plus_G[ig, :] += xk

    # pre-calculate spherical harmonics
    q = np.linalg.norm(k_plus_G, axis=1)
    ylmg = calc_ylmg(k_plus_G, q)
    if dftSO:
        ylmgc = calc_ylmg_complex_0(ylmg)
        ylmgso = calc_ylmg_so(ylmgc)

    # Cache structure factors per unique atomic position (basis
    # entries belonging to the same atom share ``tau``) and form
    # factors per unique radial table (entries of the same shell share
    # ``wfc_g``).  ``np.interp`` is the fastest 1-D linear interpolator
    # and replaces the per-basis ``scipy.interpolate.interp1d`` call.
    strf_cache = {}
    fact_cache = {}
    for i in range(natwfc):
        tau = basis[i]['tau']
        tau_key = (float(tau[0]), float(tau[1]), float(tau[2]))
        if tau_key not in strf_cache:
            strf_cache[tau_key] = np.exp(-1j * (k_plus_G @ tau))

        wfc_g = basis[i]['wfc_g']
        wkey = id(wfc_g)
        if wkey not in fact_cache:
            fact_cache[wkey] = np.interp(q, basis[i]['qmesh'], wfc_g)

    # loop over atoms
    for i in range(natwfc):
        tau = basis[i]['tau']
        strf = strf_cache[(float(tau[0]), float(tau[1]), float(tau[2]))]
        fact = fact_cache[id(basis[i]['wfc_g'])]

        l, m = basis[i]['l'], basis[i]['m']
        if l > 3:
            raise NotImplementedError('l>3 not implemented yet')
        lm = l * l + (m - 1)
        phase = (1.0j) ** l

        if not dftSO:
            atwfc = (strf * fact) * ylmg[:, lm] * phase
        else:
            jm = basis[i]['jm']
            sf = np.concatenate((strf, strf))
            ff = np.concatenate((fact, fact))
            atwfc = sf * ff * ylmgso[:, jm] * phase

        atwfc_k.append(atwfc)

    return np.array(atwfc_k)


def loewdin_factor(ovp):
    """The matrix ``X`` that Loewdin-orthonormalises functions with Gram matrix ``ovp``.

    Parameters
    ----------
    ovp : np.ndarray, shape ``(n, n)``, complex
        Hermitian overlap matrix :math:`O_{ij} = \\langle i | j \\rangle` (plain or augmented).

    Returns
    -------
    np.ndarray, shape ``(n, n)``, complex
        ``X = (O^{-1/2})^*``: with the functions as rows of ``f``, ``X @ f`` are the
        orthonormal combinations :math:`\\tilde f_i = \\sum_j (O^{-1/2})_{ji} f_j`, whose Gram
        matrix ``X^* @ ovp @ X^T`` is the identity.

    Notes
    -----
    Symmetric (Loewdin) orthogonalisation via ``eigh`` on the Hermitian overlap, which is
    faster and more stable than ``scipy.linalg.sqrtm`` on a general complex matrix. The
    original behaviour is ``oatwfc = solve(X.T, atwfc)`` with ``X = sqrtm(ovp)``; for a
    Hermitian ``X`` this equals ``(ovp^{-1/2}).conj() @ atwfc``, built from the
    eigendecomposition as ``ovp^{-1/2} = U Λ^{-1/2} U^H`` and ``(ovp^{-1/2})^* = U^* Λ^{-1/2} U^T``.
    """
    eigs, eigv = np.linalg.eigh(ovp)
    assert np.all(eigs >= -1e-12)
    inv_sqrt = 1.0 / np.sqrt(np.clip(eigs, 1e-30, None))
    return (eigv.conj() * inv_sqrt) @ eigv.T


def ortho_atwfc_k(atwfc_k, overlap=None):
    """Orthonormalise atomic wavefunctions at a k-point via symmetric orthogonalisation.

    Parameters
    ----------
    atwfc_k : np.ndarray, shape ``(natwfc, igwx)``, complex
        Atomic wavefunctions from :func:`calc_atwfc_k`.
    overlap : np.ndarray, shape ``(natwfc, natwfc)``, optional
        Gram matrix to orthonormalise with instead of the plain plane-wave one, e.g. the
        augmented :math:`\\langle\\phi_i|S|\\phi_j\\rangle` of ultrasoft / PAW
        pseudopotentials.

    Returns
    -------
    np.ndarray, shape ``(natwfc, igwx)``, complex
        Orthonormalised wavefunctions satisfying
        :math:`\\langle i | j \\rangle = \\delta_{ij}` in the metric of ``overlap``.

    Raises
    ------
    RuntimeError
        If the orthonormalisation residual exceeds ``1e-4``.
    """
    # orthonormalize atwfcs
    natwfc = atwfc_k.shape[0]

    # Overlap matrix as a single Hermitian matmul (replaces the previous
    # Python double loop, which was the dominant per-k cost: 2.8 s of
    # 3.5 s on GaAs serial).
    ovp = atwfc_k.conj() @ atwfc_k.T if overlap is None else overlap

    X = loewdin_factor(ovp)
    oatwfc_k = X @ atwfc_k

    # check orthonormalisation
    oovp = oatwfc_k.conj() @ oatwfc_k.T if overlap is None else X.conj() @ ovp @ X.T
    diff = np.linalg.norm(oovp - np.eye(natwfc))
    if np.abs(diff) > 1e-4:
        raise RuntimeError('ortogonalization failed')

    return oatwfc_k


def augmented_proj_k(data_controller, augmentation, basis, ik, ispin):
    """Projections and atomic-orbital overlap at a k-point in the augmented metric.

    The ultrasoft / PAW analogue of :func:`calc_proj_k`: the stored pseudo-wavefunctions are
    used as they are (they are orthonormal in the metric ``S``), the atomic orbitals are
    Loewdin-orthonormalised with :math:`\\langle\\phi|S|\\phi\\rangle` and the projections
    are :math:`\\langle\\tilde\\phi_i|S|\\psi_n\\rangle`, as in ``projwfc.x``.

    Parameters
    ----------
    data_controller : DataController
        See :func:`calc_proj_k` (QE or VASP input).
    augmentation : PAOFLOW.projection.augmentation.AugmentedOverlap
        The projectors and augmentation charges of the run.
    basis : list of dict
        Atomic basis functions.
    ik : int
        Zero-based k-point index.
    ispin : int
        Spin index.

    Returns
    -------
    proj_k : np.ndarray, shape ``(nbnd, natwfc)``, complex
        Projections :math:`\\langle\\psi_{n\\mathbf k}|S|\\tilde\\phi_i\\rangle^*`
        (same layout as :func:`calc_proj_k`).
    Sk : np.ndarray, shape ``(natwfc, natwfc)``, complex
        Augmented overlap of the raw atomic orbitals,
        :math:`\\langle\\phi_\\mu|S|\\phi_\\nu\\rangle`.
    """
    from .augmentation import k_plus_g_vectors

    _, attr = data_controller.data_dicts()
    gkspace, wfc = read_dft_wfc(data_controller, ik, ispin, orthonormalize=False)
    atwfc_k = calc_atwfc_k(basis, gkspace, attr['dftSO'])
    beta = augmentation.beta(k_plus_g_vectors(gkspace))
    becp_phi = augmentation.becp(beta, atwfc_k)  # <beta_p|phi_i>   (nproj, natwfc)
    becp_psi = augmentation.becp(beta, wfc['wfc'])  # <beta_p|psi_n>   (nproj, nbnd)
    Sk = augmentation.overlap(atwfc_k, atwfc_k, beta, becp_phi, becp_phi)
    X = loewdin_factor(Sk)
    raw = augmentation.overlap(atwfc_k, wfc['wfc'], beta, becp_phi, becp_psi)  # <phi|S|psi>
    proj_k = X.conj() @ raw
    return proj_k.T, Sk


def calc_proj_k(data_controller, basis, ik, ispin):
    """Compute projection matrix of crystal wavefunctions onto atomic basis at a k-point.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required attributes: ``dft`` (``'QE'`` or ``'VASP'``), ``dftSO``.
    basis : list of dict
        Atomic basis functions.
    ik : int
        Zero-based k-point index.
    ispin : int
        Spin index.

    Returns
    -------
    np.ndarray, shape ``(nbnd, natwfc)``, complex
        Projections :math:`\\langle\\psi_{n\\mathbf{k}} | \\phi_i\\rangle`
        for all bands and basis functions.
    """
    arry, attr = data_controller.data_dicts()
    augmentation = arry.get('augmentation')
    if augmentation is not None:
        return augmented_proj_k(data_controller, augmentation, basis, ik, ispin)[0]
    gkspace, wfc = read_dft_wfc(data_controller, ik, ispin)
    atwfc_k = calc_atwfc_k(basis, gkspace, attr['dftSO'])
    oatwfc_k = ortho_atwfc_k(atwfc_k)
    proj_k = np.dot(np.conj(oatwfc_k), wfc['wfc'].T)
    return proj_k.T


def calc_proj_and_ovlp_k(data_controller, basis, ik, ispin):
    """Compute projections and the raw (pre-orthogonalisation) overlap at a k-point.

    Identical to :func:`calc_proj_k` but additionally returns the
    non-orthogonal atomic-orbital overlap matrix

    .. math::

        S_{\\mu\\nu}(\\mathbf{k}) =
            \\langle \\phi_\\mu(\\mathbf{k}) | \\phi_\\nu(\\mathbf{k}) \\rangle

    computed from the raw (un-orthogonalised) atomic wavefunctions in
    G-space.  This is the same overlap that ``projwfc.x`` writes to
    ``atomic_proj.xml`` when ``lwrite_overlaps = .true.`` (with ultrasoft /
    PAW pseudopotentials both are taken in the augmented metric, see
    :func:`augmented_proj_k`).

    Parameters
    ----------
    data_controller : DataController
        See :func:`calc_proj_k`.
    basis : list of dict
        Atomic basis functions.
    ik : int
        Zero-based k-point index.
    ispin : int
        Spin index.

    Returns
    -------
    proj_k : np.ndarray, shape ``(nbnd, natwfc)``, complex
        Projections :math:`\\langle \\psi_{n\\mathbf{k}} | \\phi_i \\rangle`.
    Sk : np.ndarray, shape ``(natwfc, natwfc)``, complex
        Raw (non-orthogonal) atomic-orbital overlap matrix.
    """
    arry, attr = data_controller.data_dicts()
    augmentation = arry.get('augmentation')
    if augmentation is not None:
        return augmented_proj_k(data_controller, augmentation, basis, ik, ispin)
    gkspace, wfc = read_dft_wfc(data_controller, ik, ispin)
    atwfc_k = calc_atwfc_k(basis, gkspace, attr['dftSO'])
    # Raw (pre-Löwdin) overlap: S_μν = <φ_μ|φ_ν>
    # ``atwfc_k`` shape is (natwfc, igwx); the inner product over G-vectors
    # gives the natwfc×natwfc Gram matrix.
    Sk = atwfc_k @ atwfc_k.conj().T
    oatwfc_k = ortho_atwfc_k(atwfc_k)
    proj_k = np.dot(np.conj(oatwfc_k), wfc['wfc'].T)
    return proj_k.T, Sk


def calc_gkspace(data_controller, ik, gamma_only=False):
    """Compute the G-vector set and k+G space parameters for a given k-point.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required arrays: ``a_vectors``, ``b_vectors``, ``kgrid``.
        Required attributes: ``ecutrho``, ``ecutwfc``, ``alat``.
    ik : int
        Zero-based k-point index.
    gamma_only : bool, optional
        If ``True``, use the :math:`\\Gamma`-only symmetry (default ``False``).

    Returns
    -------
    dict
        G-space descriptor with keys ``'xk'``, ``'igwx'``, ``'mill'``,
        ``'bg'``, ``'gamma_only'``.
        Also stored in ``data_arrays['gkspace']``.
    """
    arry, attr = data_controller.data_dicts()
    # calculate sphere of Miller indeces for k + G
    gcutm = attr['ecutrho'] / (2 * np.pi / attr['alat']) ** 2
    at = arry['a_vectors']
    nx = 2 * int(np.sqrt(gcutm) * np.sqrt(at[0, 0] ** 2 + at[1, 0] ** 2 + at[2, 0] ** 2)) + 1
    ny = 2 * int(np.sqrt(gcutm) * np.sqrt(at[0, 1] ** 2 + at[1, 1] ** 2 + at[2, 1] ** 2)) + 1
    nz = 2 * int(np.sqrt(gcutm) * np.sqrt(at[0, 2] ** 2 + at[1, 2] ** 2 + at[2, 2] ** 2)) + 1
    nx = int((nx + 1) / 2)
    ny = int((ny + 1) / 2)
    nz = int((nz + 1) / 2)
    # sphere of Miller indeces
    mill_g = []
    for i in range(-nx, nx + 1):
        for j in range(-ny, ny + 1):
            for k in range(-nz, nz + 1):
                k_plus_G = np.array([i, j, k]) @ arry['b_vectors']
                if (
                    np.linalg.norm(k_plus_G) ** 2
                    <= attr['ecutrho'] / (2 * np.pi / attr['alat']) ** 2
                ):
                    mill_g.append(np.array([i, j, k]))
    mill_g = np.swapaxes(np.array(mill_g), 1, 0)
    igwx_g = mill_g.shape[1]

    mill = []
    for ig in range(igwx_g):
        k_plus_G = mill_g[:, ig] @ arry['b_vectors'] + arry['kgrid'][:, ik]
        if np.linalg.norm(k_plus_G) ** 2 <= attr['ecutwfc'] / (2 * np.pi / attr['alat']) ** 2:
            mill.append(mill_g[:, ig])
    mill = np.swapaxes(np.array(mill), 1, 0)
    igwx = mill.shape[1]

    xk = arry['kgrid'][:, ik] * 2 * np.pi / attr['alat']

    bg = arry['b_vectors'].T * 2 * np.pi / attr['alat']

    names = ['xk', 'igwx', 'mill', 'bg', 'gamma_only']
    arrays = [xk, igwx, mill, bg, gamma_only]
    gkspace = dict(zip(names, arrays))
    arry['gkspace'] = gkspace

    return gkspace


## Added functions for VASP interface - ZH
# Credit to Qijing Zheng, https://github.com/QijingZheng/VaspBandUnfolding
def read_WAVECAR_header(data_controller: 'DataController') -> None:
    """Read and validate the VASP WAVECAR file header.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required attributes: ``nspin``, ``fpath``.

    Returns
    -------
    None
        Stores the following in ``data_attributes``:

        - ``recl`` : int — record length of the WAVECAR file.
        - ``wfc_prec`` : dtype — ``np.complex64`` or ``np.complex128``.
        - ``ngrid`` : np.ndarray, shape ``(3,)`` — FFT grid dimensions.

        Stores in ``data_arrays``:

        - ``nplws`` : np.ndarray, shape ``(nkpts,)`` — number of plane waves
          per k-point.
        - ``a_vectors_wavecar`` : np.ndarray, shape ``(3, 3)`` — lattice vectors
          of the WAVECAR header (Bohr, full precision).
        - ``kred_wavecar`` : np.ndarray, shape ``(nkpts, 3)`` — reduced k-points
          of the WAVECAR records (full precision).
    """
    arry, attr = data_controller.data_dicts()
    if 'nplws' in arry and 'ngrid' in arry and 'recl' in attr and 'wfc_prec' in attr:
        return  # already read (one header per run)
    try:
        wfcfile = open(os.path.join(attr['fpath'], 'WAVECAR'), 'rb')
    except:
        print('WAVECAR was not found.')
    # go to the start of the file and read the first record
    wfcfile.seek(0)
    recl, nspin, rtag = np.array(np.fromfile(wfcfile, dtype=np.float64, count=3), dtype=np.int64)
    attr['recl'] = recl
    if nspin != attr['nspin']:
        raise Exception('NSPIN in vasprun.xml and WAVECAR differ')
    if rtag == 45200:
        attr['wfc_prec'] = np.complex64
    elif rtag == 45210:
        attr['wfc_prec'] = np.complex128
    else:
        raise Exception('Invalid rtag in WAVECAR')

    wfcfile.seek(recl)
    dump = np.fromfile(wfcfile, dtype=np.float64, count=12)
    nkpnts = int(dump[0])
    nbnds = int(dump[1])
    encut = dump[2]  # in unit of eV
    Acell = dump[3:].reshape((3, 3)) / AUTOA  # in unit of Bohr

    # Check vasprun.xml and WAVECAR have the same parameters
    if nkpnts != attr['nkpnts']:
        raise Exception(
            'Incorrect # of k-points. Restart from beginning or check if vasprun.xml and WAVECAR come from the same run'
        )
    if nbnds != attr['nbnds']:
        raise Exception('# of bands in vasprun.xml and WAVECAR differ')
    if abs(encut - attr['ecutwfc'] * 13.605826) > 1e-6:
        raise Exception('ENCUT in vasprun.xml and WAVECAR differ')
    if np.linalg.norm(arry['a_vectors'] - Acell) > 1e-6:
        raise Exception('Lattice in vasprun.xml and WAVECAR differ')

    Anorm = np.linalg.norm(Acell, axis=1)
    CUTOF = np.ceil(np.sqrt(attr['ecutwfc']) / (2 * np.pi / Anorm))
    ngrid = np.array(2 * CUTOF + 1, dtype=int)
    arry['ngrid'] = ngrid

    nplws = np.zeros(nkpnts, dtype=int)
    kred_wavecar = np.zeros((nkpnts, 3), dtype=float)

    for ispin in range(nspin):
        for ik in range(nkpnts):
            rec = 2 + ispin * nkpnts * (nbnds + 1) + ik * (nbnds + 1)
            wfcfile.seek(rec * recl)
            dump = np.fromfile(wfcfile, dtype=np.float64, count=4 + 3 * nbnds)
            if ispin == 0:
                nplws[ik] = int(dump[0])
                kred_wavecar[ik] = dump[1:4]

    arry['nplws'] = nplws
    # Full-precision lattice (Bohr) and reduced k-points of the WAVECAR header: vasprun.xml prints
    # both to 8 digits, which can move a G-vector lying within ~1e-4 eV of ENCUT across the cutoff.
    arry['a_vectors_wavecar'] = Acell
    arry['kred_wavecar'] = kred_wavecar


def readBandCoeff(data_controller, ispin=0, ikpt=0, iband=0):
    """Read plane-wave coefficients for one band from the VASP WAVECAR file.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required attributes: ``nkpnts``, ``nbnds``, ``recl``, ``wfc_prec``,
        ``fpath``.
        Required arrays: ``nplws``.
    ispin : int, optional
        Spin index (default ``0``).
    ikpt : int, optional
        Zero-based k-point index (default ``0``).
    iband : int, optional
        Zero-based band index (default ``0``).

    Returns
    -------
    np.ndarray, complex
        Plane-wave coefficients for the specified state.
    """
    # Read the planewave coefficients
    arry, attr = data_controller.data_dicts()
    rec = 3 + ispin * attr['nkpnts'] * (attr['nbnds'] + 1) + ikpt * (attr['nbnds'] + 1) + iband
    wfcfile = open(os.path.join(attr['fpath'], 'WAVECAR'), 'rb')
    wfcfile.seek(rec * attr['recl'])
    dump = np.fromfile(wfcfile, dtype=attr['wfc_prec'], count=arry['nplws'][ikpt])
    return np.asarray(dump, dtype=attr['wfc_prec'])


def read_VASP_wfc(data_controller, ik, ispin, orthonormalize=True):
    """Read VASP WAVECAR wavefunction coefficients with the k+G info of the k-point.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required attributes: ``dftSO``, ``nbnds``, ``nspin``, ``fpath``.
        Required arrays: ``nplws``, ``b_vectors``, ``kpnts``.
    ik : int
        Zero-based k-point index.
    ispin : int
        Spin index.
    orthonormalize : bool, optional
        Loewdin-orthonormalise the bands with the plain plane-wave overlap (default). Pass
        ``False`` when the PAW overlap operator of the POTCAR datasets is applied explicitly
        (:mod:`PAOFLOW.projection.augmentation`): the stored coefficients are then used as they
        are, since VASP writes them orthonormal in the augmented metric.

    Returns
    -------
    gkspace : dict
        G-space descriptor with keys ``'xk'``, ``'igwx'``, ``'mill'``,
        ``'bg'``, ``'gamma_only'``.
    wfc : dict
        Wavefunction data with keys ``'wfc'`` (coefficients, rows = bands; with spin-orbit
        coupling the two spinor components are concatenated, upper then lower), ``'npol'``,
        ``'nbnd'``, ``'ispin'``.
    """
    arry, attr = data_controller.data_dicts()
    igwx = arry['nplws'][ik] // 2 if attr['dftSO'] else arry['nplws'][ik]
    nbnd = attr['nbnds']
    bg = 2 * np.pi * arry['b_vectors'].T
    xk = 2 * np.pi * arry['kpnts'][ik, :]
    mill = calc_gvec_VASP(data_controller, ik).T

    wfc = []
    for ibnd in range(nbnd):
        wfc.append(readBandCoeff(data_controller, ispin, ik, ibnd))
    # Loewdin orthonormalisation with the plain overlap (see read_QE_wfc), unless the
    # augmented metric is applied by the caller.
    owfc = loewdin_orthonormalize(wfc) if orthonormalize else np.asarray(wfc)

    gkspace = {
        'xk': xk,
        'igwx': igwx,
        'mill': mill,
        'bg': bg,
        'gamma_only': False,
    }  # Gamma-only not supported yet
    npol = 2 if attr['dftSO'] else 1
    return gkspace, {'wfc': owfc, 'npol': npol, 'nbnd': nbnd, 'ispin': ispin}


def read_dft_wfc(data_controller, ik, ispin, orthonormalize=True):
    """Wavefunction coefficients of one k-point and spin from the DFT code of the run.

    Parameters
    ----------
    data_controller : DataController
        Required attribute ``dft`` (``'QE'`` or ``'VASP'``) and what :func:`read_QE_wfc` or
        :func:`read_VASP_wfc` need.
    ik : int
        Zero-based k-point index.
    ispin : int
        Spin index.
    orthonormalize : bool, optional
        Loewdin-orthonormalise the bands with the plain overlap (default); ``False`` keeps the
        stored coefficients (augmented metric).

    Returns
    -------
    gkspace, wfc : dict, dict
        As :func:`read_QE_wfc` (``'xk'``, ``'bg'`` in bohr^-1, ``'mill'`` of shape ``(3, npw)``
        for both codes).
    """
    _, attr = data_controller.data_dicts()
    if attr.get('dft', 'QE') == 'VASP':
        read_WAVECAR_header(data_controller)
        return read_VASP_wfc(data_controller, ik, ispin, orthonormalize=orthonormalize)
    return read_QE_wfc(data_controller, ik, ispin, orthonormalize=orthonormalize)


def calc_gvec_VASP(data_controller: 'DataController', ikpt: int = 0) -> np.ndarray:
    """Compute the G-vector set for a VASP k-point satisfying the energy cutoff.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required attributes: ``ecutwfc``, ``dftSO``.
        Required arrays: ``kpnts``, ``nplws``, ``b_vectors``, ``ngrid``.
        Optional arrays: ``a_vectors_wavecar``, ``kred_wavecar``
        (from :func:`read_WAVECAR_header`).
    ikpt : int, optional
        Zero-based k-point index (default ``0``).

    Returns
    -------
    np.ndarray, shape ``(nplw, 3)``, int
        Miller indices of the G-vectors satisfying
        :math:`|\\mathbf{k}+\\mathbf{G}|^2/2 < E_{\\rm cut}`.

    Raises
    ------
    ValueError
        If the number of computed G-vectors does not match ``nplws[ikpt]``.

    Notes
    -----
    ``vasprun.xml`` prints the lattice and the k-points to 8 digits, which can move a
    G-vector lying within about :math:`10^{-4}` eV of ENCUT across the cutoff. When the
    count does not match the WAVECAR, the selection is redone with the full-precision
    lattice and k-point of the WAVECAR header (what VASP used); the G ordering of the
    FFT grid is unchanged.
    """
    arry, attr = data_controller.data_dicts()
    kvec = arry['kpnts'][ikpt]
    nplw = arry['nplws'][ikpt]
    ngrid = arry['ngrid']
    lgam = False  # Gamma-only calculations not supported

    fx, fy, fz = [np.arange(n, dtype=int) for n in ngrid]
    fx[ngrid[0] // 2 + 1 :] -= ngrid[0]
    fy[ngrid[1] // 2 + 1 :] -= ngrid[1]
    fz[ngrid[2] // 2 + 1 :] -= ngrid[2]

    # In meshgrid, fx run the fastest, fz the slowest
    gz, gy, gx = np.array(np.meshgrid(fz, fy, fx, indexing='ij')).reshape((3, -1))
    kgrid = np.array([gx, gy, gz], dtype=float).T

    # Kinetic_Energy = (G + k)**2 / 2
    kenergy = (2 * np.pi * np.linalg.norm(np.dot(kgrid, arry['b_vectors']) + kvec, axis=1)) ** 2
    # find Gvectors where (G + k)**2 / 2 < ENCUT
    Gvec = kgrid[np.where(kenergy < attr['ecutwfc'])[0]]

    # plane waves per spinor component (a noncollinear WAVECAR counts both)
    nplw_expected = nplw // 2 if attr['dftSO'] else nplw
    if Gvec.shape[0] != nplw_expected and 'a_vectors_wavecar' in arry:
        # Count off by G-vectors at the cutoff: redo the selection with the full-precision
        # lattice and k-point of the WAVECAR (what VASP used); the G ordering is unchanged.
        bw = np.linalg.inv(arry['a_vectors_wavecar']).T
        kw = arry['kred_wavecar'][ikpt] @ bw
        kenergy = (2 * np.pi * np.linalg.norm(np.dot(kgrid, bw) + kw, axis=1)) ** 2
        Gvec = kgrid[np.where(kenergy < attr['ecutwfc'])[0]]

    # Check if the calculated number of planewaves and the one recorded in the
    # WAVECAR are equal
    if Gvec.shape[0] != nplw:
        if Gvec.shape[0] * 2 == nplw:
            if not attr['dftSO']:
                raise ValueError("""
                No. of planewaves NOT consistent: noncollinear calculation
                """)
        elif Gvec.shape[0] == 2 * nplw - 1:
            if not lgam:
                raise ValueError("""
                No. of planewaves NOT consistent: Gamma-only calculation.
                """)
        else:
            raise ValueError(
                """
            No. of planewaves NOT consistent:
                this code -> %d
                from VASP -> %d
            """
                % (Gvec.shape[0], nplw // 2 if attr['dftSO'] else nplw)
            )

    return np.asarray(Gvec, dtype=int)


# ---------------------------------------------------------------------------
# Per-shell change-of-basis matrices used by the relativistic NL-velocity
# rotation (``_jm_shell_transform`` in ``hamiltonian/nonlocal_velocity.py``).  Both helpers probe
# the existing ``calc_ylmg_complex_0`` / ``calc_ylmg_so`` routines with
# one-hot inputs so they inherit PAOFLOW's tesseral/spinor conventions
# (including the non-standard odd-|m| sign).
# ---------------------------------------------------------------------------

_L_BLOCK_START_YLM = {0: 0, 1: 1, 2: 4, 3: 9}
_L_BLOCK_START_JM = {0: 0, 1: 2, 2: 8, 3: 18}


def tesseral_to_ylm_matrix(l):
    """Per-shell unitary mapping real tesseral harmonics to complex Y_lm.

    Returns an ``(2l+1, 2l+1)`` complex matrix ``U`` such that
    ``Y_l^m = sum_k U[m_idx, k] * T_l^k`` where:

    * ``T_l^k`` are the real cubic harmonics in the local order
      ``[m=0, 1c, 1s, 2c, 2s, 3c, 3s]`` truncated to ``2l+1`` entries
      (PAOFLOW's ``ylmg`` convention);
    * ``Y_l^m`` are complex spherical harmonics in the local order
      ``[m=0, +1, -1, +2, -2, +3, -3]`` truncated to ``2l+1`` entries
      (PAOFLOW's ``ylmgc`` convention).

    Derived numerically from :func:`calc_ylmg_complex_0` so it inherits
    the non-standard odd-:math:`|m|` signs.  ``l`` must be ``<= 3``.
    """
    if l > 3:
        raise NotImplementedError('l > 3 not supported')
    n = 2 * l + 1
    s = _L_BLOCK_START_YLM[l]
    U = np.zeros((n, n), dtype=complex)
    for k in range(n):
        ylmg = np.zeros((1, 16))
        ylmg[0, s + k] = 1.0
        ylmgc = calc_ylmg_complex_0(ylmg)
        U[:, k] = ylmgc[0, s : s + n]
    return U


def clebsch_jm_matrix(l):
    """Per-shell Clebsch-Gordan map (m_l, sigma) -> (j, m_j).

    Returns an ``(2(2l+1), 2(2l+1))`` complex matrix ``C`` such that
    ``chi_{j, m_j} = sum_{m_l, sigma} C[jm_idx, (m_l, sigma)] * |Y_l^{m_l}, sigma>``
    where:

    * the row index ``jm_idx`` runs 0..2(2l+1)-1 in
      :func:`assign_jm`'s local order (j=l-1/2 sub-block first, then
      j=l+1/2, each with increasing m_j);
    * the column index is ``(m_l, sigma)`` flattened as
      ``m_l + (2l+1) * sigma`` with ``sigma in {0=up, 1=down}`` and
      ``m_l`` in PAOFLOW's local Y_lm order ``[m=0, +1, -1, ...]``.

    Derived numerically from :func:`calc_ylmg_so`.  ``l`` must be ``<= 3``.
    """
    if l > 3:
        raise NotImplementedError('l > 3 not supported')
    n = 2 * l + 1
    s = _L_BLOCK_START_YLM[l]
    jm0 = _L_BLOCK_START_JM[l]
    n_jm = 2 * n
    C = np.zeros((n_jm, n_jm), dtype=complex)
    for k in range(n):
        ylmgc = np.zeros((1, 16), dtype=complex)
        ylmgc[0, s + k] = 1.0
        ylmgso = calc_ylmg_so(ylmgc)
        C[:, k] = ylmgso[0, jm0 : jm0 + n_jm]  # upper spinor
        C[:, n + k] = ylmgso[1, jm0 : jm0 + n_jm]  # lower spinor
    return C
