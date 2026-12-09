from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from mpi4py import MPI
from scipy import linalg as spl

if TYPE_CHECKING:
    from ..DataController import DataController

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def bands_calc(
    data_controller: DataController, interpolation: str = 'fft_grid'
) -> tuple[np.ndarray, np.ndarray]:
    """Compute band eigenvalues and eigenvectors scattered over MPI pools.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required arrays: ``HRs`` (shape ``(nawf, nawf, nk1, nk2, nk3, nspin)``),
        ``kq`` (shape ``(3, nkpi)``), ``R`` (shape ``(nrtot, 3)``), and ``a_vectors``
        for the Wigner-Seitz sum.
        Required attribute: ``npool``.
    interpolation : {'fft_grid', 'wigner_seitz', 'wigner_seitz_pairs'}, optional
        Fourier sum of ``HRs`` off the DFT mesh. ``'fft_grid'`` (default) sums over the FFT grid
        as stored (:func:`band_loop_H`); ``'wigner_seitz'`` gives every grid vector its shortest
        image in the supercell lattice
        (:func:`PAOFLOW.hamiltonian.wigner_seitz.wigner_seitz_hamiltonian_k`);
        ``'wigner_seitz_pairs'`` chooses the image of every orbital pair by the length of its
        bond (:func:`PAOFLOW.hamiltonian.wigner_seitz.wigner_seitz_pair_hamiltonian_k`; needs the
        orbital centres). All reproduce the DFT mesh exactly.

    Returns
    -------
    E_kp_aux : np.ndarray, shape ``(nkpi_local, nawf, nspin)``
        Eigenvalues on the local k-point subset.  Complex if ``kq`` is
        complex (e.g. for complex band structures), float otherwise.
    v_kp_aux : np.ndarray, shape ``(nkpi_local, nawf, nawf, nspin)``, complex
        Eigenvectors on the local k-point subset.

    Notes
    -----
    Each MPI rank operates on a local slice of the k-path obtained via
    :func:`scatter_full`.  Eigenvalues are computed with
    ``scipy.linalg.eigh`` (real k) or ``scipy.linalg.eig`` (complex k).
    """
    from ..utils.communication import scatter_full

    arrays, attributes = data_controller.data_dicts()

    npool = attributes['npool']

    kq_aux = scatter_full(arrays['kq'].T, npool).T

    nawf, _, nk1, nk2, nk3, nspin = arrays['HRs'].shape
    if interpolation == 'wigner_seitz':
        from ..hamiltonian.wigner_seitz import wigner_seitz_hamiltonian_k, wigner_seitz_images

        a_vectors = np.asarray(arrays['a_vectors'], dtype=float)
        images = wigner_seitz_images((nk1, nk2, nk3), a_vectors)
        # kq is Cartesian in 2 pi / alat and a_vectors in alat: k_cryst_i = a_i . k
        Hks_aux = wigner_seitz_hamiltonian_k(arrays['HRs'], images, (a_vectors @ kq_aux).T)
    elif interpolation == 'wigner_seitz_pairs':
        from ..hamiltonian.wigner_seitz import (
            orbital_centres_for_pairs,
            wigner_seitz_pair_hamiltonian_k,
            wigner_seitz_pair_images,
        )

        a_vectors = np.asarray(arrays['a_vectors'], dtype=float)
        pair_images = wigner_seitz_pair_images(
            (nk1, nk2, nk3), a_vectors, orbital_centres_for_pairs(data_controller)
        )
        Hks_aux = wigner_seitz_pair_hamiltonian_k(
            arrays['HRs'], pair_images, (a_vectors @ kq_aux).T
        )
    elif interpolation == 'fft_grid':
        Hks_aux = band_loop_H(data_controller, kq_aux)
    else:
        from ..hamiltonian.wigner_seitz import SUPPORTED_BAND_INTERPOLATIONS

        raise ValueError(
            'bands interpolation must be one of %s, got %r'
            % (SUPPORTED_BAND_INTERPOLATIONS, interpolation)
        )

    if np.iscomplex(arrays['kq']).any():
        E_kp_aux = np.zeros((kq_aux.shape[1], nawf, nspin), dtype=complex, order='C')
    else:
        E_kp_aux = np.zeros((kq_aux.shape[1], nawf, nspin), dtype=float, order='C')
    v_kp_aux = np.zeros((kq_aux.shape[1], nawf, nawf, nspin), dtype=complex, order='C')

    for ispin in range(nspin):
        for ik in range(kq_aux.shape[1]):
            if np.iscomplex(arrays['kq']).any():
                E_kp_aux[ik, :, ispin], v_kp_aux[ik, :, :, ispin] = spl.eig(
                    Hks_aux[:, :, ik, ispin],
                    b=(None),
                    overwrite_a=True,
                    overwrite_b=True,
                    check_finite=True,
                )
            else:
                E_kp_aux[ik, :, ispin], v_kp_aux[ik, :, :, ispin] = spl.eigh(
                    Hks_aux[:, :, ik, ispin],
                    b=(None),
                    lower=False,
                    overwrite_a=True,
                    overwrite_b=True,
                    check_finite=True,
                )

    Hks_aux = None
    return E_kp_aux, v_kp_aux


def band_loop_H(data_controller, kq_aux):
    """Evaluate the Bloch Hamiltonian :math:`H(\\mathbf{k})` on a set of k-points.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays``.
        Required arrays: ``HRs`` (shape ``(nawf, nawf, nk1, nk2, nk3, nspin)``),
        ``R`` (shape ``(nrtot, 3)``).
    kq_aux : np.ndarray, shape ``(3, nksize)``
        Local k-points (Cartesian, units of :math:`2\\pi/a`) for which
        :math:`H(\\mathbf{k})` is evaluated.

    Returns
    -------
    np.ndarray, shape ``(nawf, nawf, nksize, nspin)``, complex
        :math:`H(\\mathbf{k})` evaluated at each k-point in ``kq_aux``.

    Notes
    -----
    Uses the Fourier sum

    .. math::

        H(\\mathbf{k}) = \\sum_{\\mathbf{R}} H(\\mathbf{R})\\,
            e^{-2\\pi i \\mathbf{k} \\cdot \\mathbf{R}}

    implemented as a tensor contraction between the flattened ``HRs`` and
    the phase factors :math:`e^{-2\\pi i \\mathbf{k}\\cdot\\mathbf{R}}`: PAOFLOW's convention
    (``HRs = ifftn(Hks)`` on the QE route, the hopping to the cell ``R`` at the index
    ``-R`` for the models), the one of the FFT grid and of ``do_gradient``.
    """
    arrays, _ = data_controller.data_dicts()

    nksize = kq_aux.shape[1]
    nawf, _, nk1, nk2, nk3, nspin = arrays['HRs'].shape

    HRs = np.reshape(arrays['HRs'], (nawf, nawf, nk1 * nk2 * nk3, nspin), order='C')
    # PAOFLOW's convention: HRs = ifftn(Hks), H(k) = sum_R HRs(R) e^{-2 pi i k.R} (until 15 Nov 2026 the
    # sign was +, which evaluated H(-k): the same energies with time reversal, mirrored paths otherwise)
    kdot = np.tensordot(arrays['R'], -2.0j * np.pi * kq_aux, axes=([1], [0]))
    np.exp(kdot, kdot)
    Haux = np.zeros((nawf, nawf, nksize, nspin), dtype=complex, order='C')

    for ispin in range(nspin):
        Haux[..., ispin] = np.tensordot(HRs[..., ispin], kdot, axes=([2], [0]))

    return Haux


def set_band_path(data_controller, ibrav, band_path, high_sym_points, nk, write_QE_path):
    """Store the path arguments of ``PAOFLOW.bands`` in the run data (dense and sparse)."""
    arrays, attr = data_controller.data_dicts()
    if ibrav is not None:
        attr['ibrav'] = ibrav
    if 'ibrav' not in attr and 'kq' not in arrays:
        if band_path is None or high_sym_points is None:
            if rank == 0:
                print("Must specify the high-symmetry path, 'kq', or 'ibrav'")
    if 'nk' not in attr:
        attr['nk'] = nk
    if band_path is not None:
        attr['band_path'] = band_path
    if high_sym_points is not None:
        arrays['high_sym_points'] = high_sym_points
    attr['write_QE_bands'] = write_QE_path


def do_bands(data_controller: DataController, interpolation: str = 'fft_grid') -> None:
    """Compute the electronic band structure along a k-path via Fourier interpolation.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required arrays: ``HRs`` (shape ``(nawf, nawf, nk1, nk2, nk3, nspin)``),
        ``b_vectors`` (shape ``(3, 3)``).
        Required attributes: ``alat``, ``npool``.  Either ``ibrav`` or a
        pre-loaded ``kq`` array must be present.
    interpolation : {'fft_grid', 'wigner_seitz', 'wigner_seitz_pairs'}, optional
        Fourier sum of ``HRs`` along the path; see :func:`bands_calc`.

    Returns
    -------
    None
        Adds or updates the following entries in ``data_controller.data_arrays``:

        - ``E_k`` : np.ndarray, shape ``(nkpi, nawf, nspin)`` — band eigenvalues
          (in eV) along the requested k-path.
        - ``v_k`` : np.ndarray, shape ``(nkpi, nawf, nawf, nspin)``, complex —
          corresponding eigenvectors.

    Notes
    -----
    The real-space grid ``R`` is built by :func:`get_R_grid_fft` if not
    already present, and the k-path is generated by
    :func:`kpnts_interpolation_mesh` when ``ibrav`` is provided.  k-vectors
    supplied in reduced crystal coordinates are rotated to Cartesian by
    multiplication with ``b_vectors`` before the Fourier sum.  If ``kq``
    is complex (e.g. for complex band structures), eigenvalues are sorted
    in ascending order of the real part.
    """
    from mpi4py import MPI

    from ..utils.constants import ANGSTROM_AU
    from ..utils.get_R_grid_fft import get_R_grid_fft
    from .kpnts_interpolation_mesh import kpnts_interpolation_mesh

    rank = MPI.COMM_WORLD.Get_rank()

    arrays, attributes = data_controller.data_dicts()

    #### What about ONEDIM?
    attributes['onedim'] = False
    if not attributes['onedim']:
        # --------------------------------------------
        # Compute bands on a selected path in the BZ
        # --------------------------------------------

        _, _, nk1, nk2, nk3, nspin = arrays['HRs'].shape

        # Define real space lattice vectors
        get_R_grid_fft(data_controller, nk1, nk2, nk3)

        # Define k-point mesh for bands interpolation. The path generator works with alat in
        # angstrom; alat goes back to bohr before bands_calc, whose pair-resolved images read the
        # orbital centres of a QE run as tau / alat (bohr), PAOFLOW.elphon.elph_bloch.pao_orbital_positions.
        if 'ibrav' in attributes:
            attributes['alat'] /= ANGSTROM_AU
            try:
                kpnts_interpolation_mesh(data_controller)
            finally:
                attributes['alat'] *= ANGSTROM_AU
        if 'kq' not in arrays:
            print('need external kq for bands')

        nkpi = arrays['kq'].shape[1]
        for n in range(nkpi):
            arrays['kq'][:, n] = np.dot(arrays['kq'][:, n], arrays['b_vectors'])

        # Compute the bands along the path in the IBZ
        arrays['E_k'], arrays['v_k'] = bands_calc(data_controller, interpolation)
        if np.iscomplex(arrays['kq']).any():
            for ispin in range(nspin):
                sorted_E_k = []
                for k in range(arrays['kq'].shape[1]):
                    E = np.array([item for sublist in arrays['E_k'][k] for item in sublist])
                    idx = np.argsort(E)
                    sorted_E_k.append(E[idx])
                arrays['E_k'][:, :, ispin] = np.array(sorted_E_k)
            arrays['v_k'] = arrays['v_k'][:, idx]

    else:
        if rank == 0:
            print('OneDim bands deprecated. Use band_path and high_sym_points')
