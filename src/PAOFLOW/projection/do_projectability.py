import numpy as np
from mpi4py import MPI


def _normalized_weights(weights, nkpnts):
    """BZ weights summing to 1; uniform when ``weights`` is missing or of the wrong length."""
    if weights is None:
        return np.full(nkpnts, 1.0 / nkpnts)
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != nkpnts or not np.isfinite(w).all() or w.sum() <= 0.0:
        return np.full(nkpnts, 1.0 / nkpnts)
    return w / w.sum()


def build_Pn(nawf, nbnds, nkpnts, nspin, U, weights=None):
    """Compute the BZ-averaged projectability for each DFT band.

    Parameters
    ----------
    nawf : int
        Number of atomic wave-function projectors.
    nbnds : int
        Total number of DFT bands.
    nkpnts : int
        Number of k-points.
    nspin : int
        Number of spin channels.
    U : np.ndarray, shape ``(nbnds, nawf, nkpnts, nspin)``
        Overlap matrix between PAO projectors and DFT eigenstates.
    weights : np.ndarray, shape ``(nkpnts,)``, optional
        BZ weights of the k-points (``kpnts_wght``; any normalization).
        Uniform when omitted.

    Returns
    -------
    np.ndarray, shape ``(nbnds,)``, float
        Projectability vector :math:`P_n`; values close to 1 indicate
        that band ``n`` is well represented in the PAO subspace.

    Notes
    -----
    The projectability is the BZ average of the squared norm of the
    projection coefficients:

    .. math::

        P_n = \\frac{1}{N_\\sigma}
            \\sum_{\\mathbf{k}, \\sigma} w_{\\mathbf{k}}
            \\sum_i |U_{i n \\mathbf{k} \\sigma}|^2,
        \\qquad \\sum_{\\mathbf{k}} w_{\\mathbf{k}} = 1 .

    Without ``weights`` :math:`w_{\\mathbf{k}} = 1/N_k` (the default of
    :meth:`PAOFLOW.PAOFLOW.projectability`).  On an irreducible wedge the star
    weights make :math:`P_n` (hence ``bnd`` and the 'auto' shift) those of the
    full grid; on a full grid both are the same.
    """
    w = None if weights is None else _normalized_weights(weights, nkpnts)
    Pn = 0.0
    for ispin in range(nspin):
        for ik in range(nkpnts):
            UU = np.transpose(
                U[:, :, ik, ispin]
            )  # transpose of U. Now the columns of UU are the eigenvector of length nawf
            norm2 = np.real(np.sum(np.conj(UU) * UU, axis=0))
            Pn += (norm2 / nkpnts if w is None else w[ik] * norm2) / nspin
    return Pn


def build_Pn_distributed(data_controller, k_weights=False):
    """Compute the projectability from each rank's k-share and reduce.

    Parameters
    ----------
    data_controller : DataController
        Provides :meth:`~.DataController.DataController.local_projections`,
        the ``nbnds``, ``nkpnts``, ``nspin`` and ``npool`` attributes and, with
        ``k_weights``, the ``kpnts_wght`` array.
    k_weights : bool, optional
        Average with the BZ weights ``kpnts_wght`` (uniform when the array is
        missing) instead of the plain mean over the stored k-points.  Default
        ``False``.

    Returns
    -------
    np.ndarray, shape ``(nbnds,)``, float
        The same :math:`P_n` as :func:`build_Pn`, available on every rank.

    Notes
    -----
    :math:`P_n` is a sum over k-points, so it reduces exactly without ever
    assembling the full projection matrix.  With ``k_weights`` each rank takes
    the weights of its own k-points (the partition of
    :func:`~.communication.scatter_full`).
    """
    from ..utils.communication import scatter_full_indices

    attributes = data_controller.data_attributes
    nbnds = attributes['nbnds']
    nkpnts = attributes['nkpnts']
    nspin = attributes['nspin']

    U_local = data_controller.local_projections()
    weights = None
    if k_weights:
        weights = _normalized_weights(data_controller.data_arrays.get('kpnts_wght'), nkpnts)
        k_local = scatter_full_indices(nkpnts, attributes['npool'])
        if k_local.size != U_local.shape[0]:
            raise RuntimeError(
                f'projectability: {U_local.shape[0]} local projections for {k_local.size} local k-points'
            )
    Pn_local = np.zeros(nbnds, dtype=float)
    for ispin in range(nspin):
        for ikl in range(U_local.shape[0]):
            uu = U_local[ikl, :, :, ispin]  # (nbnds, nawf)
            norm2 = np.real(np.sum(np.conj(uu) * uu, axis=1))
            if weights is None:
                Pn_local += norm2 / nkpnts / nspin
            else:
                Pn_local += weights[k_local[ikl]] * norm2 / nspin

    Pn = np.zeros_like(Pn_local)
    MPI.COMM_WORLD.Allreduce(Pn_local, Pn, op=MPI.SUM)
    return Pn


def warn_shift_above_automatic(shift: float | str, first_filtered_band: np.ndarray) -> bool:
    """Print a warning when a shift given by hand lies above the automatic value.

    Parameters
    ----------
    shift : float or str
        The shift of the run (eV); a value that is not a number is ignored.
    first_filtered_band : np.ndarray, shape ``(nkpnts, nspin)``
        Energies of the first band beyond the projectable ones (``my_eigsmat[bnd]``, eV); their
        minimum is the automatic shift.

    Returns
    -------
    bool
        ``True`` if the warning was printed.

    Notes
    -----
    A larger shift does not remove the dependence of the response band sums on it: the
    filtered states enter them through :math:`v_{nq} = (\\kappa - E_n)\\langle n|\\partial q\\rangle`.
    It also degrades the gradient, since the error of the Fourier representation of the
    projector enters :math:`\\partial H` multiplied by the distance between the bands and the
    shift (``validation/projection_window_2026-12-15/REPORT.md``, Pt).
    """
    try:
        value = float(shift)
    except (TypeError, ValueError):
        return False
    automatic = float(np.amin(first_filtered_band))
    if not np.isfinite(value) or value <= automatic + 1.0e-3:
        return False
    print(
        'WARNING: shift = %.3f eV lies above the automatic value %.3f eV. A larger shift degrades '
        'the gradient of the Hamiltonian and does not remove the dependence of the response band '
        "sums on it; see pao_hamiltonian(filtered_states='window')." % (value, automatic)
    )
    return True


def do_projectability(data_controller):
    """Determine the number of well-projected bands and the optimal energy shift.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required arrays: ``U`` (shape ``(nawf, nbnds, nkpnts, nspin)``),
        ``my_eigsmat`` (shape ``(nbnds, nkpnts, nspin)``).
        Required attributes: ``nawf``, ``nbnds``, ``nkpnts``, ``nspin``,
        ``pthr``, ``shift``, ``verbose``; optional ``projectability_k_weights``
        (average with ``kpnts_wght``, default ``False``).

    Returns
    -------
    None
        Updates the following attributes in ``data_controller.data_attributes``
        and broadcasts them to all MPI ranks:

        - ``bnd`` : int — number of bands whose projectability exceeds ``pthr``.
        - ``shift`` : float — the energy shift :math:`\\eta` to apply to states
          outside the PAO subspace (set from the minimum eigenvalue at the
          band edge when ``shift == 'auto'``).

    Notes
    -----
    :func:`build_Pn_distributed` reduces the projectability over all ranks, so
    the full projection matrix is never assembled.  ``bnd`` and ``shift`` are
    still decided on rank 0 and broadcast via
    :meth:`DataController.broadcast_attribute`.  A warning is printed if all
    bands meet the threshold, indicating that the number of DFT bands may be
    too small.
    """
    # ----------------------
    # Building the Projectability
    # ----------------------
    rank = MPI.COMM_WORLD.Get_rank()

    arry, attr = data_controller.data_dicts()

    shift = attr['shift']

    # Collective: every rank contributes its k-share.
    Pn = build_Pn_distributed(data_controller, bool(attr.get('projectability_k_weights', False)))

    if rank != 0:
        attr['shift'] = None
    else:
        if attr['verbose']:
            print('Projectability vector: \n', Pn)

        # Check projectability and decide bnd
        bnd = 0
        for n in range(attr['nbnds']):
            if Pn[n] > attr['pthr']:
                bnd += 1

        Pn = None
        attr['bnd'] = maxbnd = bnd
        warn_txt = 'WARNING: All bands meet the projectability threshold. Consider increasing number of bands.'
        if bnd == attr['nawf']:
            maxbnd = bnd - 1
            print(warn_txt)

        if 'shift' not in attr or attr['shift'] == 'auto':
            if maxbnd >= arry['my_eigsmat'].shape[0]:
                maxbnd = arry['my_eigsmat'].shape[0] - 1
                print(warn_txt)
            shift_v = np.amin(arry['my_eigsmat'][maxbnd, :, :])
            attr['shift'] = shift_v if shift == 'auto' else shift
        else:
            warn_shift_above_automatic(
                attr['shift'], arry['my_eigsmat'][min(maxbnd, arry['my_eigsmat'].shape[0] - 1)]
            )

        if attr['verbose']:
            print('# of bands with good projectability > {} = {}'.format(attr['pthr'], bnd))
        if attr['verbose'] and bnd < attr['nbnds']:
            print(
                'Range of suggested shift ',
                np.amin(arry['my_eigsmat'][maxbnd, :, :]),
                ' , ',
                np.amax(arry['my_eigsmat'][maxbnd, :, :]),
            )

    # Broadcast
    data_controller.broadcast_attribute('bnd')
    data_controller.broadcast_attribute('shift')
