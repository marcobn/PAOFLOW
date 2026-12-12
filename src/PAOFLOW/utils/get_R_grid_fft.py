from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


def get_R_grid_fft(data_controller, nr1, nr2, nr3):
    """Build the real-space lattice grid for FFT-based Hamiltonian operations.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays``.
        Required array: ``a_vectors`` (shape ``(3, 3)``), the primitive
        lattice vectors in units of the lattice constant.
    nr1 : int
        Number of grid points along the first lattice vector.
    nr2 : int
        Number of grid points along the second lattice vector.
    nr3 : int
        Number of grid points along the third lattice vector.

    Returns
    -------
    None
        Adds the following keys to ``data_controller.data_arrays``:

        - ``R`` : np.ndarray, shape ``(nr1*nr2*nr3, 3)`` — Cartesian
          coordinates of each real-space grid point in units of the lattice
          constant, centred around the origin (i.e. components folded into
          :math:`[-0.5, 0.5)`).
        - ``Rfft`` : np.ndarray, shape ``(nr1, nr2, nr3, 3)`` — same vectors
          on the 3-D grid layout, used as multiplicative factors in the FFT
          gradient and curvature routines.
        - ``idx`` : np.ndarray, shape ``(nr1, nr2, nr3)``, int — linear
          index mapping the 3-D grid position to a row in ``R``.
        - ``R_wght`` : np.ndarray, shape ``(nr1*nr2*nr3,)`` — uniform
          weights, all set to ``1.0``.

    Notes
    -----
    Grid coordinates are generated in reduced (crystal) units as
    :math:`(i/nr_1, j/nr_2, k/nr_3)` and folded into :math:`[-0.5, 0.5)`
    by subtracting 1 when the component is :math:`\\geq 0.5`.  The Cartesian
    position is then

    .. math::

        \\mathbf{R}_{ijk} = \\tilde{R}_x \\, nr_1 \\, \\mathbf{a}_1
            + \\tilde{R}_y \\, nr_2 \\, \\mathbf{a}_2
            + \\tilde{R}_z \\, nr_3 \\, \\mathbf{a}_3

    where :math:`\\tilde{R}_{x,y,z}` are the folded reduced coordinates
    and :math:`\\mathbf{a}_{1,2,3}` are the rows of ``a_vectors``.
    """
    import numpy as np

    arrays = data_controller.data_arrays

    nrtot = nr1 * nr2 * nr3

    a_vectors = arrays['a_vectors']

    arrays['R'] = np.zeros((nrtot, 3), dtype=float)
    arrays['idx'] = np.zeros((nr1, nr2, nr3), dtype=int)
    arrays['Rfft'] = np.zeros((nr1, nr2, nr3, 3), dtype=float)
    arrays['R_wght'] = np.ones((nrtot), dtype=float)

    for i in range(nr1):
        for j in range(nr2):
            for k in range(nr3):
                n = k + j * nr3 + i * nr2 * nr3
                Rx = float(i) / float(nr1)
                Ry = float(j) / float(nr2)
                Rz = float(k) / float(nr3)
                if Rx >= 0.5:
                    Rx = Rx - 1.0
                if Ry >= 0.5:
                    Ry = Ry - 1.0
                if Rz >= 0.5:
                    Rz = Rz - 1.0
                Rx -= int(Rx)
                Ry -= int(Ry)
                Rz -= int(Rz)

                # evec = np.array([[1,0,0],[0,1,0],[0,0,1]])*attributes['alat']
                # arrays['R'][n,:] = Rx*nr1*evec[0,:] + Ry*nr2*evec[1,:] + Rz*nr3*evec[2,:]
                arrays['R'][n, :] = (
                    Rx * nr1 * a_vectors[0, :]
                    + Ry * nr2 * a_vectors[1, :]
                    + Rz * nr3 * a_vectors[2, :]
                )
                arrays['Rfft'][i, j, k, :] = arrays['R'][n, :]
                arrays['idx'][i, j, k] = n


def nyquist_averaged_vectors(
    grid_shape: Sequence[int], a_vectors: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Lattice vectors of the grid of ``Rfft`` averaged over the images of the Nyquist planes.

    The zero padding of ``interpolated_hamiltonian`` (:func:`PAOFLOW.utils.zero_pad.zero_pad`)
    puts the Nyquist index ``N/2`` of an even axis at the two lattice vectors ``+N/2`` and
    ``-N/2`` with half weight each, while ``Rfft`` keeps the single image ``-N/2``. The k
    derivatives of the interpolant need the averages of the coordinate factors over those images.

    Parameters
    ----------
    grid_shape : sequence of 3 int
        ``(n1, n2, n3)``, the grid of ``Rfft`` (the grid on which the derivatives are taken).
    a_vectors : ndarray, shape ``(3, 3)``
        Lattice vectors as rows, in units of ``alat`` (the units of ``Rfft``).

    Returns
    -------
    mean : ndarray, shape ``(n1, n2, n3, 3)``
        :math:`\\bar{\\mathbf R} = \\sum_a \\bar n_a \\mathbf a_a`: ``Rfft`` with the crystal index of
        every Nyquist plane set to its image average, zero. It replaces ``Rfft`` in first
        derivatives and in the product rule.
    nyquist_parts : ndarray, shape ``(3, n1, n2, n3, 3)``
        For each axis ``a``, :math:`n_a \\mathbf a_a` on the Nyquist plane of that axis and zero
        elsewhere, the part of ``Rfft`` that averages to zero.

    Notes
    -----
    The image average of a product of coordinates is, in crystal coordinates,
    :math:`\\langle n_a n_b\\rangle = \\bar n_a \\bar n_b` for :math:`a \\ne b` and
    :math:`\\langle n_a^2\\rangle = n_a^2`, so that

    .. math::

        \\langle R_i R_j\\rangle = \\bar R_i \\bar R_j + \\sum_a P_{a,i} P_{a,j},

    with :math:`\\mathbf P_a` = ``nyquist_parts[a]`` (:func:`nyquist_averaged_product`). On a grid
    padded along every even axis the Nyquist planes of the grid carry no hopping and nothing
    changes; on an unpadded even axis (derivatives on the DFT grid, or ``nfft_i = nk_i``) the
    single image gave an anti-Hermitian error in :math:`dH/dk` and a spurious mixed curvature
    (GitHub issue #209). The sparse backend splits the Nyquist planes the same way
    (:func:`PAOFLOW.sparse.hamiltonian.split_nyquist_axis`).
    """
    import numpy as np

    grid = np.asarray(grid_shape, dtype=int).reshape(3)
    lattice = np.asarray(a_vectors, dtype=float)
    index = np.stack(np.meshgrid(*[np.arange(n) for n in grid], indexing='ij'), axis=-1)
    folded = np.where(index >= (grid + 1) // 2, index - grid, index)  # the folding of Rfft
    nyquist = (grid % 2 == 0) & (index == grid // 2)
    mean = np.where(nyquist, 0, folded) @ lattice
    nyquist_parts = np.stack(
        [np.where(nyquist[..., a], folded[..., a], 0)[..., None] * lattice[a] for a in range(3)]
    )
    return mean, nyquist_parts


def nyquist_averaged_product(
    mean: NDArray[np.float64], nyquist_parts: NDArray[np.float64], ipol: int, jpol: int
) -> NDArray[np.float64]:
    """Image average :math:`\\langle R_i R_j\\rangle` on the grid of ``Rfft``.

    Parameters
    ----------
    mean, nyquist_parts : ndarray
        The output of :func:`nyquist_averaged_vectors`.
    ipol, jpol : int
        Cartesian directions.

    Returns
    -------
    ndarray, shape ``(n1, n2, n3)``
        :math:`\\bar R_i \\bar R_j + \\sum_a P_{a,i} P_{a,j}` (units of ``alat`` squared).
    """
    return mean[..., ipol] * mean[..., jpol] + (
        nyquist_parts[..., ipol] * nyquist_parts[..., jpol]
    ).sum(axis=0)
