"""Plane-wave blocks of a QE nscf run and their transforms to and from the FFT grid.

The coarse electron-phonon vertex of :mod:`PAOFLOW.elphon.dfpt_vertex` works with the
raw plane-wave coefficients of ``wfc<ik>.dat`` (no Loewdin step, unlike the projection
reader :func:`PAOFLOW.projection.do_atwfc_proj.read_QE_wfc`), the periodic parts of the
Bloch functions on the smooth FFT grid and the gather of a real-space product back onto
the ``k + q + G`` sphere.

Conventions (QE): ``psi_nk(r) = Omega^-1/2 sum_G c_n(G) exp(i (k+G).r)`` with
``sum_G |c_n(G)|^2 = 1``; the periodic part on the grid is
``u_n(r) = sum_G c_n(G) exp(i G.r)`` (inverse FFT without scaling); the forward
transform carries the ``1/N`` factor.  Grid index ``[i, j, k]`` is the point
``i/nr1 a1 + j/nr2 a2 + k/nr3 a3``.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import pairwise

import numpy as np
import scipy.fft
from numpy.typing import NDArray
from scipy.io import FortranFile

from ..utils.parallel_resources import core_budget


@dataclass(frozen=True)
class PlaneWaveBlock:
    """Plane-wave coefficients of all bands at one k-point.

    Attributes
    ----------
    xk_cart : ndarray, shape ``(3,)``
        k-point (Cartesian, ``2 pi / alat``).
    miller : ndarray, shape ``(3, npw)``, int
        Miller indices of the ``k + G`` sphere (QE ``igk`` order).
    coefficients : ndarray, shape ``(nbnd, npol * npw)``, complex
        Raw coefficients ``c_n(G)`` (spinor components concatenated for ``npol = 2``).
    npol : int
        Spinor components.
    """

    xk_cart: NDArray[np.float64]
    miller: NDArray[np.int_]
    coefficients: NDArray[np.complex128]
    npol: int

    @property
    def npw(self) -> int:
        """Number of plane waves."""
        return int(self.miller.shape[1])

    @property
    def nbnd(self) -> int:
        """Number of bands."""
        return int(self.coefficients.shape[0])


def read_plane_wave_block(
    save_dir: str, ik: int, alat: float, nspin: int = 1, ispin: int = 0, bands: slice | None = None
) -> PlaneWaveBlock:
    """Read ``wfc<ik+1>.dat`` (or the HDF5 variant) of a QE save directory.

    Parameters
    ----------
    save_dir : str
        QE ``outdir/prefix.save`` directory.
    ik : int
        Zero-based k-point index in the nscf order.
    alat : float
        Lattice parameter (bohr): the file stores ``k`` in bohr^-1, the block in ``2 pi / alat``.
    nspin : int, optional
        1 (or 4 for noncollinear) reads ``wfc<ik>``; 2 reads ``wfcup``/``wfcdw``.
    ispin : int, optional
        Spin channel for ``nspin = 2``: 0 = up (``wfcup``), 1 = down (``wfcdw``), as the
        projection reader and the XML eigenvalues.
    bands : slice, optional
        Subset of bands to keep.

    Returns
    -------
    PlaneWaveBlock
    """
    if nspin == 2:
        name = 'wfc%s%d' % ('up' if ispin == 0 else 'dw', ik + 1)  # spin 0 = up (fixed 6 Dec 2026)
    else:
        name = 'wfc%d' % (ik + 1)
    dat = os.path.join(save_dir, name + '.dat')
    if os.path.exists(dat):
        with FortranFile(dat, 'r') as fh:
            head = fh.read_ints(np.int32)
            if len(head) != 11 or head[0] != ik + 1:
                raise ValueError('%s: unexpected header %s' % (dat, head))
            if nspin == 2 and head[7] != ispin + 1:
                raise ValueError(
                    '%s: QE spin %d in the header, expected %d' % (dat, head[7], ispin + 1)
                )
            xk = np.frombuffer(head[1:7].tobytes(), np.float64).copy()
            gamma_only = head[8] != 0
            _ngw, igwx, npol, nbnd = (int(x) for x in fh.read_ints(np.int32))
            fh.read_reals(np.float64)  # bg (3, 3)
            mill = fh.read_ints(np.int32).reshape(3, igwx, order='F')
            coef = np.array([fh.read_reals(np.complex128) for _ in range(nbnd)])
    else:
        import h5py

        with h5py.File(os.path.join(save_dir, name + '.hdf5'), 'r') as h5:
            xk = np.array(h5.attrs['xk'], dtype=float)
            gamma_only = 'TRUE' in h5.attrs['gamma_only'].decode()
            igwx, npol, nbnd = (int(h5.attrs[a]) for a in ('igwx', 'npol', 'nbnd'))
            mill = np.transpose(np.array(h5['MillerIndices'], dtype=np.int64))
            evc = np.array(h5['evc'], dtype=np.float64)
            coef = evc[:, 0::2] + 1j * evc[:, 1::2]
    if gamma_only:
        raise NotImplementedError('gamma_only wavefunctions are not supported by the DFPT vertex')
    if bands is not None:
        coef = coef[bands]
    xk = xk * float(alat) / (2.0 * np.pi)
    return PlaneWaveBlock(
        xk, np.ascontiguousarray(mill.astype(int)), np.ascontiguousarray(coef), npol
    )


def k_plus_g_cart(block: PlaneWaveBlock, bg: NDArray[np.float64]) -> NDArray[np.float64]:
    """``k + G`` vectors of a block (Cartesian, ``2 pi / alat``), shape ``(npw, 3)``.

    Parameters
    ----------
    block : PlaneWaveBlock
    bg : ndarray, shape ``(3, 3)``
        Reciprocal lattice vectors (rows, ``2 pi / alat``).
    """
    return block.miller.T @ np.asarray(bg, dtype=float) + block.xk_cart


def box_indices(
    miller: NDArray[np.int_], fft_grid: tuple[int, int, int]
) -> tuple[NDArray[np.int_], ...]:
    """FFT-box indices ``(i1, i2, i3)`` of Miller indices (negative frequencies wrap)."""
    return tuple(np.mod(miller[d], int(fft_grid[d])) for d in range(3))


def periodic_part_on_grid(
    coefficients: NDArray[np.complex128], miller: NDArray[np.int_], fft_grid: tuple[int, int, int]
) -> NDArray[np.complex128]:
    """Periodic parts ``u_n(r) = sum_G c_n(G) exp(i G.r)`` on the FFT grid.

    Parameters
    ----------
    coefficients : ndarray, shape ``(nb, npw)``, complex
        Plane-wave coefficients (one spinor component).
    miller : ndarray, shape ``(3, npw)``, int
        Their Miller indices.
    fft_grid : tuple of int
        ``(nr1, nr2, nr3)``.

    Returns
    -------
    ndarray, shape ``(nb, nr1, nr2, nr3)``, complex
    """
    nb = coefficients.shape[0]
    box = np.zeros((nb,) + tuple(int(n) for n in fft_grid), dtype=np.complex128)
    i1, i2, i3 = box_indices(miller, fft_grid)
    box[:, i1, i2, i3] = coefficients
    # threaded over this rank's core budget (scipy.fft and numpy.fft are both pocketfft);
    # norm='forward' leaves the inverse transform unscaled, so no pass over the grid for N
    return scipy.fft.ifftn(
        box, axes=(1, 2, 3), workers=core_budget(), norm='forward', overwrite_x=True
    )


def project_on_plane_waves(
    fields: NDArray[np.complex128],
    miller: NDArray[np.int_],
    fft_grid: tuple[int, int, int],
    umklapp: NDArray[np.int_] | tuple[int, int, int] = (0, 0, 0),
) -> NDArray[np.complex128]:
    """Fourier components of periodic fields on a ``k + q + G`` sphere.

    Parameters
    ----------
    fields : ndarray, shape ``(..., nr1, nr2, nr3)``, complex
        Periodic functions on the grid (for instance ``dv(r) u_n(r)``).
    miller : ndarray, shape ``(3, npw)``, int
        Miller indices of the stored block at ``k' = k + q - G0``.
    fft_grid : tuple of int
        ``(nr1, nr2, nr3)``.
    umklapp : array_like, shape ``(3,)``, int, optional
        ``G0``: the component at ``G' = G'' - G0`` is returned for every stored ``G''``.

    Returns
    -------
    ndarray, shape ``(..., npw)``, complex
        ``(1/N) sum_r f(r) exp(-i (G'' - G0).r)``.
    """
    # norm='forward' puts the 1/N inside the transform (no separate pass over the spectrum)
    spectrum = scipy.fft.fftn(fields, axes=(-3, -2, -1), workers=core_budget(), norm='forward')
    shifted = miller - np.asarray(umklapp, dtype=int).reshape(3, 1)
    i1, i2, i3 = box_indices(shifted, fft_grid)
    return spectrum[..., i1, i2, i3]


def local_potential_on_sphere(
    potential: NDArray[np.complex128],
    coefficients: NDArray[np.complex128],
    miller_k: NDArray[np.int_],
    miller_kq: NDArray[np.int_],
    fft_grid: tuple[int, int, int],
    umklapp: NDArray[np.int_] | tuple[int, int, int] = (0, 0, 0),
    max_bytes: int = 1024**3,
) -> NDArray[np.complex128]:
    """Products ``dV_c(r) u_n(r)`` on the ``k + q + G`` sphere, in memory-bounded blocks.

    Parameters
    ----------
    potential : ndarray, shape ``(nc, nr1, nr2, nr3)``, complex
        Periodic perturbing potentials on the grid.
    coefficients : ndarray, shape ``(nb, npw_k)``, complex
        Plane-wave coefficients at ``k`` (one spinor component).
    miller_k : ndarray, shape ``(3, npw_k)``, int
        Their Miller indices.
    miller_kq : ndarray, shape ``(3, npw_kq)``, int
        Miller indices of the stored block at ``k' = k + q - G0``.
    fft_grid : tuple of int
        ``(nr1, nr2, nr3)``.
    umklapp : array_like, shape ``(3,)``, int, optional
        ``G0`` (see :func:`project_on_plane_waves`).
    max_bytes : int, optional
        Size of the grid fields of one block (default 1 GiB); the peak memory is about
        three times this.

    Returns
    -------
    ndarray, shape ``(nc, nb, npw_kq)``, complex
        ``project_on_plane_waves(potential[:, None] * periodic_part_on_grid(coefficients,
        miller_k, fft_grid)[None], miller_kq, fft_grid, umklapp)``.

    Notes
    -----
    The direct product holds ``nc * nb`` grid fields at once (119 GB for 36 modes, 120 bands
    and a 120^3 grid).  Here the bands are taken in blocks of at most ``max_bytes`` of fields
    and the potentials in as many as fit beside them; every entry is computed by the same
    transforms, so the result does not depend on the blocking.

    Only the FFTs are threaded by scipy, so the passes over the grid around them are threaded
    here as well (numpy releases the GIL): the product ``dV_c(r) u_n(r)`` is split over
    :func:`~PAOFLOW.utils.parallel_resources.core_budget` threads, the ``1/N`` of the forward
    transform is applied inside it (``norm='forward'``), and the two grid buffers are allocated
    once and transformed in place.  At the sizes of the NbSn2 spin-orbit vertex (120^3 grid, 224
    functions, 36 modes; 16 threads of an Apple M2 Ultra) the serial passes took three quarters of
    the time of one product, and on Lonestar6 a rank with 64 threads ran on one core for most of
    the build; one spinor component of one k-point went from about 70 s to 10 s.
    """
    ncomp, nbands = potential.shape[0], coefficients.shape[0]
    grid = tuple(int(n) for n in fft_grid)
    npts = int(np.prod(grid))
    field_bytes = np.dtype(np.complex128).itemsize * npts
    nfields = max(1, int(max_bytes) // field_bytes)
    band_block = min(nbands, nfields)
    comp_block = max(1, min(ncomp, nfields // band_block))
    workers = core_budget()
    # flat grid indices of the k sphere (scatter) and of the shifted k + q sphere (gather)
    src = np.ravel_multi_index(box_indices(miller_k, grid), grid)
    shifted = miller_kq - np.asarray(umklapp, dtype=int).reshape(3, 1)
    dst = np.ravel_multi_index(box_indices(shifted, grid), grid)
    pot = np.ascontiguousarray(potential, dtype=np.complex128).reshape(ncomp, npts)
    out = np.empty((ncomp, nbands, dst.size), dtype=np.complex128)
    box = np.empty((band_block, npts), dtype=np.complex128)
    fields = np.empty((comp_block, band_block, npts), dtype=np.complex128)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for b0 in range(0, nbands, band_block):
            nb = min(band_block, nbands - b0)
            u = box[:nb]
            _over_grid(pool, workers, npts, partial(_zero_columns, u))
            u[:, src] = coefficients[b0 : b0 + nb]
            u_r = scipy.fft.ifftn(
                u.reshape((nb,) + grid), axes=(1, 2, 3), workers=workers, norm='forward',
                overwrite_x=True,
            ).reshape(nb, npts)  # fmt: skip
            for c0 in range(0, ncomp, comp_block):
                nc = min(comp_block, ncomp - c0)
                f = fields[:nc, :nb]
                product = partial(_multiply_columns, pot[c0 : c0 + nc, None], u_r[None], f)
                _over_grid(pool, workers, npts, product)
                spectrum = scipy.fft.fftn(
                    f.reshape((nc, nb) + grid), axes=(-3, -2, -1), workers=workers,
                    norm='forward', overwrite_x=True,
                ).reshape(nc, nb, npts)  # fmt: skip
                out[c0 : c0 + nc, b0 : b0 + nb] = spectrum[:, :, dst]
    return out


def _over_grid(
    pool: ThreadPoolExecutor, workers: int, npts: int, task: Callable[[slice], object]
) -> None:
    """Run ``task(s)`` on ``workers`` contiguous slices ``s`` of the flattened grid, and wait."""
    edges = np.linspace(0, npts, max(1, int(workers)) + 1).astype(int)
    jobs = [pool.submit(task, slice(a, b)) for a, b in pairwise(edges) if b > a]
    for job in jobs:
        job.result()


def _zero_columns(array: NDArray[np.complex128], cols: slice) -> None:
    """``array[..., cols] = 0`` (one thread's share of :func:`_over_grid`)."""
    array[..., cols].fill(0.0)


def _multiply_columns(
    a: NDArray[np.complex128], b: NDArray[np.complex128], out: NDArray[np.complex128], cols: slice
) -> None:
    """``out[..., cols] = a[..., cols] * b[..., cols]`` with broadcasting (one thread's share)."""
    np.multiply(a[..., cols], b[..., cols], out=out[..., cols])


def interpolate_to_grid(
    field: NDArray[np.complex128],
    fft_out: tuple[int, int, int],
    gcut: NDArray[np.bool_] | None = None,
) -> NDArray[np.complex128]:
    """Fourier-interpolate a periodic field from one FFT grid to another (QE ``fft_interpolate``).

    Parameters
    ----------
    field : ndarray, shape ``(..., nr1, nr2, nr3)``, complex
    fft_out : tuple of int
        Target grid.
    gcut : ndarray of bool, optional
        Mask over the *target* box selecting the G vectors to keep (``None``: every
        component representable on both grids).

    Returns
    -------
    ndarray, shape ``(..., *fft_out)``, complex
    """
    fft_in = field.shape[-3:]
    if tuple(fft_in) == tuple(fft_out) and gcut is None:
        return np.array(field, copy=True)
    spectrum = np.fft.fftn(field, axes=(-3, -2, -1)) / int(np.prod(fft_in))
    out = np.zeros(field.shape[:-3] + tuple(int(n) for n in fft_out), dtype=np.complex128)
    freqs = [np.fft.fftfreq(int(n), 1.0 / int(n)).astype(int) for n in fft_out]
    m1, m2, m3 = np.meshgrid(*freqs, indexing='ij')
    keep = np.ones(m1.shape, dtype=bool)
    for d, (m, n_in) in enumerate(zip((m1, m2, m3), fft_in)):
        keep &= (m >= -(int(n_in) - 1) // 2) & (m <= (int(n_in) - 1) // 2)
    if gcut is not None:
        keep &= gcut
    src = (np.mod(m1[keep], fft_in[0]), np.mod(m2[keep], fft_in[1]), np.mod(m3[keep], fft_in[2]))
    out[..., keep] = spectrum[..., src[0], src[1], src[2]]
    return np.fft.ifftn(out, axes=(-3, -2, -1)) * int(np.prod(fft_out))


def g_sphere(
    fft_grid: tuple[int, int, int], bg: NDArray[np.float64], gcut_tpiba2: float
) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
    """Reciprocal vectors of the FFT box inside ``|G|^2 <= gcut`` (QE ``ggen``).

    Parameters
    ----------
    fft_grid : tuple of int
    bg : ndarray, shape ``(3, 3)``
        Reciprocal lattice vectors (rows, ``2 pi / alat``).
    gcut_tpiba2 : float
        Cutoff ``ecut / tpiba^2`` in ``(2 pi / alat)^2`` units.

    Returns
    -------
    miller : ndarray, shape ``(3, ng)``, int
    g_cart : ndarray, shape ``(ng, 3)``
        Cartesian ``G`` (``2 pi / alat``).
    """
    freqs = [np.fft.fftfreq(int(n), 1.0 / int(n)).astype(int) for n in fft_grid]
    m = np.stack(np.meshgrid(*freqs, indexing='ij'), axis=0).reshape(3, -1)
    g = m.T @ np.asarray(bg, dtype=float)
    keep = np.einsum('gi,gi->g', g, g) <= gcut_tpiba2 * (1.0 + 1e-10)
    return np.ascontiguousarray(m[:, keep]), np.ascontiguousarray(g[keep])
