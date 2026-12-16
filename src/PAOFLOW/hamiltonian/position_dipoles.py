r"""Position dipoles of the PAO basis and the velocity term :math:`i[H, \mathbf d](\mathbf k)`.

PAOFLOW's velocity operator in the orthonormal PAO Bloch basis,

.. math::

    \mathbf v(\mathbf k) = \partial_{\mathbf k} H(\mathbf k) + i[H(\mathbf k), \boldsymbol\tau],

takes the position operator diagonal on the orbital centres :math:`\boldsymbol\tau_i`
(:func:`~PAOFLOW.elphon.elph_bloch.band_velocities`, the ``Dnm`` term of
:func:`~PAOFLOW.hamiltonian.do_gradient.do_gradient`).  For orthonormal localised orbitals
:math:`\omega_i` the exact tight-binding velocity has a third term,

.. math::

    \mathbf v(\mathbf k) = \partial_{\mathbf k} H + i[H, \boldsymbol\tau] + i[H, \mathbf d(\mathbf k)],
    \qquad
    \mathbf d_{ij}(\mathbf R) = \langle \omega_i(\mathbf r - \boldsymbol\tau_i)\,|\,
        \mathbf r - \mathbf R - \boldsymbol\tau_j\,|\,
        \omega_j(\mathbf r - \mathbf R - \boldsymbol\tau_j)\rangle,

whose band-basis form :math:`i(\varepsilon_n - \varepsilon_m)\,d_{nm}` is the analogue of EPW's
Berry-connection term in ``vme = 'wannier'``.  Its largest part is the on-site
:math:`\Delta l = \pm 1` dipole (:math:`\langle s|\mathbf r|p\rangle`,
:math:`\langle p|\mathbf r|d\rangle`) between orbitals of the same atom.  It vanishes on the
diagonal and inside degenerate blocks, so group velocities (transport, adaptive smearing) are
unchanged.

PAOFLOW's basis functions are the atomic orbitals :math:`\varphi` symmetrically (Löwdin)
orthogonalised, :math:`\omega = \varphi\,S^{-1/2}`.  With the two-centre tables of the atomic
orbitals, the overlap :math:`S_{ij}(\mathbf R) = \langle\varphi_i|\varphi_j(\mathbf R)\rangle` and
the intrinsic dipole :math:`X_{ij}(\mathbf R) = \langle\varphi_i(\mathbf r - \boldsymbol\tau_i)|
\mathbf r - \boldsymbol\tau_i|\varphi_j(\mathbf r - \mathbf R - \boldsymbol\tau_j)\rangle`
(origin on the bra site), the Bloch-space dipole of the orthonormal basis is

.. math::

    \mathbf d(\mathbf k) = S^{-1/2} X S^{-1/2} + S^{-1/2}\boldsymbol\tau S^{1/2} - \boldsymbol\tau
        + i\,S^{-1/2}\,\partial_{\mathbf k} S^{1/2},

all matrices at :math:`\mathbf k` (:math:`S(\mathbf k) = \sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}
S(\mathbf R)`, likewise :math:`X`), with :math:`\boldsymbol\tau` the diagonal matrix of orbital
centres.  The last three terms come from the cell-position operator, which does not commute with
:math:`S^{\pm 1/2}` (:math:`[\hat{\mathbf R}, M](\mathbf k) = i\,\partial_{\mathbf k} M(\mathbf k)`),
and from the bra-site origin of :math:`X`; :math:`\mathbf d(\mathbf k)` is Hermitian.
``level='intra-atomic'`` keeps the textbook approximation :math:`S \equiv 1` with the on-site
blocks of :math:`X` only.

The real-space tables are built with the primitives of :mod:`PAOFLOW.hamiltonian._two_center`
(the PAO radial function as bra, :math:`g(r) = r\,R(r)` at :math:`l \pm 1` for the dipole),
vectorised over the orbitals of a site pair in :mod:`PAOFLOW.hamiltonian.two_center_blocks`.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray

from ._two_center import _SPHERE_DIRS, _SPHERE_WEIGHTS, _SPHERE_YLM, radial_bessel_transform
from .nonlocal_velocity import (
    PAOCatalog,
    _lattice_search_bounds,
    load_pao_orbitals,
    pao_orbital_signs,
    site_pao_cutoff,
)
from .two_center_blocks import qe_order, two_center_pair_blocks

DIPOLE_LEVELS = ('full', 'intra-atomic')


@dataclass(frozen=True)
class PAOPair:
    r"""One (bra site, ket site, lattice translation) triple of the position tables.

    Attributes
    ----------
    bra_site : int
        Site of the bra orbitals (home cell).
    ket_site : int
        Site of the ket orbitals, in the periodic image ``deltaR_lattice``.
    deltaR_lattice : tuple of int
        Integer lattice translation ``(n1, n2, n3)`` of the ket site.
    deltaR_cart : ndarray, shape ``(3,)``
        The same translation in Cartesian bohr; it carries the Bloch phase
        :math:`e^{i\mathbf k\cdot\Delta\mathbf R}`.
    displacement : ndarray, shape ``(3,)``
        :math:`\boldsymbol\tau_{\rm ket} + \Delta\mathbf R - \boldsymbol\tau_{\rm bra}` (bohr).
    distance : float
        Length of ``displacement`` (bohr).
    """

    bra_site: int
    ket_site: int
    deltaR_lattice: tuple
    deltaR_cart: NDArray[np.float64]
    displacement: NDArray[np.float64]
    distance: float


@dataclass
class PositionTables:
    r"""Real-space overlap and intrinsic-dipole blocks of the atomic orbitals.

    Attributes
    ----------
    pairs : list of PAOPair
        Pairs of :func:`enumerate_pao_pairs`.
    overlap : list of ndarray
        ``overlap[p]`` has shape ``(n_bra, n_ket)``: :math:`S_{ij}(\Delta\mathbf R)`.
    dipole : list of ndarray
        ``dipole[p]`` has shape ``(3, n_bra, n_ket)``: the intrinsic dipole
        :math:`X_{ij}(\Delta\mathbf R)` with the origin on the bra site (bohr).
    basis_offsets : list of int
        First global orbital index of every site.
    orbitals_per_site : list of int
        Number of orbitals of every site.
    tau_orbitals : ndarray, shape ``(nawf, 3)``
        Centre of every orbital (Cartesian bohr).
    nawf : int
        Number of PAO orbitals.
    """

    pairs: list
    overlap: list
    dipole: list
    basis_offsets: list
    orbitals_per_site: list
    tau_orbitals: NDArray[np.float64]
    nawf: int


def enumerate_pao_pairs(
    pao_catalog: PAOCatalog,
    a_vectors_cart: NDArray[np.float64],
    *,
    extra_pad: float = 0.0,
    pao_tol: float = 1.0e-4,
) -> list[PAOPair]:
    r"""Enumerate the (bra site, ket site, lattice translation) triples within the orbital cutoffs.

    Parameters
    ----------
    pao_catalog : PAOCatalog
        Loaded by :func:`~PAOFLOW.hamiltonian.nonlocal_velocity.load_pao_orbitals`.
    a_vectors_cart : ndarray, shape ``(3, 3)``
        Cartesian lattice vectors (rows, bohr).
    extra_pad : float, optional
        Padding added to every pair cutoff :math:`r_{\rm bra} + r_{\rm ket}` (bohr).
    pao_tol : float, optional
        Relative tail threshold of
        :func:`~PAOFLOW.hamiltonian.nonlocal_velocity.pao_cutoff_radius`.

    Returns
    -------
    list of PAOPair
        Every ordered pair of sites and every image whose centres are closer than the pair
        cutoff, including the on-site pair ``(I, I, 0)``.  The list is symmetric: with
        ``(I, J, dR)`` it also holds ``(J, I, -dR)``.

    Raises
    ------
    ValueError
        If ``a_vectors_cart`` is not ``(3, 3)``.
    """
    a_cart = np.asarray(a_vectors_cart, dtype=float)
    if a_cart.shape != (3, 3):
        raise ValueError(f'a_vectors_cart must have shape (3, 3); got {a_cart.shape}.')
    cutoffs = [site_pao_cutoff(site, tol=pao_tol) for site in pao_catalog.sites]
    max_pair_cut = 2.0 * (max(cutoffs) if cutoffs else 0.0) + extra_pad
    N1, N2, N3 = _lattice_search_bounds(a_cart, max_pair_cut)

    pairs: list[PAOPair] = []
    images = np.array(
        [
            (n1, n2, n3)
            for n1 in range(-N1, N1 + 1)
            for n2 in range(-N2, N2 + 1)
            for n3 in range(-N3, N3 + 1)
        ],
        dtype=int,
    ).reshape(-1, 3)  # the loop order of the original nested enumeration
    deltaR_all = images @ a_cart  # (nimg, 3)
    taus = np.array([site.tau for site in pao_catalog.sites], dtype=float).reshape(-1, 3)
    cut_arr = np.asarray(cutoffs, dtype=float)
    for bra in range(len(pao_catalog.sites)):
        cut = cut_arr[bra] + cut_arr + extra_pad  # (nket,)
        # (nket, nimg, 3) displacements of every ket image from the bra site
        disp = taus[:, None, :] + deltaR_all[None, :, :] - taus[bra][None, None, :]
        d2 = np.einsum('kid,kid->ki', disp, disp)
        keep = (cut[:, None] > 0.0) & (d2 <= (cut * cut)[:, None])
        for ket, img in np.argwhere(keep):  # ket outer, image inner: the original order
            pairs.append(
                PAOPair(
                    bra_site=int(bra),
                    ket_site=int(ket),
                    deltaR_lattice=(int(images[img, 0]), int(images[img, 1]), int(images[img, 2])),
                    deltaR_cart=deltaR_all[img].copy(),
                    displacement=disp[ket, img].copy(),
                    distance=float(np.sqrt(d2[ket, img])),
                )
            )
    return pairs


def _dipole_bra_channels(l: int) -> tuple[int, ...]:
    """Parity-allowed angular momenta ``l +- 1`` of the dipole-modified bra."""
    return tuple(sorted({abs(l - 1), l + 1}))


def build_position_tables(
    pao_catalog: PAOCatalog,
    pairs: list[PAOPair],
    *,
    q_max: float = 20.0,
    n_q: int = 600,
    include_dipole: bool = True,
) -> PositionTables:
    r"""Two-centre overlap and intrinsic-dipole blocks for every pair.

    Parameters
    ----------
    pao_catalog : PAOCatalog
        Loaded by :func:`~PAOFLOW.hamiltonian.nonlocal_velocity.load_pao_orbitals`.
    pairs : list of PAOPair
        Output of :func:`enumerate_pao_pairs`.
    q_max, n_q : float, int, optional
        Reciprocal-space Simpson grid of the radial Bessel transforms
        (:func:`~PAOFLOW.hamiltonian._two_center.radial_bessel_transform`).
    include_dipole : bool, optional
        ``False`` computes the overlap blocks only (the dipole blocks are zero): the input of
        the Löwdin transformation of the non-local velocity correction, at a third of the cost.

    Returns
    -------
    PositionTables

    Notes
    -----
    For a pair with displacement :math:`\mathbf d = \boldsymbol\tau_j + \Delta\mathbf R -
    \boldsymbol\tau_i` the blocks are

    .. math::

        S_{ij} = \int \varphi_i(\mathbf r)\,\varphi_j(\mathbf r - \mathbf d)\,d^3r,
        \qquad
        X^\alpha_{ij} = \int \varphi_i(\mathbf r)\, r_\alpha\, \varphi_j(\mathbf r - \mathbf d)\,d^3r,

    with the origin on the bra orbital.  The radial Bessel transforms of every channel (and of
    the modified bra :math:`g(r) = r R(r)` at :math:`l \pm 1`) are computed once; every pair is
    then one vectorised evaluation of
    :func:`~PAOFLOW.hamiltonian.two_center_blocks.two_center_pair_blocks` (all channels, all
    :math:`L` and all magnetic indices at once), which is what makes the tables of a 44-orbital
    basis a matter of seconds.
    """
    q_grid = np.linspace(0.0, q_max, n_q)
    bessel_phi: dict = {}
    bessel_bra: dict = {}
    for label, species in pao_catalog.species.items():
        for channel_index, channel in enumerate(species.channels):
            bessel_phi[(label, channel_index)] = radial_bessel_transform(
                species.r, channel.R_radial, channel.l, q_grid
            )
            modified_bra = species.r * channel.R_radial
            for lp in _dipole_bra_channels(channel.l) if include_dipole else ():
                bessel_bra[(label, channel_index, lp)] = radial_bessel_transform(
                    species.r, modified_bra, lp, q_grid
                )

    sites = pao_catalog.sites
    overlap_blocks: list[np.ndarray] = []
    dipole_blocks: list[np.ndarray] = []
    channels_of_site = {}
    for index, site in enumerate(sites):
        bra = [
            (
                channel.l,
                bessel_phi[(site.label, channel_index)],
                {
                    lp: bessel_bra[(site.label, channel_index, lp)]
                    for lp in _dipole_bra_channels(channel.l)
                }
                if include_dipole
                else None,
            )
            for channel_index, channel in enumerate(site.species.channels)
        ]
        channels_of_site[index] = (bra, [(l, j) for l, j, _ in bra])
    for pair in pairs:
        overlap_block, dipole_block = two_center_pair_blocks(
            channels_of_site[pair.bra_site][0],
            channels_of_site[pair.ket_site][1],
            pair.displacement,
            q_grid,
            include_dipole=include_dipole,
        )
        overlap_blocks.append(overlap_block)
        dipole_blocks.append(dipole_block)

    tau_orbitals = np.array([sites[orbital.site_index].tau for orbital in pao_catalog.basis])
    return PositionTables(
        pairs=pairs,
        overlap=overlap_blocks,
        dipole=dipole_blocks,
        basis_offsets=[site.basis_offset for site in sites],
        orbitals_per_site=[len(site.orbitals) for site in sites],
        tau_orbitals=tau_orbitals.reshape(-1, 3),
        nawf=pao_catalog.total_nlm,
    )


def _grouped_blocks(
    tables: PositionTables,
) -> list[tuple[slice, slice, np.ndarray, np.ndarray, np.ndarray]]:
    """Pair blocks grouped by site pair: ``(rows, cols, translations (np, 3), overlap (np, nb, nk),
    dipole (np, 3, nb, nk))`` per group, cached on the tables.

    The Bloch sums are assembled group by group into the ``(nawf, nawf)`` k-space matrices, so the
    memory is that of the blocks themselves and never ``npairs x nawf^2`` (for a 54-atom cell with
    864 orbitals the padded stack of the 24 000 pairs would be 950 GB).
    """
    cached = getattr(tables, '_grouped', None)
    if cached is not None:
        return cached
    groups: dict = {}
    for p, pair in enumerate(tables.pairs):
        groups.setdefault((pair.bra_site, pair.ket_site), []).append(p)
    out = []
    has_dipole = len(tables.dipole) == len(tables.pairs) and len(tables.pairs) > 0
    for (bra, ket), index in groups.items():
        rows = slice(
            tables.basis_offsets[bra], tables.basis_offsets[bra] + tables.orbitals_per_site[bra]
        )
        cols = slice(
            tables.basis_offsets[ket], tables.basis_offsets[ket] + tables.orbitals_per_site[ket]
        )
        translations = np.array([tables.pairs[p].deltaR_cart for p in index], dtype=float).reshape(
            -1, 3
        )
        overlap = np.stack([np.asarray(tables.overlap[p], dtype=float) for p in index])
        dipole = (
            np.stack([np.asarray(tables.dipole[p], dtype=float) for p in index])
            if has_dipole
            else np.zeros((len(index), 3) + overlap.shape[1:])
        )
        out.append((rows, cols, translations, overlap, dipole))
    try:
        tables._grouped = out
    except AttributeError:
        pass
    return out


def _stacked_blocks(tables: PositionTables) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair blocks padded to full ``(nawf, nawf)`` matrices, stacked along the pair axis.

    Kept for small bases and tests; ``npairs x nawf^2`` memory (see :func:`_grouped_blocks`).
    """
    npairs, nawf = len(tables.pairs), tables.nawf
    overlap = np.zeros((npairs, nawf, nawf))
    dipole = np.zeros((npairs, 3, nawf, nawf))
    translations = np.zeros((npairs, 3))
    for p, pair in enumerate(tables.pairs):
        rows = slice(
            tables.basis_offsets[pair.bra_site],
            tables.basis_offsets[pair.bra_site] + tables.orbitals_per_site[pair.bra_site],
        )
        cols = slice(
            tables.basis_offsets[pair.ket_site],
            tables.basis_offsets[pair.ket_site] + tables.orbitals_per_site[pair.ket_site],
        )
        overlap[p, rows, cols] = tables.overlap[p]
        dipole[p, :, rows, cols] = tables.dipole[p]
        translations[p] = pair.deltaR_cart
    return overlap, dipole, translations


def assemble_position_kspace(
    tables: PositionTables,
    k_points_cart: NDArray[np.float64],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    r"""Bloch sums of the overlap, its k-derivative and the intrinsic dipole.

    Parameters
    ----------
    tables : PositionTables
        Output of :func:`build_position_tables`.
    k_points_cart : ndarray, shape ``(nk, 3)``
        k-points in Cartesian inverse bohr (no :math:`2\pi` factor).

    Returns
    -------
    overlap_k : ndarray, shape ``(nk, nawf, nawf)``, complex
        :math:`S(\mathbf k) = \sum_{\Delta\mathbf R} e^{i\mathbf k\cdot\Delta\mathbf R}
        S(\Delta\mathbf R)`.
    overlap_gradient_k : ndarray, shape ``(nk, 3, nawf, nawf)``, complex
        :math:`\partial_{\mathbf k} S(\mathbf k) = \sum_{\Delta\mathbf R} i\,\Delta\mathbf R\,
        e^{i\mathbf k\cdot\Delta\mathbf R} S(\Delta\mathbf R)` (bohr).
    dipole_k : ndarray, shape ``(nk, 3, nawf, nawf)``, complex
        :math:`X(\mathbf k)` (bohr).

    Notes
    -----
    The phase carries the lattice translation only, as the Hamiltonian of
    :func:`~PAOFLOW.elphon.elph_bloch.band_velocities`; the orbital centres enter through
    :math:`\boldsymbol\tau` in :func:`lowdin_dipole_kspace`.  The sums are accumulated site pair by
    site pair from the stored blocks (:func:`_grouped_blocks`), so the memory is the k-space
    matrices only.
    """
    k_points_cart = np.asarray(k_points_cart, dtype=float)
    if k_points_cart.ndim != 2 or k_points_cart.shape[1] != 3:
        raise ValueError('k_points_cart must have shape (nk, 3).')
    nk, nawf = k_points_cart.shape[0], tables.nawf
    overlap_k = np.zeros((nk, nawf, nawf), dtype=complex)
    overlap_gradient_k = np.zeros((nk, 3, nawf, nawf), dtype=complex)
    dipole_k = np.zeros((nk, 3, nawf, nawf), dtype=complex)
    for rows, cols, translations, overlap, dipole in _grouped_blocks(tables):
        phases = np.exp(1j * (k_points_cart @ translations.T))  # (nk, np)
        overlap_k[:, rows, cols] += np.tensordot(phases, overlap, axes=(1, 0))
        dipole_k[:, :, rows, cols] += np.tensordot(phases, dipole, axes=(1, 0))
        gradient_phases = phases[:, :, None] * (1j * translations)[None, :, :]  # (nk, np, 3)
        overlap_gradient_k[:, :, rows, cols] += np.tensordot(gradient_phases, overlap, axes=(1, 0))
    return overlap_k, overlap_gradient_k, dipole_k


def assemble_overlap_kspace(
    tables: PositionTables, k_points_cart: NDArray[np.float64]
) -> NDArray[np.complex128]:
    r"""Bloch overlap :math:`S(\mathbf k) = \sum_{\Delta\mathbf R} e^{i\mathbf k\cdot\Delta\mathbf R} S(\Delta\mathbf R)` alone.

    Parameters
    ----------
    tables : PositionTables
        Output of :func:`build_position_tables` (``include_dipole=False`` is enough).
    k_points_cart : ndarray, shape ``(nk, 3)``
        k-points in Cartesian inverse bohr.

    Returns
    -------
    ndarray, shape ``(nk, nawf, nawf)``, complex
        The input of :func:`~PAOFLOW.hamiltonian.nonlocal_velocity.lowdin_transform`.
    """
    k_points_cart = np.asarray(k_points_cart, dtype=float)
    if k_points_cart.ndim != 2 or k_points_cart.shape[1] != 3:
        raise ValueError('k_points_cart must have shape (nk, 3).')
    nk, nawf = k_points_cart.shape[0], tables.nawf
    overlap_k = np.zeros((nk, nawf, nawf), dtype=complex)
    for rows, cols, translations, overlap, _dipole in _grouped_blocks(tables):
        phases = np.exp(1j * (k_points_cart @ translations.T))
        overlap_k[:, rows, cols] += np.tensordot(phases, overlap, axes=(1, 0))
    return overlap_k


def on_site_dipoles(tables: PositionTables) -> NDArray[np.float64]:
    r"""Intra-atomic dipole matrix :math:`\langle\varphi_i|\mathbf r - \boldsymbol\tau|\varphi_j\rangle`.

    Parameters
    ----------
    tables : PositionTables

    Returns
    -------
    ndarray, shape ``(3, nawf, nawf)``
        The ``(I, I, 0)`` blocks of :attr:`PositionTables.dipole` (bohr); zero between sites.
    """
    dipole = np.zeros((3, tables.nawf, tables.nawf))
    for p, pair in enumerate(tables.pairs):
        if pair.bra_site != pair.ket_site or any(pair.deltaR_lattice):
            continue
        block = slice(
            tables.basis_offsets[pair.bra_site],
            tables.basis_offsets[pair.bra_site] + tables.orbitals_per_site[pair.bra_site],
        )
        dipole[:, block, block] = tables.dipole[p]
    return dipole


#: The ill-conditioning warning of :func:`overlap_sqrt_and_derivative` is shown once, by the first
#: MPI rank (it is a property of the basis, not of the k chunk or of the rank).
_ILL_CONDITIONED_WARNED = False


def _first_rank() -> bool:
    """True on MPI rank 0 and without MPI (``mpi4py`` is read only when already loaded)."""
    mpi = sys.modules.get('mpi4py.MPI')
    if mpi is None or not mpi.Is_initialized() or mpi.Is_finalized():
        return True
    return mpi.COMM_WORLD.Get_rank() == 0


def overlap_sqrt_and_derivative(
    overlap_k: NDArray[np.complex128],
    overlap_gradient_k: NDArray[np.complex128],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    r"""``S^{1/2}``, ``S^{-1/2}`` and :math:`\partial_{\mathbf k} S^{1/2}` from the eigendecomposition.

    Parameters
    ----------
    overlap_k : ndarray, shape ``(nk, nawf, nawf)``, complex
        Hermitian positive-definite overlap :math:`S(\mathbf k)`.
    overlap_gradient_k : ndarray, shape ``(nk, 3, nawf, nawf)``, complex
        :math:`\partial_{\mathbf k} S(\mathbf k)`.

    Returns
    -------
    sqrt_k, inverse_sqrt_k : ndarray, shape ``(nk, nawf, nawf)``, complex
    sqrt_gradient_k : ndarray, shape ``(nk, 3, nawf, nawf)``, complex

    Raises
    ------
    ValueError
        If :math:`S(\mathbf k)` is not positive definite (linearly dependent orbitals).

    Notes
    -----
    With :math:`S = U\Lambda U^\dagger`, the derivative of the matrix square root solves
    :math:`S^{1/2}\,\partial S^{1/2} + \partial S^{1/2}\,S^{1/2} = \partial S`, i.e.

    .. math::

        (U^\dagger\,\partial S^{1/2}\,U)_{ab}
            = \frac{(U^\dagger\,\partial S\,U)_{ab}}{\sqrt{\lambda_a} + \sqrt{\lambda_b}}.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(overlap_k)
    if eigenvalues.min() <= 0.0:
        raise ValueError(
            f'the PAO overlap S(k) is not positive definite (smallest eigenvalue '
            f'{eigenvalues.min():.3e}): linearly dependent orbitals'
        )
    global _ILL_CONDITIONED_WARNED
    ill_conditioned = eigenvalues.min() < 1.0e-4 * eigenvalues.max()
    if ill_conditioned and not _ILL_CONDITIONED_WARNED and _first_rank():
        _ILL_CONDITIONED_WARNED = True
        warnings.warn(
            'the PAO overlap S(k) is ill-conditioned (eigenvalues %.1e .. %.1e): some combinations '
            'of the basis orbitals are nearly linearly dependent, whatever the pseudopotential '
            '(typically diffuse shells, such as the 4S/4P/5S/5P of the extended preset, '
            'overlapping the orbitals of the neighbours in a dense crystal). The Löwdin position '
            'dipoles amplify the quadrature noise of those combinations; the optical response is '
            'usually unaffected (Si, extended basis: eps2 changes by 1.5 %% when the most diffuse '
            'shell is dropped). To check, compare with configuration="standard" or without the '
            'outermost shells. Shown once, by the first MPI rank.'
            % (eigenvalues.min(), eigenvalues.max()),
            RuntimeWarning,
            stacklevel=2,
        )
    sqrt_eigenvalues = np.sqrt(eigenvalues)
    adjoint = np.conj(np.transpose(eigenvectors, (0, 2, 1)))
    sqrt_k = (eigenvectors * sqrt_eigenvalues[:, None, :]) @ adjoint
    inverse_sqrt_k = (eigenvectors / sqrt_eigenvalues[:, None, :]) @ adjoint
    denominator = sqrt_eigenvalues[:, None, :, None] + sqrt_eigenvalues[:, None, None, :]
    rotated_gradient = adjoint[:, None] @ overlap_gradient_k @ eigenvectors[:, None]
    sqrt_gradient_k = eigenvectors[:, None] @ (rotated_gradient / denominator) @ adjoint[:, None]
    return sqrt_k, inverse_sqrt_k, sqrt_gradient_k


def lowdin_dipole_kspace(
    overlap_k: NDArray[np.complex128],
    overlap_gradient_k: NDArray[np.complex128],
    dipole_k: NDArray[np.complex128],
    tau_orbitals: NDArray[np.float64],
    *,
    level: str = 'full',
    on_site: NDArray[np.float64] | None = None,
) -> NDArray[np.complex128]:
    r"""Position dipoles :math:`\mathbf d(\mathbf k)` of the Löwdin-orthonormal PAO basis.

    Parameters
    ----------
    overlap_k, overlap_gradient_k, dipole_k : ndarray
        Output of :func:`assemble_position_kspace`.
    tau_orbitals : ndarray, shape ``(nawf, 3)``
        Orbital centres (Cartesian bohr).
    level : {'full', 'intra-atomic'}, optional
        ``'full'``: the Löwdin formula of the module docstring.  ``'intra-atomic'``: the
        on-site blocks ``on_site`` alone (:math:`S \equiv 1`).
    on_site : ndarray, shape ``(3, nawf, nawf)``, optional
        :func:`on_site_dipoles`; required for ``level='intra-atomic'``.

    Returns
    -------
    ndarray, shape ``(nk, 3, nawf, nawf)``, complex
        :math:`\mathbf d(\mathbf k)` (bohr), Hermitian at every k up to the quadrature
        accuracy of the tables.

    Raises
    ------
    ValueError
        For an unknown ``level`` or a missing ``on_site`` with ``'intra-atomic'``.
    """
    if level not in DIPOLE_LEVELS:
        raise ValueError(f'level must be one of {DIPOLE_LEVELS}, got {level!r}')
    nk = overlap_k.shape[0]
    if level == 'intra-atomic':
        if on_site is None:
            raise ValueError("level='intra-atomic' needs the on_site dipoles")
        return np.broadcast_to(on_site.astype(complex), (nk,) + on_site.shape).copy()

    sqrt_k, inverse_sqrt_k, sqrt_gradient_k = overlap_sqrt_and_derivative(
        overlap_k, overlap_gradient_k
    )
    tau = np.asarray(tau_orbitals, dtype=float)
    dipole = np.empty_like(dipole_k)
    for alpha in range(3):
        # S^{-1/2} X S^{-1/2}
        term_dipole = inverse_sqrt_k @ dipole_k[:, alpha] @ inverse_sqrt_k
        # S^{-1/2} tau S^{1/2} - tau  (tau diagonal: scale the columns of S^{-1/2})
        term_centres = (inverse_sqrt_k * tau[None, None, :, alpha]) @ sqrt_k
        term_centres[:, np.arange(tau.shape[0]), np.arange(tau.shape[0])] -= tau[None, :, alpha]
        # i S^{-1/2} d_k S^{1/2}
        term_gradient = 1j * (inverse_sqrt_k @ sqrt_gradient_k[:, alpha])
        dipole[:, alpha] = term_dipole + term_centres + term_gradient
    return dipole


def hermiticity_residual(dipole_k: NDArray[np.complex128]) -> float:
    """Largest ``|d - d^dagger|`` over k and Cartesian components (bohr)."""
    return float(np.abs(dipole_k - np.conj(np.transpose(dipole_k, (0, 1, 3, 2)))).max())


def dipole_velocity_term(
    hamiltonian_k: NDArray[np.complex128],
    dipole_k: NDArray[np.complex128],
) -> NDArray[np.complex128]:
    r"""The velocity term :math:`i[H(\mathbf k), \mathbf d(\mathbf k)]` in the orbital basis.

    Parameters
    ----------
    hamiltonian_k : ndarray, shape ``(nk, nawf, nawf)``, complex
        :math:`H(\mathbf k)` (any energy unit).
    dipole_k : ndarray, shape ``(nk, 3, nawf, nawf)``, complex
        :math:`\mathbf d(\mathbf k)` (bohr).

    Returns
    -------
    ndarray, shape ``(nk, 3, nawf, nawf)``, complex
        :math:`i(H\mathbf d - \mathbf d H)` in (energy unit) bohr; in the band basis
        :math:`i(\varepsilon_n - \varepsilon_m)\,d_{nm}`, zero on the diagonal.
    """
    hamiltonian = hamiltonian_k[:, None]
    return 1j * (hamiltonian @ dipole_k - dipole_k @ hamiltonian)


def tesseral_signs(pao_catalog: PAOCatalog) -> NDArray[np.float64]:
    """Sign of every PAOFLOW orbital with respect to the orbitals of the tables.

    Alias of :func:`~PAOFLOW.hamiltonian.nonlocal_velocity.pao_orbital_signs`, where the
    convention :math:`(-1)^l (-1)^{|m| \\bmod 2}` is documented.
    """
    return pao_orbital_signs(pao_catalog)


# --------------------------------------------------------------------------- PAW augmentation
@dataclass
class ProjectorAugmentation:
    r"""PAW augmentation of the overlap and position matrices of the PAO Bloch basis.

    With the projectors :math:`\tilde p^a_i` and the partial waves :math:`\phi^a_i`,
    :math:`\tilde\phi^a_i` of the PAW datasets, a local operator between the all-electron
    counterparts of two pseudo functions is
    :math:`\langle\tilde f|A|\tilde g\rangle + \sum_{a,ij}\langle\tilde f|\tilde p^a_i\rangle
    [\langle\phi^a_i|A|\phi^a_j\rangle - \langle\tilde\phi^a_i|A|\tilde\phi^a_j\rangle]
    \langle\tilde p^a_j|\tilde g\rangle`. For :math:`A = 1` the bracket is :math:`q^a_{ij}`
    (``PP_Q``); for :math:`A = \mathbf r - \boldsymbol\tau_a` it is the dipole of the partial
    waves, a radial integral of :math:`(\phi_i\phi_j - \tilde\phi_i\tilde\phi_j)\,r` times the
    angular factor :math:`\langle Y_{l_i m_i}|\hat r_\alpha|Y_{l_j m_j}\rangle`.

    Attributes
    ----------
    atoms : list of int
        Atom index of every projector block.
    tau_atoms : ndarray ``(nat, 3)``
        Atom positions (Cartesian bohr).
    q_blocks, dipole_blocks : list of ndarray
        ``q^a`` ``(np_a, np_a)`` and ``Delta r^a`` ``(3, np_a, np_a)`` with the magnetic index
        resolved (QE order inside every channel), per atom.
    overlaps : list of tuple
        ``(atom, site, deltaR_cart, block)``: :math:`\langle\tilde p^a_i|\tilde\varphi_\mu
        (\boldsymbol\tau_\mu + \Delta\mathbf R)\rangle`, ``block`` of shape ``(np_a, n_site)``.
    basis_offsets, orbitals_per_site, nawf : as in :class:`PositionTables`.
    """

    atoms: list
    tau_atoms: NDArray[np.float64]
    q_blocks: list
    dipole_blocks: list
    overlaps: list
    basis_offsets: list
    orbitals_per_site: list
    nawf: int


def partial_wave_dipole_radial(upf) -> NDArray[np.float64]:
    r"""Radial dipole integrals of the PAW partial waves, :math:`\int (u_i u_j - \tilde u_i \tilde u_j)\, r\, dr`.

    Parameters
    ----------
    upf : UPF
        A PAW dataset with ``PP_FULL_WFC`` (:attr:`aewfc`, :attr:`pswfc_partial`).

    Returns
    -------
    ndarray ``(nbeta, nbeta)``
        Bohr; zero beyond the projector cutoff by construction (the partial waves coincide).
    """
    from ..elphon.pseudopotential_terms import qe_simpson

    nb = len(upf.beta)
    out = np.zeros((nb, nb))
    for i in range(nb):
        for j in range(nb):
            n = max(
                int(upf.beta[i].get('cutoff_index') or upf.r.size),
                int(upf.beta[j].get('cutoff_index') or upf.r.size),
            )
            n = min(n, upf.r.size)
            diff = (
                upf.aewfc[i][:n] * upf.aewfc[j][:n]
                - upf.pswfc_partial[i][:n] * upf.pswfc_partial[j][:n]
            ) * upf.r[:n]
            out[i, j] = qe_simpson(diff, upf.rab[:n])
    return out


@cache
def _angular_dipole(l_i: int, l_j: int) -> NDArray[np.float64]:
    r"""``<Y_{l_i m}|r_hat_alpha|Y_{l_j m'}>`` as ``(3, 2l_i+1, 2l_j+1)`` in QE magnetic order."""
    dirs, weights, ylm = _SPHERE_DIRS, _SPHERE_WEIGHTS, _SPHERE_YLM
    out = np.zeros((3, 2 * l_i + 1, 2 * l_j + 1))
    for a, m_i in enumerate(range(-l_i, l_i + 1)):
        for b, m_j in enumerate(range(-l_j, l_j + 1)):
            prod = weights * ylm[(l_i, m_i)] * ylm[(l_j, m_j)]
            out[:, a, b] = prod @ dirs
    rows, cols = qe_order(l_i), qe_order(l_j)
    return out[:, rows][:, :, cols]


def build_projector_augmentation(
    data_controller,
    pao_catalog: PAOCatalog,
    *,
    q_max: float = 20.0,
    n_q: int = 600,
    pao_tol: float = 1.0e-4,
) -> ProjectorAugmentation | None:
    r"""The PAW augmentation of the PAO overlap and position matrices, or ``None`` without PAW.

    Parameters
    ----------
    data_controller : DataController
        ``arrays['species']``, ``arrays['atoms']``, ``arrays['tau']`` (bohr), ``attr['fpath']``
        (and ``attr['potcar_dir']`` for VASP: the partial waves and projectors then come from
        the POTCAR datasets, :mod:`PAOFLOW.inputs.pseudopotentials`).
    pao_catalog : PAOCatalog
        The PAO orbitals (:func:`~PAOFLOW.hamiltonian.nonlocal_velocity.load_pao_orbitals`).
    q_max, n_q, pao_tol : optional
        As in :func:`build_position_tables` / :func:`enumerate_pao_pairs`.

    Returns
    -------
    ProjectorAugmentation or None
        ``None`` when no species carries augmentation charges. Ultrasoft datasets without
        partial waves (``PP_FULL_WFC``) are skipped with a warning: their overlap augmentation
        ``q_ij`` is applied, their dipole augmentation is not available.
    """
    from ..inputs.pseudopotentials import load_pseudopotentials

    arrays, attributes = data_controller.data_dicts()
    species_upf = load_pseudopotentials(data_controller)
    augmented = {
        name
        for name, upf in species_upf.items()
        if getattr(upf, 'ptype', 'NC') != 'NC' or getattr(upf, 'has_augmentation', False)
    }
    if not augmented:
        return None
    q_grid = np.linspace(0.0, q_max, n_q)
    per_species = {}
    for name in augmented:
        upf = species_upf[name]
        if upf.qqq is None:
            continue
        betas = [(int(b['l']), np.asarray(b['wfc'], dtype=float)) for b in upf.beta]
        if upf.aewfc is None:
            warnings.warn(
                '%s: no PAW partial waves (PP_FULL_WFC) in the UPF, the position dipoles are '
                'augmented for the overlap only' % name,
                RuntimeWarning,
                stacklevel=2,
            )
            radial_dipole = np.zeros((len(betas), len(betas)))
        else:
            radial_dipole = partial_wave_dipole_radial(upf)
        # m-resolved q and Delta r, channel-major with QE magnetic order
        sizes = [2 * l + 1 for l, _ in betas]
        offsets = np.concatenate([[0], np.cumsum(sizes)])
        nproj = int(offsets[-1])
        q_block = np.zeros((nproj, nproj))
        d_block = np.zeros((3, nproj, nproj))
        for i, (l_i, _) in enumerate(betas):
            for j, (l_j, _) in enumerate(betas):
                si, sj = slice(offsets[i], offsets[i + 1]), slice(offsets[j], offsets[j + 1])
                if l_i == l_j:
                    q_block[si, sj] = upf.qqq[i, j] * np.eye(2 * l_i + 1)
                if abs(l_i - l_j) == 1 and radial_dipole[i, j] != 0.0:
                    d_block[:, si, sj] = radial_dipole[i, j] * _angular_dipole(l_i, l_j)
        cutoff = max(
            float(b['cutoff_radius'])
            if b.get('cutoff_radius')
            else float(upf.r[min(int(b['cutoff_index'] or upf.r.size), upf.r.size) - 1])
            for b in upf.beta
        )
        channels = []
        for l, u in betas:
            radial = np.zeros_like(u)
            radial[1:] = u[1:] / upf.r[1:]
            radial[0] = radial[1]
            channels.append((l, radial_bessel_transform(upf.r, radial, l, q_grid)))
        per_species[name] = (q_block, d_block, channels, cutoff)
    if not per_species:
        return None
    # Bessel transforms of the PAO channels of every species
    bessel_phi = {}
    for label, species in pao_catalog.species.items():
        for channel_index, channel in enumerate(species.channels):
            bessel_phi[(label, channel_index)] = radial_bessel_transform(
                species.r, channel.R_radial, channel.l, q_grid
            )
    sites = pao_catalog.sites
    site_cutoffs = [site_pao_cutoff(site, tol=pao_tol) for site in sites]
    a_cart = np.asarray(arrays['a_vectors'], dtype=float) * float(attributes['alat'])
    tau_atoms = np.asarray(arrays['tau'], dtype=float)
    atoms, q_blocks, d_blocks, overlaps = [], [], [], []
    for atom_index, name in enumerate(arrays['atoms']):
        if name not in per_species:
            continue
        q_block, d_block, proj_channels, cutoff = per_species[name]
        atoms.append(atom_index)
        q_blocks.append(q_block)
        d_blocks.append(d_block)
        bra = [(l, j, None) for l, j in proj_channels]
        for site_index, site in enumerate(sites):
            ket = [
                (channel.l, bessel_phi[(site.label, channel_index)])
                for channel_index, channel in enumerate(site.species.channels)
            ]
            reach = cutoff + site_cutoffs[site_index]
            N1, N2, N3 = _lattice_search_bounds(a_cart, reach)
            for n1 in range(-N1, N1 + 1):
                for n2 in range(-N2, N2 + 1):
                    for n3 in range(-N3, N3 + 1):
                        deltaR = n1 * a_cart[0] + n2 * a_cart[1] + n3 * a_cart[2]
                        displacement = site.tau + deltaR - tau_atoms[atom_index]
                        if float(displacement @ displacement) > reach * reach:
                            continue
                        block, _ = two_center_pair_blocks(
                            bra, ket, displacement, q_grid, include_dipole=False
                        )
                        overlaps.append((len(atoms) - 1, site_index, deltaR.copy(), block))
    return ProjectorAugmentation(
        atoms=atoms,
        tau_atoms=tau_atoms,
        q_blocks=q_blocks,
        dipole_blocks=d_blocks,
        overlaps=overlaps,
        basis_offsets=[site.basis_offset for site in sites],
        orbitals_per_site=[len(site.orbitals) for site in sites],
        nawf=pao_catalog.total_nlm,
    )


def augmentation_kspace(
    aug: ProjectorAugmentation,
    k_points_cart: NDArray[np.float64],
    tau_orbitals: NDArray[np.float64],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.complex128]]:
    r"""PAW corrections to ``S(k)``, ``d_k S(k)`` and ``X(k)`` of :func:`assemble_position_kspace`.

    Parameters
    ----------
    aug : ProjectorAugmentation
    k_points_cart : ndarray ``(nk, 3)``
        Cartesian inverse bohr (no :math:`2\pi`).
    tau_orbitals : ndarray ``(nawf, 3)``
        Orbital centres (bohr), the bra origin of :math:`X`.

    Returns
    -------
    overlap, overlap_gradient, dipole : ndarray
        ``(nk, nawf, nawf)``, ``(nk, 3, nawf, nawf)``, ``(nk, 3, nawf, nawf)``: with
        :math:`B^a(\mathbf k) = \sum_{\Delta\mathbf R} e^{i\mathbf k\cdot\Delta\mathbf R}
        \langle\tilde p^a|\tilde\varphi(\Delta\mathbf R)\rangle`,
        :math:`\Delta S = \sum_a B^{a\dagger} q^a B^a`, its k-gradient, and
        :math:`\Delta X_\alpha = \sum_a B^{a\dagger}(\Delta r^a_\alpha + \tau_{a\alpha} q^a)B^a
        - \tau_{\mu\alpha}\Delta S_{\mu\nu}` (origin on the bra orbital).
    """
    k = np.asarray(k_points_cart, dtype=float)
    nk, nawf = k.shape[0], aug.nawf
    tau = np.asarray(tau_orbitals, dtype=float)
    dS = np.zeros((nk, nawf, nawf), dtype=complex)
    dS_grad = np.zeros((nk, 3, nawf, nawf), dtype=complex)
    dX = np.zeros((nk, 3, nawf, nawf), dtype=complex)
    for ia, atom_index in enumerate(aug.atoms):
        nproj = aug.q_blocks[ia].shape[0]
        B = np.zeros((nk, nproj, nawf), dtype=complex)
        dB = np.zeros((nk, 3, nproj, nawf), dtype=complex)
        for ja, site_index, deltaR, block in aug.overlaps:
            if ja != ia:
                continue
            phase = np.exp(1j * (k @ deltaR))  # (nk,)
            start = aug.basis_offsets[site_index]
            stop = start + aug.orbitals_per_site[site_index]
            B[:, :, start:stop] += phase[:, None, None] * block[None]
            dB[:, :, :, start:stop] += (phase[:, None] * (1j * deltaR)[None, :])[
                :, :, None, None
            ] * block[None, None]
        Bh = np.conj(np.transpose(B, (0, 2, 1)))
        q = aug.q_blocks[ia]
        dS += Bh @ q @ B
        for alpha in range(3):
            dBh = np.conj(np.transpose(dB[:, alpha], (0, 2, 1)))
            dS_grad[:, alpha] += dBh @ q @ B + Bh @ q @ dB[:, alpha]
            op = aug.dipole_blocks[ia][alpha] + aug.tau_atoms[atom_index, alpha] * q
            dX[:, alpha] += Bh @ op @ B
    dX -= tau.T[None, :, :, None] * dS[:, None, :, :]
    return dS, dS_grad, dX


def relativistic_parity(pao_catalog) -> NDArray[np.float64]:
    r""":math:`(-1)^l` of every orbital of the relativistic :math:`(j, m_j)` basis.

    Parameters
    ----------
    pao_catalog : PAOCatalog

    Returns
    -------
    ndarray, shape ``(2 nawf,)``
        The phase between the scalar tables rotated to :math:`(j, m_j)` and the orbitals of the
        relativistic ``HRs`` (``assign_jm`` order), as :func:`relativistic_dipoles` applies it.
    """
    from .nonlocal_velocity import _pao_jm_channel_info

    parity = np.ones(2 * pao_catalog.total_nlm)
    for site in pao_catalog.sites:
        for l_p, _col0, n_m, rel_col0 in _pao_jm_channel_info(site):
            parity[rel_col0 : rel_col0 + 2 * n_m] = (-1.0) ** l_p
    return parity


def relativistic_dipoles(dipole: NDArray[np.complex128], pao_catalog) -> NDArray[np.complex128]:
    r"""Scalar PAO dipoles (no orbital signs) in the relativistic :math:`(j, m_j)` basis of a spin-orbit run.

    Parameters
    ----------
    dipole : ndarray ``(nk, 3, n, n)``
        :math:`\mathbf d(\mathbf k)` of the scalar PAO orbitals, before :func:`tesseral_signs`.
    pao_catalog : PAOCatalog

    Returns
    -------
    ndarray ``(nk, 3, 2n, 2n)``
        The spin-doubled operator rotated with
        :func:`~PAOFLOW.hamiltonian.nonlocal_velocity.scalar_to_jm_matrix` (the odd-``|m|`` sign is
        inside the shell transform) and :math:`(-1)^l` per channel on both indices: the basis of
        the relativistic ``HRs`` (``assign_jm`` order).
    """
    from .nonlocal_velocity import scalar_to_jm_matrix

    parity = relativistic_parity(pao_catalog)
    rotated = np.stack(
        [scalar_to_jm_matrix(dipole[:, alpha], pao_catalog) for alpha in range(3)], axis=1
    )
    return rotated * parity[None, None, :, None] * parity[None, None, None, :]


def _j_radial_mismatch(arrays: dict) -> tuple[float, str]:
    """Largest 1 - <R_{l-1/2}|R_{l+1/2}> over the j-split shells of ``arrays['atomic_basis']``."""
    groups: dict[tuple, list] = {}
    for record in arrays.get('atomic_basis') or []:
        if int(record.get('l', 0)) > 0:
            groups.setdefault((record['atom'], record['label'], int(record['l'])), []).append(
                record
            )
    worst, where = 0.0, ''
    for key, records in groups.items():
        first, last = records[0], records[-1]
        if first['wfc'] is last['wfc'] or len(first['wfc']) != len(last['wfc']):
            continue
        r = np.asarray(first['r'], dtype=float)
        a, b = np.asarray(first['wfc'], dtype=float), np.asarray(last['wfc'], dtype=float)
        norm = np.sqrt(np.trapezoid(a * a, r) * np.trapezoid(b * b, r))
        if norm > 0.0:
            mismatch = 1.0 - abs(np.trapezoid(a * b, r)) / norm
            if mismatch > worst:
                worst, where = float(mismatch), f'{key[0]} {key[1]}'
    return worst, where


def position_dipole_operator(
    data_controller,
    bg: NDArray[np.float64],
    alat: float,
    *,
    level: str = 'full',
    q_max: float = 20.0,
    n_q: int = 600,
    pao_tol: float = 1.0e-4,
    extra_pad: float = 0.0,
    augmentation: bool | str = 'auto',
) -> Callable[[NDArray[np.float64]], NDArray[np.complex128]]:
    r"""Position dipoles of the PAO basis at arbitrary k, in PAOFLOW's orbital conventions.

    Parameters
    ----------
    data_controller : DataController
        PAOFLOW data after ``projections`` (PAO basis, species, UPF files, ``a_vectors``).
    bg : ndarray, shape ``(3, 3)``
        Reciprocal lattice vectors (rows, :math:`2\pi/a` units).
    alat : float
        Lattice parameter (bohr).
    level : {'full', 'intra-atomic'}, optional
        See :func:`lowdin_dipole_kspace`.
    q_max, n_q, pao_tol, extra_pad : optional
        Table parameters of :func:`build_position_tables` and :func:`enumerate_pao_pairs`.
    augmentation : {'auto', True, False}, optional
        PAW augmentation of the overlap and of the position matrix
        (:class:`ProjectorAugmentation`): the PAO orbitals are pseudo functions whose
        all-electron counterparts carry the partial-wave corrections inside the augmentation
        spheres. ``'auto'`` applies it when a species is ultrasoft / PAW (the ``level='full'``
        Löwdin formula only); ``False`` gives the plain tables.

    Returns
    -------
    callable
        ``K_cryst (nk, 3) -> (nk, 3, nawf, nawf)``: :math:`\mathbf d(\mathbf k)` in bohr, the
        ``position_dipoles`` input of :func:`~PAOFLOW.elphon.elph_bloch.band_velocities`.

    Raises
    ------
    NotImplementedError
        For a fully relativistic run with ultrasoft / PAW species (the augmentation of the
        dipoles has no spinor version).

    Notes
    -----
    The tables are built once; every call Fourier-sums them at the requested k (folded to
    ``[-0.5, 0.5)``), applies the Löwdin formula, symmetrises the result
    (:math:`(\mathbf d + \mathbf d^\dagger)/2` removes the quadrature noise) and restores
    PAOFLOW's tesseral signs on both orbital indices (:func:`tesseral_signs`).

    Spin-orbit runs (13 Nov 2026): fully relativistic bases get the scalar operator rotated to the
    :math:`(j, m_j)` basis (:func:`relativistic_dipoles`, as :func:`position_dipoles_on_grid`),
    ad-hoc spin-orbit the spin-diagonal doubling. The radial functions are one per shell and
    :math:`l`: with j-resolved tables both :math:`j = l \pm 1/2` use the :math:`j = l - 1/2` one,
    exact when they coincide; the largest mismatch is printed when it exceeds :math:`10^{-3}`.
    """
    arrays, attributes = data_controller.data_dicts()
    spin_orbit = bool(attributes.get('dftSO', False))
    fully_relativistic = spin_orbit and not bool(attributes.get('adhoc_SO', False))
    if level not in DIPOLE_LEVELS:
        raise ValueError(f'level must be one of {DIPOLE_LEVELS}, got {level!r}')
    pao_catalog = load_pao_orbitals(data_controller)
    a_cart = np.asarray(arrays['a_vectors'], dtype=float) * float(alat)
    pairs = enumerate_pao_pairs(pao_catalog, a_cart, extra_pad=extra_pad, pao_tol=pao_tol)
    tables = build_position_tables(pao_catalog, pairs, q_max=q_max, n_q=n_q)
    on_site = on_site_dipoles(tables)
    signs = tesseral_signs(pao_catalog)
    sign_matrix = signs[:, None] * signs[None, :]
    bg = np.asarray(bg, dtype=float)
    aug = None
    if augmentation and level == 'full':
        aug = build_projector_augmentation(
            data_controller, pao_catalog, q_max=q_max, n_q=n_q, pao_tol=pao_tol
        )
    if fully_relativistic and aug is not None:
        raise NotImplementedError(
            'position dipoles with spin-orbit coupling: the ultrasoft / PAW augmentation has no '
            'spinor version (norm-conserving pseudopotentials only)'
        )
    if fully_relativistic:
        mismatch, shell = _j_radial_mismatch(arrays)
        if mismatch > 1.0e-3 and _first_rank():
            print(
                'WARNING: position dipoles use one radial function per shell; the j = l -+ 1/2 '
                f'tables of {shell} differ by 1 - overlap = {mismatch:.1e}'
            )

    def dipoles(k_cryst: NDArray[np.float64]) -> NDArray[np.complex128]:
        folded = k_cryst - np.floor(k_cryst + 0.5)
        k_cart = (folded @ bg) * (2.0 * np.pi / float(alat))
        overlap_k, overlap_gradient_k, dipole_k = assemble_position_kspace(tables, k_cart)
        if aug is not None:
            d_overlap, d_gradient, d_dipole = augmentation_kspace(aug, k_cart, tables.tau_orbitals)
            overlap_k = overlap_k + d_overlap
            overlap_gradient_k = overlap_gradient_k + d_gradient
            dipole_k = dipole_k + d_dipole
        dipole = lowdin_dipole_kspace(
            overlap_k,
            overlap_gradient_k,
            dipole_k,
            tables.tau_orbitals,
            level=level,
            on_site=on_site,
        )
        dipole = 0.5 * (dipole + np.conj(np.transpose(dipole, (0, 1, 3, 2))))
        if fully_relativistic:
            return relativistic_dipoles(dipole, pao_catalog)
        dipole = dipole * sign_matrix
        if spin_orbit:  # ad-hoc spin-orbit: [up; down] blocks
            n = pao_catalog.total_nlm
            doubled = np.zeros(dipole.shape[:2] + (2 * n, 2 * n), dtype=complex)
            doubled[:, :, :n, :n] = dipole
            doubled[:, :, n:, n:] = dipole
            return doubled
        return dipole

    return dipoles


def position_dipoles_on_grid(
    data_controller,
    kgrid_2pi_alat: NDArray[np.float64],
    *,
    level: str = 'full',
    q_max: float = 20.0,
    n_q: int = 600,
    pao_tol: float = 1.0e-3,
) -> NDArray[np.complex128]:
    r"""Position dipoles :math:`\mathbf d(\mathbf k)` on PAOFLOW's k-grid, in the basis of ``dHksp``.

    Parameters
    ----------
    data_controller : DataController
        PAOFLOW data after ``projections`` (PAO basis, species, UPF files, ``a_vectors``,
        ``alat``, ``dftSO``, ``adhoc_SO``).  The tables are cached under
        ``'_PD_tables'`` / ``'_PD_on_site'`` so repeated calls (MPI slices) are cheap.
    kgrid_2pi_alat : ndarray, shape ``(3, nk)`` or ``(nk, 3)``
        Cartesian k-points in units of :math:`2\pi/a` (PAOFLOW's ``arrays['kgrid']``). A first
        axis of length 3 is read as ``(3, nk)``, also for ``nk = 3``.
    level : {'full', 'intra-atomic'}, optional
        See :func:`lowdin_dipole_kspace`.
    q_max, n_q, pao_tol : optional
        Table parameters (:func:`build_position_tables`, :func:`enumerate_pao_pairs`).

    Returns
    -------
    ndarray, shape ``(nk, 3, n, n)``, complex
        :math:`\mathbf d(\mathbf k)` in bohr with PAOFLOW's orbital signs, Hermitian; ``n`` is
        ``nawf`` for scalar runs, ``2 nawf`` for fully relativistic ones (the scalar matrix
        rotated to the ``(j, m_j)`` basis of ``dHksp`` with
        :func:`~PAOFLOW.hamiltonian.nonlocal_velocity.scalar_to_jm_matrix`) and for the
        ad-hoc spin-orbit path (block-diagonal in spin).

    Notes
    -----
    The input of :func:`inject_dipole_velocity_into_dHksp`; the k-grid layout is the caller's
    (global, or the rank's slice under MPI, as in
    :meth:`PAOFLOW.PAOFLOW.position_dipole_correction`).
    """
    from .nonlocal_velocity import _kgrid_to_cart

    arrays, attributes = data_controller.data_dicts()
    if level not in DIPOLE_LEVELS:
        raise ValueError(f'level must be one of {DIPOLE_LEVELS}, got {level!r}')
    alat = float(attributes['alat'])
    if '_PD_tables' not in arrays:
        pao_catalog = arrays.get('_NL_pao_catalog') or load_pao_orbitals(data_controller)
        arrays['_NL_pao_catalog'] = pao_catalog
        a_cart = np.asarray(arrays['a_vectors'], dtype=float) * alat
        pairs = enumerate_pao_pairs(pao_catalog, a_cart, pao_tol=pao_tol)
        arrays['_PD_tables'] = build_position_tables(pao_catalog, pairs, q_max=q_max, n_q=n_q)
        arrays['_PD_on_site'] = on_site_dipoles(arrays['_PD_tables'])
    pao_catalog, tables, on_site = (
        arrays['_NL_pao_catalog'],
        arrays['_PD_tables'],
        arrays['_PD_on_site'],
    )
    k_cart = _kgrid_to_cart(kgrid_2pi_alat, alat)
    # blocks of k keep the Bloch sums and the Loewdin temporaries, ~16 complex (nawf, nawf)
    # per k, within about 1 GB
    kblock = max(1, int(1.0e9 // (16 * 16 * tables.nawf**2)))
    dipole = np.empty((k_cart.shape[0], 3, tables.nawf, tables.nawf), dtype=complex)
    for start in range(0, k_cart.shape[0], kblock):
        overlap_k, overlap_gradient_k, dipole_k = assemble_position_kspace(
            tables, k_cart[start : start + kblock]
        )
        dipole[start : start + kblock] = lowdin_dipole_kspace(
            overlap_k,
            overlap_gradient_k,
            dipole_k,
            tables.tau_orbitals,
            level=level,
            on_site=on_site,
        )
    dipole = 0.5 * (dipole + np.conj(np.transpose(dipole, (0, 1, 3, 2))))
    return to_paoflow_orbital_basis(dipole, pao_catalog, attributes)


#: The pairs ``(i, j)`` of the three components of :math:`\nabla_{\mathbf k}\times\mathbf d`:
#: component ``c`` is :math:`\partial_{k_i} d_j - \partial_{k_j} d_i` (x = (y, z), y = (z, x),
#: z = (x, y)).
CURL_COMPONENTS = ((1, 2), (2, 0), (0, 1))

#: Step of the central differences of :func:`position_dipole_curl` (1/bohr). The validation
#: (``validation/dipoles_window_MoS2_2026-12-15``) found 1e-4 and 3e-4 identical to the digits shown.
CURL_STEP = 1.0e-4


def curl_component(i: int, j: int) -> tuple[int, float]:
    r"""Component of :data:`CURL_COMPONENTS` and sign that give :math:`\partial_i d_j - \partial_j d_i`.

    Parameters
    ----------
    i, j : int
        Cartesian directions, ``i != j``.

    Returns
    -------
    component : int
        Index into the curl array (0, 1, 2 for x, y, z).
    sign : float
        ``+1`` for the cyclic order of ``(i, j)``, ``-1`` for the other one.

    Raises
    ------
    ValueError
        ``i == j`` (the antisymmetric derivative vanishes).
    """
    if i == j:
        raise ValueError('the curl has no component with i == j')
    for component, pair in enumerate(CURL_COMPONENTS):
        if pair == (i, j):
            return component, 1.0
        if pair == (j, i):
            return component, -1.0
    raise ValueError(f'directions must be 0, 1 or 2; got {(i, j)}')


def position_dipole_curl(
    data_controller,
    kgrid_2pi_alat: NDArray[np.float64],
    *,
    step: float = CURL_STEP,
    level: str = 'full',
    q_max: float = 20.0,
    n_q: int = 600,
    pao_tol: float = 1.0e-3,
) -> NDArray[np.complex128]:
    r"""Curl of the position dipoles, :math:`\nabla_{\mathbf k}\times\mathbf d(\mathbf k)`, by central
    differences of :func:`position_dipoles_on_grid`.

    Parameters
    ----------
    data_controller : DataController
        As :func:`position_dipoles_on_grid`.
    kgrid_2pi_alat : ndarray, shape ``(3, nk)`` or ``(nk, 3)``
        Cartesian k-points in units of :math:`2\pi/a`, read as :func:`position_dipoles_on_grid`
        reads them.
    step : float, optional
        :math:`\delta` of the differences (1/bohr).
    level, q_max, n_q, pao_tol : optional
        As :func:`position_dipoles_on_grid`; the values of the dipoles in the velocity.

    Returns
    -------
    ndarray, shape ``(nk, 3, n, n)``, complex
        Component ``c`` is :math:`\partial_{k_i} d_j - \partial_{k_j} d_i` (bohr\ :sup:`2`,
        :math:`k` Cartesian in 1/bohr), ``(i, j)`` from :data:`CURL_COMPONENTS`; Hermitian, in the
        orbital basis of ``dHksp``.

    Notes
    -----
    .. math::

        \partial_{k_a}\mathbf d(\mathbf k) \simeq
            \frac{\mathbf d(\mathbf k + \delta\hat{\mathbf e}_a)
                  - \mathbf d(\mathbf k - \delta\hat{\mathbf e}_a)}{2\delta},

    six builds of the dipoles per k-point. The input of the derivative form of the Berry
    curvature (:func:`~PAOFLOW.response.kubo_kernels.position_curvature_correction`).
    """
    attributes = data_controller.data_attributes
    kgrid = np.asarray(kgrid_2pi_alat, dtype=float)
    if kgrid.ndim != 2 or 3 not in kgrid.shape:
        raise ValueError(f'kgrid_2pi_alat must have shape (3, nk) or (nk, 3); got {kgrid.shape}')
    if kgrid.shape[0] != 3:
        kgrid = kgrid.T
    params = dict(level=level, q_max=q_max, n_q=n_q, pao_tol=pao_tol)
    shift = step * float(attributes['alat']) / (2.0 * np.pi)  # 1/bohr -> 2 pi / alat
    nk = kgrid.shape[1]
    # blocks of k: the two shifted builds and their difference, within about 1 GB
    n_guess = 2 * int(attributes.get('nawf', 1))  # at most the spin-doubled basis
    kblock = max(1, int(1.0e9 // (3 * 3 * 16 * n_guess**2)))
    curl = None
    for start in range(0, nk, kblock):
        block = kgrid[:, start : start + kblock]
        for axis in range(3):
            offset = np.zeros((3, 1))
            offset[axis] = shift
            derivative = position_dipoles_on_grid(data_controller, block + offset, **params)
            derivative -= position_dipoles_on_grid(data_controller, block - offset, **params)
            derivative /= 2.0 * step
            if curl is None:
                curl = np.zeros((nk,) + derivative.shape[1:], dtype=complex)
            for component, (i, j) in enumerate(CURL_COMPONENTS):
                if i == axis:
                    curl[start : start + kblock, component] += derivative[:, j]
                elif j == axis:
                    curl[start : start + kblock, component] -= derivative[:, i]
    return curl


def position_dipole_geometry(
    data_controller,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    r""":math:`\mathbf d(\mathbf k)` and :math:`\nabla_{\mathbf k}\times\mathbf d` at the local k-points,
    built on first use and cached.

    Parameters
    ----------
    data_controller : DataController
        After :meth:`~PAOFLOW.PAOFLOW.PAOFLOW.position_dipole_correction`, whose table
        parameters (``arrays['_PD_params']``) are used, so that the dipoles are those of the
        velocity.

    Returns
    -------
    dipoles, curl : ndarray, shape ``(nk_local, 3, n, n)``, complex
        :func:`position_dipoles_on_grid` and :func:`position_dipole_curl` at the k-points of
        ``dHksp`` on this rank (the ``scatter_full`` layout), cached as
        ``arrays['position_dipoles_k']`` and ``arrays['position_dipole_curl_k']``.

    Raises
    ------
    RuntimeError
        No dipoles in the velocity, or a k layout that does not match ``dHksp``.

    Notes
    -----
    Read by the geometric routes in the derivative form (``dipole_curvature='derivative'``);
    a run that computes only optics or transport builds neither. The cache is dropped by
    :meth:`~PAOFLOW.PAOFLOW.PAOFLOW.position_dipole_correction` and
    :meth:`~PAOFLOW.PAOFLOW.PAOFLOW.gradient_and_momenta`.
    """
    arrays, attributes = data_controller.data_dicts()
    if 'position_dipole_curl_k' not in arrays:
        params = arrays.get('_PD_params')
        if params is None:
            raise RuntimeError(
                'the derivative form of the Berry curvature needs the position dipoles of the '
                'velocity (position_dipole_correction)'
            )
        kgrid = np.asarray(arrays['kgrid'])
        if attributes.get('mpisize', 1) > 1:
            from ..utils.communication import scatter_full_indices

            kgrid = kgrid[:, scatter_full_indices(kgrid.shape[1], attributes['npool'])]
        if kgrid.shape[1] != arrays['dHksp'].shape[0]:
            raise RuntimeError(
                'position dipoles: %d local k-points, dHksp has %d'
                % (kgrid.shape[1], arrays['dHksp'].shape[0])
            )
        arrays['position_dipoles_k'] = position_dipoles_on_grid(data_controller, kgrid, **params)
        arrays['position_dipole_curl_k'] = position_dipole_curl(data_controller, kgrid, **params)
    return arrays['position_dipoles_k'], arrays['position_dipole_curl_k']


def drop_position_dipole_geometry(arrays: dict) -> None:
    """Remove the cache of :func:`position_dipole_geometry` (a new k-grid or new dipoles)."""
    arrays.pop('position_dipoles_k', None)
    arrays.pop('position_dipole_curl_k', None)


def to_paoflow_orbital_basis(
    operator: NDArray[np.complex128], pao_catalog: PAOCatalog, attributes: dict
) -> NDArray[np.complex128]:
    r"""A spin-independent operator of the tables in the orbital basis of PAOFLOW's Hamiltonian.

    Parameters
    ----------
    operator : ndarray, shape ``(nk, 3, n, n)``
        Built from the two-centre tables (real harmonics, no orbital signs), ``n = nawf``.
    pao_catalog : PAOCatalog
    attributes : dict
        ``dftSO`` and ``adhoc_SO`` of the run.

    Returns
    -------
    ndarray, shape ``(nk, 3, n', n')``
        Fully relativistic runs: the spin-doubled operator in the :math:`(j, m_j)` basis
        (:func:`relativistic_dipoles`, ``n' = 2n``); ad-hoc spin-orbit: the orbital signs
        (:func:`tesseral_signs`) and ``[up; down]`` blocks (``n' = 2n``); otherwise the orbital
        signs (``n' = n``).
    """
    fully_rel = bool(attributes.get('dftSO', False)) and not bool(attributes.get('adhoc_SO', False))
    if fully_rel:
        return relativistic_dipoles(operator, pao_catalog)
    signs = pao_orbital_signs(pao_catalog)
    operator = operator * signs[None, None, :, None] * signs[None, None, None, :]
    if bool(attributes.get('dftSO', False)):  # ad-hoc spin-orbit: [up; down] blocks
        n = pao_catalog.total_nlm
        doubled = np.zeros(operator.shape[:2] + (2 * n, 2 * n), dtype=complex)
        doubled[:, :, :n, :n] = operator
        doubled[:, :, n:, n:] = operator
        return doubled
    return operator


def inject_dipole_velocity_into_dHksp(
    dHksp: NDArray[np.complex128],
    energies_k: NDArray[np.float64],
    eigenvectors_k: NDArray[np.complex128],
    dipole_k: NDArray[np.complex128],
) -> None:
    r"""Add the position-dipole velocity term to ``dHksp`` in place.

    Parameters
    ----------
    dHksp : ndarray, shape ``(nk, 3, n, n, nspin)``, complex
        PAOFLOW's gradient (eV bohr), which is minus the velocity operator
        (``pksp = -<n|p|m>``); modified in place.
    energies_k, eigenvectors_k : ndarray, shapes ``(nk, n, nspin)`` (eV) and ``(nk, n, n, nspin)``
        ``arrays['E_k']`` and ``arrays['v_k']`` of ``pao_eigh`` at the same k-points, from which
        :math:`H(\mathbf k) = V E V^\dagger` is rebuilt (``do_gradient`` has overwritten ``Hksp``).
    dipole_k : ndarray, shape ``(nk, 3, n, n)``, complex
        :func:`position_dipoles_on_grid` (bohr).

    Returns
    -------
    None
        ``dHksp`` gains :math:`-\,i[H(\mathbf k), \mathbf d(\mathbf k)]` (eV bohr), i.e. the
        velocity gains :math:`+i[H, \mathbf d]` as in
        :func:`~PAOFLOW.elphon.elph_bloch.band_velocities`.

    Raises
    ------
    ValueError
        On shape mismatches.
    """
    nk, _three, n, _, nspin = dHksp.shape
    if dipole_k.shape != (nk, 3, n, n):
        raise ValueError(f'dipole_k must have shape {(nk, 3, n, n)}; got {dipole_k.shape}')
    if energies_k.shape[:2] != (nk, n) or eigenvectors_k.shape[:3] != (nk, n, n):
        raise ValueError('E_k / v_k do not match dHksp')
    for ispin in range(nspin):
        vectors = eigenvectors_k[:, :, :, ispin]
        hamiltonian = (vectors * energies_k[:, None, :, ispin]) @ np.conj(
            np.transpose(vectors, (0, 2, 1))
        )
        dHksp[:, :, :, :, ispin] -= dipole_velocity_term(hamiltonian, dipole_k)
