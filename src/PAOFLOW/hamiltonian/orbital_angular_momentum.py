r"""Angular momentum of the Löwdin PAO basis about the orbital centres, inter-site terms included.

The atom-centred moment of :meth:`PAOFLOW.PAOFLOW.orbital_magnetization` takes the angular
momentum of the atomic orbitals :math:`\varphi`, block-diagonal on every atom. PAOFLOW's basis
functions are the Löwdin orbitals :math:`\omega = \varphi\,S^{-1/2}`, which have tails on the
neighbours; this module gives their local angular momentum

.. math::

    \Lambda_{ij}(\mathbf R) = \tfrac12\langle\omega_{i\mathbf 0}|
        (\mathbf r - \boldsymbol\tau_i)\times\mathbf p + (\mathbf r - \boldsymbol\tau_j - \mathbf R)
        \times\mathbf p\,|\omega_{j\mathbf R}\rangle

(:math:`\hbar = 1`), the angular momentum of each pair about the centres of its two orbitals,
for orbitals of the same atom and of different atoms. With the two-centre tables of the atomic
orbitals, the overlap :math:`S_{ab}(\mathbf d)` and the momentum
:math:`P_{ab}(\mathbf d) = \langle\varphi_a|\mathbf p|\varphi_b(\cdot - \mathbf d)\rangle =
i\nabla_{\mathbf d} S_{ab}`, and the on-site matrix :math:`\mathbf L` of the atomic orbitals,
the angular momentum about the bra centre is, at every k,

.. math::

    \Lambda^{\rm bra}_\gamma(\mathbf k) = S^{-1/2} L_\gamma S^{1/2}
        + \varepsilon_{\gamma\alpha\beta}\, W_\alpha P_\beta S^{-1/2},
    \qquad
    W_\alpha = S^{-1/2}\hat\tau_\alpha - \hat\tau_\alpha S^{-1/2}
        - i\,\partial_{k_\alpha} S^{-1/2},

and :math:`\Lambda = (\Lambda^{\rm bra} + \Lambda^{\rm bra\dagger})/2`. It follows from
:math:`\mathbf r - \boldsymbol\tau_i = (\mathbf r - \mathbf c_a) + (\mathbf c_a - \boldsymbol\tau_i)`
for every atomic orbital :math:`a` (centre :math:`\mathbf c_a`) inside :math:`\omega_i`: the first
part is the angular momentum about the atom of :math:`a`, :math:`\langle\varphi_a|\mathbf L_a|
\varphi_b\rangle = (L S)_{ab}`; the second is a lever arm times :math:`\mathbf P`, whose lattice
part becomes :math:`-i\,\partial_{\mathbf k}S^{-1/2}`. Without overlap (:math:`S = 1`)
:math:`\Lambda` is the on-site :math:`\mathbf L`. The k-average of the blocks of one atom is the
dressed on-site angular momentum of the Löwdin orbitals; the rest is the inter-site part.

The momentum table needs no radial derivative: the gradient of :math:`R_l(r) Y_{lm}` has the
components :math:`l \pm 1`, whose Bessel transforms are :math:`\mp q J_l(q)`, so it is the
dipole table of :func:`~PAOFLOW.hamiltonian.two_center_blocks.two_center_pair_blocks` with these
transforms as the modified bra. Two identities check it: :math:`\nabla_{\mathbf d} S = -i\mathbf P`
and :math:`L S - S L = \mathbf d\times\mathbf P` (the angular momenta about the two centres
differ by the lever arm).
"""

from __future__ import annotations

from functools import cache

import numpy as np
from numpy.typing import NDArray

from ._two_center import (
    _SPHERE_DIRS,
    _SPHERE_WEIGHTS,
    radial_bessel_transform,
    real_spherical_harmonic,
)
from .nonlocal_velocity import PAOCatalog, load_pao_orbitals
from .position_dipoles import (
    PositionTables,
    _dipole_bra_channels,
    assemble_position_kspace,
    enumerate_pao_pairs,
    overlap_sqrt_and_derivative,
    to_paoflow_orbital_basis,
)
from .two_center_blocks import qe_order, two_center_pair_blocks

CENTRES = ('symmetric', 'bra', 'ket')


def _rotation(axis: int, angle: float) -> NDArray[np.float64]:
    """Active rotation by ``angle`` about the Cartesian ``axis``."""
    c, s = np.cos(angle), np.sin(angle)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    out = np.eye(3)
    out[i, i], out[i, j], out[j, i], out[j, j] = c, -s, s, c
    return out


@cache
def angular_momentum_matrices(l: int) -> NDArray[np.complex128]:
    r"""On-site matrices :math:`\langle Y_{lm}|L_\alpha|Y_{lm'}\rangle` of the real harmonics of the tables.

    Parameters
    ----------
    l : int
        Angular momentum.

    Returns
    -------
    ndarray, shape ``(3, 2l+1, 2l+1)``, complex
        :math:`L_x, L_y, L_z` (units of :math:`\hbar`) in Quantum ESPRESSO's magnetic order,
        with the harmonics of :func:`~PAOFLOW.hamiltonian._two_center.real_spherical_harmonic`
        (no orbital signs): purely imaginary and antisymmetric.

    Notes
    -----
    :math:`L_\alpha Y(\hat r) = -i\,\frac{d}{d\theta} Y(R_\alpha(\theta)\hat r)|_0`, by
    Richardson-extrapolated central differences (error below :math:`10^{-11}`) on the sphere
    quadrature of the tables, so the matrices carry the sign convention of the tables whatever it
    is. The orbital signs of PAOFLOW's basis turn them into the matrices of
    :func:`~PAOFLOW.hamiltonian.do_spin_orbit._angular_momentum_matrices`.
    """
    size = 2 * l + 1
    if l == 0:
        return np.zeros((3, 1, 1), dtype=complex)
    dirs, weights = _SPHERE_DIRS, _SPHERE_WEIGHTS
    ms = range(-l, l + 1)
    ylm = np.array([real_spherical_harmonic(l, m, dirs) for m in ms])  # (size, npts)

    def derivative(axis: int, step: float) -> NDArray[np.float64]:
        plus = dirs @ _rotation(axis, step).T
        minus = dirs @ _rotation(axis, -step).T
        return np.array(
            [real_spherical_harmonic(l, m, plus) - real_spherical_harmonic(l, m, minus) for m in ms]
        ) / (2.0 * step)

    step = 1.0e-3
    out = np.zeros((3, size, size), dtype=complex)
    for axis in range(3):
        rotated = (4.0 * derivative(axis, step) - derivative(axis, 2.0 * step)) / 3.0
        out[axis] = -1j * ((ylm * weights) @ rotated.T)  # <Y_m | L Y_m'>
    out = 1j * out.imag  # real harmonics: L is imaginary
    out = 0.5 * (out - np.transpose(out, (0, 2, 1)))  # and antisymmetric
    rows = qe_order(l)
    return out[:, rows][:, :, rows]


def on_site_angular_momentum(pao_catalog: PAOCatalog) -> NDArray[np.complex128]:
    r"""Angular momentum operator of the atomic orbitals, one block per radial channel.

    Parameters
    ----------
    pao_catalog : PAOCatalog

    Returns
    -------
    ndarray, shape ``(3, nawf, nawf)``, complex
        :math:`L_\alpha` acting on every channel :math:`R(r) Y_{lm}` about its own atom, in the
        orbital order and sign convention of the tables. The matrix element between two channels
        of equal :math:`l` on one atom is this block times their radial overlap,
        :math:`(L S)_{ab}`.
    """
    n = pao_catalog.total_nlm
    out = np.zeros((3, n, n), dtype=complex)
    for site in pao_catalog.sites:
        start = site.basis_offset
        for channel in site.species.channels:
            size = 2 * channel.l + 1
            out[:, start : start + size, start : start + size] = angular_momentum_matrices(
                channel.l
            )
            start += size
    return out


def build_momentum_tables(
    pao_catalog: PAOCatalog,
    pairs: list,
    *,
    q_max: float = 20.0,
    n_q: int = 600,
) -> PositionTables:
    r"""Two-centre overlap and gradient blocks for every pair.

    Parameters
    ----------
    pao_catalog : PAOCatalog
    pairs : list of PAOPair
        :func:`~PAOFLOW.hamiltonian.position_dipoles.enumerate_pao_pairs`.
    q_max, n_q : float, int, optional
        Reciprocal-space grid of the radial Bessel transforms.

    Returns
    -------
    PositionTables
        ``overlap[p]`` is :math:`S_{ab}(\mathbf d)`; ``dipole[p]`` holds the gradient blocks
        :math:`G_{ab}(\mathbf d) = \int(\nabla\varphi_a)(\mathbf r)\,\varphi_b(\mathbf r - \mathbf d)
        \,d^3r = \nabla_{\mathbf d} S_{ab}` (bohr\ :sup:`-1`), so that
        :math:`\mathbf P = i G` and
        :func:`~PAOFLOW.hamiltonian.position_dipoles.assemble_position_kspace` returns
        :math:`S(\mathbf k)`, :math:`\partial_{\mathbf k}S` and :math:`G(\mathbf k)`.
    """
    q_grid = np.linspace(0.0, q_max, n_q)
    channels_of_species = {}
    for label, species in pao_catalog.species.items():
        channels = []
        for channel in species.channels:
            transform = radial_bessel_transform(species.r, channel.R_radial, channel.l, q_grid)
            # components l+1 and l-1 of the gradient: Bessel transforms -q J_l and +q J_l
            gradient = {
                lp: (-q_grid if lp == channel.l + 1 else q_grid) * transform
                for lp in _dipole_bra_channels(channel.l)
            }
            channels.append((channel.l, transform, gradient))
        channels_of_species[label] = channels
    overlap_blocks, gradient_blocks = [], []
    for pair in pairs:
        bra = channels_of_species[pao_catalog.sites[pair.bra_site].label]
        ket = [(l, j) for l, j, _ in channels_of_species[pao_catalog.sites[pair.ket_site].label]]
        overlap, gradient = two_center_pair_blocks(
            bra, ket, pair.displacement, q_grid, include_dipole=True
        )
        overlap_blocks.append(overlap)
        gradient_blocks.append(gradient)
    sites = pao_catalog.sites
    tau_orbitals = np.array([sites[orbital.site_index].tau for orbital in pao_catalog.basis])
    return PositionTables(
        pairs=pairs,
        overlap=overlap_blocks,
        dipole=gradient_blocks,
        basis_offsets=[site.basis_offset for site in sites],
        orbitals_per_site=[len(site.orbitals) for site in sites],
        tau_orbitals=tau_orbitals.reshape(-1, 3),
        nawf=pao_catalog.total_nlm,
    )


def lowdin_angular_momentum_kspace(
    overlap_k: NDArray[np.complex128],
    overlap_gradient_k: NDArray[np.complex128],
    gradient_k: NDArray[np.complex128],
    tau_orbitals: NDArray[np.float64],
    on_site: NDArray[np.complex128],
    *,
    centre: str = 'symmetric',
) -> NDArray[np.complex128]:
    r"""Angular momentum :math:`\Lambda(\mathbf k)` of the Löwdin orbitals about their centres.

    Parameters
    ----------
    overlap_k, overlap_gradient_k, gradient_k : ndarray
        :func:`~PAOFLOW.hamiltonian.position_dipoles.assemble_position_kspace` of
        :func:`build_momentum_tables`: :math:`S`, :math:`\partial_{\mathbf k}S`, :math:`G`.
    tau_orbitals : ndarray, shape ``(nawf, 3)``
        Orbital centres (bohr).
    on_site : ndarray, shape ``(3, nawf, nawf)``
        :func:`on_site_angular_momentum`.
    centre : {'symmetric', 'bra', 'ket'}, optional
        About the centre of the bra orbital, of the ket orbital, or the mean of the two (the
        Hermitian operator).

    Returns
    -------
    ndarray, shape ``(nk, 3, nawf, nawf)``, complex
        Units of :math:`\hbar`, in the orbital convention of the tables.
    """
    if centre not in CENTRES:
        raise ValueError(f'centre must be one of {CENTRES}, got {centre!r}')
    sqrt_k, inverse_sqrt_k, sqrt_gradient_k = overlap_sqrt_and_derivative(
        overlap_k, overlap_gradient_k
    )
    tau = np.asarray(tau_orbitals, dtype=float)
    inverse_gradient = -inverse_sqrt_k[:, None] @ sqrt_gradient_k @ inverse_sqrt_k[:, None]
    lever = np.empty_like(inverse_gradient)  # W_alpha
    momentum_t = np.empty_like(inverse_gradient)  # P_beta S^{-1/2}
    for alpha in range(3):
        lever[:, alpha] = (
            inverse_sqrt_k * tau[None, None, :, alpha]
            - tau[None, :, None, alpha] * inverse_sqrt_k
            - 1j * inverse_gradient[:, alpha]
        )
        momentum_t[:, alpha] = 1j * gradient_k[:, alpha] @ inverse_sqrt_k
    bra = np.empty_like(inverse_gradient)
    for gamma in range(3):
        alpha, beta = (gamma + 1) % 3, (gamma + 2) % 3
        bra[:, gamma] = (
            inverse_sqrt_k @ on_site[gamma] @ sqrt_k
            + lever[:, alpha] @ momentum_t[:, beta]
            - lever[:, beta] @ momentum_t[:, alpha]
        )
    if centre == 'bra':
        return bra
    adjoint = np.conj(np.transpose(bra, (0, 1, 3, 2)))
    if centre == 'ket':
        return adjoint
    return 0.5 * (bra + adjoint)


def same_site_mask(pao_catalog: PAOCatalog, attributes: dict) -> NDArray[np.bool_]:
    """``(n, n)`` mask of the orbital pairs on one atom, in the basis of :func:`angular_momentum_on_grid`."""
    site = np.zeros((1, 3, pao_catalog.total_nlm, pao_catalog.total_nlm), dtype=complex)
    for orbital in pao_catalog.basis:
        site[:, :, orbital.basis_index, orbital.basis_index] = orbital.site_index + 1.0
    labels = np.real(np.diagonal(to_paoflow_orbital_basis(site, pao_catalog, attributes)[0, 0]))
    labels = np.rint(np.abs(labels))  # the orbital signs and the (j, m_j) rotation keep the label
    return labels[:, None] == labels[None, :]


def _momentum_tables_cached(data_controller, q_max: float, n_q: int, pao_tol: float):
    arrays, attributes = data_controller.data_dicts()
    key = (float(q_max), int(n_q), float(pao_tol))
    if arrays.get('_AM_tables_key') != key:
        pao_catalog = arrays.get('_NL_pao_catalog') or load_pao_orbitals(data_controller)
        arrays['_NL_pao_catalog'] = pao_catalog
        a_cart = np.asarray(arrays['a_vectors'], dtype=float) * float(attributes['alat'])
        pairs = enumerate_pao_pairs(pao_catalog, a_cart, pao_tol=pao_tol)
        arrays['_AM_tables'] = build_momentum_tables(pao_catalog, pairs, q_max=q_max, n_q=n_q)
        arrays['_AM_on_site'] = on_site_angular_momentum(pao_catalog)
        arrays['_AM_tables_key'] = key
    return arrays['_NL_pao_catalog'], arrays['_AM_tables'], arrays['_AM_on_site']


def angular_momentum_on_grid(
    data_controller,
    kgrid_2pi_alat: NDArray[np.float64],
    *,
    centre: str = 'symmetric',
    q_max: float = 20.0,
    n_q: int = 600,
    pao_tol: float = 1.0e-3,
) -> NDArray[np.complex128]:
    r"""Angular momentum :math:`\Lambda(\mathbf k)` of PAOFLOW's basis on a k-grid.

    Parameters
    ----------
    data_controller : DataController
        PAOFLOW data after ``projections`` (``atomic_basis``, ``a_vectors``, ``alat``, ``dftSO``,
        ``adhoc_SO``). The tables are cached under ``'_AM_tables'``.
    kgrid_2pi_alat : ndarray, shape ``(3, nk)`` or ``(nk, 3)``
        Cartesian k-points in units of :math:`2\pi/a` (``arrays['kgrid']``).
    centre : {'symmetric', 'bra', 'ket'}, optional
        See :func:`lowdin_angular_momentum_kspace`.
    q_max, n_q, pao_tol : optional
        Table parameters (:func:`build_momentum_tables`,
        :func:`~PAOFLOW.hamiltonian.position_dipoles.enumerate_pao_pairs`).

    Returns
    -------
    ndarray, shape ``(nk, 3, n, n)``, complex
        In the orbital basis of the Hamiltonian
        (:func:`~PAOFLOW.hamiltonian.position_dipoles.to_paoflow_orbital_basis`), units of
        :math:`\hbar`.

    Raises
    ------
    NotImplementedError
        For ultrasoft / PAW species: the augmentation of the momentum is not implemented.
    """
    from ..inputs.pseudopotentials import load_pseudopotentials
    from .nonlocal_velocity import _kgrid_to_cart

    arrays, attributes = data_controller.data_dicts()
    if '_AM_norm_conserving' not in arrays:
        try:
            species = load_pseudopotentials(data_controller)
            arrays['_AM_norm_conserving'] = all(
                getattr(upf, 'ptype', 'NC') == 'NC' and not getattr(upf, 'has_augmentation', False)
                for upf in species.values()
            )
        except (
            OSError,
            KeyError,
            ValueError,
            TypeError,
        ):  # no pseudopotential files (synthetic data)
            arrays['_AM_norm_conserving'] = True
    if not arrays['_AM_norm_conserving']:
        raise NotImplementedError(
            'the angular momentum of the Löwdin orbitals needs norm-conserving pseudopotentials '
            '(the ultrasoft / PAW augmentation of the momentum is not implemented)'
        )
    pao_catalog, tables, on_site = _momentum_tables_cached(data_controller, q_max, n_q, pao_tol)
    k_cart = _kgrid_to_cart(kgrid_2pi_alat, float(attributes['alat']))
    kblock = max(1, int(1.0e9 // (24 * 16 * tables.nawf**2)))
    out = np.empty((k_cart.shape[0], 3, tables.nawf, tables.nawf), dtype=complex)
    for start in range(0, k_cart.shape[0], kblock):
        overlap_k, overlap_gradient_k, gradient_k = assemble_position_kspace(
            tables, k_cart[start : start + kblock]
        )
        out[start : start + kblock] = lowdin_angular_momentum_kspace(
            overlap_k, overlap_gradient_k, gradient_k, tables.tau_orbitals, on_site, centre=centre
        )
    return to_paoflow_orbital_basis(out, pao_catalog, attributes)


def atomic_angular_momentum_operator(data_controller) -> NDArray[np.complex128]:
    """The on-site :math:`\\mathbf L` of the atomic orbitals in the basis of :func:`angular_momentum_on_grid`.

    The :math:`S = 1` limit of :math:`\\Lambda`; for a check against ``arrays['Lj']``.
    """
    arrays, attributes = data_controller.data_dicts()
    pao_catalog = arrays.get('_NL_pao_catalog') or load_pao_orbitals(data_controller)
    arrays['_NL_pao_catalog'] = pao_catalog
    return to_paoflow_orbital_basis(
        on_site_angular_momentum(pao_catalog)[None], pao_catalog, attributes
    )[0]
