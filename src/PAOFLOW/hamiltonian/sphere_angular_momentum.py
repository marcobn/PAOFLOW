r"""Angular momentum about the atoms inside atomic spheres, in PAOFLOW's Löwdin basis.

The orbital operator of :meth:`PAOFLOW.PAOFLOW.orbital_operator` (``method='atomic'``) is the on-site
:math:`\mathbf L` of the atomic orbitals, assigned to the Löwdin orbitals
:math:`\omega = \varphi S^{-1/2}`. In a large basis the diffuse orbitals take Löwdin weight that a
smaller basis gives to the neighbours, and that weight is counted with the angular momentum about
the wrong atom (``docs/internals/orbital-operator-plan.md``). This module gives the operator that
does not depend on the basis: for every atom :math:`a`, the angular momentum about the atom inside
a sphere of radius :math:`R_a`,

.. math::

    \hat{\mathbf L} = \sum_{a,\mathbf T} \theta(R_a - |\mathbf r - \boldsymbol\tau_a - \mathbf T|)\,
        (\mathbf r - \boldsymbol\tau_a - \mathbf T)\times\mathbf p ,

projected on the PAO space,

.. math::

    L^{\rm sph}(\mathbf k) = S(\mathbf k)^{-1/2}\,\tilde L(\mathbf k)\,S(\mathbf k)^{-1/2},
    \qquad
    \tilde L_{ij}(\mathbf k) = \sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}
        \langle\varphi_{i\mathbf 0}|\hat{\mathbf L}|\varphi_{j\mathbf R}\rangle

(:math:`\hbar = 1`). Inside sphere :math:`a` every orbital that reaches it is expanded about
:math:`\boldsymbol\tau_a` (the one-centre expansion, route B of the plan),

.. math::

    f^{j\mathbf R}_{a,LM}(r) = \int d\Omega\,Y_{LM}(\hat\Omega)\,
        \varphi_j(\boldsymbol\tau_a + r\hat\Omega - \boldsymbol\tau_j - \mathbf R),
    \qquad r \le R_a ,

on Gauss-Legendre nodes in :math:`r` and the sphere quadrature of
:mod:`~PAOFLOW.hamiltonian._two_center`, for :math:`L \le L_{\max}`. The angular momentum about
:math:`\boldsymbol\tau_a` acts within each :math:`L`, so with the Bloch sums
:math:`G^a_j(\mathbf k) = \sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R} f^{j\mathbf R}_a`,

.. math::

    \tilde L_{ij}(\mathbf k) = \sum_a \sum_{L, MM'} \int_0^{R_a} r^2 dr\,
        G^{a*}_{i,LM}(r)\,\langle Y_{LM}|\mathbf L|Y_{LM'}\rangle\,G^a_{j,LM'}(r).

An orbital centred on the sphere is expanded exactly (:math:`f = R(r)\,\delta_{Ll}\delta_{Mm}`);
the others are centred outside it (the spheres do not overlap), where they are smooth. The
interstitial region carries no angular momentum: the operator is the atom-centred approximation
of all-electron codes, and depends on the radii.

PAW datasets add the one-centre term of the augmentation spheres,
:math:`\sum_a B^{a\dagger}[\langle\phi_i|\theta_a\mathbf L|\phi_j\rangle -
\langle\tilde\phi_i|\theta_a\mathbf L|\tilde\phi_j\rangle]B^a`, with
:math:`B^a = \langle\tilde p^a|\tilde\varphi\rangle` of
:func:`~PAOFLOW.hamiltonian.position_dipoles.build_projector_augmentation`, and the augmented
overlap in :math:`S(\mathbf k)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from ._two_center import LMAX_REAL_YLM, _SPHERE_DIRS, _SPHERE_WEIGHTS, _SPHERE_YLM
from .nonlocal_velocity import (
    PAOCatalog,
    _kgrid_to_cart,
    _lattice_search_bounds,
    load_pao_orbitals,
    site_pao_cutoff,
)
from .orbital_angular_momentum import angular_momentum_matrices
from .two_center_blocks import qe_order

#: The orbital operators of :meth:`PAOFLOW.PAOFLOW.orbital_operator`.
ORBITAL_OPERATOR_METHODS = ('atomic', 'sphere')
#: Central part of a bond (fractions of its length from the first atom) where the boundary of two
#: default spheres may lie (:func:`bond_split`).
SPHERE_SPLIT_RANGE = (0.25, 0.75)
#: Largest angular momentum of the one-centre expansions (the harmonics of the tables stop at 7).
SPHERE_L_MAX = LMAX_REAL_YLM
#: Gauss-Legendre nodes on :math:`[0, R_a]`.
SPHERE_RADIAL_NODES = 32
#: Relative tail threshold of the orbital cutoffs (as the position dipoles on the grid).
SPHERE_PAO_TOL = 1.0e-3
#: Smallest amplitude, relative to its largest value, with which an orbital image enters a sphere.
SPHERE_REACH_TOL = 1.0e-4


@dataclass
class SphereExpansions:
    r"""One-centre expansions of the PAO orbitals inside the atomic spheres.

    Attributes
    ----------
    atoms : list of int
        Atom (site) at the centre of every sphere.
    radii : ndarray, shape ``(nsphere,)``
        Sphere radii (bohr).
    nodes, weights : ndarray, shape ``(nsphere, n_r)``
        Radial nodes and the weights :math:`w\,r^2` of :math:`\int_0^{R_a} r^2 dr`.
    l_max : int
        Largest :math:`L` of the expansions; the harmonic index is :math:`L^2 + L + M`.
    blocks : list of list of tuple
        ``blocks[s]``: ``(site, deltaR_cart, F)`` per site whose images reach sphere ``s``, with
        the lattice translations ``deltaR_cart`` of shape ``(n_images, 3)`` and ``F`` of shape
        ``(n_images, n_orbitals_site, (l_max+1)^2, n_r)``.
    basis_offsets, orbitals_per_site : list of int
        As in :class:`~PAOFLOW.hamiltonian.position_dipoles.PositionTables`.
    nawf : int
        Number of PAO orbitals (no spin).
    """

    atoms: list
    radii: NDArray[np.float64]
    nodes: NDArray[np.float64]
    weights: NDArray[np.float64]
    l_max: int
    blocks: list
    basis_offsets: list
    orbitals_per_site: list
    nawf: int


def atomic_densities(data_controller) -> dict:
    r"""Spherical valence densities of the free pseudo-atoms of a run.

    Parameters
    ----------
    data_controller : DataController
        PAOFLOW data with the species of the run
        (:func:`~PAOFLOW.inputs.pseudopotentials.load_pseudopotentials`).

    Returns
    -------
    dict
        ``{species: (r, n)}``: the radial mesh (bohr) and :math:`n(r)` (bohr\ :sup:`-3`) from
        ``atrho`` :math:`= 4\pi r^2 n(r)` (UPF ``PP_RHOATOM``, POTCAR atomic density); ``None``
        for a species that carries none.
    """
    from ..inputs.pseudopotentials import load_pseudopotentials

    out: dict = {}
    for name, pseudo in load_pseudopotentials(data_controller).items():
        atrho, mesh = getattr(pseudo, 'atrho', None), getattr(pseudo, 'r', None)
        if atrho is None or mesh is None:
            out[name] = None
            continue
        size = min(len(atrho), len(mesh))
        r, density = np.asarray(mesh[:size], float), np.asarray(atrho[:size], float)
        keep = r > 1.0e-8
        out[name] = (r[keep], density[keep] / (4.0 * np.pi * r[keep] ** 2))
    return out


def bond_split(
    density_a: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
    density_b: tuple[NDArray[np.float64], NDArray[np.float64]] | None,
    distance: float,
) -> float:
    r"""Distance from atom :math:`a` of the point of a bond where the free-atom densities meet.

    Parameters
    ----------
    density_a, density_b : tuple of ndarray or None
        ``(r, n)`` of :func:`atomic_densities` for the two atoms.
    distance : float
        Length of the bond (bohr).

    Returns
    -------
    float
        The crossing of :math:`n_a(x)` and :math:`n_b(d - x)` closest to the middle of the bond,
        within :data:`SPHERE_SPLIT_RANGE`; the end of that range on the side of the weaker density
        when they do not cross there; half the bond when a density is missing or both are the same.
    """
    half = 0.5 * distance
    if density_a is None or density_b is None:
        return half
    (ra, na), (rb, nb) = density_a, density_b
    if ra.shape == rb.shape and np.array_equal(ra, rb) and np.array_equal(na, nb):
        return half
    low, high = SPHERE_SPLIT_RANGE
    x = np.linspace(low * distance, high * distance, 2001)
    difference = np.interp(x, ra, na, right=0.0) - np.interp(distance - x, rb, nb, right=0.0)
    if not np.any(difference):
        return half
    changes = np.where(difference[:-1] * difference[1:] < 0.0)[0]
    if changes.size:
        left, right = difference[changes], difference[changes + 1]
        crossings = x[changes] - left * (x[changes + 1] - x[changes]) / (right - left)
        return float(crossings[np.argmin(np.abs(crossings - half))])
    return float((high if difference.mean() > 0.0 else low) * distance)


def default_sphere_radii(
    pao_catalog: PAOCatalog, a_cart: NDArray[np.float64], densities: dict | None = None
) -> dict:
    r"""Default sphere radius of every species: touching spheres split by the free-atom densities.

    Parameters
    ----------
    pao_catalog : PAOCatalog
        The sites (labels and positions, bohr).
    a_cart : ndarray, shape ``(3, 3)``
        Lattice vectors (rows, bohr).
    densities : dict, optional
        ``{label: (r, n)}`` of :func:`atomic_densities`. Without it, or for a species without a
        density, every bond is split in the middle.

    Returns
    -------
    dict
        ``{label: radius}`` (bohr). Two spheres never overlap, :math:`R_a + R_b \le d_{ab}`.

    Notes
    -----
    Every bond :math:`ab` short enough for the spheres to meet is split at :math:`s_{ab}`, the
    point where the valence densities of the free pseudo-atoms are equal
    (:func:`bond_split`), and

    .. math::

        R_a = \min_b s_{ab}, \qquad R_a + R_b \le s_{ab} + (d_{ab} - s_{ab}) = d_{ab} .

    Atoms of one species (or of species with the same density) meet in the middle, so a crystal
    of one element keeps half its nearest-neighbour distance. In a compound the larger atom gets
    the larger sphere: in MoS2 (Mo-S 4.561 bohr) Mo 2.308 and S 2.252 bohr
    (``validation/sphere_radii_MoS2_2026-12-16``). The densities are the pseudo-densities of the
    data set; they equal the all-electron ones outside the core radii, where the crossing is.
    """
    taus = np.array([site.tau for site in pao_catalog.sites], dtype=float).reshape(-1, 3)
    labels = [site.label for site in pao_catalog.sites]
    nearest = _neighbour_distances(taus, a_cart)
    if densities is None:
        radius = 0.5 * nearest
    else:
        # every R_a stays below 0.75 d_min(a), so only the bonds shorter than d_min(a) + d_min(b)
        # can bring two spheres into contact
        radius = np.full(len(taus), np.inf)
        splits: dict = {}
        for a, b, distance in _neighbour_pairs(taus, a_cart, 2.0 * float(nearest.max()) + 1e-6):
            if distance > nearest[a] + nearest[b] + 1.0e-6:
                continue
            key = (labels[a], labels[b], round(distance, 8))
            if key not in splits:
                splits[key] = bond_split(
                    densities.get(labels[a]), densities.get(labels[b]), distance
                )
            radius[a] = min(radius[a], splits[key])
    radii: dict = {}
    for index, label in enumerate(labels):
        radii[label] = min(radii.get(label, float(radius[index])), float(radius[index]))
    return radii


def _neighbour_pairs(
    taus: NDArray[np.float64], a_cart: NDArray[np.float64], cutoff: float
) -> list[tuple[int, int, float]]:
    """Every ordered pair of a site and another site or image closer than ``cutoff``.

    Parameters
    ----------
    taus : ndarray, shape ``(natoms, 3)``
        Positions (bohr).
    a_cart : ndarray, shape ``(3, 3)``
        Lattice vectors (rows, bohr).
    cutoff : float
        Largest distance (bohr), excluded.

    Returns
    -------
    list of tuple
        ``(a, b, distance)``, one entry per image of ``b``.
    """
    n1, n2, n3 = _lattice_search_bounds(a_cart, cutoff)
    images = np.array(
        [
            (i, j, k)
            for i in range(-n1, n1 + 1)
            for j in range(-n2, n2 + 1)
            for k in range(-n3, n3 + 1)
        ]
    )
    shifts = images @ a_cart
    pairs = []
    for a, tau in enumerate(taus):
        d = np.linalg.norm(taus[None, :, :] + shifts[:, None, :] - tau, axis=-1)
        for image, b in zip(*np.where((d > 1.0e-8) & (d < cutoff))):
            pairs.append((a, int(b), float(d[image, b])))
    return pairs


def _neighbour_distances(taus: NDArray[np.float64], a_cart: NDArray[np.float64]) -> NDArray:
    """Shortest distance from every site to another site or image (bohr)."""
    span = 2.0 * float(np.max(np.linalg.norm(a_cart, axis=1)))
    n1, n2, n3 = _lattice_search_bounds(a_cart, span)
    images = np.array(
        [
            (i, j, k)
            for i in range(-n1, n1 + 1)
            for j in range(-n2, n2 + 1)
            for k in range(-n3, n3 + 1)
        ]
    )
    shifts = images @ a_cart
    out = np.empty(len(taus))
    for a, tau in enumerate(taus):
        d = np.linalg.norm(taus[None, :, :] + shifts[:, None, :] - tau, axis=-1)
        d[d < 1.0e-8] = np.inf
        out[a] = d.min()
    return out


def sphere_radii(
    pao_catalog: PAOCatalog,
    a_cart: NDArray[np.float64],
    radii: dict | None = None,
    densities: dict | None = None,
) -> NDArray[np.float64]:
    r"""Radius of the sphere of every atom, checked against overlap.

    Parameters
    ----------
    pao_catalog : PAOCatalog
    a_cart : ndarray, shape ``(3, 3)``
        Lattice vectors (rows, bohr).
    radii : dict, optional
        ``{label: radius}`` in bohr; the species not given take :func:`default_sphere_radii`.
    densities : dict, optional
        Free-atom densities of the default radii (:func:`atomic_densities`).

    Returns
    -------
    ndarray, shape ``(natoms,)``

    Raises
    ------
    ValueError
        A radius that is not positive, a label that is not a species of the run, or two
        spheres that overlap.
    """
    labels = {site.label for site in pao_catalog.sites}
    given = dict(radii or {})
    unknown = sorted(set(given) - labels)
    if unknown:
        raise ValueError(f'radii: {unknown} not among the species {sorted(labels)}')
    resolved = default_sphere_radii(pao_catalog, a_cart, densities)
    resolved.update({label: float(value) for label, value in given.items()})
    out = np.array([resolved[site.label] for site in pao_catalog.sites], dtype=float)
    if np.any(out <= 0.0):
        raise ValueError(f'sphere radii must be positive, got {resolved}')
    taus = np.array([site.tau for site in pao_catalog.sites], dtype=float).reshape(-1, 3)
    span = 2.0 * float(out.max())
    n1, n2, n3 = _lattice_search_bounds(a_cart, span)
    for a, tau in enumerate(taus):
        for b, other in enumerate(taus):
            for i in range(-n1, n1 + 1):
                for j in range(-n2, n2 + 1):
                    for k in range(-n3, n3 + 1):
                        d = float(
                            np.linalg.norm(
                                other + i * a_cart[0] + j * a_cart[1] + k * a_cart[2] - tau
                            )
                        )
                        if d > 1.0e-8 and d < out[a] + out[b] - 1.0e-6:
                            raise ValueError(
                                'the spheres of %s (%.3f bohr) and %s (%.3f bohr) overlap at a '
                                'distance of %.3f bohr'
                                % (pao_catalog.sites[a].label, out[a], pao_catalog.sites[b].label,
                                   out[b], d)
                            )  # fmt: skip
    return out


@cache
def angular_momentum_blocks(l_max: int) -> tuple[NDArray[np.complex128], ...]:
    r"""``<Y_{LM}|L_alpha|Y_{LM'}>`` for every :math:`L \le` ``l_max``, magnetic order ``M = -L..L``.

    Parameters
    ----------
    l_max : int

    Returns
    -------
    tuple of ndarray
        Entry ``L`` has shape ``(3, 2L+1, 2L+1)`` (units of :math:`\hbar`), the matrices of
        :func:`~PAOFLOW.hamiltonian.orbital_angular_momentum.angular_momentum_matrices` taken
        back from Quantum ESPRESSO's order to ``M = -L..L``.
    """
    blocks = []
    for big_l in range(l_max + 1):
        order = qe_order(big_l)
        block = np.zeros((3, 2 * big_l + 1, 2 * big_l + 1), dtype=complex)
        block[:, order[:, None], order[None, :]] = angular_momentum_matrices(big_l)
        blocks.append(block)
    return tuple(blocks)


@cache
def _harmonics_on_sphere(l_max: int) -> NDArray[np.float64]:
    """``(n_lm, n_dirs)`` real harmonics on the sphere quadrature, times its weights."""
    rows = [_SPHERE_YLM[(big_l, m)] for big_l in range(l_max + 1) for m in range(-big_l, big_l + 1)]
    return np.array(rows) * _SPHERE_WEIGHTS[None, :]


def real_harmonics(l: int, vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    r"""Every real harmonic :math:`Y_{lm}`, ``m = -l..l``, of the directions of ``vectors``.

    Parameters
    ----------
    l : int
        Angular momentum (at most 7).
    vectors : ndarray, shape ``(..., 3)``
        Cartesian vectors, normalised here.

    Returns
    -------
    ndarray, shape ``(2l+1,) + vectors.shape[:-1]``
        The harmonics of :func:`~PAOFLOW.hamiltonian._two_center.real_spherical_harmonic`
        (same convention, zero vector included), with one associated Legendre function per
        :math:`|m|`.
    """
    import scipy.special

    v = np.asarray(vectors, dtype=float)
    r = np.sqrt(np.einsum('...i,...i->...', v, v))
    cos_t = v[..., 2] / np.where(r > 0, r, 1.0)
    phi = np.arctan2(v[..., 1], v[..., 0])
    out = np.empty((2 * l + 1,) + r.shape)
    for am in range(l + 1):
        ratio = 1.0
        for k in range(l - am + 1, l + am + 1):
            ratio /= float(k)
        norm = np.sqrt((2 * l + 1) / (4.0 * np.pi) * ratio)
        legendre = scipy.special.lpmv(am, l, cos_t) * norm
        if am == 0:
            out[l] = legendre
        else:
            factor = np.sqrt(2.0) * (-1.0) ** am * legendre
            out[l + am] = factor * np.cos(am * phi)
            out[l - am] = factor * np.sin(am * phi)
    if l > 0:
        out[:, r == 0] = 0.0
    return out


def one_centre_expansion(
    radial: CubicSpline,
    r_end: float,
    l: int,
    ms: list[int],
    displacement: NDArray[np.float64],
    nodes: NDArray[np.float64],
    l_max: int,
) -> NDArray[np.float64]:
    r"""Expansion about the origin of the orbitals :math:`R(|\mathbf r - \mathbf D|)\,Y_{lm}(\mathbf r - \mathbf D)`.

    Parameters
    ----------
    radial : CubicSpline
        :math:`R(r)` of the channel.
    r_end : float
        End of the radial mesh (bohr); :math:`R = 0` beyond it.
    l : int
        Angular momentum of the channel.
    ms : list of int
        Magnetic numbers of the orbitals (``-l..l``, any order).
    displacement : ndarray, shape ``(3,)``
        Centre :math:`\mathbf D` of the orbitals relative to the sphere centre (bohr).
    nodes : ndarray, shape ``(n_r,)``
        Radial nodes (bohr).
    l_max : int
        Largest :math:`L` of the expansion.

    Returns
    -------
    ndarray, shape ``(len(ms), (l_max+1)^2, n_r)``
        :math:`f_{LM}(r)`, harmonic index :math:`L^2 + L + M`.

    Notes
    -----
    For :math:`\mathbf D = 0` the expansion is exact,
    :math:`f_{LM} = R(r)\,\delta_{Ll}\delta_{Mm}`; otherwise it is the projection on
    :math:`Y_{LM}` of the values on the sphere quadrature (exact for products of degree below
    about 30), which converges with :math:`L_{\max}` like the multipoles of an orbital centred
    outside the sphere.
    """
    n_lm, n_r = (l_max + 1) ** 2, nodes.size
    out = np.zeros((len(ms), n_lm, n_r))
    if float(np.linalg.norm(displacement)) < 1.0e-10:
        if l > l_max:
            return out
        values = radial(nodes) * (nodes <= r_end)
        for i, m in enumerate(ms):
            out[i, l * l + l + m] = values
        return out
    points = nodes[:, None, None] * _SPHERE_DIRS[None, :, :] - displacement  # (n_r, n_dirs, 3)
    distance = np.sqrt(np.einsum('rdi,rdi->rd', points, points))
    values = np.where(distance <= r_end, radial(np.minimum(distance, r_end)), 0.0)
    harmonics = real_harmonics(l, points)[np.asarray(ms) + l]  # (n_m, n_r, n_dirs)
    orbitals = (harmonics * values[None]).reshape(-1, values.shape[1])
    projected = orbitals @ _harmonics_on_sphere(l_max).T  # (n_m n_r, n_lm)
    return np.transpose(projected.reshape(len(ms), n_r, n_lm), (0, 2, 1))


def _reaches(site, displacement: NDArray[np.float64], radius: float, tol: float) -> bool:
    """Whether an orbital of ``site`` centred at ``displacement`` reaches the sphere with an
    amplitude above ``tol`` times its largest value."""
    distance = float(np.linalg.norm(displacement))
    r = site.species.r
    shell = (r >= distance - radius) & (r <= distance + radius)
    if not np.any(shell):
        return distance - radius <= r[-1] and distance + radius >= r[0]
    for channel in site.species.channels:
        values = np.abs(channel.R_radial)
        if values[shell].max() >= tol * values.max():
            return True
    return False


def build_sphere_expansions(
    pao_catalog: PAOCatalog,
    a_cart: NDArray[np.float64],
    radii: NDArray[np.float64],
    *,
    l_max: int = SPHERE_L_MAX,
    n_r: int = SPHERE_RADIAL_NODES,
    pao_tol: float = SPHERE_PAO_TOL,
    reach_tol: float = SPHERE_REACH_TOL,
) -> SphereExpansions:
    r"""One-centre expansions of every orbital image that reaches an atomic sphere.

    Parameters
    ----------
    pao_catalog : PAOCatalog
        Loaded by :func:`~PAOFLOW.hamiltonian.nonlocal_velocity.load_pao_orbitals`.
    a_cart : ndarray, shape ``(3, 3)``
        Lattice vectors (rows, bohr).
    radii : ndarray, shape ``(natoms,)``
        :func:`sphere_radii`.
    l_max : int, optional
        Largest :math:`L` of the expansions (at most 7).
    n_r : int, optional
        Gauss-Legendre nodes on :math:`[0, R_a]`.
    pao_tol : float, optional
        Relative tail threshold of the orbital cutoffs.
    reach_tol : float, optional
        An orbital image enters a sphere when its radial function reaches it with more than
        ``reach_tol`` times its largest value.

    Returns
    -------
    SphereExpansions

    Raises
    ------
    ValueError
        ``l_max`` outside ``0..7`` or ``n_r < 2``.
    """
    if not 0 <= l_max <= SPHERE_L_MAX:
        raise ValueError(f'l_max must be in 0..{SPHERE_L_MAX}, got {l_max}')
    if n_r < 2:
        raise ValueError(f'n_r must be at least 2, got {n_r}')
    a_cart = np.asarray(a_cart, dtype=float)
    sites = pao_catalog.sites
    splines = {
        (label, index): CubicSpline(species.r, channel.R_radial)
        for label, species in pao_catalog.species.items()
        for index, channel in enumerate(species.channels)
    }
    cutoffs = [site_pao_cutoff(site, tol=pao_tol) for site in sites]
    x, w = np.polynomial.legendre.leggauss(n_r)
    all_nodes, all_weights, blocks = [], [], []
    for a, centre in enumerate(sites):
        radius = float(radii[a])
        nodes = 0.5 * radius * (x + 1.0)
        all_nodes.append(nodes)
        all_weights.append(0.5 * radius * w * nodes**2)
        reach = max(cutoffs) + radius
        n1, n2, n3 = _lattice_search_bounds(a_cart, reach)
        sphere_blocks = []
        for j, site in enumerate(sites):
            deltas, expansions = [], []
            for i1 in range(-n1, n1 + 1):
                for i2 in range(-n2, n2 + 1):
                    for i3 in range(-n3, n3 + 1):
                        delta = i1 * a_cart[0] + i2 * a_cart[1] + i3 * a_cart[2]
                        displacement = site.tau + delta - centre.tau
                        if float(np.linalg.norm(displacement)) > cutoffs[j] + radius:
                            continue
                        if not _reaches(site, displacement, radius, reach_tol):
                            continue
                        block = _site_expansion(site, splines, displacement, nodes, l_max)
                        if np.abs(block).max() > 0.0:
                            deltas.append(delta.copy())
                            expansions.append(block)
            if deltas:
                sphere_blocks.append((j, np.array(deltas), np.array(expansions)))
        blocks.append(sphere_blocks)
    return SphereExpansions(
        atoms=list(range(len(sites))),
        radii=np.asarray(radii, dtype=float),
        nodes=np.array(all_nodes),
        weights=np.array(all_weights),
        l_max=l_max,
        blocks=blocks,
        basis_offsets=[site.basis_offset for site in sites],
        orbitals_per_site=[len(site.orbitals) for site in sites],
        nawf=pao_catalog.total_nlm,
    )


def _site_expansion(site, splines, displacement, nodes, l_max) -> NDArray[np.float64]:
    """``(n_orbitals_site, n_lm, n_r)`` expansions of the orbitals of one site image."""
    out = np.zeros((len(site.orbitals), (l_max + 1) ** 2, nodes.size))
    by_channel: dict = {}
    for position, orbital in enumerate(site.orbitals):
        by_channel.setdefault(orbital.channel_index, []).append((position, orbital.m))
    r_end = float(site.species.r[-1])
    for channel_index, members in by_channel.items():
        channel = site.species.channels[channel_index]
        positions = [p for p, _ in members]
        out[positions] = one_centre_expansion(
            splines[(site.label, channel_index)],
            r_end,
            channel.l,
            [m for _, m in members],
            displacement,
            nodes,
            l_max,
        )
    return out


def sphere_bloch_sums(
    expansions: SphereExpansions, sphere_index: int, k_points_cart: NDArray[np.float64]
) -> NDArray[np.complex128]:
    r"""Bloch sums of the one-centre expansions inside one sphere.

    Parameters
    ----------
    expansions : SphereExpansions
    sphere_index : int
        The sphere (atom).
    k_points_cart : ndarray, shape ``(nk, 3)``
        Cartesian inverse bohr (no :math:`2\pi`).

    Returns
    -------
    ndarray, shape ``(nk, nawf, (l_max+1)^2, n_r)``, complex
        :math:`G^a_{j,LM}(\mathbf k; r) = \sum_{\mathbf R} e^{i\mathbf k\cdot\mathbf R}
        f^{j\mathbf R}_{a,LM}(r)`, the expansion about atom :math:`a` of the Bloch orbital
        :math:`j`, in the orbital convention of the tables.
    """
    k = np.asarray(k_points_cart, dtype=float).reshape(-1, 3)
    n_r = expansions.weights[sphere_index].size
    bloch = np.zeros((k.shape[0], expansions.nawf, (expansions.l_max + 1) ** 2, n_r), dtype=complex)
    for site, deltas, block in expansions.blocks[sphere_index]:
        start = expansions.basis_offsets[site]
        stop = start + expansions.orbitals_per_site[site]
        phases = np.exp(1j * (k @ deltas.T))  # (nk, n_images)
        bloch[:, start:stop] += np.tensordot(phases, block, axes=(1, 0))
    return bloch


def sphere_angular_momentum_kspace(
    expansions: SphereExpansions,
    k_points_cart: NDArray[np.float64],
    *,
    with_overlap: bool = False,
) -> NDArray[np.complex128] | tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    r""":math:`\tilde L(\mathbf k)`, the angular momentum in the spheres between the atomic orbitals.

    Parameters
    ----------
    expansions : SphereExpansions
    k_points_cart : ndarray, shape ``(nk, 3)``
        Cartesian inverse bohr (no :math:`2\pi`).
    with_overlap : bool, optional
        Also return :math:`\langle\varphi_i|\sum_a\theta_a|\varphi_j\rangle(\mathbf k)`, the
        overlap inside the spheres (a check).

    Returns
    -------
    ndarray, shape ``(nk, 3, nawf, nawf)``, complex
        Hermitian, units of :math:`\hbar`, in the orbital order and convention of the tables.
        With ``with_overlap``, also the ``(nk, nawf, nawf)`` overlap in the spheres.
    """
    k = np.asarray(k_points_cart, dtype=float).reshape(-1, 3)
    nk, n, l_max = k.shape[0], expansions.nawf, expansions.l_max
    blocks_l = angular_momentum_blocks(l_max)
    out = np.zeros((nk, 3, n, n), dtype=complex)
    theta = np.zeros((nk, n, n), dtype=complex) if with_overlap else None
    for s in range(len(expansions.blocks)):
        weights = expansions.weights[s]
        bloch = sphere_bloch_sums(expansions, s, k)
        weighted = bloch * weights  # w r^2 on the radial axis
        flat = np.conj(bloch).reshape(nk, n, -1)
        if with_overlap:
            theta += flat @ np.transpose(weighted.reshape(nk, n, -1), (0, 2, 1))
        for alpha in range(3):
            acted = np.zeros_like(weighted)
            for big_l in range(1, l_max + 1):
                rows = slice(big_l * big_l, (big_l + 1) * (big_l + 1))
                acted[:, :, rows] = np.einsum(
                    'MN,kjNr->kjMr', blocks_l[big_l][alpha], weighted[:, :, rows]
                )
            out[:, alpha] += flat @ np.transpose(acted.reshape(nk, n, -1), (0, 2, 1))
    out = 0.5 * (out + np.conj(np.transpose(out, (0, 1, 3, 2))))
    if with_overlap:
        return out, 0.5 * (theta + np.conj(np.transpose(theta, (0, 2, 1))))
    return out


def partial_wave_radial_inside(upf, radius: float) -> NDArray[np.float64]:
    r"""Radial integrals :math:`\int_0^{R}(u_i u_j - \tilde u_i\tilde u_j)\,dr` of the PAW partial waves.

    Parameters
    ----------
    upf : UPF
        A PAW dataset with ``PP_FULL_WFC`` (:attr:`aewfc`, :attr:`pswfc_partial`, :math:`u = rR`).
    radius : float
        Upper limit (bohr); the integrand vanishes beyond the augmentation sphere.

    Returns
    -------
    ndarray, shape ``(nbeta, nbeta)``
    """
    r = np.asarray(upf.r, dtype=float)
    inside = int(np.searchsorted(r, radius, side='right'))
    rr = np.append(r[:inside], radius)
    nb = len(upf.beta)
    out = np.zeros((nb, nb))
    for i in range(nb):
        for j in range(nb):
            diff = np.asarray(upf.aewfc[i]) * np.asarray(upf.aewfc[j]) - np.asarray(
                upf.pswfc_partial[i]
            ) * np.asarray(upf.pswfc_partial[j])
            values = np.append(diff[:inside], np.interp(radius, r, diff))
            out[i, j] = np.trapezoid(values, rr)
    return out


def partial_wave_charge_blocks(upf, radius: float) -> NDArray[np.float64]:
    r"""PAW charge inside a sphere by angular momentum, in the projector basis of the dataset.

    Parameters
    ----------
    upf : UPF
        A PAW dataset with ``PP_FULL_WFC`` (:func:`partial_wave_radial_inside`) and the
        angular momentum ``l`` of every projector in ``beta``.
    radius : float
        Sphere radius (bohr).

    Returns
    -------
    ndarray, shape ``(l_top + 1, np, np)``
        Block :math:`l`: :math:`\delta_{l_il}\,\delta_{l_jl}\,\delta_{m_im_j}
        \int_0^{R}(u_iu_j - \tilde u_i\tilde u_j)\,dr`, with :math:`l_{\rm top}` the largest
        projector :math:`l` and :math:`np = \sum_i (2l_i + 1)` in the order of ``beta`` and of
        :math:`m` within each projector (the order of ``q_blocks``).

    Notes
    -----
    The charge of a state :math:`|\psi\rangle` inside the sphere in the channel :math:`l` is
    the pseudo part plus

    .. math::

        \Delta Q_l = \sum_{ij} \langle\psi|\tilde p_i\rangle\,\delta_{l_il}\delta_{l_jl}
            \delta_{m_im_j}\int_0^{R}(u_iu_j - \tilde u_i\tilde u_j)\,dr\,
            \langle\tilde p_j|\psi\rangle .
    """
    radial = partial_wave_radial_inside(upf, radius)
    ls = [int(b['l']) for b in upf.beta]
    offsets = np.concatenate([[0], np.cumsum([2 * l + 1 for l in ls])]).astype(int)
    out = np.zeros((max(ls) + 1, offsets[-1], offsets[-1]))
    for i, l_i in enumerate(ls):
        for j, l_j in enumerate(ls):
            if l_i == l_j:
                out[l_i, offsets[i] : offsets[i + 1], offsets[j] : offsets[j + 1]] = radial[
                    i, j
                ] * np.eye(2 * l_i + 1)
    return out


@dataclass
class SphereAugmentation:
    r"""PAW one-centre terms of the sphere operator.

    Attributes
    ----------
    projectors : ProjectorAugmentation
        :func:`~PAOFLOW.hamiltonian.position_dipoles.build_projector_augmentation`: the overlaps
        :math:`\langle\tilde p^a|\tilde\varphi\rangle` and :math:`q^a`.
    angular_blocks : list of ndarray
        Per augmented atom, ``(3, np_a, np_a)``: :math:`\delta_{l_il_j}\,
        \langle Y_{lm}|\mathbf L|Y_{lm'}\rangle\int_0^{R_a}(u_iu_j - \tilde u_i\tilde u_j)\,dr`,
        in the projector order of ``q_blocks``.
    charge_blocks : list of ndarray
        Per augmented atom, :func:`partial_wave_charge_blocks`: the PAW charge inside the sphere
        by angular momentum (the sphere PDOS).
    """

    projectors: object
    angular_blocks: list
    charge_blocks: list


def build_sphere_augmentation(
    data_controller,
    pao_catalog: PAOCatalog,
    radii: NDArray[np.float64],
    *,
    caller: str = 'orbital_operator(method="sphere")',
    **table_params,
) -> SphereAugmentation | None:
    r"""The PAW terms of the sphere operator, or ``None`` without augmented species.

    Parameters
    ----------
    data_controller : DataController
        As :func:`~PAOFLOW.hamiltonian.position_dipoles.build_projector_augmentation`.
    pao_catalog : PAOCatalog
    radii : ndarray, shape ``(natoms,)``
        Sphere radii (bohr).
    caller : str, optional
        The public call, for the messages.
    **table_params
        ``q_max``, ``n_q``, ``pao_tol`` of the projector overlaps.

    Returns
    -------
    SphereAugmentation or None

    Raises
    ------
    NotImplementedError
        Ultrasoft data without partial waves (no all-electron angular momentum inside the
        sphere), and fully relativistic runs with augmented species (the partial waves depend on
        :math:`j`: no spinor version).
    """
    from ..inputs.pseudopotentials import load_pseudopotentials
    from .position_dipoles import build_projector_augmentation

    arrays, attributes = data_controller.data_dicts()
    species_upf = load_pseudopotentials(data_controller)
    augmented = {
        name
        for name, upf in species_upf.items()
        if getattr(upf, 'ptype', 'NC') != 'NC' or getattr(upf, 'has_augmentation', False)
    }
    if not augmented:
        return None
    missing = sorted(
        name for name in augmented if getattr(species_upf[name], 'aewfc', None) is None
    )
    if missing:
        raise NotImplementedError(
            '%s: %s carry no all-electron partial waves (ultrasoft data); the states inside the '
            'spheres need PAW datasets with PP_FULL_WFC or norm-conserving pseudopotentials'
            % (caller, missing)
        )
    if attributes.get('dftSO', False) and not attributes.get('adhoc_SO', False):
        raise NotImplementedError(
            '%s with spin-orbit coupling and PAW datasets: the one-centre term has no spinor '
            'version (norm-conserving pseudopotentials only)' % caller
        )
    projectors = build_projector_augmentation(data_controller, pao_catalog, **table_params)
    blocks, charges = [], []
    for atom in projectors.atoms:
        upf = species_upf[arrays['atoms'][atom]]
        radial = partial_wave_radial_inside(upf, float(radii[atom]))
        ls = [int(b['l']) for b in upf.beta]
        offsets = np.concatenate([[0], np.cumsum([2 * l + 1 for l in ls])])
        block = np.zeros((3, offsets[-1], offsets[-1]), dtype=complex)
        spans = [slice(offsets[i], offsets[i + 1]) for i in range(len(ls))]
        for i, l_i in enumerate(ls):
            for j, l_j in enumerate(ls):
                if l_i == l_j and l_i > 0:
                    block[:, spans[i], spans[j]] = radial[i, j] * angular_momentum_matrices(l_i)
        blocks.append(block)
        charges.append(partial_wave_charge_blocks(upf, float(radii[atom])))
    return SphereAugmentation(projectors=projectors, angular_blocks=blocks, charge_blocks=charges)


def projector_bloch_sums(
    projectors, augmented_index: int, k_points_cart: NDArray[np.float64]
) -> NDArray[np.complex128]:
    r"""Bloch sums :math:`B^a(\mathbf k) = \langle\tilde p^a|\tilde\varphi(\mathbf k)\rangle` of one augmented atom.

    Parameters
    ----------
    projectors : ProjectorAugmentation
        :func:`~PAOFLOW.hamiltonian.position_dipoles.build_projector_augmentation`.
    augmented_index : int
        Position of the atom in ``projectors.atoms``.
    k_points_cart : ndarray, shape ``(nk, 3)``
        Cartesian inverse bohr.

    Returns
    -------
    ndarray, shape ``(nk, np_a, nawf)``, complex
        In the projector order of ``q_blocks`` and the orbital convention of the tables.
    """
    k = np.asarray(k_points_cart, dtype=float).reshape(-1, 3)
    nproj = projectors.q_blocks[augmented_index].shape[0]
    bloch = np.zeros((k.shape[0], nproj, projectors.nawf), dtype=complex)
    for ja, site, delta, block in projectors.overlaps:
        if ja != augmented_index:
            continue
        start = projectors.basis_offsets[site]
        stop = start + projectors.orbitals_per_site[site]
        bloch[:, :, start:stop] += np.exp(1j * (k @ delta))[:, None, None] * block[None]
    return bloch


def augmentation_terms_kspace(
    augmentation: SphereAugmentation, k_points_cart: NDArray[np.float64]
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    r"""PAW corrections to :math:`\tilde L(\mathbf k)` and :math:`S(\mathbf k)`.

    Parameters
    ----------
    augmentation : SphereAugmentation
    k_points_cart : ndarray, shape ``(nk, 3)``
        Cartesian inverse bohr.

    Returns
    -------
    angular, overlap : ndarray
        ``(nk, 3, nawf, nawf)`` :math:`\sum_a B^{a\dagger}\Delta L^a B^a` and ``(nk, nawf, nawf)``
        :math:`\sum_a B^{a\dagger} q^a B^a`.
    """
    aug = augmentation.projectors
    k = np.asarray(k_points_cart, dtype=float).reshape(-1, 3)
    nk, n = k.shape[0], aug.nawf
    angular = np.zeros((nk, 3, n, n), dtype=complex)
    overlap = np.zeros((nk, n, n), dtype=complex)
    for ia in range(len(aug.atoms)):
        bloch = projector_bloch_sums(aug, ia, k)
        adjoint = np.conj(np.transpose(bloch, (0, 2, 1)))
        overlap += adjoint @ aug.q_blocks[ia] @ bloch
        for alpha in range(3):
            angular[:, alpha] += adjoint @ augmentation.angular_blocks[ia][alpha] @ bloch
    return angular, overlap


@dataclass
class SphereOperatorSetup:
    """Everything :func:`sphere_operator_kspace` needs, built once per run.

    Attributes
    ----------
    pao_catalog : PAOCatalog
    overlap_tables : PositionTables
        Two-centre overlaps (no dipoles).
    expansions : SphereExpansions
    augmentation : SphereAugmentation or None
    """

    pao_catalog: PAOCatalog
    overlap_tables: object
    expansions: SphereExpansions
    augmentation: SphereAugmentation | None


def build_sphere_operator_setup(
    data_controller,
    *,
    radii: dict | None = None,
    l_max: int = SPHERE_L_MAX,
    n_r: int = SPHERE_RADIAL_NODES,
    q_max: float = 20.0,
    n_q: int = 600,
    pao_tol: float = SPHERE_PAO_TOL,
    caller: str = 'orbital_operator(method="sphere")',
) -> SphereOperatorSetup:
    r"""Tables of the sphere operator of a run: overlaps, expansions and PAW terms.

    Parameters
    ----------
    data_controller : DataController
        PAOFLOW data after ``projections`` (PAO basis, species, ``a_vectors``, ``alat``).
    radii : dict, optional
        ``{label: radius}`` (bohr); the species not given take :func:`default_sphere_radii`, the
        bonds split where the densities of the free pseudo-atoms (:func:`atomic_densities`) are
        equal.
    l_max, n_r : int, optional
        :func:`build_sphere_expansions`.
    q_max, n_q, pao_tol : optional
        Table parameters (:func:`~PAOFLOW.hamiltonian.position_dipoles.build_position_tables`).
    caller : str, optional
        The public call, for the messages of :func:`build_sphere_augmentation`.

    Returns
    -------
    SphereOperatorSetup
    """
    from .position_dipoles import build_position_tables, enumerate_pao_pairs

    arrays, attributes = data_controller.data_dicts()
    pao_catalog = arrays.get('_NL_pao_catalog') or load_pao_orbitals(data_controller)
    arrays['_NL_pao_catalog'] = pao_catalog
    a_cart = np.asarray(arrays['a_vectors'], dtype=float) * float(attributes['alat'])
    radius_of_atom = sphere_radii(pao_catalog, a_cart, radii, atomic_densities(data_controller))
    augmentation = build_sphere_augmentation(
        data_controller,
        pao_catalog,
        radius_of_atom,
        caller=caller,
        q_max=q_max,
        n_q=n_q,
        pao_tol=pao_tol,
    )
    pairs = enumerate_pao_pairs(pao_catalog, a_cart, pao_tol=pao_tol)
    tables = build_position_tables(pao_catalog, pairs, q_max=q_max, n_q=n_q, include_dipole=False)
    expansions = build_sphere_expansions(
        pao_catalog, a_cart, radius_of_atom, l_max=l_max, n_r=n_r, pao_tol=pao_tol
    )
    return SphereOperatorSetup(pao_catalog, tables, expansions, augmentation)


def overlap_inverse_sqrt(overlap: NDArray[np.complex128]) -> NDArray[np.complex128]:
    r""":math:`S(\mathbf k)^{-1/2}` of the PAO overlap, Hermitized first.

    Parameters
    ----------
    overlap : ndarray, shape ``(nk, n, n)``, complex

    Returns
    -------
    ndarray, shape ``(nk, n, n)``, complex

    Raises
    ------
    ValueError
        If :math:`S(\mathbf k)` is not positive definite.
    """
    overlap = 0.5 * (overlap + np.conj(np.transpose(overlap, (0, 2, 1))))
    values, vectors = np.linalg.eigh(overlap)
    if values.min() <= 0.0:
        raise ValueError(
            'the PAO overlap S(k) is not positive definite (smallest eigenvalue %.3e): linearly '
            'dependent orbitals' % values.min()
        )
    return (vectors / np.sqrt(values)[:, None, :]) @ np.conj(np.transpose(vectors, (0, 2, 1)))


def sphere_operator_kspace(
    setup: SphereOperatorSetup, k_points_cart: NDArray[np.float64]
) -> NDArray[np.complex128]:
    r""":math:`L^{\rm sph}(\mathbf k) = S^{-1/2}\tilde L S^{-1/2}` in the orbital convention of the tables.

    Parameters
    ----------
    setup : SphereOperatorSetup
    k_points_cart : ndarray, shape ``(nk, 3)``
        Cartesian inverse bohr.

    Returns
    -------
    ndarray, shape ``(nk, 3, nawf, nawf)``, complex
        Hermitian, units of :math:`\hbar`.

    Raises
    ------
    ValueError
        If :math:`S(\mathbf k)` is not positive definite.
    """
    from .position_dipoles import assemble_overlap_kspace

    k = np.asarray(k_points_cart, dtype=float).reshape(-1, 3)
    overlap = assemble_overlap_kspace(setup.overlap_tables, k)
    angular = sphere_angular_momentum_kspace(setup.expansions, k)
    if setup.augmentation is not None:
        d_angular, d_overlap = augmentation_terms_kspace(setup.augmentation, k)
        angular = angular + d_angular
        overlap = overlap + d_overlap
    inverse_sqrt = overlap_inverse_sqrt(overlap)
    out = inverse_sqrt[:, None] @ angular @ inverse_sqrt[:, None]
    return 0.5 * (out + np.conj(np.transpose(out, (0, 1, 3, 2))))


def sphere_operator_on_grid(
    data_controller, kgrid_2pi_alat: NDArray[np.float64], setup: SphereOperatorSetup
) -> NDArray[np.complex128]:
    r"""The sphere operator on k-points of PAOFLOW's grid, in the orbital basis of the Hamiltonian.

    Parameters
    ----------
    data_controller : DataController
        ``alat``, ``dftSO``, ``adhoc_SO``.
    kgrid_2pi_alat : ndarray, shape ``(3, nk)`` or ``(nk, 3)``
        Cartesian k-points in units of :math:`2\pi/a`.
    setup : SphereOperatorSetup

    Returns
    -------
    ndarray, shape ``(nk, 3, n, n)``, complex
        With PAOFLOW's orbital signs; ``n = 2 nawf`` with spin-orbit (the operator acts on the
        orbital part, :func:`~PAOFLOW.hamiltonian.position_dipoles.to_paoflow_orbital_basis`).
    """
    from .position_dipoles import to_paoflow_orbital_basis

    attributes = data_controller.data_attributes
    k_cart = _kgrid_to_cart(kgrid_2pi_alat, float(attributes['alat']))
    n = setup.expansions.nawf
    width = (setup.expansions.l_max + 1) ** 2 * setup.expansions.nodes.shape[1]
    kblock = max(1, int(1.0e9 // (16 * (4 * n * width + 12 * n * n))))
    out = []
    for start in range(0, k_cart.shape[0], kblock):
        out.append(sphere_operator_kspace(setup, k_cart[start : start + kblock]))
    operator = np.concatenate(out) if out else np.zeros((0, 3, n, n), dtype=complex)
    return to_paoflow_orbital_basis(operator, setup.pao_catalog, attributes)


def local_kgrid(data_controller) -> NDArray[np.float64]:
    r"""The k-points of ``v_k`` on this rank, Cartesian in units of :math:`2\pi/a`.

    Parameters
    ----------
    data_controller : DataController
        ``arrays['kgrid']`` (the full grid, ``(3, nk)``), ``mpisize`` and ``npool``.

    Returns
    -------
    ndarray, shape ``(3, nk_local)``
        The ``scatter_full`` layout of the eigenvectors.
    """
    arrays, attributes = data_controller.data_dicts()
    kgrid = np.asarray(arrays['kgrid'])
    if attributes.get('mpisize', 1) > 1:
        from ..utils.communication import scatter_full_indices

        kgrid = kgrid[:, scatter_full_indices(kgrid.shape[1], attributes['npool'])]
    return kgrid


def orbital_operator_geometry(data_controller) -> NDArray[np.complex128]:
    r"""The sphere operator at the local k-points, built on first use and cached.

    Parameters
    ----------
    data_controller : DataController
        After :meth:`~PAOFLOW.PAOFLOW.PAOFLOW.orbital_operator` with ``method='sphere'``
        (``arrays['_LS_setup']``), and :meth:`~PAOFLOW.PAOFLOW.PAOFLOW.pao_eigh`.

    Returns
    -------
    ndarray, shape ``(nk_local, 3, n, n)``, complex
        :func:`sphere_operator_on_grid` at the k-points of ``v_k`` on this rank (the
        ``scatter_full`` layout), cached as ``arrays['orbital_operator_k']`` with the grid it was
        built on.

    Raises
    ------
    RuntimeError
        No sphere setup, or a k layout or basis that does not match ``v_k``.
    """
    arrays, attributes = data_controller.data_dicts()
    setup = arrays.get('_LS_setup')
    if setup is None:
        raise RuntimeError(
            "the sphere orbital operator needs orbital_operator(method='sphere') first"
        )
    kgrid = local_kgrid(data_controller)
    key = (kgrid.shape, float(np.sum(kgrid)), float(np.sum(kgrid**2)))
    if arrays.get('_LS_grid_key') != key or 'orbital_operator_k' not in arrays:
        nk_local = arrays['v_k'].shape[0]
        if kgrid.shape[1] != nk_local:
            raise RuntimeError(
                'sphere orbital operator: %d local k-points, v_k has %d'
                % (kgrid.shape[1], nk_local)
            )
        operator = sphere_operator_on_grid(data_controller, kgrid, setup)
        if operator.shape[-1] != arrays['v_k'].shape[1]:
            raise RuntimeError(
                'sphere orbital operator: %d orbitals, the Hamiltonian %d (a doubled cell? call '
                "orbital_operator(method='sphere') on the cell of the Hamiltonian)"
                % (operator.shape[-1], arrays['v_k'].shape[1])
            )
        arrays['orbital_operator_k'] = operator
        arrays['_LS_grid_key'] = key
    return arrays['orbital_operator_k']


def drop_orbital_operator_geometry(arrays: dict) -> None:
    """Remove the cache of :func:`orbital_operator_geometry` (a new grid or a new operator)."""
    arrays.pop('orbital_operator_k', None)
    arrays.pop('_LS_grid_key', None)


def require_atomic_orbital_operator(attributes: dict, caller: str) -> None:
    """Raise when ``caller``, which has no sphere version, meets ``orbital_operator(method='sphere')``.

    Parameters
    ----------
    attributes : dict
        ``attributes['orbital_operator']``.
    caller : str
        The public method, for the message.

    Raises
    ------
    NotImplementedError
        After ``orbital_operator(method='sphere')``.
    """
    if attributes.get('orbital_operator') == 'sphere':
        raise NotImplementedError(
            f"{caller} has no version with orbital_operator(method='sphere'), which serves the "
            'orbital currents and densities of orbital_Hall, kubo_response and '
            f"kubo_optical_response; call orbital_operator() (method='atomic') before {caller}"
        )
