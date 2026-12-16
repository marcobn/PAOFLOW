"""Unit tests for :mod:`PAOFLOW.hamiltonian.sphere_angular_momentum`.

Gaussian orbitals in large cells. The one-centre expansions are checked against a direct
quadrature of the orbitals inside the sphere with the angular momentum applied by finite
differences, independent of the harmonic expansion; the on-site blocks against the radial weights
of the atomic matrices; the k-dependence against time reversal; the radii against overlap and,
with exponential densities, against the analytic crossing of the densities.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from PAOFLOW.hamiltonian._two_center import real_spherical_harmonic
from PAOFLOW.hamiltonian.orbital_angular_momentum import (
    angular_momentum_matrices,
    on_site_angular_momentum,
)
from PAOFLOW.hamiltonian.position_dipoles import build_position_tables, enumerate_pao_pairs
from PAOFLOW.hamiltonian.sphere_angular_momentum import (
    SPHERE_SPLIT_RANGE,
    SphereOperatorSetup,
    angular_momentum_blocks,
    bond_split,
    build_sphere_expansions,
    default_sphere_radii,
    partial_wave_radial_inside,
    sphere_angular_momentum_kspace,
    sphere_operator_kspace,
    sphere_radii,
)

from .test_orbital_angular_momentum import MESH, _species
from .test_position_dipoles import _catalog, si_data_controller  # noqa: F401 (fixture)

pytestmark = pytest.mark.unit

BOX = 30.0 * np.eye(3)


def _gaussian(l: int, alpha: float, m: int, centre, points):
    """Normalised r^l exp(-alpha r^2) Y_lm about ``centre`` (the radial function of _species)."""
    radial = MESH**l * np.exp(-alpha * MESH * MESH)
    norm = np.sqrt(np.trapezoid(MESH**2 * radial**2, MESH))
    d = points - centre
    r = np.linalg.norm(d, axis=-1)
    return r**l * np.exp(-alpha * r * r) / norm * real_spherical_harmonic(l, m, d)


def _direct_matrix(orbitals, radius, n_r=48, n_theta=40, n_phi=81, h=1.0e-5):
    """<f_i| theta(R - r) L |f_j> about the origin by direct quadrature, L by finite differences."""
    x, w = np.polynomial.legendre.leggauss(n_r)
    r = 0.5 * radius * (x + 1.0)
    wr = 0.5 * radius * w * r * r
    c, wc = np.polynomial.legendre.leggauss(n_theta)
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    s = np.sqrt(1.0 - c * c)
    dirs = np.stack(
        [np.outer(s, np.cos(phi)), np.outer(s, np.sin(phi)), np.outer(c, np.ones(n_phi))], axis=-1
    ).reshape(-1, 3)
    wd = np.outer(wc, np.full(n_phi, 2.0 * np.pi / n_phi)).reshape(-1)
    points = (r[:, None, None] * dirs[None]).reshape(-1, 3)
    weights = (wr[:, None] * wd[None]).reshape(-1)
    values = np.array([f(points) for f in orbitals])
    gradients = []
    for f in orbitals:
        g = []
        for axis in range(3):
            step = np.zeros(3)
            step[axis] = h
            g.append((f(points + step) - f(points - step)) / (2.0 * h))
        gradients.append(np.array(g))
    gradients = np.array(gradients)  # (n, 3, npts)
    out = np.zeros((3, len(orbitals), len(orbitals)), dtype=complex)
    for alpha in range(3):
        b, c_ = (alpha + 1) % 3, (alpha + 2) % 3
        acted = -1j * (points[:, b] * gradients[:, c_] - points[:, c_] * gradients[:, b])
        out[alpha] = (values * weights) @ acted.T
    return out


def _site_orbitals(shells, centre):
    """Callables of the orbitals of one site, in the order of _catalog (QE magnetic order)."""
    from PAOFLOW.hamiltonian.nonlocal_velocity import qe_m_index_to_std

    out = []
    for l, alpha in shells:
        for qe_m in range(1, 2 * l + 2):
            m = qe_m_index_to_std(qe_m, l)
            out.append(lambda p, l=l, a=alpha, m=m: _gaussian(l, a, m, centre, p))
    return out


SHELLS_A = [(0, 0.9), (1, 0.7)]
SHELLS_B = [(1, 0.6), (2, 0.8)]
TAU_B = np.array([2.6, 1.2, 0.9])


def _two_sites():
    catalog = _catalog(
        [_species('A', SHELLS_A), _species('B', SHELLS_B)], np.array([np.zeros(3), TAU_B])
    )
    return catalog


def test_off_centre_expansion_matches_direct_quadrature():
    catalog = _two_sites()
    radii = np.array([1.4, 1.2])
    direct = _direct_matrix(
        _site_orbitals(SHELLS_A, np.zeros(3)) + _site_orbitals(SHELLS_B, TAU_B), radii[0]
    )
    errors = {}
    for l_max in (3, 7):
        expansions = build_sphere_expansions(catalog, BOX, radii, l_max=l_max)
        expansions.blocks[1] = []  # the sphere of A only
        tilde = sphere_angular_momentum_kspace(expansions, np.zeros((1, 3)))[0]
        errors[l_max] = np.abs(tilde - direct).max() / np.abs(direct).max()
    assert np.abs(direct).max() > 0.1
    assert errors[7] < 2.0e-4
    assert errors[7] < 0.1 * errors[3]


def test_on_site_block_is_the_radial_weight_of_the_atomic_matrix():
    shells = [(1, 0.5), (2, 0.6)]
    catalog = _catalog([_species('A', shells)], np.zeros((1, 3)))
    radius = 1.1
    expansions = build_sphere_expansions(catalog, BOX, np.array([radius]))
    tilde = sphere_angular_momentum_kspace(expansions, np.zeros((1, 3)))[0]
    inside = MESH <= radius
    offset = 0
    for channel in catalog.species['A'].channels:
        size = 2 * channel.l + 1
        weight = np.trapezoid((MESH**2 * channel.R_radial**2)[inside], MESH[inside])
        np.testing.assert_allclose(
            tilde[:, offset : offset + size, offset : offset + size],
            weight * angular_momentum_matrices(channel.l),
            atol=2e-5,
        )
        offset += size
    assert np.abs(tilde[:, :3, 3:]).max() < 1e-12  # p and d do not mix on site


def test_large_sphere_gives_the_atomic_operator():
    shells = [(0, 1.0), (1, 0.8), (2, 0.9)]
    catalog = _catalog([_species('A', shells)], np.zeros((1, 3)))
    expansions = build_sphere_expansions(catalog, BOX, np.array([11.0]))
    tables = build_position_tables(catalog, enumerate_pao_pairs(catalog, BOX), include_dipole=False)
    setup = SphereOperatorSetup(catalog, tables, expansions, None)
    k = np.array([[0.0, 0.0, 0.0], [0.05, -0.02, 0.07]])
    operator = sphere_operator_kspace(setup, k)
    for ik in range(2):
        np.testing.assert_allclose(operator[ik], on_site_angular_momentum(catalog), atol=1e-6)


def test_hermitian_and_odd_under_time_reversal():
    a_cart = 4.6 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    catalog = _catalog(
        [_species('A', [(0, 0.5), (1, 0.4)]), _species('B', [(1, 0.45), (2, 0.6)])],
        np.array([np.zeros(3), 0.25 * a_cart.sum(axis=0)]),
    )
    radii = sphere_radii(catalog, a_cart)
    expansions = build_sphere_expansions(catalog, a_cart, radii, l_max=5)
    tables = build_position_tables(
        catalog, enumerate_pao_pairs(catalog, a_cart), include_dipole=False
    )
    setup = SphereOperatorSetup(catalog, tables, expansions, None)
    k = np.array([[0.11, -0.07, 0.23]])
    plus, minus = sphere_operator_kspace(setup, k)[0], sphere_operator_kspace(setup, -k)[0]
    np.testing.assert_allclose(plus, np.conj(np.transpose(plus, (0, 2, 1))), atol=1e-12)
    np.testing.assert_allclose(minus, -np.conj(plus), atol=1e-10)
    assert np.abs(plus).max() > 1e-2


def test_overlap_inside_the_spheres_is_below_the_overlap():
    """0 <= <phi|theta|phi> <= S as operators: the spheres hold part of every combination."""
    from PAOFLOW.hamiltonian.position_dipoles import assemble_overlap_kspace

    catalog = _two_sites()
    expansions = build_sphere_expansions(catalog, BOX, np.array([1.4, 1.2]))
    _, theta = sphere_angular_momentum_kspace(expansions, np.zeros((1, 3)), with_overlap=True)
    tables = build_position_tables(catalog, enumerate_pao_pairs(catalog, BOX), include_dipole=False)
    overlap = assemble_overlap_kspace(tables, np.zeros((1, 3)))
    assert np.linalg.eigvalsh(theta[0]).min() > -1e-10
    assert np.linalg.eigvalsh(overlap[0] - theta[0]).min() > -1e-6


def test_silicon_pseudo_orbitals(si_data_controller):  # noqa: F811 (fixture)
    """The ONCV Si orbitals: tables of both spheres, Hermitian, odd under time reversal, and the
    overlap inside the spheres between 0 and S."""
    from PAOFLOW.hamiltonian.position_dipoles import assemble_overlap_kspace
    from PAOFLOW.hamiltonian.sphere_angular_momentum import build_sphere_operator_setup

    dc, alat, _ = si_data_controller
    setup = build_sphere_operator_setup(dc)
    # half the Si-Si bond
    np.testing.assert_allclose(setup.expansions.radii, 0.5 * np.sqrt(3.0) / 4.0 * alat, rtol=1e-12)
    k = np.array([[0.1, 0.2, -0.15], [-0.1, -0.2, 0.15]])
    operator = sphere_operator_kspace(setup, k)
    np.testing.assert_allclose(operator, np.conj(np.transpose(operator, (0, 1, 3, 2))), atol=1e-12)
    np.testing.assert_allclose(operator[1], -np.conj(operator[0]), atol=1e-10)
    _, theta = sphere_angular_momentum_kspace(setup.expansions, k[:1], with_overlap=True)
    overlap = assemble_overlap_kspace(setup.overlap_tables, k[:1])
    assert np.linalg.eigvalsh(theta[0]).min() > -1e-10
    assert np.linalg.eigvalsh(overlap[0] - theta[0]).min() > -1e-4


def test_angular_blocks_obey_the_algebra():
    for big_l, (lx, ly, lz) in enumerate(angular_momentum_blocks(4)):
        np.testing.assert_allclose(lx @ ly - ly @ lx, 1j * lz, atol=1e-9)
        np.testing.assert_allclose(
            np.sort(np.linalg.eigvalsh(lz)), np.arange(-big_l, big_l + 1), atol=1e-9
        )


def test_radii_default_overlap_and_labels():
    catalog = _two_sites()
    distance = float(np.linalg.norm(TAU_B))
    radii = default_sphere_radii(catalog, BOX)
    assert radii == pytest.approx({'A': 0.5 * distance, 'B': 0.5 * distance})
    np.testing.assert_allclose(sphere_radii(catalog, BOX, {'A': 1.0}), [1.0, 0.5 * distance])
    with pytest.raises(ValueError, match='overlap'):
        sphere_radii(catalog, BOX, {'A': distance, 'B': 1.0})
    with pytest.raises(ValueError, match='not among the species'):
        sphere_radii(catalog, BOX, {'C': 1.0})
    with pytest.raises(ValueError, match='positive'):
        sphere_radii(catalog, BOX, {'A': -1.0})


DENSITY_MESH = np.linspace(1.0e-3, 30.0, 30001)


def _exponential(decay: float, scale: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    r"""``(r, n)`` with :math:`n = c\,e^{-r/\lambda}`, the layout of ``atomic_densities``."""
    return DENSITY_MESH, scale * np.exp(-DENSITY_MESH / decay)


def _crossing(decay_a: float, decay_b: float, distance: float, ratio: float = 1.0) -> float:
    r"""Where :math:`c_a e^{-x/\lambda_a} = c_b e^{-(d - x)/\lambda_b}`; ratio = c_a/c_b."""
    return (np.log(ratio) + distance / decay_b) / (1.0 / decay_a + 1.0 / decay_b)


def test_bond_split_at_the_crossing_of_the_densities():
    distance = 4.0
    big, small = _exponential(1.2), _exponential(0.8)
    expected = _crossing(1.2, 0.8, distance)  # 2.4 bohr: the larger atom takes more of the bond
    assert bond_split(big, small, distance) == pytest.approx(expected, abs=1e-5)
    assert bond_split(small, big, distance) == pytest.approx(distance - expected, abs=1e-5)
    # equal or missing densities: the middle
    assert bond_split(big, _exponential(1.2), distance) == pytest.approx(0.5 * distance)
    assert bond_split(big, None, distance) == pytest.approx(0.5 * distance)
    # a density that dominates the whole range: its end on the side of the weaker atom
    strong = _exponential(1.2, scale=1.0e6)
    assert _crossing(1.2, 0.8, distance, 1.0e6) > SPHERE_SPLIT_RANGE[1] * distance
    assert bond_split(strong, small, distance) == pytest.approx(SPHERE_SPLIT_RANGE[1] * distance)
    assert bond_split(small, strong, distance) == pytest.approx(SPHERE_SPLIT_RANGE[0] * distance)


def test_radii_touch_where_the_densities_cross():
    catalog = _two_sites()
    distance = float(np.linalg.norm(TAU_B))
    densities = {'A': _exponential(1.2), 'B': _exponential(0.8)}
    radii = default_sphere_radii(catalog, BOX, densities)
    split = _crossing(1.2, 0.8, distance)
    assert radii == pytest.approx({'A': split, 'B': distance - split}, abs=1e-5)
    assert radii['A'] > radii['B']
    np.testing.assert_allclose(
        sphere_radii(catalog, BOX, densities=densities), [radii['A'], radii['B']]
    )
    # one density for both species, or none for one of them: the middle of the bond
    same = default_sphere_radii(catalog, BOX, {'A': _exponential(1.0), 'B': _exponential(1.0)})
    assert same == pytest.approx({'A': 0.5 * distance, 'B': 0.5 * distance})
    missing = default_sphere_radii(catalog, BOX, {'A': _exponential(1.2), 'B': None})
    assert missing == pytest.approx({'A': 0.5 * distance, 'B': 0.5 * distance})


def test_radii_take_the_shortest_bond_of_every_species():
    """A-B-A on a line, the second bond longer: no two spheres overlap, A keeps its smallest R."""
    short, long = 3.0, 3.6
    taus = np.array([[0.0, 0.0, 0.0], [short, 0.0, 0.0], [short + long, 0.0, 0.0]])
    catalog = _catalog(
        [_species('A', SHELLS_A), _species('B', SHELLS_B), _species('A', SHELLS_A)], taus
    )
    densities = {'A': _exponential(1.2), 'B': _exponential(0.8)}
    radii = default_sphere_radii(catalog, BOX, densities)
    assert radii['B'] == pytest.approx(short - _crossing(1.2, 0.8, short), abs=1e-5)
    assert radii['A'] == pytest.approx(_crossing(1.2, 0.8, short), abs=1e-5)
    assert radii['A'] + radii['B'] <= short + 1e-9
    sphere_radii(catalog, BOX, densities=densities)  # no overlap error


def test_partial_wave_integrals_stop_at_the_radius():
    r = np.linspace(0.0, 4.0, 4001)
    ae = [r * np.exp(-r), r**2 * np.exp(-r)]
    ps = [r * np.exp(-1.2 * r), r**2 * np.exp(-1.1 * r)]
    upf = SimpleNamespace(r=r, beta=[{'l': 0}, {'l': 1}], aewfc=ae, pswfc_partial=ps)
    inside = partial_wave_radial_inside(upf, 1.5)
    keep = r <= 1.5
    expected = np.trapezoid((ae[0] * ae[1] - ps[0] * ps[1])[keep], r[keep])
    assert inside[0, 1] == pytest.approx(expected, rel=1e-6)
    np.testing.assert_allclose(inside, inside.T)


def test_vectorised_harmonics_match_the_tables():
    from PAOFLOW.hamiltonian.sphere_angular_momentum import real_harmonics

    rng = np.random.default_rng(3)
    vectors = np.vstack([rng.standard_normal((50, 3)), np.zeros((1, 3)), [[0.0, 0.0, 2.0]]])
    for l in range(8):
        expected = np.array([real_spherical_harmonic(l, m, vectors) for m in range(-l, l + 1)])
        np.testing.assert_allclose(real_harmonics(l, vectors), expected, atol=1e-13)
