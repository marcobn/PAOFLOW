"""Unit tests for the weights of :mod:`PAOFLOW.spectrum.sphere_pdos`.

Gaussian orbitals in large cells and the ONCV Si orbitals. The weights of the amplitude route are
checked against the projector matrices built from the Bloch sums of the expansions, the total
against the overlap inside the spheres of the sphere operator, the vectors of PAOFLOW's basis
against :func:`~PAOFLOW.hamiltonian.position_dipoles.to_paoflow_orbital_basis` (scalar, ad-hoc
and fully relativistic), the PAW charge blocks against the radial integrals, and the electrons
in the spheres against direct sums over the occupied states.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from PAOFLOW.hamiltonian.nonlocal_velocity import scalar_to_jm_matrix, scalar_to_jm_unitary
from PAOFLOW.hamiltonian.position_dipoles import (
    assemble_overlap_kspace,
    build_position_tables,
    enumerate_pao_pairs,
    to_paoflow_orbital_basis,
)
from PAOFLOW.hamiltonian.sphere_angular_momentum import (
    SphereOperatorSetup,
    build_sphere_expansions,
    overlap_inverse_sqrt,
    partial_wave_charge_blocks,
    partial_wave_radial_inside,
    sphere_angular_momentum_kspace,
    sphere_bloch_sums,
    sphere_radii,
)
from PAOFLOW.spectrum.sphere_pdos import (
    OCCUPIED_TOLERANCE,
    occupied_sphere_charges,
    report_sphere_charges,
    sphere_channel_labels,
    sphere_weights_kspace,
    table_basis_vectors,
)

from .test_orbital_angular_momentum import _species
from .test_position_dipoles import _catalog, si_data_controller  # noqa: F401 (fixture)
from .test_sphere_angular_momentum import BOX, SHELLS_A, SHELLS_B, TAU_B

pytestmark = pytest.mark.unit

FCC = 4.6 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])


def _orthonormal(rng, n: int, nev: int, nk: int = 1) -> np.ndarray:
    matrix = rng.standard_normal((nk, n, n)) + 1j * rng.standard_normal((nk, n, n))
    return np.linalg.qr(matrix)[0][:, :, :nev]


def _setup(catalog, a_cart, radii, l_max: int) -> SphereOperatorSetup:
    expansions = build_sphere_expansions(catalog, a_cart, radii, l_max=l_max)
    pairs = enumerate_pao_pairs(catalog, a_cart)
    tables = build_position_tables(catalog, pairs, include_dipole=False)
    return SphereOperatorSetup(catalog, tables, expansions, None)


def _fcc_pair():
    catalog = _catalog(
        [_species('A', [(0, 0.5), (1, 0.4)]), _species('B', [(1, 0.45), (2, 0.6)])],
        np.array([np.zeros(3), 0.25 * FCC.sum(axis=0)]),
    )
    return catalog, sphere_radii(catalog, FCC)


def test_orbitals_in_a_large_sphere_have_their_own_l():
    catalog = _catalog([_species('A', [(0, 1.0), (1, 0.8), (2, 0.9)])], np.zeros((1, 3)))
    setup = _setup(catalog, BOX, np.array([11.0]), l_max=3)
    n = catalog.total_nlm
    weights = sphere_weights_kspace(setup, np.zeros((1, 3)), np.eye(n)[None, None])[0]
    expected = np.zeros((4, n))
    for j, orbital in enumerate(catalog.basis):
        expected[orbital.l, j] = 1.0
    np.testing.assert_allclose(weights, expected, atol=1e-6)


def test_weights_are_the_projectors_of_the_expansions():
    """Per atom and l, w = diag(C^+ M_al C) with M_al from the Bloch sums; their sum over l <= 7 is
    the overlap inside the spheres of the sphere operator."""
    catalog, radii = _fcc_pair()
    setup = _setup(catalog, FCC, radii, l_max=7)
    rng = np.random.default_rng(3)
    k = np.array([[0.13, -0.08, 0.21]])
    n, nev = catalog.total_nlm, 5
    vectors = _orthonormal(rng, n, nev)
    weights = sphere_weights_kspace(setup, k, vectors[:, None])[0]
    coefficients = (
        overlap_inverse_sqrt(assemble_overlap_kspace(setup.overlap_tables, k))[0] @ (vectors[0])
    )
    expected = []
    for s in range(2):
        bloch = sphere_bloch_sums(setup.expansions, s, k)[0]
        for l in range(8):
            rows = slice(l * l, (l + 1) * (l + 1))
            projector = np.einsum(
                'iLr,r,jLr->ij',
                np.conj(bloch[:, rows]),
                setup.expansions.weights[s],
                bloch[:, rows],
            )
            expected.append(
                np.einsum('in,ij,jn->n', np.conj(coefficients), projector, coefficients)
            )
    np.testing.assert_allclose(weights, np.real(expected), atol=1e-12)
    np.testing.assert_allclose(np.imag(expected), 0.0, atol=1e-12)
    _, theta = sphere_angular_momentum_kspace(setup.expansions, k, with_overlap=True)
    inside = np.real(np.einsum('in,ij,jn->n', np.conj(coefficients), theta[0], coefficients))
    np.testing.assert_allclose(weights.sum(axis=0), inside, atol=1e-12)
    assert weights.min() > -1e-12
    assert inside.max() < 1.0
    assert weights[:8].sum() > 0.05 and weights[8:].sum() > 0.05


@pytest.mark.parametrize(
    'attributes',
    [
        {'dftSO': False},
        {'dftSO': True, 'adhoc_SO': True},
        {'dftSO': True, 'adhoc_SO': False},
    ],
    ids=['scalar', 'adhoc', 'fully_relativistic'],
)
def test_vectors_of_paoflows_basis_reproduce_its_operators(attributes):
    catalog = _catalog(
        [_species('A', SHELLS_A), _species('B', SHELLS_B)], np.array([np.zeros(3), TAU_B])
    )
    rng = np.random.default_rng(5)
    n, nev = catalog.total_nlm, 4
    operator = rng.standard_normal((1, 3, n, n)) + 1j * rng.standard_normal((1, 3, n, n))
    operator = operator + np.conj(np.transpose(operator, (0, 1, 3, 2)))
    width = 2 * n if attributes['dftSO'] else n
    vectors = rng.standard_normal((1, width, nev)) + 1j * rng.standard_normal((1, width, nev))
    in_paoflow = to_paoflow_orbital_basis(operator, catalog, attributes)
    expected = np.einsum('kin,kaij,kjn->kan', np.conj(vectors), in_paoflow, vectors)
    table = table_basis_vectors(vectors, catalog, attributes)
    assert table.shape == (1, 2 if attributes['dftSO'] else 1, n, nev)
    got = np.einsum('kcin,kaij,kcjn->kan', np.conj(table), operator, table)
    np.testing.assert_allclose(got, expected, atol=1e-11)


def test_jm_unitary_is_the_transform_of_the_spin_orbit_matrices():
    catalog = _catalog(
        [_species('A', SHELLS_A), _species('B', SHELLS_B)], np.array([np.zeros(3), TAU_B])
    )
    n = catalog.total_nlm
    unitary = scalar_to_jm_unitary(catalog)
    np.testing.assert_allclose(unitary @ np.conj(unitary.T), np.eye(2 * n), atol=1e-12)
    rng = np.random.default_rng(7)
    matrix = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    doubled = np.zeros((2 * n, 2 * n), dtype=complex)
    doubled[:n, :n] = doubled[n:, n:] = matrix
    np.testing.assert_allclose(
        unitary @ doubled @ np.conj(unitary.T),
        scalar_to_jm_matrix(matrix[None], catalog)[0],
        atol=1e-12,
    )


def test_wrong_basis_size_raises():
    catalog = _catalog([_species('A', SHELLS_A)], np.zeros((1, 3)))
    with pytest.raises(RuntimeError, match='doubled cell'):
        table_basis_vectors(np.zeros((1, 2 * catalog.total_nlm, 3)), catalog, {'dftSO': False})


def test_paw_charge_blocks_follow_the_projector_l():
    r = np.linspace(0.0, 3.0, 601)
    rng = np.random.default_rng(11)

    def smooth():
        return r * np.exp(-r) * (1.0 + 0.3 * rng.standard_normal() * r)

    upf = SimpleNamespace(
        r=r,
        beta=[{'l': 0}, {'l': 1}, {'l': 1}],
        aewfc=[smooth() for _ in range(3)],
        pswfc_partial=[smooth() for _ in range(3)],
    )
    radius = 1.7
    blocks = partial_wave_charge_blocks(upf, radius)
    radial = partial_wave_radial_inside(upf, radius)
    assert blocks.shape == (2, 7, 7)
    assert np.abs(blocks[0, 1:, :]).max() == 0.0 and np.abs(blocks[0, :, 1:]).max() == 0.0
    assert blocks[0, 0, 0] == pytest.approx(radial[0, 0])
    assert np.abs(blocks[1, 0, :]).max() == 0.0
    for i, j in ((1, 1), (1, 2), (2, 1), (2, 2)):
        span_i = slice(1 + 3 * (i - 1), 4 + 3 * (i - 1))
        span_j = slice(1 + 3 * (j - 1), 4 + 3 * (j - 1))
        np.testing.assert_allclose(blocks[1, span_i, span_j], radial[i, j] * np.eye(3))


def test_channel_labels_count_the_atoms_of_each_species():
    catalog = _catalog(
        [_species('Ga', SHELLS_A), _species('As', SHELLS_B), _species('Ga', SHELLS_A)],
        np.array([np.zeros(3), TAU_B, 2.0 * TAU_B]),
    )
    labels = sphere_channel_labels(catalog, 2)
    assert labels == [
        'Ga1_s', 'Ga1_p', 'Ga1_d', 'As1_s', 'As1_p', 'As1_d', 'Ga2_s', 'Ga2_p', 'Ga2_d'
    ]  # fmt: skip


def test_silicon_pseudo_orbitals(si_data_controller):  # noqa: F811 (fixture)
    """ONCV Si: weights between 0 and 1, the same at -k for the conjugate states."""
    from PAOFLOW.hamiltonian.sphere_angular_momentum import build_sphere_operator_setup

    dc, _, _ = si_data_controller
    setup = build_sphere_operator_setup(dc, l_max=4)
    n = setup.expansions.nawf
    rng = np.random.default_rng(13)
    vectors = _orthonormal(rng, n, min(n, 6))
    k = np.array([[0.1, 0.2, -0.15]])
    plus = sphere_weights_kspace(setup, k, vectors[:, None])[0]
    minus = sphere_weights_kspace(setup, -k, np.conj(vectors)[:, None])[0]
    np.testing.assert_allclose(minus, plus, atol=1e-10)
    assert plus.min() > -1e-12
    assert plus.sum(axis=0).max() < 1.0
    assert plus.sum(axis=0).min() > 0.1


def test_electrons_in_the_spheres(capsys):
    """Occupied states up to the tolerance, two electrons per band without spin-orbit coupling."""
    catalog = _catalog(
        [_species('A', SHELLS_A), _species('B', SHELLS_B)], np.array([np.zeros(3), TAU_B])
    )
    rng = np.random.default_rng(11)
    weights = rng.uniform(0.0, 0.2, size=(2, 4, 3))  # 2 k-points, 2 atoms x (s, p), 3 bands
    energies = np.array(
        [[-1.0, 0.5 * OCCUPIED_TOLERANCE, 0.5], [-2.0, -0.1, 2.0 * OCCUPIED_TOLERANCE]]
    )
    occupied = weights[:, :, :2]  # the first two bands at both k-points
    channels, interstitial = occupied_sphere_charges(weights, energies)
    np.testing.assert_allclose(channels, occupied.sum(axis=(0, 2)))
    assert interstitial == pytest.approx(4.0 - occupied.sum())
    setup = SimpleNamespace(
        pao_catalog=catalog, expansions=SimpleNamespace(radii=np.array([1.6, 1.4]), l_max=1)
    )
    for spin_orbit, electrons_per_band in ((False, 2.0), (True, 1.0)):
        attributes = dict(nkpnts=2, nspin=1, dftSO=spin_orbit, nelec=2.0 * electrons_per_band)
        controller = SimpleNamespace(data_attributes=attributes)
        result = report_sphere_charges(controller, setup, channels[None], np.array([interstitial]))
        factor = electrons_per_band / 2.0
        np.testing.assert_allclose(result['channels'], factor * channels.reshape(2, 2))
        assert result['interstitial'] == pytest.approx(factor * interstitial)
        assert result['total'] == pytest.approx(attributes['nelec'])
        assert result['labels'] == ['A1', 'B1']
    printed = capsys.readouterr().out
    assert 'interstitial' in printed and '(nelec 4)' in printed and '(nelec 2)' in printed
