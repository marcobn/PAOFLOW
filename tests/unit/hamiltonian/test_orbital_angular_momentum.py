"""Unit tests for :mod:`PAOFLOW.hamiltonian.orbital_angular_momentum`.

Gaussian s, p, d and f orbitals pin the on-site matrices (angular-momentum algebra, PAOFLOW's
own matrices), the momentum table (the displacement derivative of the overlap, the lever-arm sum
rule ``L S - S L = d x P``) and the Löwdin formula: the compact-orbital limit, translation
invariance, the bra/ket relation and, on a chain, the real-space construction of the Löwdin
orbitals from the Fourier transform of ``S(k)^{-1/2}``.
"""

from __future__ import annotations

import numpy as np
import pytest

from PAOFLOW.hamiltonian.do_spin_orbit import _angular_momentum_matrices
from PAOFLOW.hamiltonian.nonlocal_velocity import PAOChannelData, PAOSpeciesData, pao_orbital_signs
from PAOFLOW.hamiltonian.orbital_angular_momentum import (
    angular_momentum_matrices,
    angular_momentum_on_grid,
    atomic_angular_momentum_operator,
    build_momentum_tables,
    lowdin_angular_momentum_kspace,
    on_site_angular_momentum,
    same_site_mask,
)
from PAOFLOW.hamiltonian.position_dipoles import (
    PAOPair,
    assemble_position_kspace,
    enumerate_pao_pairs,
    overlap_sqrt_and_derivative,
)

from .test_position_dipoles import _catalog, si_data_controller  # noqa: F401 (fixture)

pytestmark = pytest.mark.unit

MESH = np.linspace(0.0, 12.0, 2401)


def _species(label: str, shells: list[tuple[int, float]]) -> PAOSpeciesData:
    """Normalised Gaussian channels r^l exp(-a r^2), one per ``(l, a)``."""
    channels = []
    for l, alpha in shells:
        radial = MESH**l * np.exp(-alpha * MESH * MESH)
        radial /= np.sqrt(np.trapezoid(MESH**2 * radial**2, MESH))
        channels.append(
            PAOChannelData(label=f'{l}', l=l, R_radial=radial, wfc=MESH * radial, occupation=0.0)
        )
    return PAOSpeciesData(
        label=label,
        pseudo_file='',
        upf=None,
        r=MESH,
        rab=np.full_like(MESH, MESH[1]),
        channels=channels,
    )


def _cross(d, g):
    """(d x g)_gamma for a vector d (3,) and a stack g (3, ...)."""
    return np.array(
        [d[(c + 1) % 3] * g[(c + 2) % 3] - d[(c + 2) % 3] * g[(c + 1) % 3] for c in range(3)]
    )


def _pair(bra, ket, displacement):
    displacement = np.asarray(displacement, dtype=float)
    return PAOPair(
        bra, ket, (0, 0, 0), np.zeros(3), displacement, float(np.linalg.norm(displacement))
    )


def test_on_site_matrices_obey_the_angular_momentum_algebra():
    for l in range(4):
        lx, ly, lz = angular_momentum_matrices(l)
        for op in (lx, ly, lz):
            np.testing.assert_allclose(op, op.conj().T, atol=1e-12)
            assert np.abs(op.real).max() == 0.0
        np.testing.assert_allclose(lx @ ly - ly @ lx, 1j * lz, atol=1e-10)
        np.testing.assert_allclose(ly @ lz - lz @ ly, 1j * lx, atol=1e-10)
        np.testing.assert_allclose(
            lx @ lx + ly @ ly + lz @ lz, l * (l + 1) * np.eye(2 * l + 1), atol=1e-10
        )
        np.testing.assert_allclose(np.linalg.eigvalsh(lz), np.arange(-l, l + 1), atol=1e-10)


def _paoflow_harmonics_l(l: int) -> np.ndarray:
    """<Y|L|Y'> of the harmonics of PAOFLOW's atomic orbitals (calc_ylmg), by quadrature of r x grad."""
    from PAOFLOW.hamiltonian._two_center import _SPHERE_DIRS, _SPHERE_WEIGHTS
    from PAOFLOW.projection.do_atwfc_proj import calc_ylmg

    block = slice(l * l, (l + 1) * (l + 1))
    dirs = _SPHERE_DIRS
    values = calc_ylmg(dirs, np.ones(len(dirs)))[:, block]
    step = 1.0e-4
    out = np.zeros((3, 2 * l + 1, 2 * l + 1), dtype=complex)
    for axis in range(3):
        # r x grad along axis: the derivative along e_axis x r, by central differences on the unit sphere
        tangent = np.cross(np.eye(3)[axis], dirs)
        plus, minus = dirs + step * tangent, dirs - step * tangent
        plus /= np.linalg.norm(plus, axis=1)[:, None]
        minus /= np.linalg.norm(minus, axis=1)[:, None]
        derivative = (calc_ylmg(plus, np.ones(len(dirs))) - calc_ylmg(minus, np.ones(len(dirs))))[
            :, block
        ] / (2 * step)
        out[axis] = -1j * (values * _SPHERE_WEIGHTS[:, None]).T @ derivative
    return out


def test_on_site_operator_with_the_orbital_signs_is_the_l_of_paoflows_harmonics():
    """The tables' L, times the orbital signs of PAOFLOW's basis, is the L of the calc_ylmg harmonics.

    The ad-hoc spin-orbit matrices of do_spin_orbit (and the scalar Lj) are the same for l = 1..3.
    Until 16 Dec 2026 they lacked the odd-|m| sign for l = 1, 2 (and had a third convention for
    l = 3): the same L.S spectrum, but the spins rotated by pi about z (GaAs spin texture against
    the fully relativistic run, validation/orbital_sphere_operator_2026-12-15).
    """
    catalog = _catalog(
        [_species('A', [(0, 0.5), (1, 0.4), (2, 0.6), (3, 0.7), (1, 0.2)])], np.zeros((1, 3))
    )
    signs = pao_orbital_signs(catalog)
    tables_l = on_site_angular_momentum(catalog) * signs[None, :, None] * signs[None, None, :]
    expected = np.zeros_like(tables_l)
    start = 0
    for l in (0, 1, 2, 3, 1):
        size = 2 * l + 1
        expected[:, start : start + size, start : start + size] = _paoflow_harmonics_l(l)
        start += size
    np.testing.assert_allclose(tables_l, expected, atol=1e-6)
    # the ad-hoc spin-orbit p, d and f matrices are the L of PAOFLOW's harmonics
    for l, block in ((1, slice(1, 4)), (2, slice(4, 9)), (3, slice(9, 16))):
        np.testing.assert_allclose(
            np.array(_angular_momentum_matrices(l)), tables_l[:, block, block], atol=1e-6
        )
        np.testing.assert_allclose(
            np.array(_angular_momentum_matrices(l)), expected[:, block, block], atol=1e-6
        )


def test_gradient_table_is_the_displacement_derivative_of_the_overlap():
    catalog = _catalog(
        [
            _species('A', [(0, 0.5), (1, 0.4), (2, 0.6)]),
            _species('B', [(0, 0.3), (1, 0.45), (2, 0.5)]),
        ],
        np.zeros((2, 3)),
    )
    step = 1.0e-4
    for bra, ket, d in [
        (0, 1, [1.3, -0.7, 2.1]),
        (0, 0, [0.0, 0.0, 0.0]),
        (1, 0, [-0.4, 1.9, 0.8]),
    ]:
        d = np.asarray(d, dtype=float)
        pairs = [_pair(bra, ket, d)]
        for alpha in range(3):
            shift = np.zeros(3)
            shift[alpha] = step
            pairs += [_pair(bra, ket, d + shift), _pair(bra, ket, d - shift)]
        tables = build_momentum_tables(catalog, pairs)
        gradient = tables.dipole[0]
        assert np.abs(gradient).max() > 0.05
        for alpha in range(3):
            difference = (tables.overlap[1 + 2 * alpha] - tables.overlap[2 + 2 * alpha]) / (
                2 * step
            )
            np.testing.assert_allclose(gradient[alpha], difference, atol=1e-7)


def test_tables_against_a_real_space_grid():
    """S, the momentum P = iG and <a|L_z|b> by brute-force quadrature: the ket sits at +d.

    The lever-arm sum rule is blind to the sign of the displacement (d -> -d with P -> -P), so
    the orientation of the tables is pinned here directly.
    """
    from PAOFLOW.hamiltonian._two_center import real_spherical_harmonic
    from PAOFLOW.hamiltonian.two_center_blocks import qe_order

    bra, ket = _species('A', [(0, 0.6), (1, 0.5)]), _species('B', [(1, 0.45), (2, 0.55)])
    catalog = _catalog([bra, ket], np.zeros((2, 3)))
    d = np.array([0.7, -0.4, 1.9])
    tables = build_momentum_tables(catalog, [_pair(0, 1, d)])
    step = 0.2
    axis = np.arange(-6.0, 8.0, step)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing='ij'), -1)
    points = grid.reshape(-1, 3)

    def orbitals(species, centre):
        v = points - centre
        r = np.linalg.norm(v, axis=1)
        unit = v / np.where(r == 0.0, 1.0, r)[:, None]
        out = []
        for channel in species.channels:
            radial = np.interp(r, MESH, channel.R_radial)
            harmonics = [
                real_spherical_harmonic(channel.l, m, unit)
                for m in range(-channel.l, channel.l + 1)
            ]
            out += [radial * harmonics[i] for i in qe_order(channel.l)]
        return np.array(out)

    phi_a, phi_b = orbitals(bra, np.zeros(3)), orbitals(ket, d)
    volume = step**3
    np.testing.assert_allclose(tables.overlap[0], phi_a @ phi_b.T * volume, atol=2e-3)
    gradients = [np.gradient(f.reshape(grid.shape[:3]), step) for f in phi_b]
    # <a|p|b(r - d)> = -i int phi_a grad phi_b(r - d) = i G_ab
    momentum = (
        -1j
        * volume
        * np.einsum(
            'ap,cbp->cab',
            phi_a,
            np.array([[g.reshape(-1) for g in gb] for gb in gradients]).transpose(1, 0, 2),
        )
    )
    np.testing.assert_allclose(momentum, 1j * tables.dipole[0], atol=2e-2)
    l_z = np.array([[-1j * volume * np.sum(phi_a[a] * (points[:, 0] * gradients[b][1].reshape(-1)
                                                        - points[:, 1] * gradients[b][0].reshape(-1)))
                     for b in range(len(phi_b))] for a in range(len(phi_a))])  # fmt: skip
    on_site = on_site_angular_momentum(catalog)[2, :4, :4]
    np.testing.assert_allclose(l_z, on_site @ tables.overlap[0], atol=2e-2)
    assert np.abs(l_z).max() > 0.2


def test_angular_momenta_about_the_two_centres_differ_by_the_lever_arm():
    """L_bra S - S L_ket = d x P for every pair of a periodic s, p, d crystal."""
    catalog = _catalog(
        [_species('A', [(0, 0.5), (1, 0.4), (2, 0.6)]), _species('B', [(0, 0.3), (1, 0.45)])],
        np.array([[0.0, 0.0, 0.0], [1.5, 1.2, 1.7]]),
    )
    tables = build_momentum_tables(
        catalog, enumerate_pao_pairs(catalog, 6.5 * np.eye(3), pao_tol=1e-3)
    )
    on_site = on_site_angular_momentum(catalog)
    largest = 0.0
    for p, pair in enumerate(tables.pairs):
        rows = slice(
            tables.basis_offsets[pair.bra_site],
            tables.basis_offsets[pair.bra_site] + tables.orbitals_per_site[pair.bra_site],
        )
        cols = slice(
            tables.basis_offsets[pair.ket_site],
            tables.basis_offsets[pair.ket_site] + tables.orbitals_per_site[pair.ket_site],
        )
        overlap = tables.overlap[p]
        lever = 1j * _cross(pair.displacement, tables.dipole[p])
        difference = on_site[:, rows, rows] @ overlap - overlap @ on_site[:, cols, cols]
        np.testing.assert_allclose(difference, lever, atol=1e-8)
        largest = max(largest, np.abs(lever).max())
    assert largest > 0.1


@pytest.fixture(scope='module')
def overlapping_crystal():
    """Two s+p+d sites 2.6 bohr apart in a 6.5 bohr cubic cell: S(k) far from 1."""
    catalog = _catalog(
        [_species('A', [(0, 0.35), (1, 0.3), (2, 0.6)]), _species('B', [(0, 0.3), (1, 0.35)])],
        np.array([[0.0, 0.0, 0.0], [1.5, 1.2, 1.7]]),
    )
    tables = build_momentum_tables(
        catalog, enumerate_pao_pairs(catalog, 6.5 * np.eye(3), pao_tol=1e-3), n_q=400
    )
    return catalog, tables, on_site_angular_momentum(catalog)


def test_compact_orbitals_give_the_on_site_angular_momentum():
    catalog = _catalog(
        [_species('C', [(0, 2.0), (1, 1.5), (2, 1.8)])] * 2,
        np.array([[0.0, 0.0, 0.0], [3.0, 3.0, 3.0]]),
    )
    tables = build_momentum_tables(catalog, enumerate_pao_pairs(catalog, 12.0 * np.eye(3)))
    on_site = on_site_angular_momentum(catalog)
    k = np.array([[0.1, 0.2, -0.3], [0.0, 0.0, 0.0]])
    for centre in ('symmetric', 'bra', 'ket'):
        local = lowdin_angular_momentum_kspace(
            *assemble_position_kspace(tables, k), tables.tau_orbitals, on_site, centre=centre
        )
        np.testing.assert_allclose(local, np.broadcast_to(on_site, local.shape), atol=1e-6)


def test_lowdin_angular_momentum_is_hermitian_and_translation_invariant(overlapping_crystal):
    _, tables, on_site = overlapping_crystal
    k = np.array([[0.0, 0.0, 0.0], [0.23, -0.41, 0.07], [0.5, 0.5, 0.5]])
    blocks = assemble_position_kspace(tables, k)
    local = lowdin_angular_momentum_kspace(*blocks, tables.tau_orbitals, on_site)
    np.testing.assert_allclose(local, np.conj(np.transpose(local, (0, 1, 3, 2))), atol=1e-12)
    assert np.abs(local - on_site[None]).max() > 0.1  # the Löwdin tails matter here
    bra = lowdin_angular_momentum_kspace(*blocks, tables.tau_orbitals, on_site, centre='bra')
    ket = lowdin_angular_momentum_kspace(*blocks, tables.tau_orbitals, on_site, centre='ket')
    np.testing.assert_allclose(ket, np.conj(np.transpose(bra, (0, 1, 3, 2))), atol=1e-12)
    shifted = lowdin_angular_momentum_kspace(
        *blocks, tables.tau_orbitals + np.array([3.1, -2.2, 0.4]), on_site, centre='bra'
    )
    np.testing.assert_allclose(shifted, bra, atol=1e-10)


def test_bra_and_ket_centres_differ_by_the_lever_arm_of_the_momentum(overlapping_crystal):
    """Lambda_bra - Lambda_ket = eps_gab ([p_b, tau_a] - i d_a p_b), with p = S^-1/2 P S^-1/2."""
    _, tables, on_site = overlapping_crystal
    k = np.array([[0.17, -0.05, 0.31]])
    tau = tables.tau_orbitals

    def momentum(kpts):
        overlap, overlap_gradient, gradient = assemble_position_kspace(tables, kpts)
        _, inverse_sqrt, _ = overlap_sqrt_and_derivative(overlap, overlap_gradient)
        return np.einsum(
            'kij,akjl,klm->akim', inverse_sqrt, 1j * np.moveaxis(gradient, 1, 0), inverse_sqrt
        )[:, 0]

    p = momentum(k)
    step = 1.0e-5
    dp = []
    for alpha in range(3):
        shift = np.zeros(3)
        shift[alpha] = step
        dp.append((momentum(k + shift) - momentum(k - shift)) / (2 * step))
    blocks = assemble_position_kspace(tables, k)
    bra = lowdin_angular_momentum_kspace(*blocks, tau, on_site, centre='bra')[0]
    ket = lowdin_angular_momentum_kspace(*blocks, tau, on_site, centre='ket')[0]
    expected = np.zeros_like(bra)
    for gamma in range(3):
        for alpha, beta, sign in (
            ((gamma + 1) % 3, (gamma + 2) % 3, 1.0),
            ((gamma + 2) % 3, (gamma + 1) % 3, -1.0),
        ):
            commutator = p[beta] * tau[None, :, alpha] - tau[:, None, alpha] * p[beta]
            expected[gamma] += sign * (commutator - 1j * dp[alpha][beta])
    assert np.abs(expected).max() > 0.05
    np.testing.assert_allclose(bra - ket, expected, atol=1e-6)


def test_k_space_formula_equals_the_real_space_lowdin_orbitals():
    """A chain: the Löwdin orbitals from the Fourier transform of S(k)^-1/2, L about their centres."""
    c = 3.2
    catalog = _catalog(
        [_species('A', [(0, 0.7), (1, 0.6)]), _species('B', [(0, 0.65), (1, 0.7)])],
        np.array([[0.0, 0.0, 0.0], [1.4, 1.0, 1.6]]),
    )
    tables = build_momentum_tables(
        catalog, enumerate_pao_pairs(catalog, np.diag([20.0, 20.0, c]), pao_tol=1e-3), n_q=400
    )
    on_site = on_site_angular_momentum(catalog)
    tau, n = tables.tau_orbitals, tables.nawf
    nk = 32
    k = np.zeros((nk, 3))
    k[:, 2] = 2.0 * np.pi * np.arange(nk) / (nk * c)
    overlap_k, overlap_gradient_k, gradient_k = assemble_position_kspace(tables, k)
    _, inverse_sqrt, _ = overlap_sqrt_and_derivative(overlap_k, overlap_gradient_k)
    cells = np.arange(-nk // 2, nk // 2)
    # omega_{j0} = sum_{a,R} phi_{aR} C_aj(R), C(R) = (1/N) sum_k e^{ikR} S(k)^{-1/2}
    coefficients = (
        np.einsum('mk,kij->mij', np.exp(1j * np.outer(cells * c, k[:, 2])), inverse_sqrt) / nk
    )
    assert np.abs(coefficients[[0, -1]]).max() < 1e-7  # the edges of the Born-von Karman cell
    # two-centre (L S)(R) and P(R) of the atomic orbitals, keyed by the cell of the ket
    ls, mom = {}, {}
    for p, pair in enumerate(tables.pairs):
        assert pair.deltaR_lattice[:2] == (0, 0)
        cell = pair.deltaR_lattice[2]
        rows = slice(
            tables.basis_offsets[pair.bra_site],
            tables.basis_offsets[pair.bra_site] + tables.orbitals_per_site[pair.bra_site],
        )
        cols = slice(
            tables.basis_offsets[pair.ket_site],
            tables.basis_offsets[pair.ket_site] + tables.orbitals_per_site[pair.ket_site],
        )
        ls.setdefault(cell, np.zeros((3, n, n), complex))[:, rows, cols] = (
            on_site[:, rows, rows] @ tables.overlap[p]
        )
        mom.setdefault(cell, np.zeros((3, n, n), complex))[:, rows, cols] = 1j * tables.dipole[p]
    overlap_r = {cell: np.zeros((n, n)) for cell in ls}
    for p, pair in enumerate(tables.pairs):
        rows = slice(
            tables.basis_offsets[pair.bra_site],
            tables.basis_offsets[pair.bra_site] + tables.orbitals_per_site[pair.bra_site],
        )
        cols = slice(
            tables.basis_offsets[pair.ket_site],
            tables.basis_offsets[pair.ket_site] + tables.orbitals_per_site[pair.ket_site],
        )
        overlap_r[pair.deltaR_lattice[2]][rows, cols] = tables.overlap[p]
    # <omega_{i0}| (r - tau_i) x p |omega_{jR}> = sum C^dag(Ra) [L S + (tau_a + Ra - tau_i) x P](Rb + R - Ra) C(Rb)
    targets = np.arange(-11, 12)
    local_r = np.zeros((targets.size, 3, n, n), dtype=complex)
    for t, target in enumerate(targets):
        identity = np.zeros((n, n), dtype=complex)
        for ia, ra in enumerate(cells):
            left = coefficients[ia].conj().T
            for ib, rb in enumerate(cells):
                cell = rb + target - ra
                if cell not in ls:
                    continue
                right = coefficients[ib]
                identity += left @ overlap_r[cell] @ right
                arm = tau.copy()
                arm[:, 2] += ra * c  # tau_a + Ra on the rows of P
                for gamma in range(3):
                    alpha, beta = (gamma + 1) % 3, (gamma + 2) % 3
                    lever = (
                        arm[:, alpha, None] * mom[cell][beta]
                        - arm[:, beta, None] * mom[cell][alpha]
                    )
                    lever_i = tau[:, alpha, None] * (left @ mom[cell][beta] @ right) - tau[
                        :, beta, None
                    ] * (left @ mom[cell][alpha] @ right)
                    local_r[t, gamma] += left @ (ls[cell][gamma] + lever) @ right - lever_i
        np.testing.assert_allclose(identity, np.eye(n) * (target == 0), atol=1e-9)
    assert np.abs(local_r[[0, -1]]).max() < 1e-6 * np.abs(local_r).max()
    from_real_space = np.einsum(
        'kt,tgij->kgij', np.exp(1j * np.outer(k[:, 2], targets * c)), local_r
    )
    bra = lowdin_angular_momentum_kspace(
        overlap_k, overlap_gradient_k, gradient_k, tau, on_site, centre='bra'
    )
    assert np.abs(bra - on_site[None]).max() > 0.1
    np.testing.assert_allclose(bra, from_real_space, atol=1e-6)


def test_on_grid_operator_in_paoflows_scalar_and_relativistic_bases(si_data_controller):  # noqa: F811
    dc, _alat, _a = si_data_controller
    arrays, attributes = dc.data_dicts()
    kgrid = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.25], [0.1, 0.2, 0.3]]).T
    local = angular_momentum_on_grid(dc, kgrid, pao_tol=1e-2, n_q=300)
    n = local.shape[-1]
    assert local.shape == (3, 3, n, n)
    np.testing.assert_allclose(local, np.conj(np.transpose(local, (0, 1, 3, 2))), atol=1e-12)
    atomic = atomic_angular_momentum_operator(dc)
    mask = same_site_mask(arrays['_NL_pao_catalog'], attributes)
    assert mask.shape == (n, n) and mask.sum() == 2 * (n // 2) ** 2  # two Si atoms
    assert np.abs(atomic[:, ~mask]).max() == 0.0
    assert np.abs(local[:, :, ~mask]).max() > 1e-3  # inter-site terms
    attributes['dftSO'] = True
    try:
        rel = angular_momentum_on_grid(dc, kgrid, pao_tol=1e-2, n_q=300)
        rel_mask = same_site_mask(arrays['_NL_pao_catalog'], attributes)
        rel_atomic = atomic_angular_momentum_operator(dc)
    finally:
        attributes['dftSO'] = False
    assert rel.shape == (3, 3, 2 * n, 2 * n) and rel_mask.sum() == 4 * mask.sum()
    assert np.abs(rel_atomic[:, ~rel_mask]).max() < 1e-12
    for k in range(3):
        for alpha in range(3):
            np.testing.assert_allclose(
                np.sort(np.linalg.eigvalsh(rel[k, alpha])),
                np.sort(np.repeat(np.linalg.eigvalsh(local[k, alpha]), 2)),
                atol=1e-9,
            )
