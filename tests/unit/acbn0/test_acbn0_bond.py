"""The bond U of tetrahedral sp semiconductors (``PAOFLOW.acbn0_bond``).

A two-centre sp3 tight-binding model of diamond (Slater-Koster, nearest neighbours), with a semicore orbital below
the sp bands and an empty s shell above them on each atom, stands in for the PAO Hamiltonian: the bond guesses
must be found in the convention the model was built in, the scissor must lower the occupied sp bands by exactly
U/2 and leave everything else alone, and the cut Coulomb potential must give the self-interaction of a Gaussian.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from PAOFLOW import acbn0_bond as ab

ALAT = 10.26
A_FCC = np.array([[-0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [-0.5, 0.5, 0.0]])  # QE ibrav = 2, alat units
TAU = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]])
SK = {'ss': -2.0, 'sp': 2.5, 'pps': 3.0, 'ppp': -0.8}
ONSITE = {'3D': -20.0, '3S': -5.0, '3P': 1.0, '4S': 15.0}
ORBS = [
    ('3D', 2, 1),
    ('3S', 0, 1),
    ('3P', 1, 1),
    ('3P', 1, 2),
    ('3P', 1, 3),
    ('4S', 0, 1),
]  # p order x, y, z


def _sk_block(d):
    """Slater-Koster block between the s, px, py, pz of atom I and atom J at unit vector d (I -> J)."""
    b = np.zeros((4, 4))
    b[0, 0] = SK['ss']
    b[0, 1:] = d * SK['sp']
    b[1:, 0] = -d * SK['sp']
    b[1:, 1:] = np.outer(d, d) * (SK['pps'] - SK['ppp']) + np.eye(3) * SK['ppp']
    return b


def _diamond(n):
    """arrays, attributes of the model on the n^3 grid; H(R) couples cell 0 to cell R = R.A (rsign = +1)."""
    nat, norb = 2, len(ORBS)
    nawf = nat * norb
    sp = [1, 2, 3, 4]
    HRs = np.zeros((nawf, nawf, n, n, n, 1), dtype=complex)
    for at in range(nat):
        for o, (label, _, _) in enumerate(ORBS):
            HRs[at * norb + o, at * norb + o, 0, 0, 0, 0] = ONSITE[label]
    for R in ab.rgrid(n):
        for I, J in ((0, 1), (1, 0)):
            d = R @ A_FCC + TAU[J] - TAU[I]
            if abs(np.linalg.norm(d) - np.sqrt(3) / 4) > 1e-9:
                continue
            i, j, k = np.mod(R, n)
            rows = [I * norb + o for o in sp]
            cols = [J * norb + o for o in sp]
            HRs[np.ix_(rows, cols, [i], [j], [k], [0])] += _sk_block(d / np.linalg.norm(d))[
                :, :, None, None, None, None
            ]
    basis = [{'atom': 'Si', 'tau': TAU[at] * ALAT, 'label': label, 'l': l, 'm': m}
             for at in range(nat) for label, l, m in ORBS]  # fmt: skip
    arrays = {'HRs': HRs, 'a_vectors': A_FCC, 'tau': TAU * ALAT, 'atomic_basis': basis}
    attributes = {
        'nawf': nawf,
        'alat': ALAT,
        'nelec': 12,
        'nspin': 1,
        'dftSO': False,
        'qe_smearing': None,
    }
    return arrays, attributes


@pytest.fixture(scope='module')
def grid():
    arrays, attributes = _diamond(6)
    nocc, nsemi = ab.default_occupations(attributes)
    return ab.BondGrid(arrays, attributes, nocc, nsemi)


# ---- k <-> R


def test_fft_sums_match_the_explicit_phase_sums():
    n = 4
    rng = np.random.default_rng(1)
    XR = rng.normal(size=(n**3, 2, 3)) + 1j * rng.normal(size=(n**3, 2, 3))
    R, k = ab.rgrid(n), ab.rgrid(n) / n
    ph = np.exp(2j * np.pi * k @ R.T)
    Xk = np.einsum('kr,rab->kab', ph, XR)
    assert np.allclose(ab.r_to_k(XR, n), Xk, atol=1e-12)
    assert np.allclose(ab.k_to_r(Xk, n), np.einsum('kr,kab->rab', ph.conj(), Xk) / n**3, atol=1e-12)
    assert np.allclose(ab.k_to_r(ab.r_to_k(XR, n), n), XR, atol=1e-12)


def test_rgrid_is_the_fft_index_order():
    n = 5
    R = ab.rgrid(n)
    idx = np.array(list(itertools.product(range(n), repeat=3)))
    assert np.array_equal(np.mod(R, n), idx)
    assert R.min() == -(n // 2) and R.max() == (n - 1) // 2


def test_hr_stack_and_add_to_hrs_are_inverse():
    rng = np.random.default_rng(2)
    HRs = rng.normal(size=(3, 3, 4, 4, 4, 1)) + 1j * rng.normal(size=(3, 3, 4, 4, 4, 1))
    stack = ab.hr_stack(HRs)
    assert np.array_equal(
        stack[5], HRs[:, :, 0, 1, 1, 0]
    )  # flat index 5 = (0, 1, 1) on the 4^3 grid
    out = np.zeros_like(HRs)
    ab.add_to_hrs(out, stack)
    assert np.array_equal(out, HRs)


# ---- shells and occupations


def test_valence_sp_shells_follow_the_period():
    assert ab.valence_sp('C') == ('2S', '2P')
    assert ab.valence_sp('Si') == ('3S', '3P')
    assert ab.valence_sp('Ga') == ('4S', '4P')
    assert ab.valence_sp('Sn') == ('5S', '5P')
    with pytest.raises(ValueError):
        ab.valence_sp('H')
    with pytest.raises(ValueError):
        ab.valence_sp('Xx')


def test_default_occupations():
    att = {'nelec': 28, 'nspin': 1, 'dftSO': False}
    assert ab.default_occupations(att) == (14, 10)
    assert ab.default_occupations({**att, 'nelec': 8}) == (4, 0)
    assert ab.default_occupations(att, nocc=9, nsemi=5) == (9, 5)
    with pytest.raises(ValueError):
        ab.default_occupations({**att, 'nspin': 2})
    with pytest.raises(ValueError):
        ab.default_occupations({**att, 'nelec': 27})


def test_midgap_auto_follows_the_smearing_of_the_dft_run():
    assert ab.resolve_midgap({'qe_smearing': 'gaussian'}, 'auto') is True
    assert ab.resolve_midgap({'qe_smearing': None}, 'auto') is False
    assert ab.resolve_midgap({'qe_smearing': None}, True) is True


# ---- the model


def test_model_has_a_gap_between_bonding_and_antibonding_sp_bands(grid):
    assert (grid.nocc, grid.nsemi) == (6, 2)
    assert np.allclose(grid.ek[:, :2], ONSITE['3D'])
    assert grid.ek[:, grid.nocc].min() - grid.ek[:, grid.nocc - 1].max() > 1.0


def test_bond_guesses_are_found_in_the_convention_of_the_model(grid):
    assert grid.s_idx == [1, 7] and grid.p_idx == [[2, 3, 4], [8, 9, 10]]
    assert grid.rsign == 1
    assert tuple(grid.perm) == (0, 1, 2) and tuple(grid.sg) == (1, 1, 1)
    assert len(grid.bonds) == 8
    assert 0.5 < grid.trB / 4 <= 1.0  # bond occupation of the atomic guesses
    G, dev = grid.bond_vectors()
    assert dev < 1e-12


def test_bond_guesses_are_orthonormal_at_every_k(grid):
    G, _ = grid.bond_vectors()
    assert np.allclose(np.einsum('kia,kib->kab', G.conj(), G), np.eye(4), atol=1e-12)


def test_scissor_lowers_the_occupied_sp_bands_by_half_u(grid):
    PB, fixed, gapmin = grid.bond_projector()
    assert not fixed and np.allclose(PB, grid.rho)
    U = 1.7
    dV, shift, gap = grid.scissor(U, PB)
    HRs = grid.HRs.copy()
    ab.add_to_hrs(HRs, dV)
    e, v = np.linalg.eigh(ab.r_to_k(ab.hr_stack(HRs), grid.n))
    ref = grid.ek.copy()
    ref[:, grid.nsemi : grid.nocc] -= U / 2
    assert shift == 0.0
    assert np.allclose(e, np.sort(ref, axis=1), atol=1e-10)
    assert np.isclose(gap, grid.ek[:, grid.nocc].min() - grid.ek[:, grid.nocc - 1].max() + U / 2)
    occ = slice(grid.nsemi, grid.nocc)
    rho = np.einsum('kiv,kjv->kij', v[:, :, occ], v[:, :, occ].conj())
    assert np.allclose(rho, grid.rho, atol=1e-10)  # the eigenvectors do not change


def test_midgap_puts_the_zero_in_the_middle_of_the_corrected_gap(grid):
    PB, _, _ = grid.bond_projector()
    dV, shift, gap = grid.scissor(0.9, PB, midgap=True)
    HRs = grid.HRs.copy()
    ab.add_to_hrs(HRs, dV)
    e = np.linalg.eigvalsh(ab.r_to_k(ab.hr_stack(HRs), grid.n))
    vbm, cbm = e[:, grid.nocc - 1].max(), e[:, grid.nocc].min()
    assert np.isclose(vbm, -cbm, atol=1e-10) and np.isclose(cbm - vbm, gap, atol=1e-10)


def test_bond_character_projector_keeps_rho_when_the_window_holds_only_the_occupied_bands(grid):
    PB, fixed, _ = grid.bond_projector(thr=100.0, win=0.01)  # every k is treated as a closed gap
    assert len(fixed) == len(grid.kc)
    assert all(f['bands'] == [grid.nsemi, grid.nocc - 1] for f in fixed)
    assert np.allclose(PB, grid.rho, atol=1e-10)


def test_wrong_geometry_is_refused():
    arrays, attributes = _diamond(4)
    arrays = {**arrays, 'tau': np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.0]]) * ALAT}
    with pytest.raises(ValueError, match='nearest neighbours'):
        ab.BondGrid(arrays, attributes, 6, 2)


def test_missing_shell_is_reported():
    arrays, attributes = _diamond(4)
    with pytest.raises(ValueError, match='sp_shells'):
        ab.BondGrid(arrays, attributes, 6, 2, sp_shells={'Si': ('4S', '4P')})


# ---- the PAOFLOW method


def test_paoflow_bond_hubbard_adds_the_scissor_to_hrs(tmp_path):
    import contextlib
    import io
    import json

    from PAOFLOW import PAOFLOW
    from PAOFLOW.models.models import kane_mele_model

    with contextlib.redirect_stdout(io.StringIO()):
        p = PAOFLOW.PAOFLOW(model=kane_mele_model(), outputdir=str(tmp_path), verbose=False)
    arrays, attributes = _diamond(4)
    arry, attr = p.data_controller.data_dicts()
    arry.update({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in arrays.items()})
    attr.update(attributes)
    with contextlib.redirect_stdout(io.StringIO()):
        info = p.bond_hubbard(1.7)
    g = ab.BondGrid(arrays, attributes, 6, 2)
    PB, _, _ = g.bond_projector()
    dV, _, gap = g.scissor(1.7, PB)
    expected = arrays['HRs'].copy()
    ab.add_to_hrs(expected, dV)
    assert np.allclose(arry['HRs'], expected, atol=1e-13)
    assert info['U'] == 1.7 and (info['nocc'], info['nsemi']) == (6, 2) and not info['midgap']
    assert np.isclose(info['gap on grid (eV)'], gap) and attr['bond_hubbard'] == info
    saved = json.load(open(tmp_path / 'bond_u.json'))
    assert saved['perm'] == [0, 1, 2] and saved['R_sign'] == 1


# ---- Coulomb and the loop


def test_cut_coulomb_gives_the_self_interaction_of_a_gaussian():
    # sigma = 0.8 bohr: pairs farther apart than R_c = 0.35 L = 7 bohr weigh e^-19 (at sigma = 1, 5e-6 of U)
    L, sigma, N = 20.0, 0.8, 64
    m = np.fft.fftfreq(N, 1.0 / N)
    G = 2 * np.pi * m / L
    G2 = G[:, None, None] ** 2 + G[None, :, None] ** 2 + G[None, None, :] ** 2
    nG = np.exp(-G2 * sigma**2 / 2)  # normalised Gaussian density, sum_G n(G) e^{iGr} / V
    for fac in (0.35, 0.45, 0.5):
        U = np.sum(nG**2 * ab.cut_coulomb(G2, fac * L)) / L**3
        assert np.isclose(U, 1 / (sigma * np.sqrt(np.pi)), rtol=1e-6), fac


def test_propose_interpolates_inside_a_bracket():
    # g = U_out - U: +0.2 at U = 1, -0.1 at U = 1.6 -> root 1.4
    assert np.isclose(ab.propose([(1.0, 1.2), (1.6, 1.5)]), 1.4)


def test_propose_secant_and_plain_iteration():
    assert ab.propose([(1.0, 1.3)]) == 1.3  # one point: plain iteration
    # same side, physical slope (g: 0.3 -> 0.1, slope -0.4): secant to 1.75
    assert np.isclose(ab.propose([(1.0, 1.3), (1.5, 1.6)]), 1.75)
    # slope -0.05 is unphysical (noise): plain iteration
    assert ab.propose([(1.0, 1.3), (1.5, 1.775)]) == 1.775


def test_read_dielectric_averages_the_diagonal(tmp_path):
    e = np.linspace(0.0, 4.0, 5)
    for c, e0, peak in (('xx', 12.0, 2), ('yy', 12.3, 2), ('zz', 11.7, 3)):
        eps2 = np.zeros_like(e)
        eps2[peak] = 10.0
        np.savetxt(tmp_path / f'epsr_{c}.dat', np.c_[e, e0 - e])
        np.savetxt(tmp_path / f'epsi_{c}.dat', np.c_[e, eps2])
    out = ab.read_dielectric(str(tmp_path))
    assert np.isclose(out['eps1(0)'], 12.0)
    assert out['E2 (eps2 max)'] == e[2] and np.isclose(out['eps2 max'], 20.0 / 3)
