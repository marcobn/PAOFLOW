"""Constrained static RPA screening of the ACBN0 monopole (``PAOFLOW.acbn0_rpa``, ``screening='rpa'``).

- ``SiteFormFactors``: F(0) = 1; the Gaussian s orbital in closed form; every s, p, d pair against a brute-force
  three-dimensional quadrature with PAOFLOW's (QE-ordered) real harmonics, for PAOFLOW's orbitals (-1)^l R Y and for
  R Y; the small-Q dipole in both conventions.
- ``onsite_radial_set``: the radial tables come out orthonormal within each l.
- ``gamma_tensor`` / ``chi0_from_gamma``: equal to the sum over the matrix elements themselves.
- ``response_kernel``: non-positive, and the Fermi-surface limit for degenerate energies.
- ``cell_correction``: the insulating and the perfectly screening limits.
- ``evaluate``: one s band on a simple cubic lattice. The discrete bare monopole reproduces F0, a filled band does not
  screen, the intraband head is the Thomas-Fermi wave vector of the band, and a metal screens.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from scipy.integrate import trapezoid

from PAOFLOW.acbn0_rpa import (
    SiteFormFactors,
    cell_correction,
    chi0_direct,
    chi0_from_gamma,
    evaluate,
    gamma_tensor,
    gaussian_delta,
    onsite_radial_set,
    response_kernel,
)
from PAOFLOW.arpes.harmonics import qe_harmonic
from PAOFLOW.hamiltonian._two_center import real_spherical_harmonic

R = np.linspace(1e-4, 18.0, 3000)


def _u(l, alpha, power=0):
    """Normalised u = r R with R ~ r^(l + power) exp(-alpha r^2)."""
    u = R ** (l + 1 + power) * np.exp(-alpha * R**2)
    return u / np.sqrt(trapezoid(u**2, R))


def _site():
    u = {'1S': _u(0, 0.9), '2P': _u(1, 0.6), '3D': _u(2, 0.8), '2S': _u(0, 0.35, 1)}
    orbitals = (
        [('1S', 0, 1)] + [('2P', 1, m) for m in (1, 2, 3)] + [('3D', 2, m) for m in range(1, 6)]
    )
    return orbitals, u


def _brute_force(orbitals, u, Q, n_theta=48, n_phi=96, pao_phase=True):
    """F_mu,nu(Q) by direct quadrature of phi_mu phi_nu exp(-iQ.r) on a radial x angular grid.

    phi = (-1)^l R Y, PAOFLOW's real-space orbitals (the i^l of calc_atwfc_k twice), or R Y.
    """
    x, wx = np.polynomial.legendre.leggauss(n_theta)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    ct, ph = np.meshgrid(x, phi, indexing='ij')
    st = np.sqrt(1.0 - ct**2)
    dirs = np.stack([st * np.cos(ph), st * np.sin(ph), ct], axis=-1).reshape(-1, 3)
    w_ang = (wx[:, None] * np.full(n_phi, 2.0 * np.pi / n_phi)[None, :]).reshape(-1)
    Y = []
    for _, l, m in orbitals:
        mm, sign = qe_harmonic(l, m)
        if pao_phase:
            sign *= (-1) ** l
        Y.append(sign * real_spherical_harmonic(l, mm, dirs))
    Y = np.array(Y)  # (n_orb, n_dir)
    phase = np.exp(-1j * np.outer(R, dirs @ Q))  # (nr, n_dir)
    U = np.array([u[lab] for lab, _, _ in orbitals])  # u = r R, so R_a R_b r^2 = u_a u_b
    n = len(orbitals)
    F = np.zeros((n, n), dtype=complex)
    for a in range(n):
        for b in range(n):
            ang = phase @ (w_ang * Y[a] * Y[b])  # (nr,)
            F[a, b] = trapezoid(U[a] * U[b] * ang, R)
    return F


def test_form_factor_is_identity_at_zero():
    orbitals, u = _site()
    ff = SiteFormFactors(orbitals, R, u, q_max=6.0)
    F0 = ff(np.zeros((1, 3)))[0]
    # 1S and 3D, 2P are orthonormal by construction here except 1S-2S (not in this site)
    assert np.allclose(F0, np.eye(len(orbitals)), atol=1e-6)


def test_gaussian_s_in_closed_form():
    alpha = 0.9
    ff = SiteFormFactors([('1S', 0, 1)], R, {'1S': _u(0, alpha)}, q_max=6.0)
    Q = np.array([[0.0, 0.0, 0.5], [1.0, 0.3, -0.7], [2.0, 2.0, 1.0]])
    expected = np.exp(-np.sum(Q**2, axis=1) / (8.0 * alpha))
    assert np.allclose(ff(Q)[:, 0, 0], expected, atol=2e-5)


@pytest.mark.parametrize('Q', [(0.3, -0.4, 0.9), (1.1, 0.7, -0.2), (-0.5, 1.6, 0.8)])
def test_form_factors_against_quadrature(Q):
    orbitals, u = _site()
    ff = SiteFormFactors(orbitals, R, u, q_max=6.0, n_tab=3001)
    Q = np.array(Q)
    F = ff(Q[None])[0]
    F_ref = _brute_force(orbitals, u, Q)
    assert np.allclose(F, F_ref, atol=2e-5), np.abs(F - F_ref).max()
    # the orbitals R Y (pao_phase=False): the cross-parity elements flip, F -> F(-Q) = F*
    old = SiteFormFactors(orbitals, R, u, q_max=6.0, n_tab=3001, pao_phase=False)
    assert np.allclose(old(Q[None])[0], np.conj(F), atol=1e-12)
    assert not np.allclose(old(Q[None])[0], F, atol=1e-3)


@pytest.mark.parametrize('pao_phase', [True, False])
def test_small_q_dipole(pao_phase):
    orbitals, u = _site()
    ff = SiteFormFactors(orbitals, R, u, q_max=6.0, n_tab=6001, pao_phase=pao_phase)
    q = 1e-3
    F = ff(np.array([[0.0, 0.0, q]]))[0]
    # <s|z|p_z> of R Y: p_z is QE m = 1 (z), angular factor 1/sqrt(3); PAOFLOW's p carries -1
    dip = trapezoid(u['1S'] * u['2P'] * R, R) / np.sqrt(3.0)
    if pao_phase:
        dip = -dip
    assert np.isclose(F[0, 1].imag / q, -dip, rtol=1e-3)
    assert abs(F[0, 2]) < 1e-9 and abs(F[0, 3]) < 1e-9


def test_onsite_radial_set_is_orthonormal(tmp_path):
    d = tmp_path / 'X'
    d.mkdir()
    for lab, uu in (('1S', _u(0, 0.9)), ('2S', _u(0, 0.35, 1)), ('2P', _u(1, 0.6))):
        np.savetxt(d / f'{lab}.dat', np.column_stack([R, uu]))
    r, u = onsite_radial_set(str(tmp_path), 'X', ['1S', '2S', '2P'])
    ov = trapezoid(u['1S'] * u['2S'], r)
    assert abs(ov) < 1e-10
    for lab in u:
        assert np.isclose(trapezoid(u[lab] ** 2, r), 1.0, atol=1e-10)


def test_gamma_equals_direct_sum():
    rng = np.random.default_rng(3)
    nk, N, nb = 7, 5, 4
    ct = rng.normal(size=(nk, N, nb)) + 1j * rng.normal(size=(nk, N, nb))
    ctq = rng.normal(size=(nk, N, nb)) + 1j * rng.normal(size=(nk, N, nb))
    K = -np.abs(rng.normal(size=(nk, nb, nb)))
    F = rng.normal(size=(3, N, N)) + 1j * rng.normal(size=(3, N, N))
    G = gamma_tensor(ct, ctq, K, chunk=3)
    chi = chi0_from_gamma(G, F)
    ref = [chi0_direct(ct, ctq, K, F[i]) for i in range(3)]
    assert np.allclose(chi, ref)


def test_site_restricted_gamma_equals_the_full_one():
    from PAOFLOW.acbn0_rpa import gamma_tensor_sites, pair_factors

    rng = np.random.default_rng(4)
    nk, N, nb = 5, 6, 6
    ct = rng.normal(size=(nk, N, nb)) + 1j * rng.normal(size=(nk, N, nb))
    ctq = rng.normal(size=(nk, N, nb)) + 1j * rng.normal(size=(nk, N, nb))
    K = -np.abs(rng.normal(size=(nk, nb, nb)))
    blocks = [np.array([0, 2, 3]), np.array([1, 4]), np.array([5])]
    F = np.zeros((4, N, N), dtype=complex)  # block diagonal, as the one-centre F of a cell
    for b in blocks:
        F[:, b[:, None], b[None, :]] = rng.normal(size=(4, b.size, b.size)) + 1j * rng.normal(
            size=(4, b.size, b.size)
        )
    full = chi0_from_gamma(gamma_tensor(ct, ctq, K, chunk=2), F)
    pairs = chi0_from_gamma(
        gamma_tensor_sites(ct, ctq, K, blocks, chunk=2), pair_factors(F, blocks)
    )
    assert np.allclose(full, pairs)


def test_species_labels_map_to_element_tables(tmp_path):
    from PAOFLOW.acbn0_rpa import element_directory

    (tmp_path / 'Mn').mkdir()
    (tmp_path / 'O').mkdir()
    assert element_directory(str(tmp_path), 'MnA') == 'Mn'
    assert element_directory(str(tmp_path), 'O') == 'O'
    with pytest.raises(FileNotFoundError):
        element_directory(str(tmp_path), 'Ni')


def test_response_kernel_sign_and_degenerate_limit():
    rng = np.random.default_rng(1)
    e = rng.normal(scale=0.2, size=(5, 6))
    p = rng.uniform(size=(5, 6))
    sigma = 0.01
    K = response_kernel(e, e, p, p, sigma, prefactor=1.0)
    assert np.all(K <= 1e-14)
    diag = np.einsum('knn->kn', K)
    assert np.allclose(diag, -(1.0 - p**2) * gaussian_delta(e, sigma))


def test_cell_correction_limits():
    q_c = 0.3
    assert np.isclose(cell_correction(q_c, 4.0, 0.0), 2.0 / np.pi * q_c * 0.75)
    assert np.isclose(cell_correction(q_c, 1.0, 1e6), 2.0 / np.pi * q_c, rtol=1e-5)
    assert cell_correction(q_c, 1.0, 0.0) == 0.0


def _one_band_data(tmp_path, ef_shift, n=8, a=4.0, t=0.05, alpha=0.5, sigma_eV=0.3):
    """One s orbital on a simple cubic lattice, nearest-neighbour hopping t (hartree)."""
    d = tmp_path / 'X'
    d.mkdir(exist_ok=True)
    np.savetxt(d / '1S.dat', np.column_stack([R, _u(0, alpha)]))
    grid = np.array(np.meshgrid(*[np.arange(n)] * 3, indexing='ij')).reshape(3, -1).T / n
    e = -2.0 * t * np.cos(2.0 * np.pi * grid).sum(axis=1) + ef_shift  # hartree, E_F = 0
    rho_r = (R * _u(0, alpha) / R) ** 2  # r^2 R^2 = u^2
    data = {
        'eig': [e[:, None] * 27.211396132],
        'ct': [np.ones((grid.shape[0], 1, 1), dtype=complex)],
        'kcrys': grid,
        'lattice': a * np.eye(3),
        'positions': np.zeros((1, 3)),
        'orbitals': [(0, 1, 'X', 0, 1, '1S')],
        'basispath': str(tmp_path),
        'hub_idx': np.array([], dtype=int),
        'sigma_eV': sigma_eV,
        'g_s': 2.0,
        'volume': a**3,
        'shells': {'X-1s': (R, rho_r)},
        'qstep': 1,
        'qmax': 6.0,
    }
    return data, e


def test_evaluate_one_band(tmp_path):
    from PAOFLOW.ACBN0 import monopole_coulomb

    data, e = _one_band_data(tmp_path, ef_shift=0.0)
    F0 = monopole_coulomb(R, data['shells']['X-1s'][1])
    out = evaluate(data)
    # exact bare monopole; the q + G sum is within the slow 1/q^2 sampling error of it (8^3 mesh)
    assert np.isclose(out['F0_exact']['X-1s'], F0)
    assert abs(out['F0_discrete']['X-1s'] / F0 - 1.0) < 0.03
    assert np.isclose(out['F0_exact']['X-1s'] - out['F0_screened']['X-1s'], out['delta_F0']['X-1s'])
    # half-filled band: a metal; intraband head = Thomas-Fermi of the band (p = 0)
    sigma = data['sigma_eV'] / 27.211396132
    lam2 = 4.0 * np.pi * 2.0 * np.mean(gaussian_delta(e, sigma)) / data['volume']
    assert np.isclose(out['lambda_c'], np.sqrt(lam2))
    assert out['eps_inf'] == pytest.approx(1.0)  # one band: no interband transitions
    assert 0.0 < out['delta_F0']['X-1s'] < F0
    # filled band: no screening at all
    full, _ = _one_band_data(tmp_path, ef_shift=-1.0)
    out_full = evaluate(full)
    assert abs(out_full['delta_F0']['X-1s']) < 1e-10
    assert out_full['lambda_c'] < 1e-10


def test_evaluate_one_band_both_intraband_models(tmp_path):
    data, _ = _one_band_data(tmp_path, ef_shift=0.0)
    lind = evaluate(data)
    data['intraband'] = 'rpa'
    rpa = evaluate(data)
    assert lind['intraband'] == 'lindhard' and rpa['intraband'] == 'rpa'
    assert np.isclose(lind['lambda_c'], rpa['lambda_c'])
    assert 0.0 < rpa['delta_F0']['X-1s'] and 0.0 < lind['delta_F0']['X-1s']


def test_evaluate_constraint_removes_hubbard_screening(tmp_path):
    data, _ = _one_band_data(tmp_path, ef_shift=0.0)
    data['hub_idx'] = np.array([0])  # the only orbital is the Hubbard manifold: nothing screens
    out = evaluate(data)
    assert abs(out['delta_F0']['X-1s']) < 1e-10
    assert out['lambda_c'] < 1e-10


def test_local_fields_matrix_route_reduces_to_the_diagonal_formula(tmp_path):
    """``local_fields='diagonal'`` (the matrix route with chi0 cut to its diagonal) equals the default."""
    data, _ = _one_band_data(tmp_path, ef_shift=0.0)
    data['intraband'] = 'rpa'  # the n = m terms from the band: chi0 has off-diagonal elements
    ref = evaluate(data)
    data['local_fields'] = 'diagonal'
    diag = evaluate(data)
    assert ref['local_fields'] is False and ref['eps_q_min'] is None
    assert diag['F0_screened']['X-1s'] == pytest.approx(ref['F0_screened']['X-1s'], rel=1e-10)


def test_local_fields_change_the_screening_only_through_the_off_diagonal_chi0(tmp_path):
    data, _ = _one_band_data(tmp_path, ef_shift=0.0)
    # Lindhard intraband with one band: no interband chi0 at all, eps is diagonal, nothing changes
    ref = evaluate(data)
    data['local_fields'] = True
    lfe = evaluate(data)
    assert lfe['F0_screened']['X-1s'] == pytest.approx(ref['F0_screened']['X-1s'], rel=1e-10)
    # band intraband: chi0_GG' != 0, a different (still physical) screening, real and finite
    data['intraband'] = 'rpa'
    data['local_fields'] = False
    ref = evaluate(data)
    data['local_fields'] = True
    lfe = evaluate(data)
    F0 = lfe['F0_exact']['X-1s']
    assert 0.0 < lfe['delta_F0']['X-1s'] < F0
    assert abs(lfe['F0_screened']['X-1s'] / ref['F0_screened']['X-1s'] - 1.0) > 1e-4
    eps00, eps_mac = lfe['eps_q_min']
    assert eps00 > 1.0 and eps_mac > 1.0


def test_local_fields_keep_the_constraint(tmp_path):
    data, _ = _one_band_data(tmp_path, ef_shift=0.0)
    data['hub_idx'] = np.array([0])
    data['intraband'] = 'rpa'
    data['local_fields'] = True
    out = evaluate(data)
    assert abs(out['delta_F0']['X-1s']) < 1e-10


def test_local_fields_phase_of_the_shell_site(tmp_path):
    """Moving the whole crystal (site and shell) by a vector leaves the screened monopole unchanged."""
    data, _ = _one_band_data(tmp_path, ef_shift=0.0)
    data['intraband'] = 'rpa'
    data['local_fields'] = True
    ref = evaluate(data)
    data['positions'] = np.array([[0.7, -0.3, 1.1]])
    moved = evaluate(data)
    assert moved['F0_screened']['X-1s'] == pytest.approx(ref['F0_screened']['X-1s'], rel=1e-10)


def test_shell_site_is_the_first_atom_of_the_species():
    from PAOFLOW.acbn0_rpa import shell_site

    orbitals = [(0, 1, 'O', 0, 1, '2S'), (1, 2, 'Ni1', 2, 1, '3D'), (2, 3, 'Ni1', 2, 1, '3D')]
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.allclose(shell_site('Ni1-3d', orbitals, pos), [1.0, 2.0, 3.0])
    assert np.allclose(shell_site('O-2p', orbitals, pos), [0.0, 0.0, 0.0])
    with pytest.raises(KeyError):
        shell_site('Mn-3d', orbitals, pos)


def test_module_is_importable_without_mpi_run():
    assert os.path.basename(evaluate.__code__.co_filename) == 'acbn0_rpa.py'


def _sp_chain(nz=48, a=4.0, t=0.05, t_sp=0.04):
    """One site with s and p_z on a simple cubic lattice, hopping along z only: an insulator (E_F = 0)."""
    from PAOFLOW.acbn0_rpa import grid_indices

    dims = np.array([3, 3, nz])
    grid = (
        np.array(np.meshgrid(*[np.arange(n) for n in dims], indexing='ij')).reshape(3, -1).T / dims
    )
    kz = 2.0 * np.pi * grid[:, 2]  # k . a_z
    h = np.zeros((grid.shape[0], 2, 2), dtype=complex)
    h[:, 0, 0] = -0.3 - 2.0 * t * np.cos(kz)
    h[:, 1, 1] = 0.3 + 2.0 * t * np.cos(kz)
    h[:, 0, 1] = 2.0j * t_sp * np.sin(kz)  # H(k) = sum_R e^{ikR} H(R), H_sp(+-a z) = +-t_sp
    h[:, 1, 0] = np.conj(h[:, 0, 1])
    e, c = np.linalg.eigh(h)
    _, idx = grid_indices(grid)
    return grid, dims, idx, a * np.eye(3), e, c


def test_shift_window_drops_the_degenerate_null_space():
    from PAOFLOW.acbn0_rpa import shift_window

    rng = np.random.default_rng(0)
    e = np.sort(rng.normal(size=(20, 4)), axis=1)
    e = np.concatenate([e, np.full((20, 2), 3.0)], axis=1)  # a two-fold level at the shift
    valid, eta = shift_window([e])
    assert eta == 3.0 and np.all(valid[0][:, :4]) and not np.any(valid[0][:, 4:])
    valid, eta = shift_window([e[:, :4]])  # no such level: everything is kept
    assert eta is None and np.all(valid[0])


def test_shift_window_finds_the_null_space_below_a_band_that_rises_above_it():
    """MnO, nspin = 2: the top projectable band exceeds the shift at some k (it is the minimum over k)."""
    from PAOFLOW.acbn0_rpa import shift_window

    rng = np.random.default_rng(3)
    eta = 0.5774  # hartree
    spins = []
    for _ in range(2):
        e = np.sort(rng.uniform(-1.0, 0.5, size=(40, 5)), axis=1)
        e[:, -1] = eta + rng.uniform(0.0, 0.02, size=40)  # band bnd: at or above the shift
        null = eta + 1e-12 * rng.standard_normal((40, 6))  # numerical noise on the null level
        spins.append(np.sort(np.concatenate([e, null], axis=1), axis=1))
    valid, found = shift_window(spins)
    assert found == pytest.approx(eta, abs=1e-6)
    for e, ok in zip(spins, valid):
        assert np.all(ok.sum(axis=1) == 5)  # the six null states go, the five bands stay
        assert np.all(ok[e > eta + 1e-3])  # including the band above the shift


def test_gap_reference_is_mid_gap_in_insulators_and_zero_in_metals():
    from PAOFLOW.acbn0_rpa import gap_reference, occupations

    rng = np.random.default_rng(1)
    sigma = 0.1
    # insulator as PAOFLOW writes it with fixed occupations: valence maximum at 0, gap 1.5
    val = -rng.uniform(0.0, 3.0, size=(30, 4))
    val[0, 3] = 1.0e-5  # the PAO valence maximum, within interpolation error of 0
    con = 1.5 + rng.uniform(0.0, 3.0, size=(30, 3))
    con[5, 0] = 1.5
    e = np.concatenate([val, con, np.full((30, 1), 9.0)], axis=1)  # and a shift level
    valid = [np.concatenate([np.ones((30, 7), bool), np.zeros((30, 1), bool)], axis=1)]
    ref = gap_reference([e], valid, sigma)
    assert ref == pytest.approx(0.5 * (1.0e-5 + 1.5))
    f = occupations(e[:, :7] - ref, sigma)
    assert np.all(f[:, :4] > 1.0 - 1e-8) and np.all(f[:, 4:] < 1e-8)
    # E_F already inside the gap (smearing): the reference moves to its middle
    assert gap_reference([e - 0.3], valid, sigma) == pytest.approx(ref - 0.3)
    # a metal: dense levels through 0
    metal = np.sort(rng.uniform(-3.0, 3.0, size=(400, 6)), axis=None).reshape(400, 6)
    assert gap_reference([metal], [np.ones(metal.shape, bool)], sigma) == 0.0
    # a gap narrower than 8 sigma is left alone
    narrow = np.concatenate([val, con - 1.0], axis=1)
    assert gap_reference([narrow], [np.ones(narrow.shape, bool)], sigma) == 0.0


@pytest.mark.parametrize('with_dipoles', [False, True])
def test_velocity_head_is_the_small_q_limit(with_dipoles):
    """The velocity head equals the finite-difference interband chi0 at small q (and the dipole term's sign)."""
    from PAOFLOW.acbn0_rpa import site_dipoles, velocity_head

    grid, dims, idx, lattice, e, c = _sp_chain()
    nk = grid.shape[0]
    volume = 64.0
    sigma, pref = 0.002, 2.0 / (nk * volume)
    p = np.zeros((nk, 2))
    u = {'1S': _u(0, 0.9), '2P': _u(1, 0.6)}
    ff = SiteFormFactors([('1S', 0, 1), ('2P', 1, 1)], R, u, q_max=2.0, n_tab=4001)
    dip = site_dipoles(ff) if with_dipoles else np.zeros((3, 2, 2))
    if with_dipoles:
        assert abs(dip[2, 0, 1]) > 0.1  # <s|z|p_z>
    _, eps = velocity_head([e], [c], [p], dims, idx, lattice, dip, sigma, pref, 1e-6)
    q = np.array([0.0, 0.0, 2.0 * np.pi / (4.0 * dims[2])])
    ikq = np.array([np.flatnonzero((idx == (i + [0, 0, 1]) % dims).all(axis=1))[0] for i in idx])
    K = response_kernel(e, e[ikq], p, p[ikq], sigma, pref)
    F = ff(q[None])[0] if with_dipoles else np.eye(2)
    chi = chi0_direct(c, c[ikq], K, F, 1.0 - np.eye(2)[None])
    eps_fd = 1.0 - 4.0 * np.pi * chi / np.dot(q, q)
    assert eps[2, 2] > 1.05
    assert eps_fd == pytest.approx(eps[2, 2], rel=0.02)
    assert eps[0, 0] == pytest.approx(1.0) and eps[1, 1] == pytest.approx(1.0)


def _s_cgbf(alpha):
    """Normalised s Gaussian exp(-alpha r^2) as a one-primitive CGBF."""
    from PAOFLOW.utils.pyints import CGBF

    g = CGBF(np.zeros(3), 'X')
    g.pexps.append(alpha)
    g.pcoefs.append((2.0 * alpha / np.pi) ** 0.75)
    g.pnorms.append(1.0)
    g.powers.append((0, 0, 0))
    return g


def test_driver_builds_the_worker_input(tmp_path, monkeypatch):
    """``ACBN0._rpa_screening``: k units, Löwdin coefficients, metadata and shells reach the worker."""
    import pickle

    from PAOFLOW import ACBN0 as acbn0_module
    from PAOFLOW.ACBN0 import ACBN0

    monkeypatch.chdir(tmp_path)
    data, e = _one_band_data(tmp_path, ef_shift=0.0)
    a = 4.0
    (tmp_path / 'scf.out').write_text(f'     lattice parameter (alat)  =       {a:.4f}  a.u.\n')
    out = tmp_path / 'output'
    out.mkdir()
    (out / 'pao_basis.dat').write_text('0 1 X 0 1 1S\n')

    def fake_run(cmd, check):
        with open(out / 'rpa_in.pkl', 'rb') as f:
            inp = pickle.load(f)
        with open(out / 'rpa_out.pkl', 'wb') as f:
            pickle.dump(evaluate(inp), f)

    monkeypatch.setattr(acbn0_module.subprocess, 'run', fake_run)
    driver = ACBN0.__new__(ACBN0)
    driver.outputdir = str(out)
    driver.basispath = str(tmp_path)
    driver.screening = 'rpa'
    driver.screening_smearing = data['sigma_eV']
    driver.screening_info = {'lambda': 0.5, 'dos_total': 1.0}
    driver.rpa_qstep, driver.rpa_qmax, driver.rpa_intraband = 1, 6.0, 'lindhard'
    driver.rpa_local_fields = False
    driver.rpa_matrix_elements = 'one_centre'
    driver.mpi_hartree, driver.ppath, driver._pao_meta = '', '', None
    s = 1.7  # a non-orthogonal one-orbital basis: c = 1/sqrt(s), Löwdin coefficient 1
    eig_sets = [[(np.array([x * 27.211396132]), np.array([[1.0 / np.sqrt(s)]])) for x in e]]
    sks = np.full((1, 1, e.size), s, dtype=complex)
    kpnts = data['kcrys']  # Cartesian in 2 pi / a = crystal coordinates of a cubic cell
    shell = {'X-1s': [_s_cgbf(0.5)]}
    info = driver._rpa_screening(
        eig_sets, sks, kpnts, np.array([], int), shell, a * np.eye(3), np.zeros((1, 3)), a**3
    )
    with open(out / 'rpa_in.pkl', 'rb') as f:
        inp = pickle.load(f)
    assert np.allclose(inp['ct'][0], 1.0) and np.allclose(inp['kcrys'], data['kcrys'])
    assert inp['orbitals'] == [(0, 1, 'X', 0, 1, '1S')] and inp['g_s'] == 2.0
    assert inp['local_fields'] is False and info['local_fields'] is False
    assert inp['matrix_elements'] == 'one_centre' and 'overlap' not in inp
    assert info['matrix_elements'] == 'one_centre'
    ref = evaluate(inp)
    assert driver._rpa_delta['X-1s'] == pytest.approx(ref['delta_F0']['X-1s'])
    assert info['lambda'] == pytest.approx(ref['lambda_c']) and info['lambda_tf'] == 0.5
    assert info['eps_inf'] == pytest.approx(1.0) and info['dos_total'] == 1.0


# ------------------------------------------------------------------------------------------------
# exact matrix elements (PlaneWaveStates)
# ------------------------------------------------------------------------------------------------


def _sp_crystal(tmp_path, a, alpha_s, alpha_p, dims, ecut, t=0.05, t_sp=0.04, qmax=1.2):
    """s and p (QE order z, x, y) on one site of a cubic lattice; Löwdin-basis H(k) with s-p_z hopping along z.

    An insulator (s band at -0.3, p bands at +0.3 and +0.5 hartree) whose bands mix s and p_z, so that the matrix
    elements depend on the relative sign of the s and p orbitals.
    """
    from PAOFLOW.acbn0_rpa import grid_indices

    d = tmp_path / 'X'
    d.mkdir(exist_ok=True)
    np.savetxt(d / '1S.dat', np.column_stack([R, _u(0, alpha_s)]))
    np.savetxt(d / '2P.dat', np.column_stack([R, _u(1, alpha_p)]))
    dims = np.asarray(dims)
    grid = (
        np.array(np.meshgrid(*[np.arange(n) for n in dims], indexing='ij')).reshape(3, -1).T / dims
    )
    kz = 2.0 * np.pi * grid[:, 2]
    h = np.zeros((grid.shape[0], 4, 4), dtype=complex)
    h[:, 0, 0] = -0.3 - 2.0 * t * np.cos(kz)
    h[:, 1, 1] = 0.3 + 2.0 * t * np.cos(kz)
    h[:, 2, 2] = h[:, 3, 3] = 0.5
    h[:, 0, 1] = 2.0j * t_sp * np.sin(kz)
    h[:, 1, 0] = np.conj(h[:, 0, 1])
    e, c = np.linalg.eigh(h)
    _, idx = grid_indices(grid)
    rho_r = _u(0, alpha_s) ** 2
    data = {
        'eig': [e * 27.211396132],
        'ct': [c],
        'kcrys': grid,
        'lattice': a * np.eye(3),
        'positions': np.zeros((1, 3)),
        'orbitals': [(0, 1, 'X', 0, 1, '1S')] + [(i, 1, 'X', 1, i, '2P') for i in (1, 2, 3)],
        'basispath': str(tmp_path),
        'hub_idx': np.array([], dtype=int),
        'sigma_eV': 0.3,
        'g_s': 2.0,
        'volume': a**3,
        'shells': {'X-1s': (R, rho_r)},
        'qstep': 1,
        'qmax': qmax,
        'ecutwfc': ecut,
        'ecutrho': 4.0 * ecut,
    }
    return data, dims, idx, e, c


def test_exact_matrix_elements_of_separated_sites_are_the_one_centre_ones(tmp_path):
    """Sites far apart: no two-centre products, so the exact route equals the one-centre one, with PAOFLOW's
    (-1)^l and not without it (the bands mix s and p_z); the exact position matrix is the site's dipoles."""
    data, *_ = _sp_crystal(tmp_path, a=11.0, alpha_s=0.9, alpha_p=0.6, dims=(2, 2, 6), ecut=40.0)
    data['local_fields'] = True
    out = {}
    for name, extra in (
        ('oc', {}),
        ('old', {'pao_phase': False}),
        ('ex', {'matrix_elements': 'exact'}),
    ):
        out[name] = evaluate(dict(data, **extra))
    f = {k: v['F0_screened']['X-1s'] for k, v in out.items()}
    assert 0.0 < out['ex']['delta_F0']['X-1s'] < out['ex']['F0_exact']['X-1s']
    assert f['ex'] == pytest.approx(f['oc'], rel=1e-5)
    assert abs(f['old'] - f['ex']) > 100.0 * abs(f['oc'] - f['ex'])
    ex = out['ex']
    assert ex['matrix_elements'] == 'exact' and ex['overlap_deviation'] is None
    assert ex['eps_inf_velocity'] == pytest.approx(ex['eps_inf_velocity_one_centre'], rel=1e-5)
    assert ex['eps_inf_velocity'] > 1.01
    assert out['old']['eps_inf_velocity'] != pytest.approx(ex['eps_inf_velocity'], rel=1e-3)


def test_exact_velocity_head_is_the_small_q_limit_of_the_exact_matrix_elements(tmp_path):
    """Overlapping sites: the Löwdin position matrix has intersite parts, and the velocity head built with it is
    the small-q limit of the exact interband chi0. The rebuilt states are orthonormal."""
    from PAOFLOW.acbn0_rpa import (
        PlaneWaveStates,
        onsite_radial_set,
        site_dipoles,
        velocity_head,
    )

    a = 4.5
    data, dims, idx, e, c = _sp_crystal(
        tmp_path, a=a, alpha_s=0.4, alpha_p=0.3, dims=(3, 3, 40), ecut=25.0
    )
    nk = idx.shape[0]
    states = PlaneWaveStates(data, [c], dims, idx, 4, q_max=1.0)
    # orthonormal Bloch states: M_nm(q = 0, G = 0) = delta_nm
    u = states.periodic(0, 5)
    n, m = np.meshgrid(np.arange(4), np.arange(4), indexing='ij')
    M = states.matrix_elements(u, u, n.ravel(), m.ravel(), np.zeros((1, 3), int), np.zeros(3, int))
    assert np.allclose(M[:, 0].reshape(4, 4), np.eye(4), atol=1e-10)
    # the exact position matrix differs from the one-centre one (sites + on-site dipoles)
    X = states.position_matrix()
    r, uu = onsite_radial_set(str(tmp_path), 'X', ['1S', '2P'])
    ff = SiteFormFactors([('1S', 0, 1), ('2P', 1, 1), ('2P', 1, 2), ('2P', 1, 3)], r, uu, q_max=2.0)
    assert np.abs(X - site_dipoles(ff)[None]).max() > 1e-2
    # velocity head against the interband chi0 at the shortest q along z
    sigma, pref = 0.002, 2.0 / (nk * a**3)
    p = np.zeros((nk, 4))
    _, eps = velocity_head([e], [c], [p], dims, idx, data['lattice'], X, sigma, pref, 1e-6)
    shift = np.array([0, 0, 1])
    ikq = np.array([np.flatnonzero((idx == (i + shift) % dims).all(axis=1))[0] for i in idx])
    qfrac = shift / dims
    g0_shift = np.rint(idx / dims + qfrac - idx[ikq] / dims).astype(int)
    K = response_kernel(e, e[ikq], p, p[ikq], sigma, pref) * (1.0 - np.eye(4)[None])
    _, head = states.chi0(0, ikq, g0_shift, np.zeros((1, 3), int), K, False, head_index=0)
    q = 2.0 * np.pi / (a * dims[2])
    eps_fd = 1.0 - 4.0 * np.pi * head / q**2
    assert eps[2, 2] > 1.05
    assert eps_fd == pytest.approx(eps[2, 2], rel=0.02)


def test_pruned_transform_and_hermitian_update_equal_the_direct_route(tmp_path):
    """matrix_elements (pruned DFT, blocks over threads) equals the FFT of the products; chi0 (zherk where
    K <= 0, a plain product otherwise) equals the direct sum over k and pairs."""
    from scipy import fft as sfft

    from PAOFLOW.acbn0_rpa import PlaneWaveStates

    data, dims, idx, e, c = _sp_crystal(
        tmp_path, a=4.5, alpha_s=0.4, alpha_p=0.3, dims=(2, 2, 3), ecut=25.0
    )
    states = PlaneWaveStates(data, [c], dims, idx, 4, q_max=1.0)
    rng = np.random.default_rng(3)
    shape = (4,) + states.grid
    u, v = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape) for _ in range(2))
    nsel, msel = rng.integers(0, 4, 11), rng.integers(0, 4, 11)
    gsel = rng.integers(-3, 4, (17, 3))
    g0 = np.array([1, -1, 0])
    f = sfft.fftn(np.conj(u[nsel]) * v[msel], axes=(1, 2, 3)) / states.n_r
    g = np.mod(gsel + g0, states.grid)
    ref = f[:, g[:, 0], g[:, 1], g[:, 2]]
    for workers in (1, 3):
        states.workers = workers
        M = states.matrix_elements(u, v, nsel, msel, gsel, g0, chunk=3)
        assert np.abs(M - ref).max() < 1e-12 * np.abs(ref).max()
    # chi0 against the direct sum, both signs of K
    nk = idx.shape[0]
    shift = np.array([0, 1, 1])
    ikq = np.array([np.flatnonzero((idx == (i + shift) % dims).all(axis=1))[0] for i in idx])
    g0_shift = np.rint(idx / dims + shift / dims - idx[ikq] / dims).astype(int)
    p = np.zeros((nk, 4))
    K = response_kernel(e, e[ikq], p, p[ikq], 0.01, 1.0) * (1.0 - np.eye(4)[None])
    gsel = np.array([[0, 0, 0], [1, 0, 0], [0, -1, 0], [1, 1, -1]])
    direct = np.zeros((4, 4), dtype=complex)
    for ik in range(nk):
        n, m = np.nonzero(np.abs(K[ik]) > 0.0)
        M = states.matrix_elements(
            states.periodic(0, ik), states.periodic(0, ikq[ik]), n, m, gsel, g0_shift[ik]
        )
        direct += (M.T * K[ik, n, m]) @ np.conj(M)
    assert np.abs(direct).max() > 1e-3
    for sign in (1.0, -1.0):
        chi, _ = states.chi0(0, ikq, g0_shift, gsel, sign * K, True, batch=5)
        assert np.abs(chi - sign * direct).max() < 1e-12 * np.abs(direct).max()
        diag, _ = states.chi0(0, ikq, g0_shift, gsel, sign * K, False)
        assert np.allclose(diag, sign * np.real(np.diag(direct)), rtol=1e-12, atol=0.0)


def test_time_reversal_computes_half_the_q_and_keeps_the_sums(tmp_path):
    data, *_ = _sp_crystal(tmp_path, a=6.0, alpha_s=0.5, alpha_p=0.4, dims=(2, 2, 6), ecut=25.0)
    data.update(local_fields=True, matrix_elements='exact')
    out = {tr: evaluate(dict(data, time_reversal=tr)) for tr in (False, True)}
    full, half = out[False], out[True]
    assert full['n_q_computed'] == full['n_q'] == 24 and half['n_q_computed'] == 16
    assert half['time_reversal'] and not full['time_reversal']
    assert half['n_G'] == full['n_G']
    for key in ('F0_screened', 'F0_discrete'):
        assert half[key]['X-1s'] == pytest.approx(full[key]['X-1s'], rel=1e-10)
    for key in ('eps_inf', 'eps_inf_fd'):
        assert half[key] == pytest.approx(full[key], rel=1e-10)
    assert half['eps_q_min'] == pytest.approx(full['eps_q_min'], rel=1e-10)
    assert np.allclose(half['eps_bins'][1], full['eps_bins'][1], rtol=1e-10, equal_nan=True)
    assert full['eps_inf_fd'] > 1.01


def test_exact_route_rejects_a_basis_that_is_not_paoflow_s(tmp_path):
    from PAOFLOW.acbn0_rpa import PlaneWaveStates

    data, dims, idx, _, c = _sp_crystal(
        tmp_path, a=4.5, alpha_s=0.4, alpha_p=0.3, dims=(2, 2, 2), ecut=25.0
    )
    states = PlaneWaveStates(data, [c], dims, idx, 4, q_max=1.0)
    assert states.overlap_deviation is None
    phi = states.orbitals(states.kcart[0], states.mill[0])
    S = np.conj(phi) @ phi.T
    data['overlap'] = np.repeat(S[None], idx.shape[0], axis=0)  # right at Gamma only
    with pytest.raises(ValueError, match='overlap'):
        PlaneWaveStates(data, [c], dims, idx, 4, q_max=1.0)


def test_driver_passes_cutoffs_and_overlap_to_the_exact_route(tmp_path, monkeypatch):
    import pickle

    from PAOFLOW import ACBN0 as acbn0_module
    from PAOFLOW.ACBN0 import ACBN0

    monkeypatch.chdir(tmp_path)
    data, e = _one_band_data(tmp_path, ef_shift=0.0)
    a = 4.0
    (tmp_path / 'scf.out').write_text(
        f'     lattice parameter (alat)  =       {a:.4f}  a.u.\n'
        '     kinetic-energy cutoff     =      45.0000  Ry\n'
        '     charge density cutoff     =     360.0000  Ry\n'
    )
    out = tmp_path / 'output'
    out.mkdir()
    (out / 'pao_basis.dat').write_text('0 1 X 0 1 1S\n')

    def fake_run(
        cmd, check
    ):  # the inputs reach the worker; evaluate one-centre (the fake S is not the basis')
        with open(out / 'rpa_in.pkl', 'rb') as f:
            inp = pickle.load(f)
        with open(out / 'rpa_out.pkl', 'wb') as f:
            pickle.dump(evaluate(dict(inp, matrix_elements='one_centre')), f)

    monkeypatch.setattr(acbn0_module.subprocess, 'run', fake_run)
    driver = ACBN0.__new__(ACBN0)
    driver.outputdir = str(out)
    driver.basispath = str(tmp_path)
    driver.screening = 'rpa'
    driver.screening_smearing = data['sigma_eV']
    driver.screening_info = {'lambda': 0.5}
    driver.rpa_qstep, driver.rpa_qmax, driver.rpa_intraband = 1, 6.0, 'lindhard'
    driver.rpa_local_fields = True
    driver.rpa_matrix_elements = 'exact'
    driver.mpi_hartree, driver.ppath, driver._pao_meta = '', '', None
    s = 1.7
    eig_sets = [[(np.array([x * 27.211396132]), np.array([[1.0 / np.sqrt(s)]])) for x in e]]
    sks = np.full((1, 1, e.size), s, dtype=complex)
    driver._rpa_screening(
        eig_sets,
        sks,
        data['kcrys'],
        np.array([], int),
        {'X-1s': [_s_cgbf(0.5)]},
        a * np.eye(3),
        np.zeros((1, 3)),
        a**3,
    )
    with open(out / 'rpa_in.pkl', 'rb') as f:
        inp = pickle.load(f)
    assert inp['matrix_elements'] == 'exact' and inp['local_fields'] is True
    assert inp['ecutwfc'] == 45.0 and inp['ecutrho'] == 360.0
    assert inp['overlap'].shape == (e.size, 1, 1) and np.allclose(inp['overlap'], s)
