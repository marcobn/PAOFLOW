"""Self-free mapping and metallic screening of the monopole (mACBN0).

- ``ACBN0_Hartree._shell_extras`` and ``ACBN0._map_UJ``: the published and self-free U, J of a uniformly
  occupied d shell (exact identities of the Slater tensor), the Slater parameters U_S = F0 and J_S, and a J that
  the monopole shift does not change.
- ``screened_monopole_shift``: the Thomas-Fermi (Yukawa) monopole of a Gaussian charge in closed form; Lindhard
  screens less and reaches Thomas-Fermi for a dense gas.
- ``shell_radial_density`` / ``monopole_coulomb``: the F0 of a contracted-Gaussian d shell equals the average of its
  (aa|bb).
- ``thomas_fermi_lambda``, ``ACBN0._fermi_level_dos``: the electron-gas lambda; the Hubbard weight at E_F.
- ``ACBN0._write_UJ`` / ``_card_value``: the published file keeps its three lines; Liechtenstein gets U_S, J_S.
- ``screening='rpa'`` diagnostics: the numerators of the bare density matrix (``U_bare_P``, ``J_bare_P``) from the
  same integrals, ``ACBN0._bare_density``, and the stored RPA shift in ``_monopole_shift``.
"""

from __future__ import annotations

import pickle
from os.path import join

import numpy as np
import pytest
from mpi4py import MPI
from scipy.special import erfcx

from PAOFLOW.ACBN0 import (
    ACBN0,
    ACBN0_Hartree,
    lindhard_static,
    monopole_coulomb,
    screened_monopole_shift,
    shell_radial_density,
    thomas_fermi_lambda,
)
from PAOFLOW.utils.pyints import CGBF

H2EV = ACBN0.HARTREE_TO_EV


def _d_shell(zetas=(1.3, 0.4), coefs=(0.7, 0.5)):
    """Real-harmonic d shell (z2, xz, yz, x2-y2, xy) with one contracted radial function."""
    s3 = 1.0 / (2.0 * np.sqrt(3.0))
    cart = [
        [((0, 0, 2), 2 * s3), ((2, 0, 0), -s3), ((0, 2, 0), -s3)],
        [((1, 0, 1), 1.0)],
        [((0, 1, 1), 1.0)],
        [((2, 0, 0), 0.5), ((0, 2, 0), -0.5)],
        [((1, 1, 0), 1.0)],
    ]
    shell = []
    for terms in cart:
        g = CGBF(np.zeros(3), 'Fe')
        for zeta, c in zip(zetas, coefs):
            for powers, w in terms:
                g.pnorms.append(1.0)
                g.pexps.append(zeta)
                g.pcoefs.append(c * w)
                g.powers.append(powers)
        shell.append(g)
    return shell


def _kernel(data):
    obj = ACBN0_Hartree.__new__(ACBN0_Hartree)
    obj.comm = MPI.COMM_WORLD
    obj.rank = obj.comm.Get_rank()
    obj.size = obj.comm.Get_size()
    obj.data = data
    return obj


def _numerators(tmp_path, d_up, d_dn, delta_f0=0.0, basis=None):
    basis = _d_shell() if basis is None else basis
    data = {
        'DR_up': d_up,
        'DR_dn': d_dn,
        'basis': basis,
        'basis_2e': list(range(5)),
        'delta_F0': delta_f0,
    }
    _kernel(data).hartree_energy(str(tmp_path))
    with open(join(tmp_path, 'tmp_uj.pkl'), 'rb') as fh:
        return pickle.load(fh)


def _driver(mapping='published', screening=None, hubbard_J=False):
    driver = ACBN0.__new__(ACBN0)
    driver.mapping = mapping
    driver.screening = screening
    driver.hubbard_J = hubbard_J
    driver.screening_info = {}
    return driver


@pytest.fixture(scope='module')
def shell_eri():
    """(ab|cd) of the synthetic d shell (Hartree), and its averages."""
    from PAOFLOW import acbn0_native

    basis = _d_shell()
    keys = np.array(
        [(a, b, c, d) for a in range(5) for b in range(5) for c in range(5) for d in range(5)]
    )
    if acbn0_native.available():
        eri = np.array(acbn0_native.eri_batch(basis, keys)).reshape(5, 5, 5, 5)
    else:
        from PAOFLOW.ACBN0 import _HartreeKernel

        k = _HartreeKernel.__new__(_HartreeKernel)
        eri = np.array([k.coulomb(*(basis[i] for i in key)) for key in keys]).reshape(5, 5, 5, 5)
    u = np.einsum('aabb->ab', eri)
    kx = np.einsum('abba->ab', eri)
    off = ~np.eye(5, dtype=bool)
    f0 = u.mean()
    return {
        'eri': eri,
        'F0': f0,
        'J_S': f0 - (u[off] - kx[off]).mean(),
        'U_off': u[off].mean(),
        'K_off': kx[off].mean(),
    }


@pytest.mark.parametrize('occ', [0.3, 0.9])
def test_uniform_d_shell_gives_the_slater_identities(tmp_path, shell_eri, occ):
    d = occ * np.eye(5)
    uj = _numerators(tmp_path, d, d)
    den_u, den_j = ACBN0._acbn0_denominator(np.full(5, occ), np.full(5, occ))
    f0, j_s = shell_eri['F0'], shell_eri['J_S']
    assert uj['F0'] == pytest.approx(f0, rel=1e-12)
    assert uj['J_S_bare'] == pytest.approx(j_s, rel=1e-10)
    assert uj['kappa'] == pytest.approx(5 / 7, rel=1e-10)

    info = _driver('self_free')._map_UJ(uj, den_u, den_j)
    # published: U = 10/9 F0, J = F0/4 + J_S (the self-exchange carries F0)
    assert info['U_published'] == pytest.approx(H2EV * 10 / 9 * f0, rel=1e-10)
    assert info['J_published'] == pytest.approx(H2EV * (f0 / 4 + j_s), rel=1e-10)
    # self-free: averages over distinct pairs; U = F0 - (8/63) J_S, J = <K>_{a != b} = (5/7) J_S
    assert info['U'] == pytest.approx(H2EV * (50 * f0 + 40 * shell_eri['U_off']) / 90, rel=1e-10)
    assert info['U'] == pytest.approx(H2EV * (f0 - 8 / 63 * j_s), rel=1e-10)
    assert info['J'] == pytest.approx(H2EV * shell_eri['K_off'], rel=1e-10)
    assert info['J'] == pytest.approx(H2EV * 5 / 7 * j_s, rel=1e-10)
    # Slater parameters for the Liechtenstein form
    assert info['U_S'] == pytest.approx(H2EV * f0, rel=1e-10)
    assert info['J_S'] == pytest.approx(H2EV * j_s, rel=1e-10)
    assert info['rho_pairs'] == pytest.approx(1.0, rel=1e-12)


def test_monopole_shift_screens_u_and_leaves_j(tmp_path, shell_eri):
    rng = np.random.default_rng(3)
    a = rng.normal(size=(5, 5))
    d_up = 0.6 * np.eye(5) + 0.05 * (a + a.T)
    d_dn = 0.3 * np.eye(5) + 0.04 * (a @ a.T) / 5
    n_up, n_dn = (
        np.diag(d_up) + 0.02,
        np.diag(d_dn) + 0.01,
    )  # Mulliken occupations differ from P-bar
    den_u, den_j = ACBN0._acbn0_denominator(n_up, n_dn)
    shift = 0.1  # Hartree
    driver = _driver('self_free')
    bare = driver._map_UJ(_numerators(tmp_path, d_up, d_dn), den_u, den_j)
    scr = driver._map_UJ(_numerators(tmp_path, d_up, d_dn, shift), den_u, den_j, shift)
    # J changes only through the off-diagonal P-bar: -dF0 sum_s (Tr D_s^2 - sum_m D_s,mm^2) / den_J
    off = sum(np.sum(d**2) - np.sum(np.diag(d) ** 2) for d in (d_up, d_dn))
    assert scr['J'] - bare['J'] == pytest.approx(-H2EV * shift * off / den_j, rel=1e-8)
    # the monopole part of U moves by the full shift times the renormalized pair fraction
    assert scr['U_S'] - bare['U_S'] == pytest.approx(-H2EV * shift * bare['rho_pairs'], rel=1e-10)
    assert scr['F0_screened'] == pytest.approx(bare['F0_bare'] - H2EV * shift, rel=1e-12)
    # diagonal P-bar: J does not move at all
    dd_up, dd_dn = np.diag(np.diag(d_up)), np.diag(np.diag(d_dn))
    j0 = driver._map_UJ(_numerators(tmp_path, dd_up, dd_dn), den_u, den_j)['J']
    j1 = driver._map_UJ(_numerators(tmp_path, dd_up, dd_dn, shift), den_u, den_j, shift)['J']
    assert j1 == pytest.approx(j0, rel=1e-12)


def test_bare_density_matrix_numerators_of_the_rpa_diagnostic(tmp_path, shell_eri):
    rng = np.random.default_rng(5)
    a = rng.normal(size=(5, 5))
    d = 0.6 * np.eye(5) + 0.05 * (a + a.T)
    b = 0.8 * np.eye(5) + 0.02 * (a @ a.T) / 5
    data = {
        'DR_up': d,
        'DR_dn': d,
        'basis': _d_shell(),
        'basis_2e': list(range(5)),
        'delta_F0': 0.05,
        'DR_up_bare': b,
        'DR_dn_bare': b,
    }
    _kernel(data).hartree_energy(str(tmp_path))
    with open(join(tmp_path, 'tmp_uj.pkl'), 'rb') as fh:
        uj = pickle.load(fh)
    eri = shell_eri['eri'].copy()
    i = np.arange(5)
    eri[i[:, None], i[:, None], i[None, :], i[None, :]] -= 0.05  # the screened integrals
    assert uj['U_bare_P'] == pytest.approx(np.einsum('abcd,ab,cd->', eri, 2 * b, 2 * b), rel=1e-10)
    eri_j = eri.transpose(0, 2, 1, 3)
    assert uj['J_bare_P'] == pytest.approx(2 * np.einsum('abcd,ab,cd->', eri_j, b, b), rel=1e-10)
    assert uj['X_bare_P'] == pytest.approx(2 * np.sum(np.einsum('aaaa->a', eri) * np.diag(b) ** 2))
    # with the bare matrix equal to the renormalized one, the diagnostic repeats U, J
    data['DR_up_bare'] = data['DR_dn_bare'] = d
    _kernel(data).hartree_energy(str(tmp_path))
    with open(join(tmp_path, 'tmp_uj.pkl'), 'rb') as fh:
        uj = pickle.load(fh)
    den_u, den_j = ACBN0._acbn0_denominator(np.diag(d) + 0.01, np.diag(d) + 0.01)
    for mapping in ('self_free', 'published'):
        info = _driver(mapping, 'rpa')._map_UJ(uj, den_u, den_j, 0.05)
        assert info['U_bare_P'] == pytest.approx(info['U'], rel=1e-12)
        assert info['J_bare_P'] == pytest.approx(info['J'], rel=1e-12)
        assert info['U_eff_bare_P'] == pytest.approx(info['U_eff'], rel=1e-12)


def test_bare_density_and_the_rpa_monopole_shift():
    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    eig = np.array([-2.0, -0.5, 0.0, 1.5])
    d_k = ACBN0._bare_density([(eig, q)])[:, :, 0]
    occ = q[:, :3]
    assert np.allclose(d_k, np.conj(occ) @ occ.T)
    assert np.trace(d_k).real == pytest.approx(3.0)
    driver = _driver('self_free', 'rpa')
    driver._rpa_delta = {'Fe-3d': 0.123}
    shift, f0 = driver._monopole_shift(_d_shell(), 'Fe-3d')
    assert shift == 0.123 and f0 > 0.0


def test_selective_screening_leaves_the_other_shells_bare():
    """screened_shells: only the named shells get the monopole shift; screening_constraint picks the manifolds of
    the constraint (all Hubbard shells, or the screened ones)."""
    driver = _driver('self_free', 'rpa')
    driver._rpa_delta = {'Fe-3d': 0.123, 'O-2p': 0.045}
    driver.screened_shells = ('Fe-3d',)
    shift_d, f0_d = driver._monopole_shift(_d_shell(), 'Fe-3d')
    shift_p, f0_p = driver._monopole_shift(_d_shell(), 'O-2p')
    assert shift_d == 0.123 and shift_p == 0.0 and f0_p == pytest.approx(f0_d) and f0_d > 0.0
    assert driver._is_screened('Fe-3d') and not driver._is_screened('O-2p')
    driver.screening_constraint = 'hubbard'
    assert driver._constraint_shells(['Fe-3d', 'O-2p']) == ['Fe-3d', 'O-2p']
    driver.screening_constraint = 'screened'
    assert driver._constraint_shells(['Fe-3d', 'O-2p']) == ['Fe-3d']
    driver.screened_shells = ('Ni-3d',)
    with pytest.raises(ValueError, match='not Hubbard shells'):
        driver._constraint_shells(['Fe-3d', 'O-2p'])
    # default: every shell; the Thomas-Fermi route follows the same switch; nothing without screening
    driver.screened_shells = None
    assert driver._is_screened('O-2p') and driver._constraint_shells(['Fe-3d', 'O-2p']) == [
        'Fe-3d',
        'O-2p',
    ]
    tf = _driver('self_free', 'thomas_fermi')
    tf.screening_info = {'lambda': 0.5}
    tf.screened_shells = ('Fe-3d',)
    assert (
        tf._monopole_shift(_d_shell(), 'Fe-3d')[0] > 0.0
        and tf._monopole_shift(_d_shell(), 'O-2p')[0] == 0.0
    )
    assert not _driver('self_free', None)._is_screened('Fe-3d')


def _gaussian_charge(sigma, r):
    """Radial density of a normalized 3D Gaussian charge; form factor exp(-q^2 sigma^2 / 2)."""
    return 4 * np.pi * r**2 * (2 * np.pi * sigma**2) ** -1.5 * np.exp(-(r**2) / (2 * sigma**2))


@pytest.mark.parametrize('lam', [0.4, 0.8, 2.1])
def test_thomas_fermi_monopole_of_a_gaussian_charge(lam):
    sigma = 0.7
    r = np.linspace(0.0, 12.0, 4001)
    rho = _gaussian_charge(sigma, r)
    f0 = 1.0 / (sigma * np.sqrt(np.pi))
    assert monopole_coulomb(r, rho) == pytest.approx(f0, rel=1e-6)
    x = lam * sigma
    exact = f0 * np.sqrt(np.pi) * x * erfcx(x)
    assert screened_monopole_shift(r, rho, lam, 'thomas_fermi') == pytest.approx(exact, rel=1e-4)
    assert screened_monopole_shift(r, rho, 0.0, 'thomas_fermi') == 0.0


def test_lindhard_static_at_large_x_is_the_series_and_never_nan():
    """The vanishing k_F of an insulator sends x = q/2k_F to 1e154 and beyond (x**2 overflows)."""
    x = np.array([50.0, 100.0, 100.0 + 1e-9, 1e3, 1e20, 1e160, 1e300, np.inf])
    f = lindhard_static(x)
    assert np.all(np.isfinite(f))
    y = (1 / x) ** 2
    series = y / 3 + y**2 / 15 + y**3 / 35  # next term y**4/63: 3e-12 relative at x = 50
    assert f == pytest.approx(series, rel=1e-9)
    assert f[-1] == 0.0
    # continuity across the switch between the closed form and the series
    assert lindhard_static(np.array([100.0]))[0] == pytest.approx(
        lindhard_static(np.array([100.0 + 1e-9]))[0], rel=1e-10
    )


def test_lindhard_screens_less_than_thomas_fermi_and_reaches_it_for_a_dense_gas():
    assert lindhard_static(np.array([0.0, 1.0]))[0] == 1.0
    assert lindhard_static(np.array([1.0]))[0] == pytest.approx(0.5)
    assert lindhard_static(np.array([30.0]))[0] == pytest.approx(1 / (3 * 30.0**2), rel=1e-2)
    sigma = 0.7
    r = np.linspace(0.0, 12.0, 4001)
    rho = _gaussian_charge(sigma, r)
    for lam in (0.8, 2.1):
        assert screened_monopole_shift(r, rho, lam, 'lindhard') < screened_monopole_shift(
            r, rho, lam, 'thomas_fermi'
        )
    lam = 6.0  # k_F = pi lam^2 / 4 = 28 bohr^-1, far above the form factor's range
    assert screened_monopole_shift(r, rho, lam, 'lindhard') == pytest.approx(
        screened_monopole_shift(r, rho, lam, 'thomas_fermi'), rel=2e-2
    )


def test_shell_radial_density_gives_the_monopole_of_the_integrals(shell_eri):
    r = np.linspace(0.0, 20.0, 4001)
    rho = shell_radial_density(_d_shell(), r)
    # the synthetic shell is not normalized; both sides scale with the norm squared
    assert monopole_coulomb(r, rho) == pytest.approx(shell_eri['F0'], rel=1e-5)


def test_thomas_fermi_lambda_of_the_electron_gas():
    k_f, volume = 0.6, 80.0
    dos_per_ha = k_f * volume / np.pi**2  # both spins, per cell
    lam = thomas_fermi_lambda(dos_per_ha / H2EV, volume)
    assert lam**2 == pytest.approx(4 * k_f / np.pi, rel=1e-12)
    assert thomas_fermi_lambda(-1.0, volume) == 0.0


def test_fermi_level_dos_splits_the_hubbard_weight():
    sigma = 0.1
    c = np.cos(0.4)
    vec = np.array([[c, -np.sin(0.4), 0.0], [np.sin(0.4), c, 0.0], [0.0, 0.0, 1.0]])
    eig = np.array([0.0, 0.0, 5.0])  # two states at E_F, one far away
    s = np.eye(3)[:, :, None]
    n_tot, n_hub = ACBN0._fermi_level_dos(
        [[(eig, vec)]], s, np.array([1.0]), np.array([0]), sigma, 2.0
    )
    peak = 1.0 / (sigma * np.sqrt(np.pi))
    assert n_tot == pytest.approx(2 * 2 * peak)
    assert n_hub == pytest.approx(2 * peak * (c**2 + np.sin(0.4) ** 2))


def test_published_file_keeps_three_lines_and_liechtenstein_gets_the_slater_parameters(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    info = {'U': 5.0, 'J': 1.0, 'U_eff': 4.0, 'U_card': 6.0, 'J_card': 1.4, 'U_S': 6.0, 'J_S': 1.4}
    _driver('published')._write_UJ('Fe-3d', info)
    assert (tmp_path / 'Fe-3d_UJ.txt').read_text().splitlines() == [
        'U : 5.0',
        'J : 1.0',
        'U_eff : 4.0',
    ]
    _driver('self_free', 'lindhard')._write_UJ('Fe-3d', info)
    text = (tmp_path / 'Fe-3d_UJ.txt').read_text()
    assert '# mapping self_free, screening lindhard' in text and 'U_S : 6.0' in text
    assert _driver('self_free', hubbard_J=True)._card_value(info) == 6.0
    assert _driver('self_free')._card_value(info) == 4.0
