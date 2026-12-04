"""Unit tests of the PAW spin-orbit operator (PAOFLOW.hamiltonian.paw_spin_orbit).

No POTCAR is needed (VASP licence): the radial integrals are checked on a hydrogenic atom, the
projector algebra on small fake projector sets. The end-to-end regression against the CrSBr data is
in the CrSBr validation set, outside the repository (docs/internals/paw-soc.md).
"""

import numpy as np
import pytest

from PAOFLOW.hamiltonian import paw_spin_orbit as pso
from PAOFLOW.hamiltonian.do_build_pao_hamiltonian import select_bands


def _hydrogenic_2p(Z, n=20000):
    r = np.geomspace(1e-6, 80.0 / Z, n)
    u = (Z**1.5 / np.sqrt(24.0)) * (Z * r) * np.exp(-Z * r / 2.0) * r  # r R_21
    return r, u


@pytest.mark.parametrize('Z', [1.0, 3.0])
def test_xi_hydrogenic_2p(Z):
    """Coulomb potential: xi_2p = Z^4 / (48 c^2) Ha (K -> 1 corrections are O(Z / c^2))."""
    r, u = _hydrogenic_2p(Z)
    radial = {'r': r, 'v': -Z / r, 'u': [u], 'l': [1]}
    xi = pso.xi_matrix(radial)[0, 0]
    exact = Z**4 / (48.0 * pso.C_AU**2) * pso.HARTREE_EV
    assert xi == pytest.approx(exact, rel=2e-3 * Z)


def test_xi_zero_for_s_and_between_l():
    r, u = _hydrogenic_2p(1.0)
    radial = {'r': r, 'v': -1.0 / r, 'u': [u, u, u], 'l': [0, 1, 2]}
    X = pso.xi_matrix(radial)
    assert X[0, 0] == 0.0
    assert X[1, 2] == X[2, 1] == X[0, 1] == 0.0
    assert X[1, 1] > 0.0


@pytest.mark.parametrize('l', [1, 2, 3])
def test_ls_block_spectrum(l):
    """L.S eigenvalues: l/2 (j = l + 1/2, 2l + 2 states), -(l + 1)/2 (j = l - 1/2, 2l states)."""
    blk = pso.ls_block(l)
    assert np.allclose(blk, blk.conj().T)
    e = np.sort(np.linalg.eigvalsh(blk))
    expect = np.sort([l / 2.0] * (2 * l + 2) + [-(l + 1) / 2.0] * (2 * l))
    assert np.allclose(e, expect)


class _FakeKB:
    """Projectors of two atoms: A (s, p, p), B (d)."""

    def __init__(self):
        self.species_of_atom = ['A', 'B']
        self.lll = {'A': [0, 1, 1], 'B': [2]}
        atom, l, nb = [], [], []
        for a, sp in enumerate(self.species_of_atom):
            for i, li in enumerate(self.lll[sp]):
                for _ in range(2 * li + 1):
                    atom.append(a), l.append(li), nb.append(i)
        self.atom_of_projector = np.array(atom)
        self.l_of_projector = np.array(l)
        self._nb = np.array(nb)
        self.nproj = len(atom)


def test_projector_soc_matrix_blocks():
    kb = _FakeKB()
    xiA = np.zeros((3, 3))
    xiA[1:, 1:] = [[0.7, 0.1], [0.1, 0.3]]
    xi = {'A': xiA, 'B': np.array([[0.05]])}
    Xi = pso.projector_soc_matrix(kb, xi)
    P = kb.nproj
    assert Xi.shape == (2 * P, 2 * P)
    assert np.allclose(Xi, Xi.conj().T)
    # p channel 1 x p channel 2 of atom A: 0.1 L.S
    i1, i2 = np.arange(1, 4), np.arange(4, 7)
    rows = np.concatenate([i1, P + i1])
    cols = np.concatenate([i2, P + i2])
    assert np.allclose(Xi[np.ix_(rows, cols)], 0.1 * pso.ls_block(1))
    # d of atom B
    iB = np.arange(7, 12)
    rows = np.concatenate([iB, P + iB])
    assert np.allclose(Xi[np.ix_(rows, rows)], 0.05 * pso.ls_block(2))
    # nothing on s, nothing between atoms
    assert np.allclose(Xi[0], 0.0) and np.allclose(Xi[P], 0.0)
    assert np.allclose(Xi[np.ix_(np.arange(1, 7), np.arange(7, 12))], 0.0)


def test_soc_like_keeps_i_im_of_spin_components():
    rng = np.random.default_rng(1)
    N = 4
    comps = [rng.normal(size=(N, N, 3)) + 1j * rng.normal(size=(N, N, 3)) for _ in range(4)]
    sig = [
        np.eye(2),
        np.array([[0, 1], [1, 0]]),
        np.array([[0, -1j], [1j, 0]]),
        np.array([[1, 0], [0, -1]]),
    ]

    def spinor(parts):
        return sum(
            np.einsum('st,ijr->sitjr', s, p).reshape(2 * N, 2 * N, 3) for s, p in zip(sig, parts)
        )

    A = spinor(comps)
    expect = spinor([np.zeros_like(comps[0])] + [1j * c.imag for c in comps[1:]])
    assert np.allclose(pso.soc_like(A, N), expect)


def test_first_order_weight_degenerate_at_shift_is_zero():
    w, nd = pso._first_order_weight(np.array([1.0, 2.0]), np.array([2.0, 5.0]), 2.0, 'test')
    assert nd == 1
    assert w[0, 1] == 0.0  # E_n = E_m = eta
    assert w[0, 0] == pytest.approx((1.0 - 2.0) / (1.0 - 2.0))
    assert w[1, 0] == pytest.approx((1.0 - 2.0) / (1.0 - 5.0))


def test_first_order_weight_degenerate_away_from_shift_raises():
    with pytest.raises(RuntimeError, match='degenerate'):
        pso._first_order_weight(np.array([1.0]), np.array([1.0]), 2.0, 'test')


def test_select_bands():
    e = np.array([-3.0, -1.0, 0.5, 1.0, 4.0])
    pk = np.array([0.99, 0.2, 0.9, 0.95, 0.99])
    assert select_bands(e, pk, 5, 1.0, 0.475) == [0, 2, 3]
    assert select_bands(e, pk, 3, 1.0, 0.475) == [0, 2]


def test_onsite_partial_wave_bound_shells_only():
    basis = []
    tau = np.zeros(3)
    for label, l in (('3P', 1), ('3D', 2), ('4P', 1)):
        for m in range(1, 2 * l + 2):
            basis.append({'atom': 'Cr', 'tau': tau, 'l': l, 'm': m, 'label': label})
    radial = {'Cr': {'l': [1, 1, 2, 2], 'bound': [('3P', 0), ('3D', 2)]}}
    xi = {'Cr': np.diag([0.7, 0.3, 0.05, 0.002])}
    A0, lam = pso.onsite_partial_wave(basis, radial, xi)
    assert lam == {('Cr', '3P'): 0.7, ('Cr', '3D'): 0.05}
    N = len(basis)
    idx = list(range(0, 3)) + list(range(N, N + 3))
    assert np.allclose(A0[np.ix_(idx, idx)], 0.7 * pso.ls_block(1))
    p4 = list(range(8, 11)) + list(range(N + 8, N + 11))
    assert np.allclose(A0[p4], 0.0)


def test_ae_soc_radial_refuses_upf():
    class FakeUPF:
        ptype = 'PAW'

    with pytest.raises(NotImplementedError, match='UPF'):
        pso.ae_soc_radial(FakeUPF())


def _fake_wfc(monkeypatch):
    rng = np.random.default_rng(3)
    bg = np.diag([1.0, 2.0, 0.5])
    mill = rng.integers(-3, 4, size=(3, 7))
    xk = np.array([0.1, -0.2, 0.0])
    c = rng.normal(size=(2, 7)) + 1j * rng.normal(size=(2, 7))
    gks = {'xk': xk, 'mill': mill, 'bg': bg}

    def fake(dc, ik, ispin, orthonormalize=True):
        return dict(gks), {'wfc': c.copy()}

    import PAOFLOW.projection.do_atwfc_proj as mod

    monkeypatch.setattr(mod, 'read_dft_wfc', fake)
    return gks, c


def test_image_wfc_rotation_and_time_reversal(monkeypatch):
    gks, c = _fake_wfc(monkeypatch)
    q = (gks['bg'] @ gks['mill']).T + gks['xk']
    # C2 about z (maps this orthorhombic reciprocal lattice onto itself) with a translation
    S = np.diag([-1.0, -1.0, 1.0])
    t = np.array([0.3, 0.0, 0.7])
    g2, w2 = pso.image_wfc(None, 0, 0, (S, t, False))
    q2 = (g2['bg'] @ g2['mill']).T + g2['xk']
    assert np.allclose(q2, q @ S.T)
    assert np.allclose(w2['wfc'], c * np.exp(-1j * (q2 @ t))[None, :])
    g3, w3 = pso.image_wfc(None, 0, 0, (S, t, True))
    q3 = (g3['bg'] @ g3['mill']).T + g3['xk']
    assert np.allclose(q3, -q2)
    assert np.allclose(w3['wfc'], np.conj(w2['wfc']))
    g0, w0 = pso.image_wfc(None, 0, 0, None)
    assert np.allclose(w0['wfc'], c)
