"""Radial tables, interpolation and spherical harmonics of the bare pseudopotential terms."""

import numpy as np
import pytest
from scipy.special import eval_legendre

from PAOFLOW.elphon.pseudopotential_terms import (
    LocalPotentialTable,
    average_relativistic_projectors,
    lagrange4,
    qe_simpson,
    radial_cutoff_index,
    real_spherical_harmonics_qe,
)

from .toy_plane_waves import toy_upf

pytestmark = pytest.mark.unit


@pytest.mark.parametrize('mesh', [101, 100])
def test_qe_simpson_integrates_polynomials(mesh):
    r = np.linspace(0.0, 2.0, mesh)
    rab = np.full(mesh, r[1] - r[0])
    assert qe_simpson(r**2, rab) == pytest.approx(8.0 / 3.0, rel=1e-6)
    assert qe_simpson(r**3, rab) == pytest.approx(4.0, rel=1e-6)


def test_radial_cutoff_index_is_odd_and_past_rcut():
    r = 1e-3 * np.exp(0.01 * np.arange(1000))
    msh = radial_cutoff_index(r, 1.0)
    assert msh % 2 == 1 and r[msh - 2] <= 1.0 < r[msh]


def test_lagrange4_is_exact_on_cubics_and_zero_past_the_table():
    dq = 0.01
    q = np.arange(50) * dq
    table = 1.0 - 2.0 * q + 0.5 * q**2 - 3.0 * q**3
    x = np.array([0.0, 0.123, 0.2995, 0.4])
    assert np.allclose(lagrange4(table, x, dq), 1.0 - 2.0 * x + 0.5 * x**2 - 3.0 * x**3)
    assert lagrange4(table, np.array([0.49]), dq)[0] == 0.0


def test_spherical_harmonics_addition_theorem():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((40, 3)), rng.standard_normal((40, 3))
    ya, yb = real_spherical_harmonics_qe(3, a), real_spherical_harmonics_qe(3, b)
    cos = np.einsum('ni,ni->n', a, b) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    for l in range(4):
        s = np.einsum('nm,nm->n', ya[:, l * l : (l + 1) ** 2], yb[:, l * l : (l + 1) ** 2])
        assert np.allclose(s, (2 * l + 1) / (4 * np.pi) * eval_legendre(l, cos))


def test_local_table_matches_direct_quadrature():
    upf = toy_upf(zp=2.0)
    omega = 100.0
    table = LocalPotentialTable(upf, omega, 5.0)
    q = np.array([0.734, 2.0155])
    r, rab, vloc = upf.r, upf.rab, 2.0 * upf.vloc
    from scipy.special import erf

    msh = radial_cutoff_index(r)
    direct = []
    for qq in q:
        aux = (r * vloc + 2.0 * 2.0 * erf(r)) * np.sin(qq * r) / qq
        direct.append(
            qe_simpson(aux[:msh], rab[:msh]) * 4 * np.pi / omega
            - 4 * np.pi / omega * 2.0 * 2.0 * np.exp(-(qq**2) / 4) / qq**2
        )
    assert np.allclose(table(q), direct, rtol=1e-6)
    assert table(np.array([0.0]))[0] == pytest.approx(
        qe_simpson(r[:msh] * (r[:msh] * vloc[:msh] + 4.0), rab[:msh]) * 4 * np.pi / omega
    )


def test_average_relativistic_projectors_pairs_j_channels():
    r = 1e-3 * np.exp(0.012 * np.arange(300))
    mk = lambda l, j, scale: {
        'l': l,
        'j': j,
        'wfc': scale * r * np.exp(-(r**2)),
        'cutoff_index': 300,
        'cutoff_radius': None,
        'label': '',
    }
    upf = type('U', (), {})()
    upf.beta = [mk(0, 0.5, 1.0), mk(1, 0.5, 1.0), mk(1, 1.5, 2.0)]
    upf.dion = np.diag([1.0, 2.0, 6.0]) / 2.0  # Hartree: Ry values 1, 2, 6
    out = average_relativistic_projectors(upf)
    assert out['lll'] == [0, 1]
    vionl = (2 * 6.0 + 1 * 2.0) / 3.0
    assert out['dion_ry'][1, 1] == pytest.approx(vionl)
    expected = (
        2 * np.sqrt(6.0 / vionl) * upf.beta[2]['wfc']
        + 1 * np.sqrt(2.0 / vionl) * upf.beta[1]['wfc']
    ) / 3.0
    assert np.allclose(out['betas'][1], expected)


def test_spin_orbit_coefficients_identity_for_s_and_hermitian_for_p():
    """``fcoef`` of an s projector is the spin identity; the spinor ``D`` of a p shell is Hermitian."""
    from PAOFLOW.elphon.pseudopotential_terms import (
        real_to_complex_harmonics,
        spin_orbit_coefficient,
    )

    rot = real_to_complex_harmonics(3)
    for s1 in (1, 2):
        for s2 in (1, 2):
            assert spin_orbit_coefficient(0, 0.5, 0, 0, s1, s2, rot) == pytest.approx(
                1.0 if s1 == s2 else 0.0
            )
    for j in (0.5, 1.5):
        d = np.array(
            [
                [
                    [spin_orbit_coefficient(1, j, mi, mk, s1, s2, rot) for mk in range(3)]
                    for mi in range(3)
                ]
                for s1 in (1, 2)
                for s2 in (1, 2)
            ]
        ).reshape(2, 2, 3, 3)
        full = np.block([[d[0, 0], d[0, 1]], [d[1, 0], d[1, 1]]])  # (spin x m) matrix
        assert np.allclose(full, full.conj().T)
        # trace = number of |j m_j> states projected onto this (l, j) manifold
        assert np.trace(full).real == pytest.approx(2 * j + 1)


def test_spin_orbit_projectors_from_a_relativistic_upf():
    from PAOFLOW.elphon.pseudopotential_terms import KleinmanBylanderProjectors

    r = 1e-3 * np.exp(0.012 * np.arange(300))
    mk = lambda l, j, scale: {
        'l': l,
        'j': j,
        'wfc': scale * r * np.exp(-(r**2)),
        'cutoff_index': 300,
        'cutoff_radius': None,
        'label': '',
    }
    upf = type('U', (), {})()
    upf.r, upf.rab = r, 0.012 * r
    upf.beta = [mk(0, 0.5, 1.0), mk(1, 0.5, 1.0), mk(1, 1.5, 2.0)]
    upf.dion = np.diag([1.0, 2.0, 6.0]) / 2.0
    upf.ptype, upf.has_augmentation, upf.has_spinorbit = 'NC', False, True
    kb = KleinmanBylanderProjectors({'X': upf}, ['X'], 100.0, 3.0, spin_orbit=True)
    assert kb.nproj == 1 + 3 + 3 and kb.D is None and kb.D_so.shape == (2, 2, 7, 7)
    full = np.block([[kb.D_so[0, 0], kb.D_so[0, 1]], [kb.D_so[1, 0], kb.D_so[1, 1]]])
    assert np.allclose(full, full.conj().T)
    assert kb.D_so[0, 0, 0, 0] == pytest.approx(1.0) and kb.D_so[0, 1, 0, 0] == 0.0
    scalar = KleinmanBylanderProjectors({'X': upf}, ['X'], 100.0, 3.0)
    assert scalar.nproj == 1 + 3  # the two j channels averaged into one p projector


def test_projector_q_table_hook_reproduces_the_simpson_table():
    """The QE path is untouched; a reciprocal-space table fed back gives the same numbers."""
    from PAOFLOW.elphon.pseudopotential_terms import (
        FPI,
        KleinmanBylanderProjectors,
        projector_q_table,
    )

    upf = toy_upf()
    omega = 125.0
    pref = FPI / np.sqrt(omega)
    q = np.arange(int(4.0 / 0.01 + 4)) * 0.01
    beta = upf.beta[0]['wfc']
    kkbeta = upf.beta[0]['cutoff_index']
    table = projector_q_table(upf, 0, beta, 0, q, upf.r, upf.rab, kkbeta, pref)
    from scipy.special import spherical_jn

    rr = upf.r[:kkbeta]
    direct = (
        np.array(
            [
                qe_simpson(beta[:kkbeta] * spherical_jn(0, qq * rr) * rr, upf.rab[:kkbeta])
                for qq in q
            ]
        )
        * pref
    )
    assert np.array_equal(table, direct)
    upf.projector_q_tables = [(q, table * FPI / pref)]  # 4 pi int r^2 beta j_l dr (no 1/sqrt omega)
    hooked = projector_q_table(upf, 0, beta, 0, q, upf.r, upf.rab, kkbeta, pref)
    assert np.allclose(hooked, table, atol=1e-12)
    kb = KleinmanBylanderProjectors({'X': upf}, ['X'], omega, 4.0)
    assert np.allclose(kb.tables['X'][0], table, atol=1e-12)


def _nonlocal_reference(kb, c, kpg_k, kpg_kq, tpiba, beta_k, beta_kq):
    """The term as written before 9 Dec 2026 (one direction, atom and spin component at a time)."""
    nb, npw_k, npw_kq = c.shape[0], kpg_k.shape[0], kpg_kq.shape[0]
    npol = c.shape[1] // npw_k
    nat = len(kb.species_of_atom)
    comps = [c[:, s * npw_k : (s + 1) * npw_k] for s in range(npol)]
    becp = [beta_k.conj() @ cs.T for cs in comps]
    if kb.spin_orbit:
        apply_d = lambda vec: [sum(kb.D_so[s1, s2] @ vec[s2] for s2 in range(2)) for s1 in range(2)]
    else:
        apply_d = lambda vec: [kb.D @ v for v in vec]
    ps2 = [-1j * tpiba * v for v in apply_d(becp)]
    out = np.zeros((3 * nat, nb, npol * npw_kq), dtype=np.complex128)
    for alpha in range(3):
        alphap = [beta_k.conj() @ (1j * tpiba * kpg_k[:, alpha][None, :] * cs).T for cs in comps]
        ps1 = apply_d(alphap)
        for kappa in range(nat):
            sel = kb.atom_of_projector == kappa
            if not sel.any():
                continue
            for s in range(npol):
                term = (
                    ps1[s][sel].T @ beta_kq[sel]
                    + (ps2[s][sel].T @ beta_kq[sel]) * kpg_kq[:, alpha][None, :]
                )
                out[3 * kappa + alpha, :, s * npw_kq : (s + 1) * npw_kq] = term
    return out


@pytest.mark.parametrize('spin_orbit', [False, True])
@pytest.mark.parametrize('threads', ['1', '3'])
def test_nonlocal_perturbation_matches_the_reference(monkeypatch, spin_orbit, threads):
    """Same term as the direction-by-direction reference, written or added (atom 2 has no projectors)."""
    from types import SimpleNamespace

    from PAOFLOW.elphon.pseudopotential_terms import nonlocal_perturbation

    monkeypatch.setenv('LOKY_MAX_CPU_COUNT', threads)
    rng = np.random.default_rng(7)
    nat, nb, npw_k, npw_kq = 3, 4, 11, 13
    atom_of_projector = np.array([0, 0, 1, 0, 1, 1, 1])  # unordered; atom 2 has none
    nproj, npol = atom_of_projector.size, 2 if spin_orbit else 1

    def cplx(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    kb = SimpleNamespace(
        spin_orbit=spin_orbit,
        species_of_atom=['A', 'B', 'C'][:nat],
        atom_of_projector=atom_of_projector,
        D=None if spin_orbit else cplx(nproj, nproj),
        D_so=cplx(2, 2, nproj, nproj) if spin_orbit else None,
    )
    c = cplx(nb, npol * npw_k)
    kpg_k, kpg_kq = rng.standard_normal((npw_k, 3)), rng.standard_normal((npw_kq, 3))
    beta_k, beta_kq = cplx(nproj, npw_k), cplx(nproj, npw_kq)
    tau = rng.standard_normal((nat, 3))
    ref = _nonlocal_reference(kb, c, kpg_k, kpg_kq, 1.7, beta_k, beta_kq)
    new = nonlocal_perturbation(kb, c, kpg_k, kpg_kq, tau, 1.7, beta_k=beta_k, beta_kq=beta_kq)
    scale = np.abs(ref).max()
    assert new.shape == ref.shape
    assert np.abs(new - ref).max() < 1e-13 * scale
    assert not new[6:9].any()  # atom 2
    base = cplx(*ref.shape)
    added = nonlocal_perturbation(
        kb, c, kpg_k, kpg_kq, tau, 1.7, beta_k=beta_k, beta_kq=beta_kq, add_to=base.copy()
    )
    assert np.abs(added - (base + ref)).max() < 1e-13 * scale
    with pytest.raises(ValueError, match='add_to has shape'):
        nonlocal_perturbation(
            kb, c, kpg_k, kpg_kq, tau, 1.7, beta_k=beta_k, beta_kq=beta_kq, add_to=base[:, :2]
        )
