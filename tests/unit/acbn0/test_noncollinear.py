"""Noncollinear (fully relativistic) ACBN0.

- ``ACBN0_Hartree._noncollinear_numerators``: the collinear numerators for a real, spin-diagonal density matrix; a
  real exchange for a complex one; U and J independent of the spin quantization axis.
- ``ACBN0.jm_to_real_spin``: the spinor records |l j m_j> of the projection code in real harmonics times spin.
- ``ACBN0._run_acbn0_noncollinear``: the collinear U and J for a spinor Hamiltonian without spin-orbit coupling.
- ``upf_gaussfit.j_average_shells``: one radial function per spin-orbit split shell.
- The ACBN0 driver scripts average the projectability with the k weights on an irreducible wedge, and the HUBBARD
  card carries J with ``hubbard_J``.
"""

from __future__ import annotations

import os
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from PAOFLOW.ACBN0 import ACBN0, ACBN0_Hartree


def _eri(n: int, seed: int) -> np.ndarray:
    """Random tensor with the 8-fold permutation symmetry of (ab|cd) for real orbitals."""
    a = np.random.default_rng(seed).normal(size=(n, n, n, n))
    a = a + a.transpose(1, 0, 2, 3)
    a = a + a.transpose(0, 1, 3, 2)
    return a + a.transpose(2, 3, 0, 1)


def _spinor_density(rho: np.ndarray, n: int) -> np.ndarray:
    """(2n, 2n) rho with spin outer -> D[s, t, a, b] in the convention of ACBN0.Dk (D = rho^T)."""
    return rho.T.reshape(2, n, 2, n).transpose(0, 2, 1, 3)


def test_noncollinear_numerators_reduce_to_collinear():
    n = 5
    rng = np.random.default_rng(1)
    eri = _eri(n, 2)
    d_up = rng.normal(size=(n, n))
    d_dn = rng.normal(size=(n, n))
    d_up, d_dn = d_up + d_up.T, d_dn + d_dn.T
    eri_j = eri.transpose(0, 2, 1, 3)
    num_u = np.einsum('abcd,ab,cd->', eri, d_up + d_dn, d_up + d_dn)
    num_j = np.einsum('abcd,ab,cd->', eri_j, d_up, d_up) + np.einsum(
        'abcd,ab,cd->', eri_j, d_dn, d_dn
    )
    spinor = np.zeros((2, 2, n, n), dtype=complex)
    spinor[0, 0], spinor[1, 1] = d_up, d_dn
    out = ACBN0_Hartree._noncollinear_numerators(eri, spinor)
    assert out['U'] == pytest.approx(num_u, rel=1e-12)
    assert out['J'] == pytest.approx(num_j, rel=1e-12)
    assert out['J_flip'] == 0.0


def test_noncollinear_exchange_is_real_and_independent_of_the_spin_axis():
    n = 5
    rng = np.random.default_rng(4)
    eri = _eri(n, 5)
    m = rng.normal(size=(2 * n, 2 * n)) + 1j * rng.normal(size=(2 * n, 2 * n))
    rho = m @ m.conj().T / (2 * n)
    d = _spinor_density(rho, n)
    exchange = sum(
        np.einsum('abcd,ad,cb->', eri, d[s, t], d[t, s]) for s in range(2) for t in range(2)
    )
    assert abs(exchange.imag) < 1e-10 * abs(exchange.real)

    theta, phi = 0.7, 0.3
    spin = np.array(
        [
            [np.cos(theta / 2), -np.exp(-1j * phi) * np.sin(theta / 2)],
            [np.exp(1j * phi) * np.sin(theta / 2), np.cos(theta / 2)],
        ]
    )
    rotation = np.kron(spin, np.eye(n))
    rotated = _spinor_density(rotation @ rho @ rotation.conj().T, n)
    before = ACBN0_Hartree._noncollinear_numerators(eri, d)
    after = ACBN0_Hartree._noncollinear_numerators(eri, rotated)
    assert after['U'] == pytest.approx(before['U'], rel=1e-12)
    assert after['J'] == pytest.approx(before['J'], rel=1e-12)
    # the like-spin part alone depends on the axis
    assert abs(after['J_like'] - before['J_like']) > 1e-3 * abs(before['J'])


def _real_harmonic_lz(l: int) -> np.ndarray:
    """L_z in PAOFLOW's real harmonics [m=0, 1c, 1s, 2c, 2s, ...] (both odd-|m| signs flipped, as QE)."""
    n = 2 * l + 1
    lz = np.zeros((n, n), dtype=complex)
    for m in range(1, l + 1):
        c, s = 2 * m - 1, 2 * m
        lz[s, c] = 1j * m
        lz[c, s] = -1j * m
    return lz


@pytest.mark.parametrize('l', [1, 2, 3])
def test_jm_to_real_spin_gives_the_jz_eigenstates_in_record_order(l):
    w = ACBN0.jm_to_real_spin(l)
    n = 2 * l + 1
    assert np.allclose(w @ w.conj().T, np.eye(2 * n), atol=1e-12)
    sz = np.kron(np.diag([0.5, -0.5]), np.eye(n))
    jz_real = np.kron(np.eye(2), _real_harmonic_lz(l)) + sz
    t = w.conj()
    jz = t @ jz_real @ t.conj().T  # J_z between the spinor records
    mj = [m - (l - 0.5) for m in range(2 * l)] + [m - (l + 0.5) for m in range(2 * l + 2)]
    assert np.allclose(jz, np.diag(mj), atol=1e-12)


def _write_spinor_meta(path, shells):
    rows, index = [], 0
    jm_start = {0: 0, 1: 2, 2: 8, 3: 18}
    for label, l in shells:
        for c in range(2 * (2 * l + 1)):
            rows.append(f'{index} 1 Fe {l} {c % (2 * l + 1) + 1} {label} {jm_start[l] + c}')
            index += 1
    (path / 'pao_basis.dat').write_text('\n'.join(rows) + '\n')


def test_noncollinear_driver_gives_the_collinear_u_and_j_without_spin_orbit(tmp_path, monkeypatch):
    """A spinor H(k) = H_up (+) H_dn in the |l j m_j> records: same U, J as the collinear formulas."""
    rng = np.random.default_rng(7)
    nk, n_d = 4, 5
    norb = n_d + 1  # 3d + 4s per spin
    weights = rng.uniform(0.5, 2.0, size=nk)
    # real H(k) per spin: without spin-orbit coupling time reversal makes D(R = 0) real, the case of the
    # collinear formulas (which take its real part)
    h_spin = []
    for _ in range(2):
        hk = np.empty((norb, norb, nk), dtype=complex)
        for ik in range(nk):
            a = rng.normal(size=(norb, norb))
            hk[:, :, ik] = 0.5 * (a + a.T) + 0.3 * np.eye(norb)
        h_spin.append(hk)
    eri = _eri(n_d, 8)

    # collinear reference
    ref = ACBN0.__new__(ACBN0)
    eye = np.repeat(np.eye(norb, dtype=complex)[:, :, None], nk, axis=2)
    d_idx = np.arange(n_d)
    dens, occ = [], []
    for hk in h_spin:
        dk, nlm = ref.Dk(d_idx, d_idx, hk, eye)
        dens.append(ref.DR(dk, weights)[np.ix_(d_idx, d_idx)])
        occ.append(ref.Nmm(nlm, hk, weights))
    den_u, den_j = ACBN0._acbn0_denominator(occ[0], occ[1])
    eri_j = eri.transpose(0, 2, 1, 3)
    u_ref = (
        ACBN0.HARTREE_TO_EV
        * np.einsum('abcd,ab,cd->', eri, dens[0] + dens[1], dens[0] + dens[1])
        / den_u
    )
    j_ref = ACBN0.HARTREE_TO_EV * sum(np.einsum('abcd,ab,cd->', eri_j, d, d) for d in dens) / den_j

    # the same bands as a spinor Hamiltonian in the spinor records (3d: 0-9, 4s: 10-11)
    t = np.zeros((2 * norb, 2 * norb), dtype=complex)
    t[:10, :10] = ACBN0.jm_to_real_spin(2).conj()
    t[10:, 10:] = ACBN0.jm_to_real_spin(0).conj()
    # real harmonics x spin, shell by shell (r = k + (2l+1) s): 3d up, 3d down, 4s up, 4s down;
    # (spin, orbital of the per-spin H) of each
    where = [(s, k) for s in range(2) for k in range(n_d)] + [(0, n_d), (1, n_d)]
    h_real = np.zeros((2 * norb, 2 * norb, nk), dtype=complex)
    for i, (si, oi) in enumerate(where):
        for j, (sj, oj) in enumerate(where):
            if si == sj:
                h_real[i, j] = h_spin[si][oi, oj]
    h_jm = np.einsum('ia,abk,jb->ijk', t, h_real, t.conj())
    s_jm = np.repeat(np.eye(2 * norb, dtype=complex)[:, :, None], nk, axis=2)

    _write_spinor_meta(tmp_path, [('3D', 2), ('4S', 0)])
    monkeypatch.chdir(tmp_path)
    driver = ACBN0.__new__(ACBN0)
    driver.outputdir = str(tmp_path)
    driver._pao_meta = None
    driver.uVals = {'Fe-3d': 1.0}
    driver.hubbard_J = False
    driver.mapping = 'published'
    driver.screening = None
    driver.last_UJ = {}
    monkeypatch.setattr(driver, 'read_ham_data', lambda nspin: (None, weights, s_jm, h_jm, None))
    monkeypatch.setattr(driver, '_atom_shell_gaussians', lambda *args: [object()] * n_d)
    monkeypatch.setattr(
        driver,
        '_hartree_numerators',
        lambda data: ACBN0_Hartree._noncollinear_numerators(eri, data['D_spin']),
    )
    out = driver._run_acbn0_noncollinear(np.zeros((1, 3)))
    info = driver.last_UJ['Fe-3d']
    assert info['U'] == pytest.approx(u_ref, rel=1e-10)
    assert info['J'] == pytest.approx(j_ref, rel=1e-10)
    assert abs(info['num_J_flip']) < 1e-12
    assert out['Fe-3d'] == pytest.approx(u_ref - j_ref, rel=1e-10)
    assert os.path.isfile(tmp_path / 'Fe-3d_UJ.txt')


_UPF = """<UPF version="2.0.1">
<PP_MESH><PP_R>{r}</PP_R><PP_RAB>{rab}</PP_RAB></PP_MESH>
<PP_PSWFC>
<PP_CHI.1 label="3D" l="2">{d52}</PP_CHI.1>
<PP_CHI.2 label="3D" l="2">{d32}</PP_CHI.2>
<PP_CHI.3 label="4S" l="0">{s}</PP_CHI.3>
</PP_PSWFC>
{spin_orb}
</UPF>"""


def _upf_root(with_spin_orb: bool):
    r = np.linspace(0.0, 10.0, 401)
    rab = np.full_like(r, r[1] - r[0])
    d52, d32, s = r**3 * np.exp(-1.0 * r), r**3 * np.exp(-1.1 * r), r * np.exp(-0.5 * r)
    spin_orb = (
        '<PP_SPIN_ORB><PP_RELWFC.1 index="1" lchi="2" jchi="2.5"/><PP_RELWFC.2 index="2" lchi="2" jchi="1.5"/>'
        '<PP_RELWFC.3 index="3" lchi="0" jchi="0.5"/></PP_SPIN_ORB>'
        if with_spin_orb
        else ''
    )
    fmt = lambda v: ' '.join(f'{x:.12e}' for x in v)
    text = _UPF.format(
        r=fmt(r), rab=fmt(rab), d52=fmt(d52), d32=fmt(d32), s=fmt(s), spin_orb=spin_orb
    )
    return ET.fromstring(text), rab, np.array([d52, d32, s])


def test_j_average_merges_the_two_j_components():
    from PAOFLOW.projection.upf_gaussfit import j_average_shells

    root, rab, wfcs = _upf_root(True)
    labels, ls, out = j_average_shells(root, ['3D', '3D', '4S'], [2, 2, 0], wfcs, rab)
    assert labels == ['3D', '4S'] and ls == [2, 0]
    avg = (3 * wfcs[0] + 2 * wfcs[1]) / 5
    avg *= np.sqrt(np.sum(rab * wfcs[0] ** 2) / np.sum(rab * avg**2))
    assert np.allclose(out[0], avg)
    assert np.allclose(out[1], wfcs[2])

    root, rab, wfcs = _upf_root(False)
    labels, ls, out = j_average_shells(root, ['3D', '3D', '4S'], [2, 2, 0], wfcs, rab)
    assert labels == ['3D', '3D', '4S'] and np.array_equal(out, wfcs)


@pytest.mark.parametrize('local', [False, True])
def test_acbn0_script_weights_the_projectability_on_a_wedge(tmp_path, monkeypatch, local):
    from PAOFLOW.inputs.file_io import create_acbn0_inputfile

    monkeypatch.chdir(tmp_path)
    for wedge in (True, False):
        create_acbn0_inputfile(
            './fe.save', 0.95, './output/', expand_wedge=wedge, use_local_basis=local
        )
        script = (tmp_path / 'acbn0.py').read_text()
        assert f'k_weights={wedge}' in script
        compile(script, 'acbn0.py', 'exec')
    if local:
        assert "_b.get('jm', -1)" in script


def test_hubbard_card_carries_j_in_the_liechtenstein_form():
    driver = ACBN0.__new__(ACBN0)
    driver.hubbard_tag = 'HUBBARD {ortho-atomic}'
    driver.uVals = {'Fe-3d': 1.15}
    driver.jVals = {'Fe-3d': 0.97}
    driver.vVals = {}
    driver.hubbard_J = True
    assert driver.hubbard_card() == [
        'HUBBARD {ortho-atomic}',
        ' U Fe-3d 1.150000',
        ' J Fe-3d 0.970000',
    ]
    driver.hubbard_J = False
    assert driver.hubbard_card() == ['HUBBARD {ortho-atomic}', ' U Fe-3d 1.150000']
