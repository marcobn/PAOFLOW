"""The bond U coupled with the on-site U of ACBN0 (``ACBN0.optimize_bond_hubbard_U``, sACBN0 semiconductors).

- ``rpa_scissor``: equal to the band shift of the campaign script that produced the GaAs and Ge results
  (``_scissored_rpa`` of run_bond_d.py, copied below), with and without a gap after the shift.
- ``ACBN0._rpa_bands``: no change without a bond U; nocc from the electrons of scf.out; refusals.
- ``ACBN0._rpa_screening``: the worker receives the shifted energies.
- ``ACBN0.optimize_hubbard_U``: the iteration cap and the history.
- ``ACBN0.optimize_bond_hubbard_U``: the order of the steps, the bond U seen by the RPA in each cycle, the outer
  convergence and the report, with the QE, PAOFLOW and ACBN0 steps replaced by contractions.
- ``ACBN0._bond_nscf`` / ``_bond_loop``: the nscf input of the bond grid, the files of its save, the input of the
  PAOFLOW worker.
"""

from __future__ import annotations

import json
import os
import pickle

import numpy as np
import pytest

from PAOFLOW import ACBN0 as acbn0_module
from PAOFLOW.ACBN0 import ACBN0
from PAOFLOW.acbn0_bond import rpa_scissor


def _campaign_scissor(eig_sets, U, nocc):
    """``_scissored_rpa`` of scripts/run_bond_d.py (mACBN0 campaign, 20 Dec 2026) without the log line."""
    shift = 0.5 * U
    new = []
    for cache in eig_sets:
        out = []
        for eig, vec in cache:
            e = np.array(eig, dtype=float, copy=True)
            e[nocc - 4 : nocc] -= shift
            out.append((e, vec))
        new.append(out)
    vbm = max(float(np.max([e[nocc - 1] for e, _ in c])) for c in new)
    cbm = min(float(np.min([e[nocc] for e, _ in c])) for c in new)
    mid = 0.5 * (vbm + cbm) if cbm > vbm else 0.0
    return [[(e - mid, v) for e, v in c] for c in new]


def _bands(nk=7, nb=20, nocc=14, gap=0.05, seed=3):
    """Sorted random levels with ``gap`` between band nocc-1 and band nocc (negative: overlap)."""
    rng = np.random.default_rng(seed)
    cache = []
    for _ in range(nk):
        occ = np.sort(rng.uniform(-12.0, -0.3, nocc))
        occ[-1] = -0.02 + 0.01 * rng.uniform()
        emp = np.sort(rng.uniform(1.0, 9.0, nb - nocc))
        emp[0] = occ[-1] + gap + 0.03 * rng.uniform()
        cache.append((np.concatenate([occ, emp]), rng.normal(size=(nb, nb))))
    return [cache]


@pytest.mark.parametrize(('gap', 'U'), [(0.05, 1.105), (-0.2, 0.578), (-3.0, 0.4), (0.3, 0.0)])
def test_rpa_scissor_is_the_campaign_shift(gap, U):
    eig = _bands(gap=gap)
    new, info = rpa_scissor(eig, U, 14)
    ref = _campaign_scissor(eig, U, 14)
    for (e, v), (er, vr), (e0, v0) in zip(new[0], ref[0], eig[0]):
        assert np.array_equal(e, er)
        assert v is v0 and vr is v0  # eigenvectors untouched
        assert not np.shares_memory(e, e0)
    vbm = max(e[13] for e, _ in eig[0]) - 0.5 * U
    cbm = min(e[14] for e, _ in eig[0])
    assert info['shift'] == 0.5 * U and info['gap'] == pytest.approx(cbm - vbm)
    assert info['zero'] == (pytest.approx(0.5 * (vbm + cbm)) if cbm > vbm else 0.0)
    if cbm > vbm:  # the zero is at mid-gap of the shifted bands
        assert max(e[13] for e, _ in new[0]) == pytest.approx(-min(e[14] for e, _ in new[0]))
        assert np.allclose(
            new[0][0][0][:10], eig[0][0][0][:10] - info['zero']
        )  # semicore: zero only
        assert np.allclose(new[0][0][0][10:14], eig[0][0][0][10:14] - 0.5 * U - info['zero'])


def test_rpa_scissor_needs_four_occupied_bands():
    with pytest.raises(ValueError, match='four occupied'):
        rpa_scissor(_bands(nb=6, nocc=3), 1.0, 3)


def _driver(**attrs):
    d = ACBN0.__new__(ACBN0)
    d.screening_info = {}
    d.bond_U, d.bond_nocc = None, None
    for k, v in attrs.items():
        setattr(d, k, v)
    return d


def test_rpa_bands(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    eig = _bands()
    d = _driver()
    assert d._rpa_bands(eig) is eig
    del d.bond_U  # drivers built before the option
    assert d._rpa_bands(eig) is eig
    (tmp_path / 'scf.out').write_text('     number of electrons       =        28.00\n')
    d = _driver(bond_U=1.1)
    new = d._rpa_bands(eig)
    ref = _campaign_scissor(eig, 1.1, 14)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(new[0], ref[0]))
    assert d.screening_info['bond_scissor']['nocc'] == 14
    assert d.screening_info['bond_scissor']['U'] == 1.1
    d = _driver(bond_U=1.1, bond_nocc=13)  # explicit nocc wins
    new = d._rpa_bands(eig)
    assert np.array_equal(new[0][0][0], _campaign_scissor(eig, 1.1, 13)[0][0][0])
    (tmp_path / 'scf.out').write_text('     number of electrons       =        27.00\n')
    with pytest.raises(ValueError, match='bond_nocc'):
        _driver(bond_U=1.1)._rpa_bands(eig)
    (tmp_path / 'scf.out').write_text('     number of electrons       =        28.00\n')
    with pytest.raises(ValueError, match='bond_nocc'):
        _driver(bond_U=1.1)._rpa_bands(eig + eig)  # two spin channels


class _Stop(Exception):
    pass


def test_rpa_screening_hands_the_shifted_bands_to_the_worker(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    nb, nk, a = 6, 4, 5.0
    (tmp_path / 'scf.out').write_text(f'     lattice parameter (alat)  =       {a:.4f}  a.u.\n')
    out = tmp_path / 'output'
    out.mkdir()
    (out / 'pao_basis.dat').write_text(''.join(f'{i} 1 X 0 1 1S\n' for i in range(nb)))
    seen = {}

    def fake_run(cmd, check):
        with open(out / 'rpa_in.pkl', 'rb') as f:
            seen.update(pickle.load(f))
        raise _Stop

    monkeypatch.setattr(acbn0_module.subprocess, 'run', fake_run)
    d = _driver(bond_U=0.8, bond_nocc=4, outputdir=str(out), basispath=str(tmp_path))
    d.screening, d.screening_smearing = 'rpa', 0.1
    d.rpa_qstep, d.rpa_qmax, d.rpa_intraband = 1, 6.0, 'lindhard'
    d.rpa_local_fields, d.rpa_matrix_elements = False, 'one_centre'
    d.mpi_hartree, d.ppath, d._pao_meta = '', '', None
    eig = _bands(nk=nk, nb=nb, nocc=4, gap=0.4)
    eig = [[(e, np.eye(nb)) for e, _ in eig[0]]]
    sks = np.repeat(np.eye(nb, dtype=complex)[:, :, None], nk, axis=2)
    kp = np.zeros((nk, 3))
    with pytest.raises(_Stop):
        d._rpa_screening(eig, sks, kp, np.array([], int), {}, a * np.eye(3), np.zeros((1, 3)), a**3)
    ref = _campaign_scissor(eig, 0.8, 4)
    assert np.array_equal(seen['eig'][0], np.array([e for e, _ in ref[0]]))


class _Stub(ACBN0):
    """ACBN0 with pw.x, PAOFLOW, the ACBN0 pass and the bond loop replaced by contractions.

    U_d <- 10 + 0.5 U_b + 0.1 (U_d - 10) at fixed U_b; U_b <- 1 + 0.02 (U_d - 10) on the ground state.
    """

    def __init__(self, tmp_path):
        self.prefix, self.uspecies = 'GaAs', ['Ga', 'As']
        self.blocks = {'control': {'prefix': "'GaAs'"}}
        self.screening, self.nspin, self.noncolin, self._has_nscf = 'rpa', 1, False, True
        self.uVals, self.jVals, self.hubbard_J, self.last_UJ = {'Ga-3d': 2.0}, {}, False, {}
        self.mpi_python, self.bond_U, self.bond_nocc = 'mpirun -np 2', None, None
        self.basispath = '/onsite/basis/'
        self.calls, self.ground = [], None

    def run_dft(self, prefix, species, uVals):
        self.calls.append(('dft', dict(uVals)))
        self.ground = dict(uVals)

    def run_paoflow(self, prefix, save_prefix):
        assert save_prefix == 'GaAs'
        self.calls.append(('paoflow',))

    def run_acbn0(self, prefix):
        self.calls.append(('acbn0', self.bond_U))
        u = self.uVals['Ga-3d']
        self.last_UJ = {'Ga-3d': {'U': 1.0, 'eps_inf': 9.0, 'radial': [1, 2]}}
        return {'Ga-3d': 10.0 + 0.5 * self.bond_U + 0.1 * (u - 10.0)}

    def _bond_loop(self, tag, U_start, **kw):
        self.calls.append(
            ('bond', tag, U_start, kw['kgrid'], kw['mpi_bond'], kw['k_weights'], kw['basispath'])
        )
        ub = 1.0 + 0.02 * (self.ground['Ga-3d'] - 10.0)
        runs = [{'tag': 'dft', 'U_in': 0.0}, {'tag': 'start', 'U_in': ub}]
        return {'U_sc': ub, 'wwww_eV': 11.5, 'converged': True, 'runs': runs}


def test_optimize_hubbard_U_cap_and_history(tmp_path):
    d = _Stub(tmp_path)
    d.bond_U = 1.0
    assert d.optimize_hubbard_U(1e-12, maxiter=3) is False
    assert [r['iteration'] for r in d.u_history] == [1, 2, 3]
    r = d.u_history[0]
    assert r['bond_U'] == 1.0 and r['Ga-3d']['U_in'] == 2.0 and r['Ga-3d']['eps_inf'] == 9.0
    assert 'radial' not in r['Ga-3d']
    assert r['Ga-3d']['U_out'] == pytest.approx(10.5 + 0.1 * (2.0 - 10.0))
    assert d.optimize_hubbard_U(0.02) is True  # no cap: until converged, as before
    assert d.uVals['Ga-3d'] == pytest.approx(10.5 / 0.9 - 1.0 / 0.9, abs=0.01)


def test_coupled_loop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = _Stub(tmp_path)
    rep = d.optimize_bond_hubbard_U(bond_U=1.1, kgrid=18, summary='s.json')
    # fixed point: U_d = (10 + 0.5 U_b - 1) / 0.9, U_b = 1 + 0.02 (U_d - 10)
    ub = (1.0 + 0.02 * (9.0 / 0.9 - 10.0)) / (1.0 - 0.02 * 0.5 / 0.9)
    assert rep['converged'] and rep['U_b'] == pytest.approx(ub, abs=0.02)
    assert d.bond_U == rep['U_b']
    cyc = rep['cycles']
    assert cyc[0]['cycle'] == 1 and cyc[0]['U_b_in'] == 1.1 and cyc[0]['U_converged']
    for c in cyc[1:]:
        assert c['U_b_in'] == pytest.approx(cyc[cyc.index(c) - 1]['U_b_out'])
    assert abs(cyc[-1]['U_b_out'] - cyc[-1]['U_b_in']) < 0.02
    assert cyc[0]['d_only']['tag'] == 'dft' and cyc[0]['final']['tag'] == 'start'
    # every ACBN0 pass of a cycle saw that cycle's U_b; the bond loop started from it, on the ground
    # state of the converged U (a run_dft after the on-site loop), on the 18^3 grid, under mpi_python
    bonds = [c for c in d.calls if c[0] == 'bond']
    assert [b[1] for b in bonds] == list(range(1, len(cyc) + 1))
    assert all(b[3] == 18 and b[4] == 'mpirun -np 2' and b[5] is True for b in bonds)
    assert all(b[6] == '/onsite/basis/' for b in bonds) and rep['basispath'] == '/onsite/basis/'
    for b, c in zip(bonds, cyc):
        assert b[2] == c['U_b_in']
        i = d.calls.index(b)
        assert d.calls[i - 1][0] == 'dft' and d.calls[i - 1][1] == c['U']
        assert all(r['bond_U'] == c['U_b_in'] for r in c['U_history'])
    passes = [c for c in d.calls if c[0] == 'acbn0']
    seen = [p[1] for p in passes]
    expect = [c['U_b_in'] for c in cyc for _ in c['U_history']]
    assert seen == expect
    with open('s.json') as f:
        assert json.load(f)['U_b'] == pytest.approx(rep['U_b'])


def test_coupled_loop_cycle_zero(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = _Stub(tmp_path)
    rep = d.optimize_bond_hubbard_U(eps_start=10.9, bond_basispath='/bond/', summary='s.json')
    assert all(c[6] == '/bond/' for c in d.calls if c[0] == 'bond')
    assert d.calls[0] == ('dft', {'Ga-3d': 2.0})  # ground state of the starting U
    assert d.calls[1][:3] == ('bond', 0, None)
    assert rep['cycles'][0]['cycle'] == 0 and rep['U_b_start'] == rep['cycles'][0]['U_b_out']
    assert rep['cycles'][1]['U_b_in'] == rep['cycles'][0]['U_b_out']


def test_coupled_loop_refusals(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = _Stub(tmp_path)
    d.screening = 'lindhard'
    with pytest.raises(ValueError, match="screening='rpa'"):
        d.optimize_bond_hubbard_U(bond_U=1.0)
    d = _Stub(tmp_path)
    d.nspin = 2
    with pytest.raises(NotImplementedError):
        d.optimize_bond_hubbard_U(bond_U=1.0)
    d = _Stub(tmp_path)
    d._has_nscf = False
    with pytest.raises(ValueError, match='nscf'):
        d.optimize_bond_hubbard_U(bond_U=1.0, kgrid=18)


NSCF = """&control
    calculation = 'nscf',
    prefix = 'GaAs',
    outdir = './',
    pseudo_dir = 'pseudo',
/
&system
    ibrav = 2, celldm(1) = 10.68, nat = 2, ntyp = 2,
    ecutwfc = 100, ecutrho = 400, nbnd = 30,
    occupations = 'smearing', smearing = 'gaussian', degauss = 0.005,
/
&electrons
    conv_thr = 1e-10,
/
ATOMIC_SPECIES
  Ga 69.723 Ga.upf
  As 74.922 As.upf
ATOMIC_POSITIONS (crystal)
  Ga 0.00 0.00 0.00
  As 0.25 0.25 0.25
K_POINTS (automatic)
  8 8 8 0 0 0
HUBBARD (ortho-atomic)
  U Ga-3d 2.0
"""


def _template_driver(tmp_path):
    (tmp_path / 'GaAs.nscf.in').write_text(NSCF)
    save = tmp_path / 'GaAs.save'
    save.mkdir()
    for name in (
        'charge-density.dat',
        'data-file-schema.xml',
        'occup.txt',
        'Ga.upf',
        'As.upf',
        'wfc1.dat',
    ):
        (save / name).write_text(name)
    d = _driver(prefix='GaAs', _has_nscf=True)
    d.blocks = {'control': {'prefix': "'GaAs'", 'outdir': "'./'"}}
    d.uVals, d.vVals, d.jVals, d.hubbard_J = {'Ga-3d': 11.6897}, {}, {}, False
    d.hubbard_tag, d.hubbard_occ, d.cards = 'HUBBARD (ortho-atomic)', {}, {}
    d.pthr, d.basispath, d.ppath = 0.95, 'basis', '/opt/py/bin'  # directory form of python_path
    return d


def test_bond_nscf(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = _template_driver(tmp_path)
    ran = []
    d.exec_QE = lambda exe, fname, cwd=None: ran.append((exe, fname, cwd))
    bd = str(tmp_path / 'bond_1')
    os.makedirs(bd)
    save = d._bond_nscf(bd, 18)
    assert save == os.path.join(bd, 'GaAs.save') and ran == [('pw.x', 'nscf.in', bd)]
    assert sorted(os.listdir(save)) == sorted(
        ['charge-density.dat', 'data-file-schema.xml', 'occup.txt', 'Ga.upf', 'As.upf']
    )  # no wave functions
    txt = open(os.path.join(bd, 'nscf.in')).read()
    assert '18 18 18 0 0 0' in txt and '8 8 8' not in txt
    assert f"outdir = '{bd}'" in txt
    assert f"pseudo_dir = '{tmp_path / 'pseudo'}'" in txt
    assert 'U Ga-3d 11.689700' in txt
    assert 'U Ga-3d 2.0' not in txt
    d._bond_nscf(bd, (12, 12, 6))  # a second call starts from a clean save
    assert '12 12 6 0 0 0' in open(os.path.join(bd, 'nscf.in')).read()
    with pytest.raises(ValueError, match='kgrid'):
        d._bond_nscf(bd, (12, 12))


def test_bond_loop_worker_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = _template_driver(tmp_path)
    ran = {}

    def fake_run(cmd, stdout, stderr, check, cwd):
        ran.update(cmd=cmd, cwd=cwd)
        os.makedirs(os.path.join(cwd, 'output'))
        with open(os.path.join(cwd, 'output', 'loop.json'), 'w') as f:
            json.dump({'U_sc': 1.08}, f)

    monkeypatch.setattr(acbn0_module.subprocess, 'run', fake_run)
    loop = d._bond_loop(2, 1.1, kgrid=None, nfft=24, eps_start=None, tol=0.01, floor=None, midgap='auto',
                        ibrav=2, nk=801, nocc=14, k_weights=False, basispath='basis',
                        mpi_bond='mpirun -np 4')  # fmt: skip
    bd = str(tmp_path / 'bond_2')
    assert loop == {'U_sc': 1.08} and ran['cwd'] == bd
    assert ran['cmd'] == ['mpirun', '-np', '4', '/opt/py/bin/python', 'compute_bond.py']
    cfg = json.load(open(os.path.join(bd, 'bond_in.json')))
    assert cfg['savedir'] == str(tmp_path / 'GaAs.save')  # the save of the on-site loop, in place
    assert (
        cfg['basispath'] == str(tmp_path / 'basis') + os.sep and cfg['configuration'] == 'extended'
    )
    assert cfg['loop'] == {'U_start': 1.1, 'eps_start': None, 'nfft': 24, 'tol': 0.01, 'floor': None,
                           'midgap': 'auto', 'ibrav': 2, 'nk': 801, 'nocc': 14, 'nsemi': 10}  # fmt: skip
    assert cfg['k_weights'] is False
    assert 'run_bond_worker' in open(os.path.join(bd, 'compute_bond.py')).read()
