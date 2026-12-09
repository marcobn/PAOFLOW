"""The orbital-magnetization adapter, the gyromagnetic conversions and the run helpers.

* the writer's files of bcc Fe (``tests/data/orbital_magnetization``): recognition, parts, closure,
  shells, orientation along the spin moment;
* Fe gyromagnetic data (Reck and Fry, Phys. Rev. 184, 492 (1969): g' = 1.919 +- 0.002,
  mu_L / M_t = 4.22 %, M_t = 2.175 mu_B at 300 K -> mu_L = 0.0918, mu_S = 2.083);
* a Zeeman-split level: <sigma> of the occupied state from a real run;
* the Haldane model: the Streda slope of a real ``orbital_magnetization.dat`` gives C = -1.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from PAOFLOW.agentic.orbital_magnetization import (
    MagnetizationModel,
    atom_spin_moments,
    convergence_table,
    occupied_spin_moment,
    read_curve,
    read_pw_magnetization,
    write_run_record,
)
from PAOFLOW.agentic.orbital_magnetization import measurements as ms
from PAOFLOW.agentic.orbital_magnetization.model import find_curves, streda_slope_per_chern
from PAOFLOW.agentic.orbital_magnetization.run import RUN_RECORD, spin_expectation_sum
from PAOFLOW.models import models as M
from PAOFLOW.models.models import HoppingModel

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[3] / 'data' / 'orbital_magnetization'
SIGMA_FE = (0.0, 0.0, 2.3)  # <sigma> along +z: the physical spin moment points along -z


@pytest.fixture
def folder(tmp_path):
    for path in FIXTURES.glob('*.dat'):
        shutil.copy(path, tmp_path / path.name)
    np.savetxt(tmp_path / 'om_other.dat', np.ones((3, 13)), header='x  a  b  c')
    return tmp_path


def _paoflow(model, tmp_path):
    from PAOFLOW import PAOFLOW

    with contextlib.redirect_stdout(io.StringIO()):
        return PAOFLOW.PAOFLOW(model=model, outputdir=str(tmp_path), verbose=False)


# ------------------------------------------------------------------ the writer's files
def test_recognises_the_writer_files_by_their_header(folder):
    curves = find_curves(folder)
    assert sorted(curves) == ['om_lowdin', 'orbital_magnetization']  # not om_other.dat
    plain, lowdin = curves['orbital_magnetization'], curves['om_lowdin']
    assert plain.method == lowdin.method == 'modern'
    assert not plain.inter_site and lowdin.inter_site
    assert plain.mu_ev.size == 21 and plain.mu_ev[0] == pytest.approx(-1.0)
    assert np.all(plain.parts['inter_site'] == 0.0) and np.any(lowdin.parts['inter_site'] != 0.0)
    assert (
        list(plain.shells)[:3] == ['Fe1:3S', 'Fe1:3P', 'Fe1:3D'] and list(plain.shells)[-1] == 'Fe1'
    )
    assert plain.sphere_radius == lowdin.sphere_radius == 'None'
    with pytest.raises(ValueError, match='not an orbital_magnetization output'):
        read_curve(folder / 'om_other.dat')


def test_parts_close_and_the_atom_block_is_the_aca(folder):
    model = MagnetizationModel(folder, spin_sigma=SIGMA_FE)
    for name in model.names:
        assert model.closure(name) < 1e-12
    curve = model.curve('orbital_magnetization')
    np.testing.assert_allclose(curve.shells['Fe1'], curve.parts['aca'], atol=1e-14)
    np.testing.assert_allclose(
        curve.part('itinerant'), curve.parts['moment_term'] + curve.parts['berry_term']
    )
    shells = model.shells_at('orbital_magnetization')
    atom = shells[shells.atom]
    assert list(atom.block) == ['Fe1']
    assert atom.value.iloc[0] == pytest.approx(model.value('orbital_magnetization', 'aca'))
    assert shells.set_index('block').value['Fe1:3D'] > 0.9 * atom.value.iloc[0]  # the 3d shell


def test_values_are_oriented_along_the_physical_spin_moment(folder):
    model = MagnetizationModel(folder, spin_sigma=SIGMA_FE)
    vector = model.vector('orbital_magnetization')
    assert model.value('orbital_magnetization') == pytest.approx(-vector[2])
    assert model.value('orbital_magnetization', direction=(0, 0, 1)) == pytest.approx(vector[2])
    assert model.value('orbital_magnetization') > 0.0  # parallel to the spin moment in Fe
    assert model.ratio('orbital_magnetization') == pytest.approx(-vector[2] / 2.3)
    assert model.transverse('orbital_magnetization') == pytest.approx(np.hypot(*vector[:2]))
    np.testing.assert_allclose(
        model.along('orbital_magnetization'),
        -model.curve('orbital_magnetization').parts['total'][:, 2],
    )
    summary = model.summary().set_index('name')
    assert summary.loc['om_lowdin', 'inter_site_part'] < 0.0  # antiparallel in Fe
    assert summary.loc['orbital_magnetization', 'total'] == pytest.approx(
        summary.loc['orbital_magnetization', 'aca']
        + summary.loc['orbital_magnetization', 'itinerant']
    )
    assert 'om_lowdin' in model.describe()
    with pytest.raises(ValueError, match='outside the window'):
        model.vector('orbital_magnetization', mu_ev=2.0)


def test_run_record_sets_the_level_and_the_spin(folder):
    (folder / RUN_RECORD).write_text(
        json.dumps({'fermi_level_ev': -0.016, 'spin_sigma': list(SIGMA_FE), 'spin_factor': 1.0,
                    'atom_spin_sigma': {'Fe1': list(SIGMA_FE)}})
    )  # fmt: skip
    model = MagnetizationModel(folder)
    # one atom: the element ratio of the whole atom is the ACA ratio, the 3d shell nearly all of it
    assert model.atom_ratio('orbital_magnetization') == pytest.approx(
        model.ratio('orbital_magnetization', 'aca')
    )
    assert model.atom_ratio('orbital_magnetization', 'Fe1', 'Fe1:3D') == pytest.approx(
        model.shells_at('orbital_magnetization').set_index('block').value['Fe1:3D'] / 2.3
    )
    assert model.fermi_level_ev == pytest.approx(-0.016)
    assert model.spin_moment() == pytest.approx(2.3)
    np.testing.assert_allclose(model.spin_axis(), (0.0, 0.0, -1.0))
    no_record = MagnetizationModel(folder, fermi_level_ev=0.0, spin_sigma=None)
    no_record.spin_sigma = None
    with pytest.raises(ValueError, match='give a direction'):
        no_record.value('orbital_magnetization')
    table = convergence_table(
        {'a': no_record, 'b': model}, 'orbital_magnetization', direction=(0, 0, -1)
    )
    assert table.loc[1, 'd_total'] == 0.0 and list(table.run) == ['a', 'b']


# ------------------------------------------------------------------ measurements
def test_gyromagnetic_conversions_reproduce_the_fe_analysis():
    ratio, uncertainty = ms.ratio_from_gyromagnetic(1.919, 0.002)
    assert ratio == pytest.approx(0.0441, abs=5e-5)
    assert uncertainty == pytest.approx(0.0012, abs=5e-5)
    assert ms.orbital_fraction(ratio) == pytest.approx((2 - 1.919) / 1.919)  # 4.22 %
    split = ms.split_total_moment(2.175, ratio)
    assert split['orbital'] == pytest.approx(0.0918, abs=5e-5)
    assert split['spin'] == pytest.approx(2.083, abs=5e-4)
    assert ms.gyromagnetic_from_ratio(ratio) == pytest.approx(1.919)
    g = ms.spectroscopic_g_from_ratio(ratio)
    assert ms.kittel_van_vleck_sum(g, ms.gyromagnetic_from_ratio(ratio)) == pytest.approx(1.0)
    assert ms.ratio_from_spectroscopic_g(g)[0] == pytest.approx(ratio)
    # free-electron g_s: the inverse relations still hold
    exact = ms.ratio_from_gyromagnetic(1.919, g_s=2.00231930436)[0]
    assert ms.gyromagnetic_from_ratio(exact, g_s=2.00231930436) == pytest.approx(1.919)


def test_magnetization_density_of_iron():
    # 2.2 mu_B in the bcc cell of a = 5.4235 bohr: about 1.73e6 A/m
    value = ms.magnetization_density(2.2, 5.4235**3 / 2.0)
    expected = 2.2 * 9.2740100783e-24 / (5.4235**3 / 2.0 * 0.529177210903e-10**3)
    assert value == pytest.approx(expected) and value == pytest.approx(1.726e6, rel=1e-3)


# ------------------------------------------------------------------ run helpers
def test_pw_magnetization_noncollinear_and_collinear(tmp_path):
    noncollinear = tmp_path / 'nc.out'
    noncollinear.write_text(
        '     total magnetization       =     0.00     0.00     2.31 Bohr mag/cell\n'
        '     the Fermi energy is    17.6296 ev\n'
        '     total magnetization       =    -0.00    -0.00     2.32 Bohr mag/cell\n'
        '     absolute magnetization    =     2.48 Bohr mag/cell\n'
    )
    record = read_pw_magnetization(noncollinear)
    np.testing.assert_allclose(record['total'], (0.0, 0.0, 2.32))
    assert record['absolute'] == 2.48 and record['fermi_energy_ev'] == 17.6296
    assert record['iterations'] == 2
    collinear = tmp_path / 'lsda.out'
    collinear.write_text('     total magnetization       =     2.32 Bohr mag/cell\n')
    np.testing.assert_allclose(read_pw_magnetization(collinear)['total'], (0.0, 0.0, 2.32))
    (tmp_path / 'empty.out').write_text('JOB DONE.\n')
    with pytest.raises(ValueError, match='no total magnetization'):
        read_pw_magnetization(tmp_path / 'empty.out')


def test_spin_expectation_of_spinors():
    half_sigma = 0.5 * np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    up, along_x = np.array([1.0, 0.0]), np.array([1.0, 1.0]) / np.sqrt(2.0)
    vectors = np.stack([np.c_[up, [0.0, 1.0]], np.c_[along_x, [1.0, -1.0] / np.sqrt(2.0)]])
    energies = np.array([[-1.0, 1.0], [-1.0, 1.0]])
    np.testing.assert_allclose(spin_expectation_sum(energies, vectors, half_sigma, 0.0), (1, 0, 1))
    np.testing.assert_allclose(
        spin_expectation_sum(energies, vectors, half_sigma, 2.0), 0.0, atol=1e-15
    )


def test_atom_spins_of_an_antiferromagnet():
    """Two atoms, one s orbital each, block spinors: A up and B down occupied, total zero."""
    from mpi4py import MPI

    radius = np.linspace(0.01, 10.0, 200)
    basis = [
        {
            'tau': tau,
            'label': '1S',
            'atom': 'X',
            'l': 0,
            'r': radius,
            'wfc': radius * np.exp(-radius),
        }
        for tau in ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
    ]
    half_sigma = 0.5 * np.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    spin = np.stack(
        [np.kron(half_sigma[a], np.eye(2)) for a in range(3)]
    )  # (up A, up B, dn A, dn B)
    vectors = np.eye(4)[:, [0, 3, 1, 2]][None, :, :, None]  # A up, B down, then the empty states
    arrays = {
        'basis': basis,
        'Sj': spin,
        'v_k': vectors,
        'E_k': np.array([[[-1.0], [-0.5], [1.0], [2.0]]]),
    }
    controller = SimpleNamespace(data_dicts=lambda: (arrays, {'nawf': 4}))
    run = SimpleNamespace(data_controller=controller, comm=MPI.COMM_WORLD, rank=0)
    moments = atom_spin_moments(run, 0.0)
    assert list(moments) == ['X1', 'X2']
    np.testing.assert_allclose(moments['X1'], (0, 0, 1)) and np.testing.assert_allclose(
        moments['X2'], (0, 0, -1)
    )
    np.testing.assert_allclose(sum(moments.values()), occupied_spin_moment(run, 0.0), atol=1e-15)


def test_occupied_spin_moment_of_a_zeeman_split_level(tmp_path):
    """A flat level in 1000 T along x: the occupied state has S_x = -1/2, <sigma> = (-1, 0, 0)."""
    level = HoppingModel(
        'level', ((0, 0, (0, 0, 0), 0.0),), 1, np.diag([1.0, 1.0, 1.5]), 6.0, np.zeros((1, 3)),
        1.0, (1, 1, 1),
    )  # fmt: skip
    p = _paoflow(level, tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        p.magnetic_field((1000.0, 0.0, 0.0), orbital=False)
        p.interpolated_hamiltonian(nfft1=3, nfft2=3, nfft3=1)
        p.pao_eigh()
    sigma = occupied_spin_moment(p, 0.0)
    np.testing.assert_allclose(sigma, (-1.0, 0.0, 0.0), atol=1e-12)
    # the level of the bands of the run (one electron per spinor state): midway between the
    # Zeeman partners for one electron, at the upper one (g_s mu_B B / 2 = 0.058 eV) for 1.4
    assert p.charge_neutral_fermi_level(temperature=0.0) == pytest.approx(0.0, abs=1e-9)
    assert p.charge_neutral_fermi_level(temperature=0.0, nelec=1.4) == pytest.approx(
        0.0579, abs=1e-4
    )
    path = write_run_record(p, tmp_path, 0.0, sigma, {'nfft': (3, 3, 1)})
    record = json.loads(path.read_text())
    assert record['spin_factor'] == 1.0 and record['spinor'] and record['nawf'] == 2
    assert record['cell_area_bohr2'] == pytest.approx(36.0)
    assert record['cell_volume_bohr3'] == pytest.approx(36.0 * 9.0)
    assert record['settings'] == {'nfft': [3, 3, 1]}


def test_streda_slope_of_the_haldane_model(tmp_path):
    haldane = M.honeycomb_model(delta=0.2, t=-1.0, t2=0.1, phi=np.pi / 2, nelec=2.0, alat=4.65)
    p = _paoflow(haldane, tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        p.interpolated_hamiltonian(nfft1=36, nfft2=36, nfft3=1)
        p.pao_eigh()
        p.gradient_and_momenta()
        p.orbital_magnetization(emin=-0.3, emax=0.3, ne=7)
    # two electrons in spin-degenerate bands: one band filled, the level mid-gap
    level = p.charge_neutral_fermi_level(temperature=0.0)
    assert level == pytest.approx(0.0, abs=1e-9)
    write_run_record(p, tmp_path, level, None)
    model = MagnetizationModel(tmp_path)
    assert model.record['spin_factor'] == 2.0
    assert model.record['cell_area_bohr2'] == pytest.approx(np.sqrt(3) / 2 * 4.65**2)
    # the tutorial's slope per unit Chern number (Phi_0 and mu_B constants): 0.43809 mu_B/eV
    assert streda_slope_per_chern(model.record['cell_area_bohr2'], 2.0) == pytest.approx(
        0.43809, rel=1e-4
    )
    streda = model.streda(window=(-0.3, 0.3))
    assert streda['points'] == 7 and streda['residual'] < 1e-3
    assert streda['chern'] == pytest.approx(-1.0, abs=5e-3)
    with pytest.raises(ValueError, match='give a direction'):
        model.value()
