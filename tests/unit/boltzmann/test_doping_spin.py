"""Electron count of ``doping()`` with spin (GitHub issue #210).

Until 11 Dec 2026 ``doping`` integrated the DOS of the last spin channel with weight 2: a collinear run lost one
channel and a spinor run counted every state twice. Flat levels pin the answer: a level that holds half an electron
per state puts mu exactly on it (the Gaussian DOS is symmetric), for spin-degenerate bands, spinor bands and the two
channels of a collinear run, whatever the channel labels. With a full lower level and an empty upper one every mu in
the gap gives the right count to machine precision, so those cases cannot test the weight.
"""

from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from PAOFLOW.boltzmann.do_doping import spin_weight
from PAOFLOW.models.models import HoppingModel

pytestmark = pytest.mark.unit

OPTIONS = dict(
    tmin=300.0, tmax=300.0, nt=1, delta=0.03, emin=-3.0, emax=3.0, ne=1201, doping_conc=0.0
)


def _paoflow(model, tmp_path):
    from PAOFLOW import PAOFLOW

    with contextlib.redirect_stdout(io.StringIO()):
        return PAOFLOW.PAOFLOW(model=model, outputdir=str(tmp_path), smearing=None, verbose=False)


def _flat_levels(tmp_path, spinful: bool, nelec: float):
    """Two flat levels at -1 and +1 eV on a 4x4x4 grid (spin-orbitals with ``spinful``)."""
    level = HoppingModel(
        'two levels', ((0, 0, (0, 0, 0), -1.0), (1, 1, (0, 0, 0), 1.0)), 2, np.eye(3), 6.0,
        np.zeros((2, 3)), nelec, (1, 1, 1), spinful=spinful,
    )  # fmt: skip
    p = _paoflow(level, tmp_path)
    with contextlib.redirect_stdout(io.StringIO()):
        p.interpolated_hamiltonian(nfft1=4, nfft2=4, nfft3=4)
        p.pao_eigh()
    return p


def _collinear(tmp_path, up: float, down: float, nelec: float = 1.0, smearing=None):
    """One flat orbital per spin channel (nspin = 2) at ``up`` and ``down`` eV, the construction of issue #210."""
    p = _paoflow({'label': 'cubium', 't': 1.0}, tmp_path)
    arrays, attributes = p.data_controller.data_dicts()
    with contextlib.redirect_stdout(io.StringIO()):
        p.interpolated_hamiltonian(nfft1=4, nfft2=4, nfft3=4)
        attributes.update(nspin=2, nelec=nelec, smearing=smearing, shift=10.0)
        arrays['Hksp'] = np.broadcast_to(np.array([up, down]), (64, 1, 1, 2)).astype(complex).copy()
        p.pao_eigh()
    return p


def _doping(p) -> float:
    with contextlib.redirect_stdout(io.StringIO()):
        return float(p.doping(**OPTIONS)[0])


def test_spin_weights():
    assert spin_weight({'nspin': 1, 'dftSO': False}) == 2.0
    assert spin_weight({'nspin': 1, 'dftSO': True}) == 1.0
    assert spin_weight({'nspin': 2, 'dftSO': False}) == 1.0


def test_spin_degenerate_bands_are_unchanged(tmp_path):
    """Levels at -1 and +1 eV, three electrons: two in the lower level, the upper one half full."""
    p = _flat_levels(tmp_path, spinful=False, nelec=3.0)
    assert _doping(p) == pytest.approx(1.0, abs=1e-3)


def test_spinor_bands_hold_one_electron(tmp_path):
    """Spinor levels at -1 and +1 eV, 1.5 electrons: the upper level half full (was -0.97 eV)."""
    p = _flat_levels(tmp_path, spinful=True, nelec=1.5)
    assert p.data_controller.data_attributes['dftSO'] is True
    mu = _doping(p)
    assert mu == pytest.approx(1.0, abs=1e-3)
    with contextlib.redirect_stdout(io.StringIO()):
        reference = p.charge_neutral_fermi_level(temperature=300.0, nk=(4, 4, 4))
    assert mu == pytest.approx(reference, abs=1e-3)


@pytest.mark.parametrize('up, down', [(-0.5, 0.5), (0.5, -0.5)])
def test_collinear_channels_are_both_counted(tmp_path, up, down):
    """1.5 electrons: the lower channel full, the upper one half full, mu = +0.5 eV for either labelling
    (was +0.53 and -0.47 eV: the last channel alone, doubled)."""
    p = _collinear(tmp_path, up, down, nelec=1.5)
    assert _doping(p) == pytest.approx(0.5, abs=1e-3)
    # the per-channel files are unchanged, the stored DOS is their sum
    channels = [np.loadtxt(tmp_path / ('dos_%d.dat' % s)) for s in (0, 1)]
    assert channels[0][np.argmax(channels[0][:, 1]), 0] == pytest.approx(up, abs=0.01)
    assert channels[1][np.argmax(channels[1][:, 1]), 0] == pytest.approx(down, abs=0.01)
    total = p.data_controller.data_arrays['dos']
    np.testing.assert_allclose(total, channels[0][:, 1] + channels[1][:, 1], rtol=1e-6, atol=1e-9)


def test_adaptive_dos_sums_the_channels(tmp_path):
    p = _collinear(tmp_path, 0.5, -0.5, nelec=1.5, smearing='gauss')
    arrays = p.data_controller.data_arrays
    arrays['deltakp'] = np.full(np.shape(arrays['E_k']), 0.03)
    assert _doping(p) == pytest.approx(0.5, abs=1e-3)
