"""The energy grid of the DOS, the PDOS and ``doping``, and the fixed-width PDOS (16 Dec 2026).

On the Si fixture: the fixed-width PDOS sums to the DOS (it was 1/sqrt(pi) of it); the DOS with
adaptive widths stops at the shift like the PDOS (it ran to ``emax``); ``doping`` solves for mu
on the grid of the DOS it reads, so an ``emax`` above the shift gives the mu of ``emax = shift``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

pytestmark = pytest.mark.unit

DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'silicon'))
DOPING = dict(tmin=300.0, tmax=300.0, nt=1, delta=0.05, emin=-15.0, ne=2001, doping_conc=0.0)


def _silicon(outdir: str, adaptive: bool):
    from PAOFLOW.PAOFLOW import PAOFLOW

    smearing = (
        'gauss' if adaptive else None
    )  # doping() reads the fixed-width DOS with smearing=None
    p = PAOFLOW(savedir='silicon.save', outputdir=outdir, smearing=smearing, npool=1, verbose=False)
    p.read_atomic_proj_QE()
    p.projectability()
    p.pao_hamiltonian()
    p.pao_eigh()
    if adaptive:
        p.gradient_and_momenta(position_dipoles=False)
        p.adaptive_smearing()
    return p


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.chdir(DATA)
    out = tmp_path_factory.mktemp('si_dos_grid')
    fixed = _silicon(str(out / 'fixed'), adaptive=False)
    adaptive = _silicon(str(out / 'adaptive'), adaptive=True)
    yield fixed, adaptive, out
    mp.undo()


def test_fixed_width_pdos_sums_to_the_dos(runs):
    fixed, _, out = runs
    fixed.dos(emin=-6.0, emax=3.0, ne=901, delta=0.1)
    dos = np.loadtxt(out / 'fixed' / 'dos_0.dat')
    pdos = np.loadtxt(out / 'fixed' / 'pdos_sum_0.dat')
    attributes = fixed.data_controller.data_attributes
    # the PDOS keeps every band, the DOS the bnd lowest: compare below the others
    top = fixed.data_controller.data_arrays['E_k'][:, attributes['bnd'], 0].min() - 0.5
    below = dos[:, 0] < top
    assert below.sum() > 300
    np.testing.assert_allclose(pdos[below, 1], dos[below, 1], atol=1e-10 * dos[:, 1].max())


def test_adaptive_dos_stops_at_the_shift_with_the_pdos(runs):
    _, adaptive, out = runs
    shift = float(adaptive.data_controller.data_attributes['shift'])
    adaptive.dos(emin=-6.0, emax=shift + 5.0, ne=301)
    dos = np.loadtxt(out / 'adaptive' / 'dosdk_0.dat')
    pdos = np.loadtxt(out / 'adaptive' / 'pdosdk_sum_0.dat')
    assert dos[-1, 0] == pytest.approx(shift)
    np.testing.assert_array_equal(dos[:, 0], pdos[:, 0])


@pytest.mark.parametrize('case', ['fixed', 'adaptive'])
def test_doping_solves_on_the_grid_of_the_dos(runs, case):
    p = runs[0] if case == 'fixed' else runs[1]
    shift = float(p.data_controller.data_attributes['shift'])
    above = p.doping(emax=shift + 5.0, fname=f'mu_above_{case}', **DOPING)
    at = p.doping(emax=shift, fname=f'mu_at_{case}', **DOPING)
    np.testing.assert_array_equal(above, at)
    assert np.isfinite(at).all()
