"""The sphere orbital operator in the routes, dense against sparse, on the Si fixture.

The UPF orbitals of the Si fixture include an unbound 3D shell whose tail reaches 37 bohr, and the
two-centre overlap cut at the table threshold is not positive definite there. The tables are
tested in ``tests/unit/hamiltonian/test_sphere_angular_momentum.py`` (ONCV Si and Gaussian models);
here a synthetic periodic Hermitian ``L(k)`` (atomic ``Lj`` plus a Fourier series in the crystal
coordinates) replaces
:func:`~PAOFLOW.hamiltonian.sphere_angular_momentum.sphere_operator_on_grid` in both pipelines,
so the orbital currents of the two pipelines take the same k-dependent operator.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'silicon'))
NAWF = 18
SHELLS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, -1, 0))


def _synthetic_operator():
    rng = np.random.default_rng(9)
    coefficients = 0.15 * (
        rng.standard_normal((len(SHELLS), 3, NAWF, NAWF))
        + 1j * rng.standard_normal((len(SHELLS), 3, NAWF, NAWF))
    )
    constant = rng.standard_normal((3, NAWF, NAWF)) + 1j * rng.standard_normal((3, NAWF, NAWF))
    constant = 0.2 * (constant + np.conj(np.transpose(constant, (0, 2, 1))))

    def operator(data_controller, kgrid_2pi_alat, setup):
        k = np.asarray(kgrid_2pi_alat, dtype=float)
        if k.shape[0] != 3:
            k = k.T
        crystal = np.asarray(data_controller.data_arrays['a_vectors'], dtype=float) @ k
        atomic = np.asarray(data_controller.data_arrays['Lj'])
        if not isinstance(atomic, np.ndarray) or atomic.dtype == object:
            from PAOFLOW.sparse.operators import to_dense_operator

            atomic = to_dense_operator(data_controller.data_arrays['Lj'])
        out = np.broadcast_to(atomic + constant, (k.shape[1], 3, NAWF, NAWF)).astype(complex)
        for R, c in zip(SHELLS, coefficients):
            term = np.exp(2j * np.pi * (np.asarray(R) @ crystal))[:, None, None, None] * c[None]
            out = out + term + np.conj(np.transpose(term, (0, 1, 3, 2)))
        return out

    return operator


def _driver(outdir, sparse):
    from PAOFLOW.PAOFLOW import PAOFLOW

    p = PAOFLOW(
        savedir='silicon.save',
        outputdir=outdir,
        smearing='gauss',
        npool=1,
        verbose=False,
        sparse=sparse,
        sparse_config={'hopping_threshold': 0.0} if sparse else None,
    )
    p.read_atomic_proj_QE()
    p.projectability()
    p.pao_hamiltonian()
    if not sparse:
        p.pao_eigh()
    p.gradient_and_momenta(position_dipoles=False)
    p.adaptive_smearing()
    return p


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    import PAOFLOW.hamiltonian.sphere_angular_momentum as module

    mp = pytest.MonkeyPatch()
    mp.setattr(module, 'sphere_operator_on_grid', _synthetic_operator())
    mp.setattr(module, 'build_sphere_operator_setup', lambda dc, **kw: SimpleNamespace(**kw))
    mp.chdir(DATA)
    out = tmp_path_factory.mktemp('si_sphere_operator')
    dense = _driver(str(out / 'dense'), False)
    dense.orbital_operator(method='sphere')
    sparse = _driver(str(out / 'sparse'), True)
    sparse.orbital_operator(method='sphere')
    yield dense, sparse, out
    mp.undo()


KUBO = dict(
    observable='orbital_current', components=['zxy'], terms=('intrinsic',), eta=0.05, emin=-3.0,
    emax=3.0, ne=21, regulariser=0.02, bands=4, write=False,
)  # fmt: skip


def _rel(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(a)).max()


def test_operator_per_k_point(runs):
    """The dense cache and the sparse mesh pass give the same operator at the same k-points."""
    from PAOFLOW.hamiltonian.sphere_angular_momentum import orbital_operator_geometry
    from PAOFLOW.sparse.properties import MeshProperty

    dense, sparse, _ = runs
    engine = sparse.sparse

    class Recorder(MeshProperty):
        method = 'recorder'

        def __init__(self, engine):
            super().__init__(engine)
            self.seen = {}

        def on_k(self, kp):
            if kp.kglobal in (0, 5, 100, 700):
                self.seen[kp.kglobal] = self.engine.orbital_operator_at(kp)

    recorder = Recorder(engine)
    engine._execute([recorder])
    assert len(recorder.seen) == 4
    reference = orbital_operator_geometry(dense.data_controller)
    for ik, value in recorder.seen.items():
        np.testing.assert_allclose(value, reference[ik], atol=1e-12)


def test_orbital_curvature_per_k_point(runs):
    """The orbital Berry curvature of the dense provider and of the sparse pass at the same
    k-points, summed over the degenerate groups (whose rotation the per-band split depends on)."""
    from PAOFLOW.response.do_Hall import berry_curvature_k
    from PAOFLOW.response.kubo_operators import band_pair, band_pair_k
    from PAOFLOW.sparse.properties import MeshProperty

    dense, sparse, _ = runs
    indices = (2, 0, 1)

    class Recorder(MeshProperty):
        method = 'recorder'
        needs = frozenset({'full_spectrum'})

        def __init__(self, engine):
            super().__init__(engine)
            self.seen = {}

        def on_k(self, kp):
            if kp.kglobal in (0, 5, 100, 700):
                operator = self.engine.orbital_operator_at(kp)
                jk, pk = band_pair_k('orbital_current', indices, kp.dhk, kp.V, kp.degen, operator)
                self.seen[kp.kglobal] = (kp.E, berry_curvature_k(kp.E, jk, pk, 0.02))

    def group_sums(energies, values):
        starts = np.flatnonzero(np.r_[True, np.diff(energies) > 1e-6])
        return np.add.reduceat(values, starts)

    recorder = Recorder(sparse.sparse)
    sparse.sparse._execute([recorder])
    arrays = dense.data_controller.data_arrays
    for ik, (energies, value) in recorder.seen.items():
        jk, pk = band_pair(dense.data_controller, 'orbital_current', indices, ik, 0)
        reference = berry_curvature_k(arrays['E_k'][ik, :, 0], jk, pk, 0.02)
        a, b = group_sums(energies, value), group_sums(arrays['E_k'][ik, :, 0], reference)
        assert np.abs(a - b).max() < 1e-8 * np.abs(b).max(), ik


# Dense and sparse differ by about 1e-5 with the atomic operator and by 1-3e-3 with this random
# operator: the occupations take per-band adaptive widths, which differ between the pipelines
# inside the degenerate groups (sparse takes them from the dressed velocity), and a random operator
# with no symmetry of the crystal splits the curvature unevenly inside a group.
ROUTE_TOLERANCE = 5.0e-3


def test_orbital_current_dense_and_sparse(runs):
    """The intrinsic orbital current of kubo_response takes the k-dependent operator in both."""
    dense, sparse, _ = runs
    a = dense.kubo_response(**KUBO)['z_xy']['intrinsic']
    b = sparse.kubo_response(**KUBO)['z_xy']['intrinsic']
    assert np.abs(a).max() > 0.0
    assert _rel(a, b) < ROUTE_TOLERANCE


def test_orbital_hall_dense_and_sparse(runs):
    dense, sparse, out = runs
    for p in (dense, sparse):
        p.orbital_Hall(o_tensor=[[0, 1, 2]], emin=-2.0, emax=2.0, ne=41)
    a = np.loadtxt(out / 'dense' / 'ohcEf_z_xy.dat')
    b = np.loadtxt(out / 'sparse' / 'ohcEf_z_xy.dat')
    assert np.abs(a[:, 1]).max() > 0.0
    assert _rel(a[:, 1], b[:, 1]) < ROUTE_TOLERANCE


def test_consumers_without_a_sphere_version_raise(runs):
    dense, sparse, _ = runs
    for p in (dense, sparse):
        with pytest.raises(NotImplementedError, match="method='sphere'"):
            p.orbital_texture()
    with pytest.raises(ValueError, match='method must be one of'):
        dense.orbital_operator(method='wannier')


def test_atomic_operator_restores_the_k_independent_current(runs):
    """orbital_operator() goes back to the atomic Lj, and the currents change."""
    dense, sparse, _ = runs
    sphere = dense.kubo_response(**KUBO)['z_xy']['intrinsic']
    for p in (dense, sparse):
        p.orbital_operator()
        assert p.data_controller.data_attributes['orbital_operator'] == 'atomic'
        assert 'orbital_operator_k' not in p.data_controller.data_arrays
    atomic = dense.kubo_response(**KUBO)['z_xy']['intrinsic']
    assert _rel(atomic, sparse.kubo_response(**KUBO)['z_xy']['intrinsic']) < 1e-4
    assert _rel(sphere, atomic) > 20 * ROUTE_TOLERANCE
