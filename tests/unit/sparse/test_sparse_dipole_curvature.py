"""Derivative form of the position dipoles, dense against sparse, on the Si fixture.

Real Si dipoles keep the PT symmetry of the crystal, under which the Berry curvature and its
correction vanish band by band. A synthetic periodic Hermitian ``d(k)`` (a Fourier series in the
crystal coordinates) replaces :func:`~PAOFLOW.hamiltonian.position_dipoles.position_dipoles_on_grid`
in both pipelines, so the velocity term, the curl and the correction are those of one function, and
the intrinsic term of ``kubo_response`` differs between ``dipole_curvature='kubo'`` and
``'derivative'``.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'silicon'))
NAWF = 18
SHELLS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0))


def _synthetic_dipoles():
    rng = np.random.default_rng(5)
    coefficients = 0.3 * (
        rng.standard_normal((len(SHELLS), 3, NAWF, NAWF))
        + 1j * rng.standard_normal((len(SHELLS), 3, NAWF, NAWF))
    )
    constant = rng.standard_normal((3, NAWF, NAWF))
    constant = 0.2 * (constant + constant.transpose(0, 2, 1))

    def dipoles(
        data_controller, kgrid_2pi_alat, *, level='full', q_max=20.0, n_q=600, pao_tol=1e-3
    ):
        k = np.asarray(kgrid_2pi_alat, dtype=float)
        if k.shape[0] != 3:
            k = k.T
        a_vectors = np.asarray(data_controller.data_arrays['a_vectors'], dtype=float)
        crystal = a_vectors @ k  # (3, nk): k . a_i in units of 2 pi
        out = np.broadcast_to(constant, (k.shape[1],) + constant.shape).astype(complex)
        for R, c in zip(SHELLS, coefficients):
            phase = np.exp(2j * np.pi * (np.asarray(R) @ crystal))
            term = phase[:, None, None, None] * c[None]
            out = out + term + np.conj(np.transpose(term, (0, 1, 3, 2)))
        return out

    return dipoles


def _driver(savedir, outdir, sparse):
    from PAOFLOW.PAOFLOW import PAOFLOW

    p = PAOFLOW(
        savedir=savedir,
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
    return p


@pytest.fixture(scope='module')
def runs(tmp_path_factory):
    import PAOFLOW.hamiltonian.position_dipoles as module

    mp = pytest.MonkeyPatch()
    mp.setattr(module, 'position_dipoles_on_grid', _synthetic_dipoles())
    mp.chdir(DATA)
    out = tmp_path_factory.mktemp('si_dipole_curvature')
    dense = _driver('silicon.save', str(out / 'dense'), False)
    dense.pao_eigh()
    dense.gradient_and_momenta(position_dipoles=False)
    assert dense.position_dipole_correction()
    dense.adaptive_smearing()
    sparse = _driver('silicon.save', str(out / 'sparse'), True)
    sparse.gradient_and_momenta(position_dipoles=True)
    sparse.adaptive_smearing()
    yield dense, sparse
    mp.undo()


KUBO = dict(
    components=['xy', 'zx'], terms=('intrinsic',), eta=0.05, emin=-3.0, emax=3.0, ne=21,
    regulariser=0.02, bands=4, write=False,
)  # fmt: skip
# four bands: the valence bands, which no degenerate group crosses (a cut through a group makes
# the per-band split, and the sum over the bands kept, depend on the rotation in the group)


def _rel(a, b):
    return np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(a)).max()


def test_correction_per_k_point(runs):
    """Delta_n of the dense cache and of the sparse mesh pass at the same k-points (1e-12)."""
    from PAOFLOW.response.kubo_operators import position_curvature
    from PAOFLOW.sparse.properties import MeshProperty

    dense, sparse = runs
    engine = sparse.sparse

    class Recorder(MeshProperty):
        method = 'recorder'
        needs = frozenset({'full_spectrum'})  # every state, as the dense pipeline

        def __init__(self, engine):
            super().__init__(engine)
            self.seen = {}

        def on_k(self, kp):
            if kp.kglobal in (0, 5, 100, 700):
                self.seen[kp.kglobal] = [
                    self.engine.position_curvature_at(kp, 'charge_current', c, 0.02, 1e-12, nb=4)
                    for c in ((0, 1), (2, 0))
                ]

    def group_sums(energies, values):
        """Sums over the degenerate groups: the per-band split depends on their rotation."""
        starts = np.flatnonzero(np.r_[True, np.diff(energies) > 1e-6])
        return np.add.reduceat(values, starts)

    recorder = Recorder(engine)
    engine._execute([recorder])
    assert len(recorder.seen) == 4
    energies = dense.data_controller.data_arrays['E_k'][:, :4, 0]
    for ik, values in recorder.seen.items():
        for c, value in zip(((0, 1), (2, 0)), values):
            reference = position_curvature(
                dense.data_controller, 'charge_current', c, ik, 0, 0.02, 1e-12, nb=4
            )
            a, b = group_sums(energies[ik], value), group_sums(energies[ik], reference)
            assert np.abs(a - b).max() < 1e-10 * np.abs(b).max(), (ik, c)


def test_intrinsic_term_dense_and_sparse(runs):
    dense, sparse = runs
    d_attr = dense.data_controller.data_attributes
    assert d_attr['velocity_dipoles'] and d_attr['dipole_curvature'] == 'derivative'
    derivative = dense.kubo_response(**KUBO)
    assert 'position_dipole_curl_k' in dense.data_controller.data_arrays
    other = sparse.kubo_response(**KUBO)
    # measured 5e-4: the Kubo products alone differ by 1e-3 between the pipelines (the adaptive
    # widths inside degenerate groups: sparse takes them from the dressed velocity)
    for label in ('xy', 'zx'):
        assert _rel(derivative[label]['intrinsic'], other[label]['intrinsic']) < 3e-3, label
    # the products of the Kubo sum give another number
    d_attr['dipole_curvature'] = 'kubo'
    try:
        kubo = dense.kubo_response(**KUBO)
    finally:
        d_attr['dipole_curvature'] = 'derivative'
    for label in ('xy', 'zx'):
        assert _rel(derivative[label]['intrinsic'], kubo[label]['intrinsic']) > 1e-2, label


def test_projected_current_raises(runs):
    dense, sparse = runs
    for p in (dense, sparse):
        with pytest.raises(NotImplementedError, match="dipole_curvature='kubo'"):
            p.kubo_response(**dict(KUBO, projection=[0]))


def test_curl_of_the_synthetic_dipoles(runs):
    """position_dipole_curl against the analytic curl of the series (central differences)."""
    from PAOFLOW.hamiltonian.position_dipoles import CURL_COMPONENTS, position_dipole_curl

    dense, _ = runs
    dc = dense.data_controller
    arrays, attr = dc.data_dicts()
    alat = float(attr['alat'])
    a_vectors = np.asarray(arrays['a_vectors'], dtype=float)
    k = np.array([[0.11, -0.23, 0.31], [0.4, 0.05, -0.17]]).T  # (3, nk), 2 pi / alat
    curl = position_dipole_curl(dc, k)
    rng = np.random.default_rng(5)
    coefficients = 0.3 * (
        rng.standard_normal((len(SHELLS), 3, NAWF, NAWF))
        + 1j * rng.standard_normal((len(SHELLS), 3, NAWF, NAWF))
    )
    # d d_b / d k_a (Cartesian, 1/bohr): the phase 2 pi R . (a k) with k in 2 pi / alat
    exact = np.zeros_like(curl)
    for ik in range(k.shape[1]):
        derivative = np.zeros((3, 3, NAWF, NAWF), dtype=complex)  # [a, b]
        for R, c in zip(SHELLS, coefficients):
            phase = np.exp(2j * np.pi * (np.asarray(R) @ (a_vectors @ k[:, ik])))
            grad = 1j * alat * (np.asarray(R) @ a_vectors)  # d phase / d k_cart over phase
            for a in range(3):
                term = grad[a] * phase * c
                derivative[a] += term + np.conj(np.transpose(term, (0, 2, 1)))
        for comp, (i, j) in enumerate(CURL_COMPONENTS):
            exact[ik, comp] = derivative[i, j] - derivative[j, i]
    assert np.abs(curl - exact).max() < 1e-6 * np.abs(exact).max()
