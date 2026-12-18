"""The window of the filtered states (response-engine step 2a, ``pao_hamiltonian(filtered_states=)``).

The PAO Hamiltonian is :math:`H = AEA^\\dagger + \\kappa Q`: its filtered eigenstates :math:`q` sit at the
shift :math:`\\kappa` and :math:`(\\partial H)_{nq} = (\\kappa - E_n)\\langle n|\\partial q\\rangle`. On a synthetic
k-point built exactly this way the tests check the classification of
``docs/internals/response-engine.md``: with the window the spin-current pairs and the orbital moment
no longer depend on :math:`\\kappa`; the Berry curvature of the charge current, which keeps every state,
never did. The route tests run the Si fixture of ``tests/data`` (dense and sparse).
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from PAOFLOW.response.kubo_operators import (
    band_matrices_k,
    band_pair_k,
    current_operator,
    restrict_pairs,
    states_in_window,
    term_window_top,
    window_current,
    window_top,
    windowed_term,
)
from PAOFLOW.response.kubo_kernels import berry_curvature
from PAOFLOW.response.orbital_moment import moment_and_curvature

SILICON = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'silicon'))
PROJECTABLE = np.array([-1.3, -0.4, 0.6])
NFILTERED = 3
MARGIN = 0.3


def _hermitian(rng: np.random.Generator, n: int) -> np.ndarray:
    m = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return 0.5 * (m + m.conj().T)


def filtered_kpoint(kappa: float, seed: int = 7):
    """One k-point of :math:`H = AEA^\\dagger + \\kappa Q`: energies, eigenvectors, gradients (PAO basis).

    The band-basis gradient has :math:`D_{pp'}` and :math:`\\langle p|\\partial q\\rangle` independent of
    :math:`\\kappa`, :math:`D_{pq} = (\\kappa - E_p)\\langle p|\\partial q\\rangle` and :math:`D_{qq'} = 0`; the
    on-site operators are :math:`\\kappa`-independent Hermitian matrices of the PAO basis.
    """
    rng = np.random.default_rng(seed)
    nproj = PROJECTABLE.size
    n = nproj + NFILTERED
    energies = np.concatenate([PROJECTABLE, np.full(NFILTERED, kappa)])
    vectors, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    gradients = []
    for _ in range(3):
        band = np.zeros((n, n), dtype=complex)
        band[:nproj, :nproj] = _hermitian(rng, nproj)
        overlap = rng.normal(size=(nproj, NFILTERED)) + 1j * rng.normal(size=(nproj, NFILTERED))
        band[:nproj, nproj:] = (kappa - PROJECTABLE)[:, None] * overlap
        band[nproj:, :nproj] = band[:nproj, nproj:].conj().T
        gradients.append(vectors @ band @ vectors.conj().T)
    operators = [_hermitian(rng, n) for _ in range(3)]
    degeneracies = [np.arange(nproj, n)]
    return energies, vectors, gradients, operators, degeneracies


class FakeController:
    """The attributes and arrays the window helpers read."""

    def __init__(self, **attributes):
        self.data_attributes = dict(attributes)
        self.data_arrays = {}

    def data_dicts(self):
        return self.data_arrays, self.data_attributes


# ----------------------------------------------------------------------------- helpers


def test_window_top_follows_the_run_setting():
    keep = FakeController(filtered_states='keep', shift=5.0)
    assert window_top(keep) is None
    window = FakeController(filtered_states='window', shift=5.0, window_margin=MARGIN)
    assert window_top(window) == pytest.approx(5.0 - MARGIN)
    assert window_top(FakeController(shift=5.0)) is None  # older runs: no attribute, keep
    model = FakeController(filtered_states='window', shift=np.inf)
    assert window_top(model) is None
    shifted = FakeController(filtered_states='window', shift=5.0, eigenvalue_offset=1.0)
    assert window_top(shifted) == pytest.approx(5.0 - 0.3 - 1.0)
    assert window_top(shifted, energy_zero='HRs') == pytest.approx(5.0 - 0.3)
    with pytest.raises(ValueError):
        window_top(shifted, energy_zero='bands')


@pytest.mark.parametrize(
    'observable, dynamic, expected',
    [
        ('charge_current', False, False),  # geometric: Berry curvature
        ('charge_current', True, True),  # resonant final states
        ('spin_current', False, True),  # growing
        ('orbital_current', True, True),
        ('spin_density', False, True),  # decaying
        ('spin_torque', False, True),
        ('custom', False, True),
    ],
)
def test_kind_of_term(observable, dynamic, expected):
    assert windowed_term(observable, dynamic) is expected
    dc = FakeController(filtered_states='window', shift=5.0)
    top = term_window_top(dc, observable, dynamic)
    assert (top is not None) is expected


def test_window_current_is_the_restricted_anticommutator():
    energies, vectors, gradients, operators, _ = filtered_kpoint(4.0)
    inside = states_in_window(energies, 4.0 - MARGIN)
    projector = vectors[:, inside] @ vectors[:, inside].conj().T
    expected = 0.5 * (
        operators[2] @ projector @ gradients[0] + gradients[0] @ projector @ operators[2]
    )
    got = window_current(operators[2], gradients[0], vectors[:, inside])
    assert np.allclose(got, expected, atol=1e-13)
    assert np.allclose(got, got.conj().T, atol=1e-13)
    # every state in the window: the whole-space current
    full = window_current(operators[2], gradients[0], vectors)
    assert np.allclose(full, current_operator(operators[2], gradients[0]), atol=1e-12)


def test_window_current_with_sparse_operands():
    from scipy.sparse import csr_matrix

    energies, vectors, gradients, operators, _ = filtered_kpoint(4.0)
    states = vectors[:, states_in_window(energies, 3.7)]
    dense = window_current(operators[1], gradients[2], states)
    sparse = window_current(csr_matrix(operators[1]), csr_matrix(gradients[2]), states)
    assert np.allclose(sparse, dense, atol=1e-13)


def test_restrict_pairs_keeps_the_pairs_inside():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(4, 4)) + 0j
    b = rng.normal(size=(4, 4)) + 0j
    inside = np.array([True, True, False, True])
    ra, rb = restrict_pairs(a, b, inside)
    keep = np.outer(inside, inside)
    assert np.array_equal(ra[keep], a[keep]) and np.array_equal(rb[keep], b[keep])
    assert not ra[~keep].any() and not rb[~keep].any()


def test_states_in_window_without_window():
    assert states_in_window(np.arange(3.0), None) is None


# ----------------------------------------------------------------------- powers of kappa


def _pairs(kappa: float, observable: str, indices: tuple, window: bool):
    energies, vectors, gradients, operators, degeneracies = filtered_kpoint(kappa)
    inside = states_in_window(energies, kappa - MARGIN) if window else None
    return energies, band_pair_k(
        observable,
        indices,
        gradients,
        vectors,
        degeneracies,
        base_operator=operators,
        inside_window=inside,
    )


def test_spin_current_pairs_do_not_depend_on_kappa_in_the_window():
    nproj = PROJECTABLE.size
    reference = None
    for kappa in (2.0, 5.0, 20.0):
        _, (current, field) = _pairs(kappa, 'spin_current', (2, 0, 1), window=True)
        block = (current[:nproj, :nproj], field[:nproj, :nproj])
        assert not current[nproj:].any() and not current[:, nproj:].any()
        if reference is None:
            reference = block
        else:
            assert np.allclose(block[0], reference[0], atol=1e-10)
            assert np.allclose(block[1], reference[1], atol=1e-10)


def test_spin_current_pairs_grow_with_kappa_in_the_whole_space():
    nproj = PROJECTABLE.size
    _, (low, _) = _pairs(2.0, 'spin_current', (2, 0, 1), window=False)
    _, (high, _) = _pairs(20.0, 'spin_current', (2, 0, 1), window=False)
    growth = np.abs(high[:nproj, :nproj]).max() / np.abs(low[:nproj, :nproj]).max()
    assert growth > 3.0


def test_spin_hall_curvature_in_the_window_does_not_depend_on_kappa():
    curvatures = []
    for kappa in (2.0, 5.0, 20.0):
        energies, (current, field) = _pairs(kappa, 'spin_current', (2, 0, 1), window=True)
        curvatures.append(berry_curvature(energies, current, field, 0.0)[: PROJECTABLE.size])
    assert np.allclose(curvatures[0], curvatures[1], rtol=1e-9)
    assert np.allclose(curvatures[0], curvatures[2], rtol=1e-9)


def test_charge_curvature_is_geometric_over_every_state():
    """The anomalous Hall term keeps every state and does not depend on kappa."""
    curvatures = []
    for kappa in (2.0, 5.0, 20.0):
        energies, (current, field) = _pairs(kappa, 'charge_current', (0, 1), window=False)
        curvatures.append(berry_curvature(energies, current, field, 0.0)[: PROJECTABLE.size])
    assert np.allclose(curvatures[0], curvatures[1], rtol=1e-9)
    assert np.allclose(curvatures[0], curvatures[2], rtol=1e-9)
    # the window would remove a kappa-independent part
    energies, (current, field) = _pairs(5.0, 'charge_current', (0, 1), window=True)
    restricted = berry_curvature(energies, current, field, 0.0)[: PROJECTABLE.size]
    assert not np.allclose(restricted, curvatures[1], rtol=1e-3)


def test_band_matrices_k_applies_the_window_with_the_signs():
    energies, vectors, gradients, operators, degeneracies = filtered_kpoint(5.0)
    inside = states_in_window(energies, 4.7)
    response, field = band_matrices_k(
        'spin_current', (2, 0, 1), gradients, vectors, degeneracies, energies, operators,
        inside_window=inside,
    )  # fmt: skip
    current, gradient = band_pair_k(
        'spin_current', (2, 0, 1), gradients, vectors, degeneracies, operators,
        legacy_matmul=True, inside_window=inside,
    )  # fmt: skip
    assert np.allclose(response, -current, atol=1e-13)
    assert np.allclose(field, -gradient, atol=1e-13)


def test_orbital_moment_window():
    """The moment loses its growing term; the curvature keeps every state."""
    nproj = PROJECTABLE.size
    moments, curvatures, full_moments = [], [], []
    for kappa in (2.0, 5.0, 20.0):
        energies, vectors, gradients, _, _ = filtered_kpoint(kappa)
        velocities = np.array([vectors.conj().T @ g @ vectors for g in gradients])
        inside = states_in_window(energies, kappa - MARGIN)
        moment, curvature = moment_and_curvature(energies, velocities, 1e-6, inside)
        full, full_curvature = moment_and_curvature(energies, velocities, 1e-6)
        assert np.array_equal(curvature, full_curvature)
        moments.append(moment[:nproj])
        curvatures.append(curvature[:nproj])
        full_moments.append(full[:nproj])
    assert np.allclose(moments[0], moments[2], rtol=1e-9)
    assert np.allclose(curvatures[0], curvatures[2], rtol=1e-9)
    assert not np.allclose(full_moments[0], full_moments[2], rtol=1e-2)


# ----------------------------------------------------------------------- non-linear optics


def test_nonlinear_geometry_restricted_to_the_window():
    from PAOFLOW.response.nonlinear_optics import band_geometry, restrict_to_window

    rng = np.random.default_rng(3)
    n = 6
    hamiltonian = np.array([_hermitian(rng, n)])
    energies, vectors = np.linalg.eigh(hamiltonian)
    velocity = np.array([[_hermitian(rng, n) for _ in range(3)]])
    curvature = np.array([[[_hermitian(rng, n) for _ in range(3)] for _ in range(3)]])
    geometry = band_geometry(energies, vectors, velocity, curvature, 1e-6)
    top = 0.5 * (energies[0, 3] + energies[0, 4])
    assert restrict_to_window(geometry, None) is geometry
    restricted = restrict_to_window(geometry, top)
    inside = energies[0] < top
    keep = np.outer(inside, inside)
    # the generalized derivative keeps its sum over every state inside the window
    assert np.array_equal(
        restricted.position_derivative[0][..., keep], geometry.position_derivative[0][..., keep]
    )
    assert not restricted.position_derivative[0][..., ~keep].any()
    assert not restricted.position[0][..., ~keep].any()
    assert not restricted.pair_mask[0][~keep].any()
    assert np.array_equal(restricted.velocity, geometry.velocity)


# ----------------------------------------------------------------------- routes on Si


def _silicon(tmp_path, filtered_states=None, sparse=False, shift=None, nfft=12):
    """The Si fixture on its DFT grid (12^3), eigenvectors, gradients and widths ready."""
    from PAOFLOW.PAOFLOW import PAOFLOW

    cwd = os.getcwd()
    os.chdir(SILICON)
    try:
        p = PAOFLOW(savedir='silicon.save', outputdir=str(tmp_path), smearing='gauss', npool=1,
                    verbose=False, sparse=sparse,
                    sparse_config=({'hopping_threshold': 0.0} if sparse else None))  # fmt: skip
        p.read_atomic_proj_QE()
        p.projectability()
        if shift is not None:
            p.data_controller.data_attributes['shift'] += shift
        if filtered_states is None:
            p.pao_hamiltonian()
        else:
            p.pao_hamiltonian(filtered_states=filtered_states)
        p.interpolated_hamiltonian(nfft1=nfft, nfft2=nfft, nfft3=nfft)
        p.pao_eigh()
        p.gradient_and_momenta()
        p.adaptive_smearing()
        p.orbital_operator()
    finally:
        os.chdir(cwd)
    return p


def _ohc(p, tmp_path, name):
    out = tmp_path / name
    out.mkdir()
    p.data_controller.data_attributes['opath'] = str(out)
    p.orbital_Hall(o_tensor=[[0, 1, 2]], emin=-1.0, emax=1.0, ne=21)
    return np.loadtxt(out / 'ohcEf_z_xy.dat')


def test_pao_hamiltonian_rejects_bad_settings(tmp_path):
    from PAOFLOW.PAOFLOW import PAOFLOW

    cwd = os.getcwd()
    os.chdir(SILICON)
    try:
        p = PAOFLOW(savedir='silicon.save', outputdir=str(tmp_path), npool=1, verbose=False)
        p.read_atomic_proj_QE()
        p.projectability()
        with pytest.raises(ValueError):
            p.pao_hamiltonian(filtered_states='drop')
        with pytest.raises(ValueError):
            p.pao_hamiltonian(filtered_states='window', window_margin=-0.1)
        with pytest.raises(ValueError):
            p.pao_hamiltonian(shift_type=2, filtered_states='window')
    finally:
        os.chdir(cwd)


@pytest.fixture(scope='module')
def silicon_runs(tmp_path_factory):
    keep = _silicon(tmp_path_factory.mktemp('keep'))
    window = _silicon(tmp_path_factory.mktemp('window'), filtered_states='window')
    return keep, window


def test_default_is_keep(silicon_runs, tmp_path):
    keep, window = silicon_runs
    assert keep.data_controller.data_attributes['filtered_states'] == 'keep'
    assert window_top(keep.data_controller) is None
    top = window_top(window.data_controller)
    assert top == pytest.approx(window.data_controller.data_attributes['shift'] - MARGIN)


def test_orbital_hall_follows_the_window(silicon_runs, tmp_path):
    keep, window = silicon_runs
    full = _ohc(keep, tmp_path, 'keep')
    restricted = _ohc(window, tmp_path, 'window')
    assert np.allclose(full[:, 0], restricted[:, 0])
    assert not np.allclose(full[:, 1], restricted[:, 1], rtol=1e-3)


def test_orbital_hall_and_kubo_agree_in_the_window(silicon_runs, tmp_path):
    """Two routes, one setting: the Berry-curvature route and the intrinsic Kubo-Bastin term."""
    _, window = silicon_runs
    hall = _ohc(window, tmp_path, 'hall')
    window.data_controller.data_attributes['opath'] = str(tmp_path)
    result = window.kubo_response(
        'orbital_current', ('zxy',), terms=('intrinsic',), emin=-1.0, emax=1.0, ne=21,
        regulariser=0.05,
    )  # fmt: skip
    intrinsic = result['z_xy']['intrinsic']
    scale = np.abs(hall[:, 1]).max()
    assert np.allclose(intrinsic, hall[:, 1], atol=2e-3 * scale)


@pytest.fixture(scope='module')
def silicon_sparse_window(tmp_path_factory):
    return _silicon(tmp_path_factory.mktemp('sparse_window'), filtered_states='window', sparse=True)


def test_orbital_hall_sparse_matches_dense_in_the_window(
    silicon_runs, silicon_sparse_window, tmp_path
):
    _, window = silicon_runs
    dense = _ohc(window, tmp_path, 'dense')
    sparse = _ohc(silicon_sparse_window, tmp_path, 'sparse')
    scale = np.abs(dense[:, 1]).max()
    assert np.allclose(sparse[:, 1], dense[:, 1], atol=1e-4 * scale)


def test_orbital_moment_sparse_matches_dense_in_the_window(silicon_runs, silicon_sparse_window):
    """Index-wise on the states away from degeneracies (inside a degenerate group the per-band
    moment depends on the basis); the window changes these moments by about 20 %."""
    keep, window = silicon_runs
    moments = {}
    for name, run in (('keep', keep), ('dense', window), ('sparse', silicon_sparse_window)):
        run.orbital_moment()
        moments[name] = run.data_controller.data_arrays['orbital_moment'][..., 0]
    nb = moments['sparse'].shape[1]
    energies = window.data_controller.data_arrays['E_k'][:, : nb + 1, 0]
    gaps = np.diff(energies, axis=1) > 1.0e-3
    isolated = gaps[:, 1:] & gaps[:, :-1]
    isolated = np.concatenate([gaps[:, :1], isolated], axis=1)
    dense, sparse = moments['dense'][:, :nb][isolated], moments['sparse'][:, :nb][isolated]
    full = moments['keep'][:, :nb][isolated]
    scale = np.abs(dense).max()
    assert np.allclose(sparse, dense, atol=1e-3 * scale)
    assert np.abs(dense - full).max() > 0.05 * scale
