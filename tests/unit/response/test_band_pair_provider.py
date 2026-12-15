"""The band-matrix provider of the linear-response routes (``kubo_operators.band_pair_k``).

Every route takes its band matrices from ``band_pair_k`` since 15 December 2026
(``docs/internals/response-engine.md``). The tests pin its contract on random matrices: the signed
matrices of the Kubo engines are the provider's pair with the signs of ``OBSERVABLES``; the currents
are formed with ``np.dot`` (``orbital_Hall``, ``linear_response``) or, with ``legacy_matmul``, with ``@``
(``spin_Hall``, Kubo engines), which keeps each older route bit for bit on the strided ``dHksp`` slices of
a DFT run; scipy sparse operands give the dense result.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from PAOFLOW.response.kubo_operators import (
    OBSERVABLES,
    band_matrices_k,
    band_pair,
    band_pair_arrays,
    band_pair_k,
    current_operator,
    project_operator,
    response_operator,
)
from PAOFLOW.utils.perturb_split import perturb_split

pytestmark = pytest.mark.unit

NAWF = 8


def _hermitian(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return 0.5 * (a + a.conj().T)


@pytest.fixture
def kpoint():
    """One k-point: gradients, eigenvectors with one degenerate pair, Sj, Lj, a projector."""
    rng = np.random.default_rng(7)
    energies = np.array([-2.0, -1.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0])
    unitary, _ = np.linalg.qr(
        rng.standard_normal((NAWF, NAWF)) + 1j * rng.standard_normal((NAWF, NAWF))
    )
    return dict(
        gradient=np.stack([_hermitian(rng, NAWF) for _ in range(3)]),
        eigenvectors=unitary,
        degeneracies=[np.array([1, 2])],
        energies=energies,
        Sj=np.stack([_hermitian(rng, NAWF) for _ in range(3)]),
        Lj=np.stack([_hermitian(rng, NAWF) for _ in range(3)]),
        projector=np.diag(rng.integers(0, 2, NAWF).astype(float)),
        custom=_hermitian(rng, NAWF),
    )


CASES = [
    ('charge_current', (0, 1)),
    ('spin_current', (2, 0, 1)),
    ('orbital_current', (2, 1, 0)),
    ('spin_density', (1, 0)),
    ('orbital_density', (2, 1)),
    ('custom', (1,)),
]


@pytest.mark.parametrize('projected', [False, True])
@pytest.mark.parametrize('observable, indices', CASES)
def test_signed_matrices_are_the_provider_pair(kpoint, observable, indices, projected):
    base = kpoint.get(OBSERVABLES[observable].base)
    projector = kpoint['projector'] if projected else None
    args = (kpoint['gradient'], kpoint['eigenvectors'], kpoint['degeneracies'])
    a, b = band_pair_k(observable, indices, *args, base, projector, kpoint['custom'])
    response, field = band_matrices_k(
        observable, indices, *args, kpoint['energies'], base, projector, kpoint['custom']
    )
    _, sign = response_operator(
        observable, indices, kpoint['gradient'], base, projector, kpoint['custom']
    )
    assert np.array_equal(response, sign * a)
    assert np.array_equal(field, -b)
    assert sign == (-1.0 if OBSERVABLES[observable].current else 1.0)


def test_pair_is_perturb_split_of_the_operators(kpoint):
    """The spin current of do_Hall: {S_s, dH_i}/2, projected, against dH_j, in the band basis."""
    gradient, Sj, P = kpoint['gradient'], kpoint['Sj'], kpoint['projector']
    current = 0.5 * (np.dot(Sj[2], gradient[0]) + np.dot(gradient[0], Sj[2]))
    projected = 0.5 * (np.dot(P, current) + np.dot(current, P))
    expected = perturb_split(projected, gradient[1], kpoint['eigenvectors'], kpoint['degeneracies'])
    got = band_pair_k(
        'spin_current', (2, 0, 1), gradient, kpoint['eigenvectors'], kpoint['degeneracies'], Sj, P
    )
    for want, have in zip(expected, got):
        assert np.array_equal(want, have)


def test_current_of_strided_slice_matches_np_dot():
    """nspin = 2 slices of dHksp are strided: the current must be the np.dot one, bit for bit."""
    rng = np.random.default_rng(11)
    n = 40
    dHksp = rng.standard_normal((2, 3, n, n, 2)) + 1j * rng.standard_normal((2, 3, n, n, 2))
    L = _hermitian(rng, n)
    for ispin in range(2):
        dH = dHksp[1, 2, :, :, ispin]
        expected = 0.5 * (np.dot(L, dH) + np.dot(dH, L))
        assert np.array_equal(current_operator(L, dH), expected)
        assert np.array_equal(
            project_operator(np.eye(n), expected),
            0.5 * (np.eye(n) @ expected + expected @ np.eye(n)),
        )
        # spin_Hall and the Kubo engines used @ until step 2 of the response engine
        legacy = 0.5 * (L @ dH + dH @ L)
        assert np.array_equal(current_operator(L, dH, legacy_matmul=True), legacy)


@pytest.mark.parametrize('observable, indices', CASES[:5])
def test_sparse_operands_give_the_dense_pair(kpoint, observable, indices):
    base = kpoint.get(OBSERVABLES[observable].base)
    args = (kpoint['eigenvectors'], kpoint['degeneracies'])
    dense = band_pair_k(observable, indices, kpoint['gradient'], *args, base, kpoint['projector'])
    to_csr = lambda ops: None if ops is None else [sparse.csr_matrix(o) for o in ops]  # noqa: E731
    got = band_pair_k(
        observable,
        indices,
        to_csr(kpoint['gradient']),
        *args,
        to_csr(base),
        sparse.csr_matrix(kpoint['projector']),
    )
    for want, have in zip(dense, got):
        assert np.allclose(have, want, rtol=0.0, atol=1e-12)


def test_arrays_stack_the_pairs(kpoint):
    rng = np.random.default_rng(3)
    nk, nspin = 3, 2
    dHksp = rng.standard_normal((nk, 3, NAWF, NAWF, nspin)) + 0j
    v_k = np.stack([np.stack([kpoint['eigenvectors']] * nspin, axis=-1)] * nk)
    arrays = dict(dHksp=dHksp, v_k=v_k, degen=[[[]] * nk] * nspin, Lj=kpoint['Lj'])
    controller = SimpleNamespace(data_arrays=arrays)
    response, field = band_pair_arrays(controller, 'orbital_current', (1, 0, 2), spins=[1])
    assert response.shape == field.shape == (nk, NAWF, NAWF, 1)
    for ik in range(nk):
        a, b = band_pair(controller, 'orbital_current', (1, 0, 2), ik, 1)
        assert np.array_equal(response[ik, :, :, 0], a)
        assert np.array_equal(field[ik, :, :, 0], b)


def test_custom_operator_may_be_sparse(kpoint):
    args = (kpoint['gradient'], kpoint['eigenvectors'], kpoint['degeneracies'])
    dense = band_pair_k('custom', (0,), *args, operator=kpoint['custom'])
    got = band_pair_k('custom', (0,), *args, operator=sparse.csr_matrix(kpoint['custom']))
    for want, have in zip(dense, got):
        assert np.allclose(have, want, rtol=0.0, atol=1e-12)
