"""Derivative form of the position dipoles in the Berry curvature (step 2e of
``docs/internals/response-engine.md``), on a truncated model with an analytic answer.

A complete lattice model of ``N`` orbitals, :math:`H_N(\\mathbf k)`, and a periodic isometry
:math:`M(\\mathbf k) = e^{iK(\\mathbf k)}[:, :n]` define a basis of ``n`` Bloch functions, like the
PAO basis inside the plane-wave space. The model of that basis is :math:`H = M^\\dagger H_N M`,
its position is :math:`X = iM^\\dagger\\partial_{\\mathbf k}M` (orbital centres plus dipoles) and its
velocity :math:`\\partial H + i[H, X]`, the velocity of ``gradient_and_momenta`` with position
dipoles. The eigenstates :math:`MU` of the basis have a Berry curvature in the complete space,
computed exactly from :math:`\\tilde H = MHM^\\dagger + \\Lambda(1 - MM^\\dagger)`, whose eigenvectors
below :math:`\\Lambda` are those states. The Kubo sum of the dipole velocity over the ``n`` states
misses it; the derivative form gives it at every k-point.

The sign of ``dHksp`` (minus the velocity) that fixes :math:`c = -U^\\dagger(\\tau + d)U` is pinned
by ``tests/unit/hamiltonian/test_velocity_hellmann_feynman.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from PAOFLOW.response.kubo_kernels import berry_curvature, position_curvature_correction
from PAOFLOW.response.kubo_operators import (
    dipole_curvature_applies,
    position_curvature_k,
    position_pair_k,
)

pytestmark = pytest.mark.unit

SHELLS = ((1, 0), (0, 1), (1, 1))  # hoppings R of the Fourier series (2D square lattice, a = 1)
LAMBDA = 60.0  # eV, energy of the states outside the basis in the exact reference


def _hermitian(rng: np.random.Generator, n: int, scale: float) -> np.ndarray:
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    return scale * (a + a.conj().T) / 2


def _series(rng: np.random.Generator, n: int, scale: float) -> tuple:
    """Coefficients of a periodic Hermitian matrix function sum_R (c_R e^{ikR} + h.c.) + c_0."""
    coefficients = []
    for _ in SHELLS:
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        coefficients.append(scale * a / 2)
    return _hermitian(rng, n, scale), coefficients


def _evaluate(series: tuple, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Value and gradient (2, n, n) of a series at k (2,)."""
    c0, coefficients = series
    value = c0.astype(complex).copy()
    gradient = np.zeros((2,) + c0.shape, dtype=complex)
    for R, c in zip(SHELLS, coefficients):
        phase = np.exp(1j * (k[0] * R[0] + k[1] * R[1]))
        term = c * phase
        value += term + term.conj().T
        for a in range(2):
            gradient[a] += 1j * R[a] * (term - term.conj().T)
    return value, gradient


def _exp_derivative(K: np.ndarray, dK: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """W = exp(iK) and its derivatives (2, N, N) (Daleckii-Krein)."""
    lam, V = np.linalg.eigh(K)
    phase = np.exp(1j * lam)
    gap = lam[:, None] - lam[None, :]
    close = np.abs(gap) < 1e-12
    divided = np.where(
        close, 1j * phase[:, None], (phase[:, None] - phase[None, :]) / np.where(close, 1, gap)
    )
    W = (V * phase) @ V.conj().T
    dW = np.array([V @ ((V.conj().T @ dK[a] @ V) * divided) @ V.conj().T for a in range(2)])
    return W, dW


class TruncatedModel:
    """``H = M^dag H_N M`` with ``X = i M^dag dM``, and the exact curvature of the states ``MU``."""

    def __init__(
        self,
        seed: int,
        n_full: int,
        n: int,
        spin_blocks: bool = False,
        hopping: float = 0.6,
        rotation: float = 0.25,
        onsite: np.ndarray | None = None,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.n = n
        blocks = 2 if spin_blocks else 1
        self.hamiltonian = [_series(rng, n_full // blocks, hopping) for _ in range(blocks)]
        self.rotation = [_series(rng, n_full // blocks, rotation) for _ in range(blocks)]
        if onsite is not None:
            self.hamiltonian = [(c0 + np.diag(onsite), c) for c0, c in self.hamiltonian]
        self.centres = np.zeros((n, 3))
        self.centres[:, :2] = rng.standard_normal((n, 2))
        self.blocks = blocks

    def _blocks(self, k: np.ndarray):
        h, dh, m, dm = [], [], [], []
        for hs, ks in zip(self.hamiltonian, self.rotation):
            hk, dhk = _evaluate(hs, k)
            K, dK = _evaluate(ks, k)
            W, dW = _exp_derivative(K, dK)
            nb = self.n // self.blocks
            h.append(hk)
            dh.append(dhk)
            m.append(W[:, :nb])
            dm.append(dW[:, :, :nb])
        return h, dh, m, dm

    def at(self, k: np.ndarray) -> dict:
        """The basis model at k and the exact Berry curvature of its eigenstates."""
        from scipy.linalg import block_diag

        h, dh, m, dm = self._blocks(k)
        H_N = block_diag(*h)
        dH_N = np.array([block_diag(*[x[a] for x in dh]) for a in range(2)])
        M = block_diag(*m)
        dM = np.array([block_diag(*[x[a] for x in dm]) for a in range(2)])
        H = M.conj().T @ H_N @ M
        dH = np.array(
            [
                dM[a].conj().T @ H_N @ M + M.conj().T @ dH_N[a] @ M + M.conj().T @ H_N @ dM[a]
                for a in range(2)
            ]
        )
        X = np.array([1j * M.conj().T @ dM[a] for a in range(2)])
        curl_X = 1j * (dM[0].conj().T @ dM[1] - dM[1].conj().T @ dM[0])
        energies, U = np.linalg.eigh(H)
        # exact: H~ = M H M^dag + Lambda Q, every derivative analytic
        Q = np.eye(M.shape[0]) - M @ M.conj().T
        H_t = M @ H @ M.conj().T + LAMBDA * Q
        dH_t = np.array(
            [
                dM[a] @ H @ M.conj().T + M @ dH[a] @ M.conj().T + M @ H @ dM[a].conj().T
                - LAMBDA * (dM[a] @ M.conj().T + M @ dM[a].conj().T)
                for a in range(2)
            ]
        )  # fmt: skip
        e_t, v_t = np.linalg.eigh(H_t)
        exact = berry_curvature(
            e_t, v_t.conj().T @ dH_t[0] @ v_t, v_t.conj().T @ dH_t[1] @ v_t, 0.0, 1e-16
        )[: self.n]
        assert np.allclose(e_t[: self.n], energies, atol=1e-9)
        # the library's arrays: dHksp = -(dH + i[H, tau + d]), d = X - tau, 3 Cartesian components
        tau = [np.diag(self.centres[:, a]) for a in range(2)]
        dipoles = np.zeros((3, self.n, self.n), dtype=complex)
        dipoles[:2] = X - np.array(tau)
        curl = np.zeros((3, self.n, self.n), dtype=complex)
        curl[2] = curl_X
        gradient = np.zeros((3, self.n, self.n), dtype=complex)
        for a in range(2):
            gradient[a] = -(dH[a] + 1j * (H @ X[a] - X[a] @ H))
        plain = np.zeros_like(gradient)
        for a in range(2):
            plain[a] = -(dH[a] + 1j * (H @ tau[a] - tau[a] @ H))
        return dict(
            energies=energies, vectors=U, gradient=gradient, plain=plain, dipoles=dipoles,
            curl=curl, exact=exact, centres=self.centres,
        )  # fmt: skip


def _kubo(
    point: dict, gradient: np.ndarray, operator: np.ndarray | None = None, delta: float = 0.0
):
    U = point['vectors']
    response = (
        gradient[0] if operator is None else 0.5 * (operator @ gradient[0] + gradient[0] @ operator)
    )
    return berry_curvature(
        point['energies'], U.conj().T @ response @ U, U.conj().T @ gradient[1] @ U, delta, 1e-16
    )


def _correction(
    point: dict, observable='charge_current', indices=(0, 1), spin=None, delta=0.0, inside=None
):
    return position_curvature_k(
        observable,
        indices,
        point['energies'],
        point['vectors'],
        point['centres'],
        point['dipoles'],
        point['curl'],
        delta,
        1e-16,
        base_operator=spin,
        inside_window=inside,
    )


K_POINTS = np.array([[0.3, 1.1], [2.0, -0.7], [-1.4, 2.6], [0.0, 0.0]])


@pytest.fixture(scope='module')
def model() -> TruncatedModel:
    return TruncatedModel(seed=7, n_full=6, n=3)


def test_derivative_form_is_the_curvature_of_the_states(model):
    """Omega^D = Omega^K + Delta equals the exact curvature of MU at every k; Omega^K does not."""
    worst_kubo = 0.0
    for k in K_POINTS:
        point = model.at(k)
        kubo = _kubo(point, point['gradient'])
        derivative = kubo + _correction(point)
        scale = np.abs(point['exact']).max()
        assert np.abs(derivative - point['exact']).max() < 1e-8 * max(scale, 1.0)
        worst_kubo = max(worst_kubo, np.abs(kubo - point['exact']).max() / scale)
    assert worst_kubo > 1e-2  # the truncation of the Kubo sum is not small


def test_chern_number_of_the_derivative_form():
    """The lowest band, isolated by 1 eV, integrates to the integer of the exact curvature (0,
    converged to 3e-8 on this grid) in the derivative form; the Kubo sum of the dipole velocity
    gives 0.043."""
    onsite = np.array([-3.0, 0.0, 0.5, 1.0, 2.0, 3.0])
    model = TruncatedModel(seed=7, n_full=6, n=3, hopping=0.3, rotation=0.1, onsite=onsite)
    nk = 32
    grid = 2 * np.pi * np.arange(nk) / nk
    derivative = kubo = exact = 0.0
    for kx in grid:
        for ky in grid:
            point = model.at(np.array([kx, ky]))
            values = _kubo(point, point['gradient'])
            kubo += values[0]
            derivative += values[0] + _correction(point)[0]
            exact += point['exact'][0]
    norm = 2 * np.pi / nk**2  # (1 / 2 pi) (2 pi / nk)^2
    chern = derivative * norm
    assert abs(chern - exact * norm) < 1e-10
    assert abs(chern - round(chern)) < 1e-6
    assert abs(kubo * norm - round(chern)) > 1e-2


def test_any_periodic_dipoles_keep_the_chern_number():
    """For any periodic Hermitian d(k), the derivative form integrates to the Chern number of
    the eigenvectors (the identity int(cross + curl) = 0)."""
    rng = np.random.default_rng(11)
    n = 3
    c0, shells = _series(rng, n, 0.3)
    hamiltonian = (c0 + np.diag([-3.0, 0.0, 1.0]), shells)  # the lowest band isolated by 1.6 eV
    dipole_series = [_series(rng, n, 0.5) for _ in range(2)]
    centres = np.zeros((n, 3))
    nk = 30
    grid = 2 * np.pi * np.arange(nk) / nk
    plain_sum = derivative_sum = kubo_sum = 0.0
    for kx in grid:
        for ky in grid:
            k = np.array([kx, ky])
            H, dH = _evaluate(hamiltonian, k)
            d_values = [_evaluate(s, k) for s in dipole_series]
            dipoles = np.zeros((3, n, n), dtype=complex)
            dipoles[0], dipoles[1] = d_values[0][0], d_values[1][0]
            curl = np.zeros((3, n, n), dtype=complex)
            curl[2] = d_values[1][1][0] - d_values[0][1][1]
            energies, U = np.linalg.eigh(H)
            gradient = np.zeros((3, n, n), dtype=complex)
            plain = np.zeros_like(gradient)
            for a in range(2):
                plain[a] = -dH[a]
                gradient[a] = -(dH[a] + 1j * (H @ dipoles[a] - dipoles[a] @ H))
            point = dict(
                energies=energies, vectors=U, dipoles=dipoles, curl=curl, centres=centres
            )  # fmt: skip
            plain_sum += _kubo(point, plain)[0]
            kubo_sum += _kubo(point, gradient)[0]
            derivative_sum += _kubo(point, gradient)[0] + _correction(point)[0]
    norm = 2 * np.pi / nk**2
    assert abs(plain_sum * norm - round(plain_sum * norm)) < 1e-6
    assert abs(derivative_sum * norm - plain_sum * norm) < 1e-8
    assert abs(kubo_sum * norm - plain_sum * norm) > 1e-2


def test_conserved_spin_gives_the_spin_weighted_curvature():
    """Phase 2: J = {S_z, v}/2 with a conserved S_z (two spin blocks): the derivative form of the
    spin Berry curvature is s_n times the exact curvature of the state."""
    model = TruncatedModel(seed=3, n_full=8, n=4, spin_blocks=True)
    s_z = 0.5 * np.diag([1.0, 1.0, -1.0, -1.0]).astype(complex)
    spin = [np.zeros((4, 4), dtype=complex), np.zeros((4, 4), dtype=complex), s_z]
    for k in K_POINTS[:3]:
        point = model.at(k)
        U = point['vectors']
        weights = np.real(np.einsum('in,ij,jn->n', U.conj(), s_z, U))
        assert np.allclose(np.abs(weights), 0.5, atol=1e-10)
        kubo = _kubo(point, point['gradient'], s_z)
        derivative = kubo + _correction(point, 'spin_current', (2, 0, 1), spin)
        assert np.abs(derivative - weights * point['exact']).max() < 1e-8 * max(
            np.abs(point['exact']).max(), 1.0
        )


def test_unit_spin_reduces_to_the_charge_current(model):
    point = model.at(K_POINTS[1])
    identity = [np.eye(3, dtype=complex)] * 3
    charge = _correction(point, delta=0.05)
    spin = _correction(point, 'spin_current', (1, 0, 1), identity, delta=0.05)
    assert np.allclose(charge, spin, atol=1e-13)


def test_regularised_correction_removes_what_the_sum_contains(model):
    """With delta > 0 the correction subtracts the position products with the weights of the
    Kubo sum: Omega^K(delta) + Delta(delta) is the sum without them plus the curl."""
    point = model.at(K_POINTS[0])
    delta = 0.1
    U, E = point['vectors'], point['energies']
    tau = [np.diag(point['centres'][:, a]) for a in range(3)]
    c = [-(U.conj().T @ (point['dipoles'][a] + tau[a]) @ U) for a in range(2)]
    G = [U.conj().T @ point['gradient'][a] @ U for a in range(2)]
    # remove i(E_n - E_m) c_nm from the matrix elements: what is left is the lattice connection
    gap = E[:, None] - E[None, :]
    lattice = [G[a] - 1j * gap * c[a] for a in range(2)]
    weight = gap**2 / (gap**2 + delta**2)
    kubo = berry_curvature(E, G[0], G[1], delta, 1e-16)
    cc = -2 * np.sum(np.imag(c[0] * c[1].T) * weight, axis=1)
    curl = np.real(np.einsum('in,ij,jn->n', U.conj(), point['curl'][2], U))
    assert np.allclose(kubo + _correction(point, delta=delta), kubo - cc + curl, atol=1e-12)
    # and the lattice part with its cross terms is untouched
    cross = berry_curvature(E, lattice[0], lattice[1], delta, 1e-16)
    assert np.abs(cross - (kubo - cc)).max() > 1e-6


def test_window_and_band_limit_act_on_the_rows(model):
    """Delta is the contribution of the space outside the basis: the window sets it to zero above
    the window top and keeps it below; with only the first p states at hand, the others enter at
    weight 1 (exact for delta -> 0, off by delta^2 / (gap^2 + delta^2) otherwise)."""
    point = model.at(K_POINTS[2])
    p = 2
    inside = np.arange(3) < p
    full = _correction(point, delta=0.02)
    windowed = _correction(point, inside=inside, delta=0.02)
    assert windowed[p:] == pytest.approx(0.0)
    assert np.allclose(windowed[:p], full[:p], atol=1e-13)

    def first_states(delta):
        return position_curvature_k(
            'charge_current', (0, 1), point['energies'][:p], point['vectors'][:, :p],
            point['centres'], point['dipoles'], point['curl'], delta, 1e-16,
        )  # fmt: skip

    assert np.allclose(first_states(0.0), _correction(point)[:p], atol=1e-12)
    assert np.abs(first_states(0.02) - full[:p]).max() < 1e-2 * np.abs(full).max()
    assert np.allclose(_correction(point, inside=np.ones(3, bool)), _correction(point))


def test_diagonal_component_and_projector():
    rng = np.random.default_rng(0)
    U = np.linalg.qr(rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)))[0]
    d = np.array([_hermitian(rng, 3, 1.0) for _ in range(3)])
    p, c, curl, product = position_pair_k('charge_current', (1, 1), U, np.zeros((3, 3)), d, d)
    assert not p.any() and not c.any() and not curl.any() and not product.any()
    energies = np.array([-1.0, 0.0, 2.0])
    assert not position_curvature_correction(energies, p, c, curl, 0.05).any()
    with pytest.raises(NotImplementedError, match="dipole_curvature='kubo'"):
        position_pair_k('charge_current', (0, 1), U, np.zeros((3, 3)), d, d, projector=np.eye(3))
    with pytest.raises(ValueError):
        position_pair_k('orbital_current', (2, 0, 1), U, np.zeros((3, 3)), d, d)


@pytest.mark.parametrize(
    'attributes, observable, expected',
    [
        ({'velocity_dipoles': True}, 'charge_current', True),
        ({'velocity_dipoles': True}, 'spin_current', True),
        ({'velocity_dipoles': True}, 'orbital_current', False),
        ({'velocity_dipoles': True, 'dipole_curvature': 'kubo'}, 'charge_current', False),
        ({'velocity_dipoles': False}, 'charge_current', False),
        ({}, 'charge_current', False),
    ],
)
def test_when_the_derivative_form_applies(attributes, observable, expected):
    assert dipole_curvature_applies(attributes, observable) is expected
