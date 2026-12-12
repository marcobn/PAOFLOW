"""k derivatives of hoppings on the Nyquist planes of even grid axes (GitHub issue #209).

The zero padding of ``interpolated_hamiltonian`` places the Nyquist index ``N/2`` of an even axis at ``+N/2`` and
``-N/2`` with half weight each; ``Rfft`` keeps the single image ``-N/2``. On a grid padded along every axis the
Nyquist planes of the grid carry no hopping, but where the derivatives are taken on an unpadded even axis (the DFT
grid, or ``nfft_i = nk_i``) the single image gave ``dH/dk`` an anti-Hermitian error and a spurious mixed curvature.
The derivatives now use the image averages: the same interpolant differentiated on the unpadded 4^3 grid and on the
padded 8^3 grid must agree at the common k-points.
"""

from __future__ import annotations

import contextlib
import io
import itertools

import numpy as np
import pytest

from PAOFLOW.hamiltonian.do_d2Hd2k import IJ_PAIRS
from PAOFLOW.models.models import HoppingModel
from PAOFLOW.utils.get_R_grid_fft import nyquist_averaged_product, nyquist_averaged_vectors

pytestmark = pytest.mark.unit

FCC = np.array([[-0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [-0.5, 0.5, 0.0]])


def _paoflow(model, tmp_path):
    from PAOFLOW import PAOFLOW

    with contextlib.redirect_stdout(io.StringIO()):
        return PAOFLOW.PAOFLOW(model=model, outputdir=str(tmp_path), verbose=False)


def _derivatives(p, hrs, nfft):
    """Interpolate ``hrs`` (on a 4^3 grid) to ``nfft``^3 and differentiate there."""
    arrays, attributes = p.data_controller.data_dicts()
    arrays['HRs'] = hrs
    attributes.update(nk1=4, nk2=4, nk3=4, nkpnts=64)
    with contextlib.redirect_stdout(io.StringIO()):
        p.interpolated_hamiltonian(nfft1=nfft, nfft2=nfft, nfft3=nfft)
        p.pao_eigh()
        p.gradient_and_momenta(band_curvature=True)
    return arrays, attributes


def test_image_averages_of_the_grid_vectors():
    """Brute-force averages over the +-N/2 images of every Nyquist coordinate (skew lattice, even/odd/2-point axes)."""
    grid = np.array([4, 3, 2])
    mean, parts = nyquist_averaged_vectors(grid, FCC)
    index = np.stack(np.meshgrid(*[np.arange(n) for n in grid], indexing='ij'), axis=-1)
    folded = np.where(index >= (grid + 1) // 2, index - grid, index)
    np.testing.assert_allclose(
        mean + parts.sum(axis=0), folded @ FCC, atol=1e-15
    )  # R = mean + Nyquist parts
    for point in itertools.product(*[range(n) for n in grid]):
        n = folded[point]
        choices = [
            [n[a], -n[a]] if (grid[a] % 2 == 0 and point[a] == grid[a] // 2) else [n[a]]
            for a in range(3)
        ]
        images = np.array([np.array(c) @ FCC for c in itertools.product(*choices)])
        np.testing.assert_allclose(mean[point], images.mean(axis=0), atol=1e-15)
        for i, j in itertools.product(range(3), repeat=2):
            assert nyquist_averaged_product(mean, parts, i, j)[point] == pytest.approx(
                np.mean(images[:, i] * images[:, j]), abs=1e-15
            )


@pytest.mark.parametrize('nfft', [4, 8])
def test_curvature_of_a_dispersion_on_the_nyquist_corner(tmp_path, nfft):
    """The reporter's case, E = 2 cos(2 kx a) cos(2 ky a): its zero-padded interpolant is E itself, so the analytic
    derivatives are exact on the unpadded 4^3 grid (mixed curvature 0, was +-28.57 eV bohr^2) and on 8^3."""
    p = _paoflow({'label': 'cubium', 't': 1.0}, tmp_path)
    k4 = 2 * np.pi * np.arange(4) / 4
    energy = 2 * np.cos(2 * k4)[:, None, None] * np.cos(2 * k4)[None, :, None] * np.ones((1, 1, 4))
    p.data_controller.data_arrays['Dnm'] = np.zeros((1, 1, 3))
    arrays, attributes = _derivatives(p, np.fft.ifftn(energy).reshape(1, 1, 4, 4, 4, 1), nfft)
    a = attributes['alat']
    k = 2 * np.pi * np.arange(nfft) / nfft
    ones = np.ones((1, 1, nfft))
    expected = {
        (0, 0): -8 * a**2 * np.cos(2 * k)[:, None, None] * np.cos(2 * k)[None, :, None] * ones,
        (0, 1): 8 * a**2 * np.sin(2 * k)[:, None, None] * np.sin(2 * k)[None, :, None] * ones,
    }
    expected[(1, 1)] = expected[(0, 0)]
    pairs = [tuple(int(v) for v in pair) for pair in IJ_PAIRS]
    for pair, values in expected.items():
        np.testing.assert_allclose(
            arrays['d2Ed2k'][pairs.index(pair), :, 0, 0], values.ravel(), atol=1e-10
        )


def test_unpadded_and_padded_grids_give_the_same_derivatives(tmp_path):
    """Two orbitals on an fcc lattice, a random Hermitian H(k) on 4^3 (every Nyquist plane occupied), orbital centres
    on two sites (Dnm terms): the derivatives on 4^3 equal those of the padded 8^3 grid at the common k-points."""
    rng = np.random.default_rng(209)
    raw = rng.normal(size=(4, 4, 4, 2, 2)) + 1j * rng.normal(size=(4, 4, 4, 2, 2))
    hks = 0.15 * (raw + np.conj(np.swapaxes(raw, -1, -2))) + np.diag([-2.0, 2.0])
    hrs = np.moveaxis(np.fft.ifftn(hks, axes=(0, 1, 2)), (3, 4), (0, 1))[..., None]
    model = HoppingModel(
        'two sites', ((0, 0, (0, 0, 0), -2.0), (1, 1, (0, 0, 0), 2.0)), 2, FCC, 6.0,
        np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]]), 2.0, (4, 4, 4),
    )  # fmt: skip
    results = {}
    for nfft in (4, 8):
        p = _paoflow(model, tmp_path / str(nfft))
        assert np.abs(p.data_controller.data_arrays['Dnm']).max() > 0.0
        arrays, _ = _derivatives(p, hrs.copy(), nfft)
        results[nfft] = (
            np.asarray(arrays['d2Ed2k']),
            np.abs(np.asarray(arrays['pksp'])),
            np.asarray(arrays['dHksp']),  # (nk, 3, nawf, nawf, nspin), orbital basis
        )
    common = np.array(
        [2 * i * 64 + 2 * j * 8 + 2 * k for i, j, k in itertools.product(range(4), repeat=3)]
    )
    curvature4, velocity4, dh4 = results[4]
    curvature8, velocity8, dh8 = results[8]
    np.testing.assert_allclose(
        curvature4, curvature8[:, common], atol=1e-9 * np.abs(curvature8).max()
    )
    np.testing.assert_allclose(velocity4, velocity8[common], atol=1e-10 * velocity8.max())
    np.testing.assert_allclose(dh4, dh8[common], atol=1e-10 * np.abs(dh8).max())
    # dH/dk is Hermitian on the unpadded grid (the single image gave it an anti-Hermitian part)
    assert np.abs(dh4 - np.conj(np.swapaxes(dh4, 2, 3))).max() < 1e-10 * np.abs(dh4).max()
