"""Projectability: the plain k mean by default; with k_weights the BZ average, so an irreducible wedge gives the full-grid P_n."""

from types import SimpleNamespace

import numpy as np
import pytest

from PAOFLOW.projection.do_projectability import build_Pn, build_Pn_distributed, do_projectability

pytestmark = pytest.mark.unit

NAWF, NBNDS, NSPIN = 3, 5, 1


def _projections(rng, nk):
    """(nbnds, nawf, nk, nspin) with band norms spread between 0 and 1."""
    u = rng.normal(size=(NBNDS, NAWF, nk, NSPIN)) + 1j * rng.normal(size=(NBNDS, NAWF, nk, NSPIN))
    norms = np.sqrt(np.sum(np.abs(u) ** 2, axis=1, keepdims=True))
    return u / norms * rng.uniform(0.2, 1.0, size=(NBNDS, 1, nk, NSPIN))


def test_wedge_with_star_weights_gives_the_full_grid_projectability():
    rng = np.random.default_rng(7)
    stars = np.array([1, 3, 4, 6])  # star sizes of the irreducible points
    wedge = _projections(rng, stars.size)
    full = np.repeat(wedge, stars, axis=2)  # every star member has the same |U|^2
    p_full = build_Pn(NAWF, NBNDS, full.shape[2], NSPIN, full)
    assert np.allclose(p_full, build_Pn(NAWF, NBNDS, stars.size, NSPIN, wedge, weights=stars))
    assert np.allclose(
        p_full, build_Pn(NAWF, NBNDS, stars.size, NSPIN, wedge, weights=2.0 * stars / stars.sum())
    )
    # the unweighted wedge average is not the BZ average
    assert not np.allclose(p_full, build_Pn(NAWF, NBNDS, stars.size, NSPIN, wedge))


def test_uniform_weights_and_fallback_reproduce_the_plain_average():
    rng = np.random.default_rng(11)
    u = _projections(rng, 6)
    plain = np.real(np.sum(np.conj(u) * u, axis=1)).sum(axis=(1, 2)) / 6
    assert np.allclose(build_Pn(NAWF, NBNDS, 6, NSPIN, u), plain)
    assert np.allclose(build_Pn(NAWF, NBNDS, 6, NSPIN, u, weights=np.full(6, 2.0 / 6)), plain)
    wrong_length = np.ones(4)
    assert np.allclose(build_Pn(NAWF, NBNDS, 6, NSPIN, u, weights=wrong_length), plain)


def _controller(u, weights, k_weights=None, eigs=None):
    nk = u.shape[2]
    arrays = {'kpnts_wght': weights}
    attrs = {'nbnds': NBNDS, 'nawf': NAWF, 'nkpnts': nk, 'nspin': NSPIN, 'npool': 1}
    if eigs is not None:
        arrays['my_eigsmat'] = eigs
        attrs.update({'pthr': 0.95, 'shift': 'auto', 'verbose': False})
    if k_weights is not None:
        attrs['projectability_k_weights'] = k_weights
    return SimpleNamespace(
        data_attributes=attrs,
        data_arrays=arrays,
        data_dicts=lambda: (arrays, attrs),
        broadcast_attribute=lambda key: None,
        local_projections=lambda: np.ascontiguousarray(np.moveaxis(u, 2, 0)),
    )


def test_distributed_projectability_uses_the_weights_of_the_local_k_points():
    rng = np.random.default_rng(13)
    weights = np.array([1.0, 3.0, 4.0, 6.0, 12.0])
    u = _projections(rng, weights.size)
    controller = _controller(u, weights)
    weighted = build_Pn(NAWF, NBNDS, weights.size, NSPIN, u, weights=weights)
    plain = build_Pn(NAWF, NBNDS, weights.size, NSPIN, u)
    assert np.allclose(build_Pn_distributed(controller, k_weights=True), weighted)
    # the default is the plain mean over the stored k-points, whatever kpnts_wght holds
    np.testing.assert_array_equal(build_Pn_distributed(controller), plain)
    controller.data_arrays.pop('kpnts_wght')
    assert np.allclose(build_Pn_distributed(controller, k_weights=True), plain)


def test_k_weights_option_sets_the_band_count_and_the_auto_shift():
    # band 1 is well projected only at the heavy k-point: plain mean 0.70, weighted mean 0.96
    nk = 4
    weights = np.array([1.0, 1.0, 1.0, 27.0])
    norms = np.full((NBNDS, nk), 0.2)
    norms[0] = 1.0
    norms[1] = [0.6, 0.6, 0.6, 1.0]
    u = np.zeros((NBNDS, NAWF, nk, NSPIN), dtype=complex)
    u[:, 0, :, 0] = np.sqrt(norms)
    eigs = np.arange(NBNDS, dtype=float)[:, None, None] + np.linspace(0.0, 0.3, nk)[None, :, None]
    plain = _controller(u, weights, eigs=eigs)
    do_projectability(plain)
    assert plain.data_attributes['bnd'] == 1 and plain.data_attributes['shift'] == eigs[1].min()
    weighted = _controller(u, weights, k_weights=True, eigs=eigs)
    do_projectability(weighted)
    assert weighted.data_attributes['bnd'] == 2
    assert weighted.data_attributes['shift'] == eigs[2].min()
