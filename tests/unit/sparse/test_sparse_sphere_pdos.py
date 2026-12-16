"""``dos(pdos_method='sphere')`` in the dense and sparse pipelines, on the Si fixture.

The two-centre overlap of the Si fixture is not positive definite (its unbound 3D shell reaches
37 bohr; see ``test_sparse_sphere_orbital_operator.py``), so the weights of the states inside the
spheres are replaced in both pipelines by a synthetic partition: the Löwdin weights summed over
the orbitals of each atom and ``l``, times a periodic function of k on the second atom. The
kernel is tested in ``tests/unit/hamiltonian/test_sphere_pdos_weights.py``. Here: the k-points
and eigenvectors each pipeline passes, the band range, the smearing, the normalization, the
files and the electrons printed in the spheres.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest

DATA = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'data', 'silicon'))
L_MAX = 2
DOS_ARGS = dict(emin=-6.0, emax=4.0, ne=201, pdos_method='sphere', l_max=L_MAX)


def _k_factor(data_controller, kgrid_2pi_alat):
    """A periodic function of k: 1 + 0.4 cos(2 pi k1) in crystal coordinates."""
    crystal = np.asarray(data_controller.data_arrays['a_vectors'], dtype=float) @ np.asarray(
        kgrid_2pi_alat, dtype=float
    )
    return 1.0 + 0.4 * np.cos(2.0 * np.pi * crystal[0])


def _synthetic_weights(data_controller, kgrid_2pi_alat, eigenvectors, setup):
    weights = np.abs(np.asarray(eigenvectors)) ** 2
    n_l = setup.expansions.l_max + 1
    out = np.zeros((weights.shape[0], len(setup.pao_catalog.sites) * n_l, weights.shape[2]))
    for s, site in enumerate(setup.pao_catalog.sites):
        for orbital in site.orbitals:
            out[:, s * n_l + orbital.l] += weights[:, orbital.basis_index]
    out[:, n_l : 2 * n_l] *= _k_factor(data_controller, kgrid_2pi_alat)[:, None, None]
    return out


def _fake_setup(data_controller, *, radii=None, l_max=4, caller=''):
    from PAOFLOW.hamiltonian.nonlocal_velocity import load_pao_orbitals

    catalog = load_pao_orbitals(data_controller)
    radii = np.full(len(catalog.sites), 2.2)
    return SimpleNamespace(
        pao_catalog=catalog,
        expansions=SimpleNamespace(l_max=l_max, nawf=catalog.total_nlm, radii=radii),
    )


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
def charges():
    """What ``report_sphere_charges`` returns in each sphere PDOS of :func:`runs`."""
    return []


@pytest.fixture(scope='module')
def runs(tmp_path_factory, charges):
    import PAOFLOW.hamiltonian.sphere_angular_momentum as operator_module
    import PAOFLOW.spectrum.sphere_pdos as module

    report = module.report_sphere_charges

    def record(*args, **kwargs):
        charges.append(report(*args, **kwargs))
        return charges[-1]

    mp = pytest.MonkeyPatch()
    mp.setattr(module, 'sphere_weights_on_grid', _synthetic_weights)
    mp.setattr(module, 'report_sphere_charges', record)
    mp.setattr(operator_module, 'build_sphere_operator_setup', _fake_setup)
    mp.chdir(DATA)
    out = tmp_path_factory.mktemp('si_sphere_pdos')
    dense = _driver(str(out / 'dense'), False)
    dense.dos(**DOS_ARGS)
    dense.dos(do_dos=False, emin=-6.0, emax=4.0, ne=201)  # the atomic PDOS
    sparse = _driver(str(out / 'sparse'), True)
    sparse.dos(**DOS_ARGS)
    sparse.dos(do_dos=False, emin=-6.0, emax=4.0, ne=201)  # the atomic PDOS
    yield dense, sparse, out
    mp.undo()


def _channels():
    return ['Si%d_%s' % (atom, 'spd'[l]) for atom in (1, 2) for l in range(L_MAX + 1)]


def _load(folder, name):
    return np.loadtxt(folder / name)


def test_files_and_normalization(runs):
    """Channels plus interstitial add up to the DOS; the sum file is the sum of the channels."""
    _, _, out = runs
    folder = out / 'dense'
    channels = [_load(folder, f'{c}_sphere_pdosdk_0.dat') for c in _channels()]
    interstitial = _load(folder, 'interstitial_sphere_pdosdk_0.dat')
    total = _load(folder, 'sphere_pdosdk_sum_0.dat')
    dos = _load(folder, 'dosdk_0.dat')
    np.testing.assert_allclose(channels[0][:, 0], dos[:, 0])
    in_spheres = np.sum([c[:, 1] for c in channels], axis=0)
    np.testing.assert_allclose(total[:, 1], in_spheres, atol=1e-6 * in_spheres.max())
    np.testing.assert_allclose(
        in_spheres + interstitial[:, 1], dos[:, 1], atol=1e-6 * dos[:, 1].max()
    )
    assert np.abs(interstitial[:, 1]).max() > 1e-3  # the k factor of the second atom


def test_first_atom_is_the_atomic_pdos_by_l(runs):
    """Without the k factor the synthetic channels are the atomic PDOS summed over m and shells
    (below the bands above ``bnd``, which the atomic PDOS keeps and the sphere PDOS does not)."""
    dense, _, out = runs
    folder = out / 'dense'
    attributes = dense.data_controller.data_attributes
    top = dense.data_controller.data_arrays['E_k'][:, attributes['bnd'], 0].min() - 0.5
    atomic = sorted(os.listdir(folder))
    for l, letter in enumerate('spd'):
        sphere = _load(folder, f'Si1_{letter}_sphere_pdosdk_0.dat')
        names = [n for n in atomic if n.startswith('Si1_') and n.endswith('_pdosdk_0.dat')]
        names = [n for n in names if 'sphere' not in n and n.split('_')[1][1] == letter]
        assert names, letter
        reference = np.sum([_load(folder, n)[:, 1] for n in names], axis=0)
        below = sphere[:, 0] < top
        assert below.sum() > 50
        np.testing.assert_allclose(
            sphere[below, 1], reference[below], atol=1e-8 * max(reference.max(), 1.0)
        )


# Measured: 9e-8 of the largest value (16 Dec 2026). The synthetic weights sum over the orbitals of
# each atom and l, so the rotations inside the degenerate groups, which differ between the
# pipelines, cancel; the zero widths at Gamma take the grid spacing in both.
PARITY_TOLERANCE = 1.0e-6


def test_dense_and_sparse(runs):
    _, _, out = runs
    for name in [f'{c}_sphere_pdosdk_0.dat' for c in _channels()] + [
        'interstitial_sphere_pdosdk_0.dat',
        'sphere_pdosdk_sum_0.dat',
    ]:
        a, b = _load(out / 'dense', name), _load(out / 'sparse', name)
        np.testing.assert_allclose(a[:, 0], b[:, 0])
        scale = max(np.abs(a[:, 1]).max(), 1e-3)
        assert np.abs(a[:, 1] - b[:, 1]).max() < PARITY_TOLERANCE * scale, name


def _shell_sums(folder):
    """The atomic PDOS summed over m within every shell of every atom (``Si1_3p``, ...)."""
    sums = {}
    for name in sorted(os.listdir(folder)):
        if not name.endswith('_pdosdk_0.dat') or 'sphere' in name or name.startswith('pdosdk'):
            continue
        atom, orbital = name.split('_')[:2]
        key = '%s_%s' % (atom, orbital[:2])
        sums[key] = sums.get(key, 0.0) + np.loadtxt(folder / name)[:, 1]
    return sums


def test_atomic_pdos_dense_and_sparse(runs):
    """The sparse atomic PDOS takes the zero widths of Gamma as the dense one (resolvable_widths).

    Compared per shell: inside the degenerate groups of Gamma the split among m depends on the
    eigensolver's basis, in the dense and in the sparse pipeline alike (p_x, p_y, p_z of the dense
    run differ by 37% at the valence top). Measured after the fix: 9e-8 of the largest value; before
    it the sparse files had spikes up to 130 times the dense values.
    """
    _, _, out = runs
    dense, sparse = _shell_sums(out / 'dense'), _shell_sums(out / 'sparse')
    assert sorted(dense) == sorted(sparse) and len(dense) == 6
    for key in dense:
        scale = max(np.abs(dense[key]).max(), 1e-3)
        assert np.abs(dense[key] - sparse[key]).max() < PARITY_TOLERANCE * scale, key
    a, b = _load(out / 'dense', 'pdosdk_sum_0.dat'), _load(out / 'sparse', 'pdosdk_sum_0.dat')
    assert np.abs(a[:, 1] - b[:, 1]).max() < PARITY_TOLERANCE * a[:, 1].max()


def test_unknown_method_raises(runs):
    dense, sparse, _ = runs
    for p in (dense, sparse):
        with pytest.raises(ValueError, match='pdos_method must be one of'):
            p.dos(pdos_method='mulliken')


def test_sphere_charges_dense_and_sparse(runs, charges):
    """The electrons printed by both pipelines agree; with the interstitial they make ``nelec``."""
    dense, _, _ = runs
    assert len(charges) == 2  # the dense and the sparse sphere PDOS
    nelec = float(dense.data_controller.data_attributes['nelec'])
    for result in charges:
        assert result['labels'] == ['Si1', 'Si2']
        assert result['channels'].shape == (2, L_MAX + 1)
        np.testing.assert_allclose(result['radii'], 2.2)
        assert result['total'] == pytest.approx(nelec, abs=1e-6)
        assert result['total'] == pytest.approx(result['channels'].sum() + result['interstitial'])
    np.testing.assert_allclose(charges[1]['channels'], charges[0]['channels'], atol=1e-6)
    assert charges[1]['interstitial'] == pytest.approx(charges[0]['interstitial'], abs=1e-6)
