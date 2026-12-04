"""G-vector selection of a VASP k-point when vasprun.xml rounds the lattice.

vasprun.xml prints the lattice and the k-points to 8 digits; a G-vector within ~1e-4 eV of ENCUT
can then fall on the other side of the cutoff, and the count no longer matches the WAVECAR.
``calc_gvec_VASP`` then redoes the selection with the full-precision lattice and k-point of the
WAVECAR header.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from PAOFLOW.projection.do_atwfc_proj import calc_gvec_VASP

pytestmark = pytest.mark.unit

LATTICE_BOHR = np.array([[7.1, 0.3, -0.2], [-1.4, 6.6, 0.5], [0.4, 0.9, 8.3]])
K_REDUCED = np.array([[0.123, 0.25, 0.4]])
ROUNDING = 1.0 + 1e-7  # relative error of the vasprun.xml lattice


def _kinetic_energies(lattice: np.ndarray, ngrid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """|k + G|^2 (Ry) on the FFT grid of calc_gvec_VASP, with the grid of Miller indices."""
    axes = [np.arange(n) for n in ngrid]
    for axis, n in zip(axes, ngrid):
        axis[n // 2 + 1 :] -= n
    gz, gy, gx = np.array(np.meshgrid(*axes[::-1], indexing='ij')).reshape((3, -1))
    miller = np.array([gx, gy, gz], dtype=float).T
    reciprocal = np.linalg.inv(lattice).T
    kvec = K_REDUCED[0] @ reciprocal
    return (2 * np.pi * np.linalg.norm(miller @ reciprocal + kvec, axis=1)) ** 2, miller


def _controller(noncollinear: bool, with_wavecar_header: bool) -> SimpleNamespace:
    target_energy = 6.0  # Ry
    cutoff_index = np.ceil(
        np.sqrt(target_energy) / (2 * np.pi / np.linalg.norm(LATTICE_BOHR, axis=1))
    )
    ngrid = np.array(2 * cutoff_index + 3, dtype=int)
    energies, _ = _kinetic_energies(LATTICE_BOHR, ngrid)
    # ENCUT just above one G-vector: inside with the exact lattice, outside with the rounded one
    boundary = energies[np.argmin(np.abs(energies - target_energy))]
    ecut = boundary * (1.0 + 0.5 * (ROUNDING**2 - 1.0))
    count = int(np.sum(energies < ecut))
    rounded_lattice = LATTICE_BOHR / ROUNDING  # shorter cell: |k + G|^2 grows
    assert np.sum(_kinetic_energies(rounded_lattice, ngrid)[0] < ecut) < count

    reciprocal = np.linalg.inv(rounded_lattice).T
    arrays = {
        'kpnts': K_REDUCED @ reciprocal,
        'b_vectors': reciprocal,
        'ngrid': ngrid,
        'nplws': np.array([2 * count if noncollinear else count]),
    }
    if with_wavecar_header:
        arrays['a_vectors_wavecar'] = LATTICE_BOHR
        arrays['kred_wavecar'] = K_REDUCED
    attributes = {'ecutwfc': ecut, 'dftSO': noncollinear}
    return SimpleNamespace(data_dicts=lambda: (arrays, attributes), ecut=ecut, count=count)


@pytest.mark.parametrize('noncollinear', [False, True])
def test_wavecar_lattice_recovers_the_plane_wave_count(noncollinear):
    controller = _controller(noncollinear, with_wavecar_header=True)
    gvectors = calc_gvec_VASP(controller, 0)
    assert gvectors.shape == (controller.count, 3)
    arrays, _ = controller.data_dicts()
    energies, miller = _kinetic_energies(LATTICE_BOHR, arrays['ngrid'])
    np.testing.assert_array_equal(gvectors, miller[energies < controller.ecut].astype(int))


def test_rounded_lattice_alone_fails_the_count_check():
    with pytest.raises(ValueError, match='NOT consistent'):
        calc_gvec_VASP(_controller(False, with_wavecar_header=False), 0)
