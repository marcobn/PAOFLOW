"""Synthetic Fermi surfaces, SKEAF tables and images with known answers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import pandas as pd
import pytest

from PAOFLOW.agentic.qo_analysis.skeaf_output import AREA_TO_KILOTESLA, RYDBERG_IN_EV
from PAOFLOW.pyskeaf.io_bxsf import BXSFData, write_bxsf

BOHR_ANG = 0.529177209
# reciprocal vectors of 1 A^-1 (with 2 pi) along x, y, z
RECIP_AU = np.eye(3) * BOHR_ANG / (2.0 * np.pi)


def write_band(path: Path, energies: np.ndarray, recip_au: np.ndarray = RECIP_AU) -> Path:
    """Write one band (general grid, periodic end points included) with PAOFLOW's writer."""
    nx, ny, nz = energies.shape
    data = BXSFData(filename=str(path), fermi_energy=0.0, nx=nx, ny=ny, nz=nz, recip_au=recip_au,
                    recip_ang=2.0 * np.pi * recip_au / BOHR_ANG, energies=energies)  # fmt: skip
    write_bxsf(path, data)
    return path


def fractional_grid(points: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    axis = np.linspace(0.0, 1.0, points)
    return np.meshgrid(axis, axis, axis, indexing='ij')


def tight_binding(points: int, offset: float) -> np.ndarray:
    """-(cos 2pi f1 + cos 2pi f2 + cos 2pi f3) + offset (periodic, smooth)."""
    f1, f2, f3 = fractional_grid(points)
    return -(np.cos(2 * np.pi * f1) + np.cos(2 * np.pi * f2) + np.cos(2 * np.pi * f3)) + offset


def sphere(points: int, centre: tuple[float, float, float], radius: float) -> np.ndarray:
    """|k - k0|^2 - r^2 with k in A^-1 (reciprocal vectors of 1 A^-1)."""
    f1, f2, f3 = fractional_grid(points)
    return (f1 - centre[0]) ** 2 + (f2 - centre[1]) ** 2 + (f3 - centre[2]) ** 2 - radius**2


def periodic_sphere(points: int, centre: tuple[float, float, float], radius: float) -> np.ndarray:
    """|k - k0|^2 - r^2 with the minimum-image distance (periodic; kink at the antipode of k0)."""
    grids = fractional_grid(points)
    return sum(((f - c + 0.5) % 1.0 - 0.5) ** 2 for f, c in zip(grids, centre)) - radius**2


@pytest.fixture
def pocket_bands(tmp_path: Path) -> Path:
    """Bands 1, 2 (Kramers pair: electron pocket at Gamma), 3 (hole pocket at the corner), 4 (empty)."""
    folder = tmp_path / 'bands'
    folder.mkdir()
    electron = tight_binding(17, 2.0)
    write_band(folder / 'Fermi_surf_band_1.bxsf', electron)
    write_band(folder / 'Fermi_surf_band_2.bxsf', electron + 1e-6)
    write_band(folder / 'Fermi_surf_band_3.bxsf', tight_binding(17, -2.0))
    write_band(folder / 'Fermi_surf_band_4.bxsf', tight_binding(17, 5.0))
    return folder


@pytest.fixture
def two_spheres(tmp_path: Path) -> tuple[Path, float]:
    """Two spherical pockets (bands 1 and 2) separated by a known k-space gap (A^-1)."""
    folder = tmp_path / 'spheres'
    folder.mkdir()
    radius, gap = 0.135, 0.03
    shift = radius + gap / 2
    write_band(folder / 'Fermi_surf_band_1.bxsf', sphere(25, (0.5 - shift, 0.5, 0.5), radius))
    write_band(folder / 'Fermi_surf_band_2.bxsf', sphere(25, (0.5 + shift, 0.5, 0.5), radius))
    return folder, gap


@pytest.fixture
def two_spheres_across_boundary(tmp_path: Path) -> tuple[Path, float]:
    """Two spherical pockets facing each other across the zone boundary x = 0, known gap (A^-1)."""
    folder = tmp_path / 'spheres_boundary'
    folder.mkdir()
    radius, gap = 0.135, 0.03
    shift = radius + gap / 2
    write_band(folder / 'Fermi_surf_band_1.bxsf', periodic_sphere(25, (shift, 0.5, 0.5), radius))
    write_band(
        folder / 'Fermi_surf_band_2.bxsf', periodic_sphere(25, (1.0 - shift, 0.5, 0.5), radius)
    )
    return folder, gap


def write_frequency_file(path: Path, rows: list[tuple]) -> Path:
    """Write a qo_EF_*_freqvsangle_*.out file; rows = (az, pol, F_kT, m*, curv, type, copies)."""
    header = (' Azimuthal(deg) ,    Polar(deg)  ,      Freq(kT)    ,     mstar(me)    ,     Curv(kTA2)   ,'
              '   Type(+e-h) ,   NumOrbCopy \n')  # fmt: skip
    body = ''.join(
        f'{a:16.6f},{p:16.6f},{f:18.6E},{m:18.6E},{c:18.6E},{t:14.3f},{n:14d}\n'
        for a, p, f, m, c, t, n in rows
    )
    path.write_text(header + body)
    return path


@pytest.fixture
def frequency_run(tmp_path: Path) -> Path:
    """Two bands over a 3-angle polar sweep at azimuthal 30, with a wall artefact (2 copies)."""
    folder = tmp_path / 'run'
    folder.mkdir()
    rows_band1, rows_band2 = [], []
    for polar in (0.0, 45.0, 90.0):
        rows_band1.append((30.0, polar, 0.5 + polar / 1000, 0.5, -100.0, -1.0, 150))
        rows_band1.append((30.0, polar, 0.5 + polar / 1000 + 1e-5, 0.5, -100.0, -1.0, 140))
        rows_band1.append((30.0, polar, 0.123, 0.2, -50.0, -1.0, 2))
        rows_band2.append((30.0, polar, 1.2, 1.1, 300.0, 1.0, 200))
    write_frequency_file(folder / 'qo_EF_0_freqvsangle_1.out', rows_band1)
    write_frequency_file(folder / 'qo_EF_0_freqvsangle_2.out', rows_band2)
    (folder / 'qo_EF_0_freqvsangle_3.out').write_text('')
    return folder


# --------------------------------------------------------------------------- FFT-vs-angle images
#: Calibration of the images of :func:`draw_fft_map` for ``digitize_fft_map``.
MAP_CALIBRATION = dict(frequency_axis='x', frequency_pixels=(100, 700), frequency_values=(10.0, 10000.0),
                       angle_pixels=(280, 100), angle_values=(0.0, 90.0), data_pixel_range=(100, 700),
                       colorbar=dict(x=800, y0=300, y1=20, vmax=1.0))  # fmt: skip


def draw_fft_map(path: Path, peaks_by_angle: dict[float, list[float]], width: float = 3.0) -> Path:
    """Draw an FFT-vs-angle map: Gaussian peaks of ``width`` pixels in the ``jet`` colour map.

    F on x (log, 10 T at x = 100, 10 kT at x = 700), angle on y (0 deg at y = 280, 90 deg at
    y = 100), colour bar in column 800 (value 0 at y = 300, vmax = 1 at y = 20): see
    :data:`MAP_CALIBRATION`.
    """
    import matplotlib
    from PIL import Image

    cmap = matplotlib.colormaps['jet']
    image = np.zeros((320, 820, 3), np.uint8)
    rows = np.arange(20, 301)
    image[rows, 795:806] = (np.array([cmap((300 - y) / 280)[:3] for y in rows]) * 255).astype(
        np.uint8
    )[:, None, :]
    background = (np.array(cmap(0.0)[:3]) * 255).astype(np.uint8)
    image[90:300, 100:701] = background
    for angle, frequencies in peaks_by_angle.items():
        row = int(round(280 - 2 * angle))
        x = np.arange(100, 701)
        value = np.zeros(x.size)
        for f in frequencies:
            centre = 100 + 600 * (np.log10(f) - 1) / 3
            value = np.maximum(value, 0.8 * np.exp(-0.5 * ((x - centre) / width) ** 2))
        colours = (np.array([cmap(v)[:3] for v in value]) * 255).astype(np.uint8)
        image[row - 4 : row + 5, 100:701] = colours[None, :, :]
    Image.fromarray(image).save(path)
    return path


@pytest.fixture
def fft_map() -> Callable[..., Path]:
    """:func:`draw_fft_map`, for the tests of the digitiser."""
    return draw_fft_map


# --------------------------------------------------------------------------- model metal
HBAR2_OVER_2ME = 3.80998212  # hbar^2 / 2 m_e (eV A^2)


def field_direction(polar: float, azimuthal: float = 0.0) -> np.ndarray:
    """Unit vector of the field at ``polar`` from z and ``azimuthal`` from x (deg)."""
    theta, phi = np.radians(polar), np.radians(azimuthal)
    return np.array([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)])


@dataclass(frozen=True)
class Pocket:
    """Parabolic pocket ``E = E_edge + tau (hbar^2 / 2) sum_i k_i^2 / m_i`` (tau = +1 electron, -1 hole).

    Its Fermi surface is an ellipsoid, and for a field along ``n`` the only extremal orbit is the
    central section: cyclotron mass ``m_c = sqrt(det M / n.M.n)`` and frequency
    ``F = (hbar / 2 pi e) pi m_c depth / (hbar^2 / 2 m_e)``, i.e. 8.638 T/meV x m_c x depth,
    linear in the depth ``|E_F - E_edge|`` (the Onsager slope holds exactly).

    The reference (scalar-relativistic) run has the depth divided by ``1 + reference_shift_pct / 100``
    and the same masses; the measured masses are the band masses times ``mass_enhancement``.
    """

    label: str
    carrier: str
    masses: tuple[float, float, float]
    depth_meV: float
    bands: tuple[int, int]
    reference_band: int
    reference_shift_pct: float
    mass_enhancement: float

    def depth(self, fermi_shift_meV: float = 0.0, reference: bool = False) -> float:
        """``|E_F - E_edge|`` in meV with E_F moved by ``fermi_shift_meV``."""
        depth = (
            self.depth_meV / (1.0 + self.reference_shift_pct / 100.0)
            if reference
            else self.depth_meV
        )
        return depth + (fermi_shift_meV if self.carrier == 'e' else -fermi_shift_meV)

    def cyclotron_mass(self, polar: float, azimuthal: float = 0.0) -> float:
        """Band cyclotron mass (m_e) of the central orbit."""
        n, masses = field_direction(polar, azimuthal), np.asarray(self.masses)
        return float(np.sqrt(np.prod(masses) / np.sum(n**2 * masses)))

    def frequency(self, polar: float, azimuthal: float = 0.0, fermi_shift_meV: float = 0.0,
                  reference: bool = False) -> float:  # fmt: skip
        """Frequency (T) of the central orbit."""
        area = (
            np.pi * self.cyclotron_mass(polar, azimuthal) * self.depth(fermi_shift_meV, reference)
        )
        return float(AREA_TO_KILOTESLA * area / HBAR2_OVER_2ME)  # meV -> eV and kT -> T cancel

    def semi_axes(self) -> np.ndarray:
        """Semi-axes (A^-1) of the Fermi surface along x, y, z."""
        return np.sqrt(1e-3 * self.depth_meV * np.asarray(self.masses) / HBAR2_OVER_2ME)

    def energies(self, points: int, centre: tuple[float, float, float]) -> np.ndarray:
        """``E - E_F`` (Ry) on a general grid of reciprocal vectors of 1 A^-1 (minimum image)."""
        grids = fractional_grid(points)
        kinetic = HBAR2_OVER_2ME * sum(((f - c + 0.5) % 1.0 - 0.5) ** 2 / m
                                       for f, c, m in zip(grids, centre, self.masses))  # fmt: skip
        depth = 1e-3 * self.depth_meV
        return (kinetic - depth if self.carrier == 'e' else depth - kinetic) / RYDBERG_IN_EV


#: alpha (electrons, prolate) and beta (holes, oblate) face each other across a gap of 0.015 A^-1
#: along x (B0 = 23 T); gamma (electrons, sphere) sits at the zone corner, far from both.
MODEL_POCKETS = (
    Pocket('alpha', 'e', (0.4, 0.4, 1.6), 120.0, (1, 2), 1, 5.0, 1.3),
    Pocket('beta', 'h', (1.0, 1.0, 0.7), 150.0, (3, 4), 2, -2.0, 1.6),
    Pocket('gamma', 'e', (0.3, 0.3, 0.3), 100.0, (5, 6), 3, 0.0, 1.1),
)
MODEL_GAP = 0.015
MODEL_POLAR = np.arange(0.0, 90.1, 5.0)  # calculated rotation: field from [001] to [100]
MODEL_MEASURED = [0, 15, 30, 45, 60, 75, 90]
MODEL_DIRECTIONS = [
    dict(label='[001]', hkl=[0, 0, 1], azimuthal=0.0, polar=0.0),
    dict(label='[101]', hkl=[1, 0, 1], azimuthal=0.0, polar=45.0),
    dict(label='[100]', hkl=[1, 0, 0], azimuthal=0.0, polar=90.0),
]


def _orbit_rows(
    pocket: Pocket, fermi_shift_meV: float = 0.0, reference: bool = False
) -> list[tuple]:
    """Frequency-file rows of one pocket over the calculated rotation (200 supercell copies)."""
    tau = 1.0 if pocket.carrier == 'e' else -1.0
    return [(0.0, polar, 1e-3 * pocket.frequency(polar, 0.0, fermi_shift_meV, reference),
             tau * pocket.cyclotron_mass(polar), -100.0, tau, 200) for polar in MODEL_POLAR]  # fmt: skip


@pytest.fixture(scope='module')
def model_metal(tmp_path_factory) -> SimpleNamespace:
    """A model metal with its calculations and a synthetic experiment, every answer analytic.

    ``main``: SOC-like run (Kramers pairs 1-2, 3-4, 5-6; frequency files and BXSF; a wall artefact
    with 3 copies in band 1). ``reference``: scalar-relativistic run (bands 1-3, frequencies shifted
    by ``reference_shift_pct``). ``fermi_scan``: the reference run at E_F - 5, E_F, E_F + 5 meV.
    Experiment at :data:`MODEL_MEASURED`: ``lk_table`` (the three directions, enhanced masses),
    ``fft_map`` (the significant peaks) and ``sweep_peaks``: significant peaks (rel_mag 1, 0.6,
    0.4) and weak ones (0.05) with a known origin, ``2 F_gamma`` at every angle, ``alpha + beta``
    (sheets in contact) at 0, 30, 60, 90 deg, ``alpha + gamma`` (no contact) at 15, 45, 75 deg, and
    three peaks that are no combination.
    """
    root = tmp_path_factory.mktemp('model_metal')
    main, reference, scan = root / 'soc', root / 'sr', root / 'sr_fermi_scan'
    for folder in (main, reference, scan):
        folder.mkdir()
    alpha, beta, gamma = MODEL_POCKETS
    centres = {
        'alpha': (0.5 - MODEL_GAP / 2 - alpha.semi_axes()[0], 0.5, 0.5),
        'beta': (0.5 + MODEL_GAP / 2 + beta.semi_axes()[0], 0.5, 0.5),
        'gamma': (0.0, 0.0, 0.0),
    }
    for pocket in MODEL_POCKETS:
        rows = _orbit_rows(pocket)
        energies = pocket.energies(33, centres[pocket.label])
        for member, band in enumerate(pocket.bands):
            artefacts = (
                [(0.0, p, 0.037, 0.2, -50.0, 1.0, 3) for p in MODEL_POLAR] if band == 1 else []
            )
            write_frequency_file(main / f'qo_EF_0_freqvsangle_{band}.out', rows + artefacts)
            write_band(main / f'Fermi_surf_band_{band}.bxsf', energies + 1e-6 * member)
        write_frequency_file(reference / f'qo_EF_0_freqvsangle_{pocket.reference_band}.out',
                             _orbit_rows(pocket, reference=True))  # fmt: skip
        for token, shift in (('-0.005', -5.0), ('0', 0.0), ('0.005', 5.0)):
            write_frequency_file(scan / f'qo_EF_{token}_freqvsangle_{pocket.reference_band}.out',
                                 _orbit_rows(pocket, shift, reference=True))  # fmt: skip

    def at(pocket: Pocket, angle: float) -> float:
        return pocket.frequency(angle)

    peaks, weak = [], dict(harmonic=0, contact=0, no_contact=0, unexplained=0)
    for angle in MODEL_MEASURED:
        peaks += [(angle, at(p, angle), m) for p, m in zip(MODEL_POCKETS, (1.0, 0.6, 0.4))]
        peaks.append((angle, 2 * at(gamma, angle), 0.05))
        weak['harmonic'] += 1
        if angle % 30 == 0:
            peaks.append((angle, at(alpha, angle) + at(beta, angle), 0.05))
            weak['contact'] += 1
        else:
            peaks.append((angle, at(alpha, angle) + at(gamma, angle), 0.05))
            weak['no_contact'] += 1
    for angle, frequency in ((0, 1900.0), (45, 2150.0), (90, 3100.0)):
        peaks.append((angle, frequency, 0.05))
        weak['unexplained'] += 1
    sweep_peaks = root / 'sweep_peaks.csv'
    pd.DataFrame(peaks, columns=['angle_deg', 'freq_T', 'rel_mag']).to_csv(sweep_peaks, index=False)
    lk_table = root / 'lk_table.csv'
    pd.DataFrame([dict(direction=d['label'], exp_angle_deg=d['polar'], label=p.label,
                       freq_T=at(p, d['polar']),
                       mstar_me=p.mass_enhancement * p.cyclotron_mass(d['polar']), observed='yes')
                  for d in MODEL_DIRECTIONS for p in MODEL_POCKETS]).to_csv(lk_table, index=False)  # fmt: skip
    image = draw_fft_map(root / 'fft_map.png',
                         {angle: [at(p, angle) for p in MODEL_POCKETS] for angle in MODEL_MEASURED})  # fmt: skip
    return SimpleNamespace(
        main=main,
        reference=reference,
        fermi_scan=scan,
        pockets=MODEL_POCKETS,
        gap=MODEL_GAP,
        polar=MODEL_POLAR,
        measured=MODEL_MEASURED,
        directions=MODEL_DIRECTIONS,
        sweep_peaks=sweep_peaks,
        lk_table=lk_table,
        fft_map=image,
        map_calibration=MAP_CALIBRATION,
        weak=weak,
        primitive_cell=(2 * np.pi * np.eye(3)).tolist(),
        parent_bands={band: p.reference_band for p in MODEL_POCKETS for band in p.bands},
    )
