"""Adapter: the orbital-magnetization outputs of a PAOFLOW run as model observables.

:meth:`PAOFLOW.orbital_magnetization` writes ``<fname>.dat`` (first header line
``# method <itinerant|aca|modern>; mu_B per cell``): the chemical potential (eV, relative to the
DFT Fermi level), then three components each of the method's total, the atom-centred part (ACA),
the moment term :math:`\\sum f\\mathbf m` and the Berry term :math:`\\sum w\\boldsymbol\\Omega`, and
with ``inter_site=True`` the inter-site part; with an atom-centred part also
``<fname>_aca_shells.dat`` (every atom and shell, then every atom). The moments are those of an
electron, in :math:`\\mu_B` per cell.

:class:`MagnetizationModel` opens a folder of such files, read-only, with the run record of
:func:`~PAOFLOW.agentic.orbital_magnetization.run.write_run_record` when there is one, and gives
the values at the charge-neutral Fermi level oriented along the spin moment (positive = parallel
to the physical spin moment :math:`-\\mu_B\\langle\\boldsymbol\\sigma\\rangle`), the ratios
:math:`\\mu_L/\\mu_S`, the shells, the checks (closure of the parts, transverse components) and the
Středa slope of a Chern insulator.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from ...response.orbital_moment import RYDBERG_EV
from .run import read_run_record

#: First header line of ``<fname>.dat`` (the rule of :mod:`PAOFLOW.results.catalogue`).
HEADER = re.compile(r'^#\s*method (?P<method>itinerant|aca|modern); mu_B per cell')
#: First header line of ``<fname>_aca_shells.dat``.
SHELLS_HEADER = re.compile(
    r'^#\s*atom-centred moment -mu_B <L> per block.*?sphere radius (?P<radius>.*?)(?:; L of the|$)'
)
#: Parts stored in the file, in column order.
FILE_PARTS = ('total', 'aca', 'moment_term', 'berry_term', 'inter_site')
#: Parts derived from the stored ones.
DERIVED_PARTS = {
    'itinerant': ('moment_term', 'berry_term'),
    'local': ('aca', 'inter_site'),
}


@dataclass
class MagnetizationCurve:
    """One ``orbital_magnetization`` output file and its shells.

    Attributes
    ----------
    name : str
        File stem (the ``fname`` of the run).
    path : Path
    method : str
        ``'itinerant'``, ``'aca'`` or ``'modern'``.
    inter_site : bool
        Whether the file has the inter-site column (``inter_site=True``: Löwdin angular momentum).
    mu_ev : ndarray, shape ``(ne,)``
        Chemical potentials (eV, relative to the DFT Fermi level).
    parts : dict of str to ndarray, shape ``(ne, 3)``
        :data:`FILE_PARTS` (a part not computed by the method is zero).
    shells : dict of str to ndarray, shape ``(ne, 3)``
        Atom-centred blocks (``'Fe1:3D'`` per shell, ``'Fe1'`` per atom), empty without a shells file.
    sphere_radius : str or None
        The ``sphere_radius`` of the run as written in the shells header (``'None'``: whole orbitals).
    """

    name: str
    path: Path
    method: str
    inter_site: bool
    mu_ev: NDArray[np.float64]
    parts: dict[str, NDArray[np.float64]]
    shells: dict[str, NDArray[np.float64]] = field(default_factory=dict)
    sphere_radius: str | None = None

    def part(self, part: str) -> NDArray[np.float64]:
        """A stored or derived part, shape ``(ne, 3)``.

        Parameters
        ----------
        part : str
            One of :data:`FILE_PARTS`, or ``'itinerant'`` (moment + Berry term) or ``'local'``
            (ACA + inter-site part).

        Returns
        -------
        ndarray, shape ``(ne, 3)``
            The part in :math:`\\mu_B` per cell, electron convention.

        Raises
        ------
        KeyError
            For an unknown part.
        """
        if part in self.parts:
            return self.parts[part]
        if part in DERIVED_PARTS:
            first, second = DERIVED_PARTS[part]
            return self.parts[first] + self.parts[second]
        raise KeyError('unknown part %r: use %s' % (part, FILE_PARTS + tuple(DERIVED_PARTS)))


def _header_lines(path: Path) -> list[str]:
    lines = []
    with open(path, errors='replace') as handle:
        for line in handle:
            if not line.startswith('#'):
                break
            lines.append(line.rstrip('\n'))
    return lines


def is_magnetization_file(path: str | Path) -> bool:
    """Whether a file was written by :meth:`PAOFLOW.orbital_magnetization` (its first header line).

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    bool
    """
    path = Path(path)
    if not path.is_file() or path.name.endswith('_aca_shells.dat'):
        return False
    lines = _header_lines(path)
    return bool(lines) and HEADER.match(lines[0]) is not None


def read_curve(path: str | Path) -> MagnetizationCurve:
    """Read one ``orbital_magnetization`` file and its ``_aca_shells.dat`` companion.

    Parameters
    ----------
    path : str or Path
        ``<fname>.dat``.

    Returns
    -------
    MagnetizationCurve

    Raises
    ------
    ValueError
        If the file was not written by :meth:`PAOFLOW.orbital_magnetization`, or the shells file
        does not match it.
    """
    path = Path(path)
    lines = _header_lines(path)
    match = HEADER.match(lines[0]) if lines else None
    if match is None:
        raise ValueError('%s is not an orbital_magnetization output (first header line)' % path)
    table = np.loadtxt(path, ndmin=2)
    if table.shape[1] not in (13, 16):
        raise ValueError('%s has %d columns, expected 13 or 16' % (path, table.shape[1]))
    inter_site = table.shape[1] == 16
    parts = {}
    for index, part in enumerate(FILE_PARTS):
        start = 1 + 3 * index
        parts[part] = (
            table[:, start : start + 3] if start < table.shape[1] else np.zeros((len(table), 3))
        )
    curve = MagnetizationCurve(
        name=path.stem, path=path, method=match['method'], inter_site=inter_site,
        mu_ev=table[:, 0], parts=parts,
    )  # fmt: skip
    shells_path = path.with_name(path.stem + '_aca_shells.dat')
    if shells_path.is_file():
        shell_lines = _header_lines(shells_path)
        radius = SHELLS_HEADER.match(shell_lines[0]) if shell_lines else None
        labels = shell_lines[-1].lstrip('#').split()[2:] if shell_lines else []
        shell_table = np.loadtxt(shells_path, ndmin=2)
        if radius is None or shell_table.shape[1] != 1 + 3 * len(labels):
            raise ValueError('%s does not match the shells layout' % shells_path)
        if not np.allclose(shell_table[:, 0], curve.mu_ev):
            raise ValueError('%s has other chemical potentials than %s' % (shells_path, path))
        curve.sphere_radius = radius['radius'].strip()
        curve.shells = {
            label: shell_table[:, 1 + 3 * b : 4 + 3 * b] for b, label in enumerate(labels)
        }
    return curve


def find_curves(folder: str | Path) -> dict[str, MagnetizationCurve]:
    """Every ``orbital_magnetization`` output of a folder, by file stem.

    Parameters
    ----------
    folder : str or Path

    Returns
    -------
    dict of str to MagnetizationCurve
    """
    return {
        path.stem: read_curve(path)
        for path in sorted(Path(folder).glob('*.dat'))
        if is_magnetization_file(path)
    }


def streda_slope_per_chern(cell_area_bohr2: float, spin_factor: float) -> float:
    """:math:`dM/d\\mu` per unit Chern number in the gap of a Chern insulator (:math:`\\mu_B`/eV).

    Parameters
    ----------
    cell_area_bohr2 : float
        Area of the cell perpendicular to the component (bohr²).
    spin_factor : float
        2 for spin-degenerate bands, 1 otherwise (the ``g`` of :meth:`PAOFLOW.orbital_magnetization`).

    Returns
    -------
    float
        :math:`g\\,(e/h)\\,A_c` in :math:`\\mu_B` per eV.

    Notes
    -----
    Středa: in a gap,

    .. math::

        \\frac{dM}{d\\mu} = g\\,\\frac{e}{h}\\,C\\,A_c,
        \\qquad \\frac{e}{h}\\,\\mathrm{eV\\,bohr^2} = \\frac{\\mu_B}{2\\pi\\,\\mathrm{Ry}},

    with :math:`C` the Chern number of the occupied bands of one spin channel, with the sign of
    :math:`(1/2\\pi)\\int\\Omega` in PAOFLOW's curvature convention (the Haldane model of the tests,
    :math:`\\phi = \\pi/2`, gives :math:`C = -1`).
    """
    return float(spin_factor) * float(cell_area_bohr2) / (2.0 * np.pi * RYDBERG_EV)


class MagnetizationModel:
    """Orbital magnetization of one PAOFLOW output folder.

    Parameters
    ----------
    output_dir : str or Path
        Folder of the ``orbital_magnetization`` files (read-only).
    fermi_level_ev : float, optional
        Chemical potential at which values are read (eV, relative to the DFT Fermi level). Default:
        the charge-neutral level of the run record, else 0.
    spin_sigma : array_like, shape ``(3,)``, optional
        :math:`\\langle\\boldsymbol\\sigma\\rangle` per cell. Default: the run record's. It sets the
        orientation (positive = parallel to the physical spin moment) and the ratios.
    system : mapping, optional
        Free-form description reported by :meth:`describe`.

    Attributes
    ----------
    curves : dict of str to MagnetizationCurve
    record : dict
        The run record (empty without ``om_run.json``).
    atom_spin_sigma : dict of str to ndarray, shape ``(3,)``
        :math:`\\langle\\boldsymbol\\sigma\\rangle` of every atom from the record (empty without).

    Raises
    ------
    FileNotFoundError
        If the folder holds no ``orbital_magnetization`` output.
    """

    def __init__(
        self,
        output_dir: str | Path,
        fermi_level_ev: float | None = None,
        spin_sigma: ArrayLike | None = None,
        system: Mapping[str, Any] | None = None,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.record = read_run_record(self.output_dir)
        self.curves = find_curves(self.output_dir)
        if not self.curves:
            raise FileNotFoundError('%s holds no orbital_magnetization output' % self.output_dir)
        if fermi_level_ev is None:
            fermi_level_ev = self.record.get('fermi_level_ev', 0.0)
        self.fermi_level_ev = float(fermi_level_ev)
        if spin_sigma is None:
            spin_sigma = self.record.get('spin_sigma')
        self.spin_sigma = None if spin_sigma is None else np.asarray(spin_sigma, dtype=float)
        self.atom_spin_sigma = {
            label: np.asarray(vector, dtype=float)
            for label, vector in (self.record.get('atom_spin_sigma') or {}).items()
        }
        self.system = dict(system or {})

    # ---------------------------------------------------------------- orientation
    @property
    def names(self) -> list[str]:
        """File stems of the curves."""
        return list(self.curves)

    def spin_moment(self) -> float:
        """Size of the spin moment :math:`|\\langle\\boldsymbol\\sigma\\rangle|` (:math:`\\mu_B` per cell).

        Returns
        -------
        float

        Raises
        ------
        ValueError
            Without a spin (pass ``spin_sigma`` or write it in the run record).
        """
        if self.spin_sigma is None:
            raise ValueError('no spin moment: pass spin_sigma or use a run record with it')
        return float(np.linalg.norm(self.spin_sigma))

    def spin_axis(self) -> NDArray[np.float64]:
        """Unit vector of the physical spin moment :math:`-\\mu_B\\langle\\boldsymbol\\sigma\\rangle`.

        Returns
        -------
        ndarray, shape ``(3,)``
        """
        return 0.0 - np.asarray(self.spin_sigma, dtype=float) / self.spin_moment()  # no -0.0

    def _direction(self, direction: ArrayLike | None) -> NDArray[np.float64]:
        if direction is None:
            if self.spin_sigma is None:
                raise ValueError('give a direction (no spin moment to orient the values along)')
            return self.spin_axis()
        vector = np.asarray(direction, dtype=float).reshape(3)
        return vector / np.linalg.norm(vector)

    def curve(self, name: str | None = None) -> MagnetizationCurve:
        """One curve by file stem (the only one when ``name`` is None).

        Parameters
        ----------
        name : str, optional

        Returns
        -------
        MagnetizationCurve
        """
        if name is None:
            if len(self.curves) != 1:
                raise ValueError('several curves (%s): give a name' % ', '.join(self.curves))
            return next(iter(self.curves.values()))
        if name not in self.curves:
            raise KeyError(
                'no %s.dat in %s (have %s)' % (name, self.output_dir, ', '.join(self.curves))
            )
        return self.curves[name]

    # ---------------------------------------------------------------- values
    def vector(
        self, name: str | None = None, part: str = 'total', mu_ev: float | None = None
    ) -> NDArray[np.float64]:
        """Cartesian vector of a part at a chemical potential (linear interpolation).

        Parameters
        ----------
        name : str, optional
            Curve (file stem).
        part : str, optional
            See :meth:`MagnetizationCurve.part`.
        mu_ev : float, optional
            Chemical potential (eV, relative to the DFT Fermi level); default the Fermi level of
            the model.

        Returns
        -------
        ndarray, shape ``(3,)``
            :math:`\\mu_B` per cell, electron convention (as written by PAOFLOW).

        Raises
        ------
        ValueError
            If ``mu_ev`` is outside the window of the curve.
        """
        curve = self.curve(name)
        mu = self.fermi_level_ev if mu_ev is None else float(mu_ev)
        if not curve.mu_ev[0] <= mu <= curve.mu_ev[-1]:
            raise ValueError('mu = %g eV is outside the window of %s' % (mu, curve.name))
        values = curve.part(part)
        return np.array([np.interp(mu, curve.mu_ev, values[:, axis]) for axis in range(3)])

    def along(
        self, name: str | None = None, part: str = 'total', direction: ArrayLike | None = None
    ) -> NDArray[np.float64]:
        """A part against the chemical potential, projected on a direction.

        Parameters
        ----------
        name : str, optional
        part : str, optional
        direction : array_like, shape ``(3,)``, optional
            Default: the physical spin moment (positive = parallel to it).

        Returns
        -------
        ndarray, shape ``(ne,)``
        """
        return self.curve(name).part(part) @ self._direction(direction)

    def value(
        self,
        name: str | None = None,
        part: str = 'total',
        mu_ev: float | None = None,
        direction: ArrayLike | None = None,
    ) -> float:
        """A part at a chemical potential, projected on a direction.

        Parameters
        ----------
        name : str, optional
        part : str, optional
        mu_ev : float, optional
            Default: the Fermi level of the model.
        direction : array_like, shape ``(3,)``, optional
            Default: the physical spin moment, so that a positive value is parallel to it.

        Returns
        -------
        float
            :math:`\\mu_B` per cell.
        """
        return float(self.vector(name, part, mu_ev) @ self._direction(direction))

    def ratio(
        self, name: str | None = None, part: str = 'total', mu_ev: float | None = None
    ) -> float:
        """:math:`\\mu_L/\\mu_S`: a part along the spin moment over the spin moment.

        Parameters
        ----------
        name : str, optional
        part : str, optional
        mu_ev : float, optional

        Returns
        -------
        float
        """
        return self.value(name, part, mu_ev) / self.spin_moment()

    def atom_ratio(
        self,
        name: str | None = None,
        atom: str | None = None,
        block: str | None = None,
        mu_ev: float | None = None,
    ) -> float:
        """Element-resolved :math:`\\mu_L/\\mu_S`: an atom-centred block over the spin of its atom.

        Both along the atom's own physical spin moment, so that a minority sublattice of a
        ferrimagnet is measured against its own spin; the counterpart of an XMCD ratio.

        Parameters
        ----------
        name : str, optional
            A curve with an atom-centred part (``'aca'`` or ``'modern'``).
        atom : str, optional
            Atom label (``'Fe1'``); the only atom when None.
        block : str, optional
            A shell of the atom (``'Fe1:3D'``, the shell of the absorption edge); default the
            whole atom.
        mu_ev : float, optional

        Returns
        -------
        float

        Raises
        ------
        ValueError
            Without atom spins in the run record.
        """
        if not self.atom_spin_sigma:
            raise ValueError('no atom spins: write them with write_run_record(atom_spin_sigma=...)')
        if atom is None:
            if len(self.atom_spin_sigma) != 1:
                raise ValueError('several atoms (%s): give one' % ', '.join(self.atom_spin_sigma))
            atom = next(iter(self.atom_spin_sigma))
        sigma = self.atom_spin_sigma[atom]
        size = float(np.linalg.norm(sigma))
        shells = self.shells_at(name, mu_ev, direction=-sigma).set_index('block')
        return float(shells.loc[block or atom, 'value']) / size

    def transverse(
        self,
        name: str | None = None,
        part: str = 'total',
        mu_ev: float | None = None,
        direction: ArrayLike | None = None,
    ) -> float:
        """Size of the component of a part perpendicular to a direction.

        For a magnetization along a high-symmetry axis (bcc Fe with m ∥ z) the magnetic point group
        forbids it; what is left is numerical noise (near-degeneracies at :math:`T = 0`).

        Parameters
        ----------
        name : str, optional
        part : str, optional
        mu_ev : float, optional
        direction : array_like, shape ``(3,)``, optional
            Default: the spin moment.

        Returns
        -------
        float
            :math:`\\mu_B` per cell.
        """
        vector = self.vector(name, part, mu_ev)
        unit = self._direction(direction)
        return float(np.linalg.norm(vector - (vector @ unit) * unit))

    def closure(self, name: str | None = None) -> float:
        """Largest deviation of the total from the sum of its parts over the window.

        Parameters
        ----------
        name : str, optional

        Returns
        -------
        float
            :math:`\\max|\\mathbf M - (\\mathrm{ACA} + \\mathrm{inter} + \\sum f\\mathbf m +
            \\sum w\\boldsymbol\\Omega)|` (:math:`\\mu_B`); round-off for an intact file.
        """
        curve = self.curve(name)
        parts = sum(curve.parts[p] for p in FILE_PARTS[1:])
        return float(np.max(np.abs(curve.parts['total'] - parts)))

    def shells_at(
        self,
        name: str | None = None,
        mu_ev: float | None = None,
        direction: ArrayLike | None = None,
    ) -> pd.DataFrame:
        """Atom-centred moment of every block at a chemical potential, along a direction.

        Parameters
        ----------
        name : str, optional
        mu_ev : float, optional
        direction : array_like, shape ``(3,)``, optional
            Default: the spin moment (positive = parallel).

        Returns
        -------
        pandas.DataFrame
            Columns ``block`` (``'Fe1:3D'`` or ``'Fe1'``), ``atom`` (whether the block is a whole
            atom), ``value`` (:math:`\\mu_B`).
        """
        curve = self.curve(name)
        if not curve.shells:
            raise ValueError('%s has no shells file (method itinerant?)' % curve.name)
        mu = self.fermi_level_ev if mu_ev is None else float(mu_ev)
        unit = self._direction(direction)
        rows = []
        for label, values in curve.shells.items():
            vector = np.array([np.interp(mu, curve.mu_ev, values[:, axis]) for axis in range(3)])
            rows.append({'block': label, 'atom': ':' not in label, 'value': float(vector @ unit)})
        return pd.DataFrame(rows)

    def summary(
        self, mu_ev: float | None = None, direction: ArrayLike | None = None
    ) -> pd.DataFrame:
        """Every curve at the Fermi level: the parts, the checks and the ratios.

        Parameters
        ----------
        mu_ev : float, optional
        direction : array_like, shape ``(3,)``, optional
            Default: the spin moment.

        Returns
        -------
        pandas.DataFrame
            One row per curve: ``name``, ``method``, ``inter_site``, ``sphere_radius``, ``total``,
            ``aca``, ``inter_site_part``, ``itinerant``, ``moment_term``, ``berry_term``
            (:math:`\\mu_B`), ``transverse``, ``closure``, and with a spin ``spin_moment``,
            ``ratio_total``, ``ratio_aca``. Only ``total``, ``aca``, ``inter_site_part`` and
            ``itinerant`` are physical: the two terms of the itinerant part do not converge apart.
        """
        rows = []
        for name, curve in self.curves.items():
            row = {
                'name': name, 'method': curve.method, 'inter_site': curve.inter_site,
                'sphere_radius': curve.sphere_radius,
            }  # fmt: skip
            for column, part in (
                ('total', 'total'), ('aca', 'aca'), ('inter_site_part', 'inter_site'),
                ('itinerant', 'itinerant'), ('moment_term', 'moment_term'), ('berry_term', 'berry_term'),
            ):  # fmt: skip
                row[column] = self.value(name, part, mu_ev, direction)
            row['transverse'] = self.transverse(name, 'total', mu_ev, direction)
            row['closure'] = self.closure(name)
            if self.spin_sigma is not None:
                row['spin_moment'] = self.spin_moment()
                row['ratio_total'] = row['total'] / row['spin_moment']
                row['ratio_aca'] = row['aca'] / row['spin_moment']
            rows.append(row)
        return pd.DataFrame(rows)

    # ---------------------------------------------------------------- Chern insulators
    def streda(
        self,
        name: str | None = None,
        window: Sequence[float] = (-0.1, 0.1),
        cell_area_bohr2: float | None = None,
        spin_factor: float | None = None,
        direction: ArrayLike = (0.0, 0.0, 1.0),
    ) -> dict[str, float]:
        """Slope :math:`dM/d\\mu` in a gap and the Chern number it implies (Středa).

        Parameters
        ----------
        name : str, optional
        window : sequence of 2 float, optional
            Chemical potentials (eV) inside the gap; every point of the curve inside is fitted.
        cell_area_bohr2 : float, optional
            Cell area perpendicular to ``direction`` (bohr²). Default: the run record's (a1 × a2).
        spin_factor : float, optional
            Default: the run record's (2 for spin-degenerate bands).
        direction : array_like, shape ``(3,)``, optional
            The component (default z; not the spin axis).

        Returns
        -------
        dict
            ``slope`` (:math:`\\mu_B`/eV), ``chern`` (per spin channel, see
            :func:`streda_slope_per_chern`), ``residual`` (largest deviation from the line,
            :math:`\\mu_B`), ``points``.

        Raises
        ------
        ValueError
            With fewer than 3 points in the window, or without an area or a spin factor.
        """
        curve = self.curve(name)
        area = (
            cell_area_bohr2 if cell_area_bohr2 is not None else self.record.get('cell_area_bohr2')
        )
        factor = spin_factor if spin_factor is not None else self.record.get('spin_factor')
        if area is None or factor is None:
            raise ValueError('give cell_area_bohr2 and spin_factor (no run record)')
        inside = (curve.mu_ev >= window[0]) & (curve.mu_ev <= window[1])
        if inside.sum() < 3:
            raise ValueError('fewer than 3 chemical potentials in the window %s' % (tuple(window),))
        projected = self.along(curve.name, 'total', direction)[inside]
        slope, intercept = np.polyfit(curve.mu_ev[inside], projected, 1)
        residual = float(np.max(np.abs(projected - (slope * curve.mu_ev[inside] + intercept))))
        return {
            'slope': float(slope),
            'chern': float(slope / streda_slope_per_chern(area, factor)),
            'residual': residual,
            'points': int(inside.sum()),
        }

    # ---------------------------------------------------------------- report
    def describe(self) -> str:
        """Text summary: the folder, the record, every curve at the Fermi level.

        Returns
        -------
        str
        """
        lines = ['Orbital magnetization in %s' % self.output_dir]
        lines.append(
            '  Fermi level %+.4f eV relative to the DFT one%s'
            % (self.fermi_level_ev, '' if self.record else ' (no run record)')
        )
        if self.spin_sigma is not None:
            lines.append(
                '  <sigma> = (%.4f, %.4f, %.4f) per cell; spin moment %.4f mu_B along (%.3f, %.3f, %.3f)'
                % (*self.spin_sigma, self.spin_moment(), *self.spin_axis())
            )
        for label, sigma in self.atom_spin_sigma.items():
            lines.append('  %s: <sigma> = (%.4f, %.4f, %.4f)' % (label, *sigma))
        for key in ('nawf', 'spin_factor', 'cell_volume_bohr3', 'settings'):
            if key in self.record:
                lines.append('  %s: %s' % (key, self.record[key]))
        for key, value in self.system.items():
            lines.append('  %s: %s' % (key, value))
        for name, curve in self.curves.items():
            lines.append(
                '  %s: method %s%s, mu %.3f..%.3f eV (%d points)%s'
                % (name, curve.method, ', inter-site' if curve.inter_site else '', curve.mu_ev[0],
                   curve.mu_ev[-1], curve.mu_ev.size,
                   ', sphere radius %s' % curve.sphere_radius if curve.shells else '')
            )  # fmt: skip
        if self.spin_sigma is not None:
            lines.append('  at the Fermi level, along the spin moment (mu_B):')
            lines.append(self.summary().to_string(index=False, float_format=lambda v: '%.5f' % v))
        return '\n'.join(lines)


def convergence_table(
    models: Mapping[str, MagnetizationModel],
    name: str | None = None,
    parts: Sequence[str] = ('total', 'aca', 'itinerant'),
    reference: str | None = None,
    direction: ArrayLike | None = None,
) -> pd.DataFrame:
    """Values of the same curve in several runs (grids), with the change from a reference run.

    Parameters
    ----------
    models : mapping of str to MagnetizationModel
        Label (``'12^3 -> 32^3'``) to model, each read at its own Fermi level.
    name : str, optional
        Curve (file stem), the same in every run.
    parts : sequence of str, optional
        Converge the physical parts, not :math:`\\sum f\\mathbf m` and :math:`\\sum w\\boldsymbol\\Omega`.
    reference : str, optional
        Label of the reference (default the last, the densest).
    direction : array_like, shape ``(3,)``, optional
        Default: each model's spin moment.

    Returns
    -------
    pandas.DataFrame
        One row per run: ``run``, ``fermi_level_ev``, every part and ``d_<part>`` (minus the
        reference).
    """
    labels = list(models)
    reference = labels[-1] if reference is None else reference
    rows = []
    for label in labels:
        model = models[label]
        row = {'run': label, 'fermi_level_ev': model.fermi_level_ev}
        for part in parts:
            row[part] = model.value(name, part, None, direction)
        rows.append(row)
    table = pd.DataFrame(rows)
    base = table[table['run'] == reference].iloc[0]
    for part in parts:
        table['d_' + part] = table[part] - base[part]
    return table
