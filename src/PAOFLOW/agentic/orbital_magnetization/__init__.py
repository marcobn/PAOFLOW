"""Orbital magnetization of PAOFLOW runs vs experiment (gyromagnetic ratio, FMR, XMCD, Středa).

Serves the repository workflow ``agentic/orbital_magnetization/`` (playbook, lessons, prompts,
templates). Experimental data in any form go through the shared toolkit of the thermo-optics
workflow (:mod:`PAOFLOW.agentic.thermo_optics`); this package holds

* :mod:`~PAOFLOW.agentic.orbital_magnetization.model` --
  :class:`~PAOFLOW.agentic.orbital_magnetization.model.MagnetizationModel`: the adapter for the
  files of :meth:`PAOFLOW.orbital_magnetization` (values at the charge-neutral Fermi level
  oriented along the spin moment, the parts, :math:`\\mu_L/\\mu_S`, shells, closure and
  transverse checks, the Středa slope of a Chern insulator), ``convergence_table``;
* :mod:`~PAOFLOW.agentic.orbital_magnetization.measurements` -- :math:`g'`, :math:`g`, the
  Kittel--Van Vleck relation and the saturation moment against :math:`\\mu_L/\\mu_S`;
* :mod:`~PAOFLOW.agentic.orbital_magnetization.run` -- the run side: the spin moment of the
  occupied states (cell and atoms), the run record ``om_run.json``, the magnetization of a pw.x
  output.
"""

from .model import MagnetizationCurve, MagnetizationModel, convergence_table, read_curve
from .run import (
    atom_spin_moments,
    occupied_spin_moment,
    read_pw_magnetization,
    read_run_record,
    write_run_record,
)

__all__ = [
    'MagnetizationCurve',
    'MagnetizationModel',
    'atom_spin_moments',
    'convergence_table',
    'occupied_spin_moment',
    'read_curve',
    'read_pw_magnetization',
    'read_run_record',
    'write_run_record',
]
