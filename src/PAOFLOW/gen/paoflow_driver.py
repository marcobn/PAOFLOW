#!/usr/bin/env python3
"""Interactive generator for PAOFLOW ``main.py`` driver scripts.

Given the output of a Quantum ESPRESSO run (a ``<prefix>.save`` directory) and
the pseudopotential used for it, this CLI asks a few questions and writes a
minimal, clearly-commented ``main.py`` that runs PAOFLOW.

Two workflows are supported:

1. **ACBN0 / eACBN0** self-consistent Hubbard U (and intersite V) using the
   standard basis for the PAO projections.
2. **Full property run** from the QE output, where the user picks the
   properties to compute from a menu.  Standard properties use the *standard*
   basis; optical properties (dielectric tensor) need the *extended* basis and
   the position dipoles in the velocity operator, so they are emitted as a
   **separate** PAOFLOW run in the same script.

Two further workflows generate multi-phase driver scripts:

3. **Harmonic phonons** (``main.phonon.py``) -- finite-displacement phonons via
   phonopy (generate supercells -> run pw.x -> analyse forces).
4. **Electron-phonon** (``paoflow-gen elphon``) -- writes an electron-phonon *system
   folder* (the layout of ``examples/cases/<system>_elphon``): ``system.py`` (the only file
   with values, an ``ElphonSystem`` plus per-workflow defaults), ``qe/`` (scf, ph.x with
   ``fildvscf``, the nscf on the irreducible wedge, ``run_qe.sh``; EPW inputs for the EPW
   source) and
   one subfolder per selected workflow (``phonons/``, ``coupling/``,
   ``superconductivity/``, ``optics/``, ``transport/``, ``arpes/``) with the drivers of
   ``PAOFLOW/gen/elphon_templates`` (the same thin drivers the examples use, built on
   ``PAOFLOW.elphon.workflows``).  See :mod:`PAOFLOW.gen.elphon_system`.

The generated script is static and heavily commented so it is easy to tweak
afterwards.
"""

import argparse
import glob
import os
import re
import sys
from pathlib import Path

from .questions import orbital_currents as oc
from .questions import orbital_magnetization as om
from .questions.orbital_magnetization import MENU_ENTRY as OM_MENU_ENTRY
from .questions.run_extras import EXTRA_PROPERTY_MENU
from .run_extras_driver import (
    RUN_MODIFIERS,
    apply_modifications,
    doped_transport_run_lines,
    extra_constant_lines,
    extra_plot_entries,
    modify_hamiltonian_lines,
    topology_search_lines,
    with_restart,
)


# --------------------------------------------------------------------------- #
# Interactive prompt helpers
# --------------------------------------------------------------------------- #
def _input(prompt):
    """input() that returns an empty string on EOF (non-interactive use)."""
    try:
        return input(prompt)
    except EOFError:
        return ''


def ask(prompt, default=None):
    """Ask for a free-text value with an optional default."""
    suffix = f' [{default}]' if default is not None else ''
    ans = _input(f'{prompt}{suffix}: ').strip()
    return ans if ans else (default if default is not None else '')


def ask_yes_no(prompt, default=False):
    """Ask a yes/no question."""
    d = 'Y/n' if default else 'y/N'
    ans = _input(f'{prompt} [{d}]: ').strip().lower()
    if not ans:
        return default
    return ans.startswith('y')


def ask_int(prompt, default):
    """Ask for an integer value with a default."""
    ans = _input(f'{prompt} [{default}]: ').strip()
    if not ans:
        return default
    try:
        return int(ans)
    except ValueError:
        print(f'  (not an integer, using {default})')
        return default


def ask_float(prompt, default):
    """Ask for a floating-point value with a default."""
    ans = _input(f'{prompt} [{default}]: ').strip()
    if not ans:
        return default
    try:
        return float(ans)
    except ValueError:
        print(f'  (not a number, using {default})')
        return default


def ask_choice(prompt, choices, default):
    """Ask the user to pick one item from *choices* (list of strings)."""
    while True:
        print(prompt)
        for i, choice in enumerate(choices, 1):
            mark = ' (default)' if choice == default else ''
            print(f'  {i}: {choice}{mark}')
        ans = _input(f'Choice [{default}]: ').strip()
        if not ans:
            return default
        if ans in choices:
            return ans
        try:
            idx = int(ans)
            if 1 <= idx <= len(choices):
                return choices[idx - 1]
        except ValueError:
            pass
        print('  (invalid choice, try again)')


def parse_laser_list(spec):
    """Parse a laser-wavelength specification into a list of floats (nm).

    Accepts a comma- or space-separated list (``'488, 514.5, 532'``) or a
    small Python expression that gives an iterable of numbers, e.g.
    ``'[n for n in range(450, 650, 5)]'``.  The expression is evaluated by
    :func:`PAOFLOW.gen.safe_lists.evaluate_number_list` (numbers, arithmetic,
    lists, ``range`` and one comprehension; no ``eval``), so it cannot import
    modules or call arbitrary functions.
    """
    from .safe_lists import evaluate_number_list

    spec = (spec or '').strip()
    if not spec:
        return []
    if any(ch in spec for ch in '[]()') or 'range' in spec or ' for ' in spec:
        try:
            values = evaluate_number_list(spec)
        except ValueError as exc:
            raise ValueError('Could not parse laser list %r: %s' % (spec, exc))
    else:
        values = [float(x) for x in spec.replace(',', ' ').split() if x.strip()]
    if not values:
        raise ValueError('No laser wavelengths parsed from %r' % spec)
    return values


# --------------------------------------------------------------------------- #
# Auto-detection of QE artifacts in the working directory
# --------------------------------------------------------------------------- #
def detect_savedir(workdir):
    matches = sorted(d for d in glob.glob(os.path.join(workdir, '*.save')) if os.path.isdir(d))
    return os.path.basename(matches[0]) if matches else None


def detect_upfs(workdir, savedir=None):
    # Per the QE standard, pseudopotentials are copied into the
    # ``<prefix>.save`` directory; look there first, then fall back to workdir.
    # Returns the list of every pseudopotential found (one per species).
    if savedir:
        save_path = os.path.join(workdir, savedir)
        save_matches = sorted(
            glob.glob(os.path.join(save_path, '*.UPF'))
            + glob.glob(os.path.join(save_path, '*.upf'))
        )
        if save_matches:
            return [os.path.join(savedir, os.path.basename(m)) for m in save_matches]
    matches = sorted(
        glob.glob(os.path.join(workdir, '*.UPF')) + glob.glob(os.path.join(workdir, '*.upf'))
    )
    return [os.path.basename(m) for m in matches]


def detect_prefix(workdir, savedir):
    if savedir:
        return os.path.splitext(os.path.basename(savedir))[0]
    for name in ('scf.in', 'nscf.in'):
        path = os.path.join(workdir, name)
        if os.path.isfile(path):
            prefix = _read_prefix_from_input(path)
            if prefix:
                return prefix
    return 'pwscf'


def detect_pw_input(workdir):
    """A pw.x input in ``workdir`` to derive the electron-phonon scf/nscf from."""
    candidates = ['scf.in'] + sorted(
        os.path.basename(p) for p in glob.glob(os.path.join(workdir, '*.scf.in'))
    )
    candidates += ['pw.in', 'nscf.in']
    for name in candidates:
        if os.path.isfile(os.path.join(workdir, name)):
            return name
    return None


def _read_namelist_value(text, name):
    """Value of a namelist variable in a QE input (quotes stripped), or None."""
    match = re.search(r"(?im)^[^!]*\b%s\s*=\s*('[^']*'|\"[^\"]*\"|[^,\s]+)" % re.escape(name), text)
    return match.group(1).strip('\'"') if match else None


def _read_prefix_from_input(path):
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as handle:
            for line in handle:
                low = line.strip().lower()
                if low.startswith('prefix'):
                    _, _, val = line.partition('=')
                    return val.strip().strip(',').strip().strip('\'"')
    except OSError:
        return None
    return None


def detect_v_cutoff(workdir):
    """Read the suggested eACBN0 intersite-V cutoff from a QE input header.

    ``paoflow-gen-qe`` writes ``! Suggested eACBN0 intersite V cutoff: <x>
    Angstrom`` into the header of the ``<compound>.scf.in`` it generates.
    Returns that cutoff (in Angstrom) from the first matching input file, or
    ``None`` if no input file or comment is found.
    """
    candidates = sorted(glob.glob(os.path.join(workdir, '*.scf.in')))
    candidates += [os.path.join(workdir, n) for n in ('scf.in', 'nscf.in')]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, 'r', encoding='utf-8', errors='replace') as handle:
                for line in handle:
                    if 'intersite v cutoff' in line.lower():
                        match = re.search(r'([0-9]+\.?[0-9]*)\s*Angstrom', line, re.IGNORECASE)
                        if match:
                            return float(match.group(1))
        except OSError:
            continue
    return None


# --------------------------------------------------------------------------- #
# Shared script fragments
# --------------------------------------------------------------------------- #
HEADER = '''#!/usr/bin/env python3
"""PAOFLOW driver script (generated by paoflow_gen.py).

Edit the constants below and the property calls in the run function(s) to
customize the calculation.  Run with:

    python main.py
    # or, in parallel:
    mpirun -np <N> python main.py
"""

import os
import sys

from PAOFLOW import PAOFLOW
from PAOFLOW.basis_gen import generate_basis_for_pseudo
from PAOFLOW.basis_gen.driver import _default_shells
from PAOFLOW.inputs.read_upf import UPF as _UPFParser

try:
    from mpi4py import MPI

    RANK = MPI.COMM_WORLD.Get_rank()
except ImportError:
    RANK = 0
'''

BASIS_GEN_BLOCK = '''
def ensure_basis(preset="extended"):
    """Generate the pseudo-atom basis under BASISPATH for every species.

    The 'extended' preset is a superset of 'standard' and 'minimal', so
    generating it once is enough for every configuration used below.
    """
    if RANK != 0:
        return
    for upf_path in UPFS:
        upf = _UPFParser(upf_path)
        element = upf.element.strip()
        elem_dir = os.path.join(BASISPATH, element)
        expected = _default_shells(upf, preset=preset)
        missing = [
            s for s in expected
            if not os.path.exists(os.path.join(elem_dir, "{}.dat".format(s)))
        ]
        if missing:
            print("Generating pseudo-atom basis for {} under {} ...".format(
                element, BASISPATH))
            generate_basis_for_pseudo(
                upf_path, BASISPATH.rstrip(os.sep), preset=preset, verbose=True
            )
        else:
            print("Using existing pseudo-atom basis for {} under {}".format(
                element, BASISPATH))
'''

PROJWFC_TEMPLATE_BLOCK = '''
def ensure_projwfc_template():
    """Write <PREFIX>.projwfc.in for the projwfc.x projector path if missing.

    The ACBN0/eACBN0 driver runs projwfc.x from this template each SCF
    iteration; lwrite_overlaps=.true. is required so the true non-orthogonal
    atomic overlap S(k) is written (mandatory for intersite V).
    """
    if RANK != 0:
        return
    fname = "{}.projwfc.in".format(PREFIX)
    if os.path.exists(fname):
        return
    with open(fname, "w") as fh:
        fh.write("\\n".join([
            "&projwfc",
            "   prefix='{}'".format(PREFIX),
            "   outdir='./'",
            "   lwrite_overlaps = .true.",
            "   lbinary_data = .false.",
            "/",
            "",
        ]))
    print("Wrote {}".format(fname))
'''

ENERGY_RANGE_BLOCK = '''
def suggest_energy_window(p):
    """Print the full PAO band range (eV, rel. to E_F) as a suggested window.

    Must be called after p.pao_eigh().  The eigenvalues ('E_k') are distributed
    across MPI ranks, so the local extrema are reduced to give every process the
    same global range.  This only prints a hint; the calculation uses the
    user-defined EMIN / EMAX / NE constants above.
    """
    import numpy as np

    E_k = p.data_controller.data_arrays['E_k']
    emin = float(np.amin(E_k))
    emax = float(np.amax(E_k))
    if "MPI" in globals():
        comm = MPI.COMM_WORLD
        emin = comm.allreduce(emin, op=MPI.MIN)
        emax = comm.allreduce(emax, op=MPI.MAX)
    if RANK == 0:
        print('Suggested energy window from PAO bands: '
              'EMIN={:.4f}, EMAX={:.4f} eV'.format(emin, emax))
        print('  (currently using EMIN={}, EMAX={}, NE={})'.format(EMIN, EMAX, NE))
    return emin, emax
'''


# --------------------------------------------------------------------------- #
# Property registry for the full run
# --------------------------------------------------------------------------- #
# Each property: menu label and a flag for whether it needs the spin operator.
PROPERTY_MENU = [
    ('bands', 'Band structure'),
    ('dos', 'DOS / projected DOS'),
    ('transport', 'Boltzmann transport (conductivity, Seebeck)'),
    ('fermi_surface', 'Fermi surface'),
    ('spin_texture', 'Spin texture'),
    ('spin_Hall', 'Spin Hall conductivity'),
    ('orbital_Hall', 'Orbital Hall conductivity'),
    ('anomalous_Hall', 'Anomalous Hall / Berry curvature'),
    ('topology', 'Band topology (Berry, effective mass)'),
    ('optical', 'Optical / dielectric tensor (separate extended-basis run)'),
    ('emissivity', 'Emissivity (Fresnel/Kirchhoff; implies the optical run)'),
    ('nonlinear', 'Non-linear optics (shift / injection currents, SHG) on the PAO Hamiltonian'),
    ('linear_response', 'Linear response (Kubo): Hall, Edelstein, conductivity, any term'),
    (
        'spin_susceptibility',
        'Spin susceptibility (Pauli, Stoner, LSDA grid) and Stoner instability',
    ),
    *EXTRA_PROPERTY_MENU,
    OM_MENU_ENTRY,  # 7 December 2026, appended so the earlier menu numbers stay
]
SPIN_PROPERTIES = {'spin_texture', 'spin_Hall'}
# Properties that read an explicit (emin, emax) energy window.
ENERGY_WINDOW_PROPERTIES = {
    'dos',
    'transport',
    'spin_Hall',
    'orbital_Hall',
    'anomalous_Hall',
    'linear_response',
    'rashba_edelstein',
    'orbital_magnetization',
}


def select_properties():
    """Show the property menu and return the ordered list of chosen keys."""
    from .questions.prompt import ask_menu

    return ask_menu('Available properties:', PROPERTY_MENU)


# --------------------------------------------------------------------------- #
# Script builders
# --------------------------------------------------------------------------- #
def _format_upfs_line(upfs):
    """Render the ``UPFS = [...]`` constant listing one pseudo per species."""
    items = ', '.join(f'os.path.join(HERE, {u!r})' for u in upfs)
    return f'UPFS = [{items}]'


# In-plane high-symmetry band paths for 2D systems (vacuum along c, kz = 0).
# Keyed by the in-plane Bravais lattice (the QE ibrav used by detect_ibrav_2d):
# 4 hexagonal, 6 square (tetragonal), 8 rectangular (orthorhombic),
# 9 centred-rectangular, 12 oblique (monoclinic).  Only the kz = 0 points of
# the corresponding 3D path are retained.
_BAND_PATH_2D = {
    4: (
        'gG-M-K-gG',
        {'gG': (0.0, 0.0, 0.0), 'M': (0.5, 0.0, 0.0), 'K': (1.0 / 3.0, 1.0 / 3.0, 0.0)},
    ),
    6: ('gG-X-M-gG', {'gG': (0.0, 0.0, 0.0), 'X': (0.0, 0.5, 0.0), 'M': (0.5, 0.5, 0.0)}),
    8: (
        'gG-X-S-Y-gG',
        {'gG': (0.0, 0.0, 0.0), 'X': (0.5, 0.0, 0.0), 'S': (0.5, 0.5, 0.0), 'Y': (0.0, 0.5, 0.0)},
    ),
    9: (
        'gG-X-S-Y-gG',
        {'gG': (0.0, 0.0, 0.0), 'X': (0.5, 0.0, 0.0), 'S': (0.5, 0.5, 0.0), 'Y': (0.0, 0.5, 0.0)},
    ),
    12: ('X-gG-Y', {'gG': (0.0, 0.0, 0.0), 'X': (0.5, 0.0, 0.0), 'Y': (0.0, 0.5, 0.0)}),
}


def _band_path_2d(ibrav):
    """Return ``(band_path, high_sym_points)`` for a 2D in-plane path.

    Returns ``(None, None)`` when there is no built-in 2D path for *ibrav*.
    """
    try:
        return _BAND_PATH_2D[int(ibrav)]
    except (KeyError, ValueError, TypeError):
        return None, None


def _format_high_sym(high_sym):
    """Render a HIGH_SYM dict literal for the generated script."""
    items = ', '.join('{!r}: ({}, {}, {})'.format(k, *v) for k, v in high_sym.items())
    return '{' + items + '}'


def _wants_explicit_band_path(cfg):
    """True when the script must pass an explicit band_path/high_sym to bands()."""
    return cfg['ibrav'] == 0 or bool(cfg.get('is_2d')) or bool(cfg.get('band_path'))


def _band_path_constant_lines(cfg):
    """Source lines defining BAND_PATH / HIGH_SYM (empty list when not needed)."""
    ibrav = cfg['ibrav']
    if cfg.get('band_path') and cfg.get('high_sym'):
        return [
            '# Band path (labels joined by "-", segments split by "|") and the crystal',
            '# coordinates of its points (set in PAOFLOW Studio).',
            'BAND_PATH = {!r}'.format(cfg['band_path']),
            'HIGH_SYM = {}'.format(_format_high_sym(cfg['high_sym'])),
        ]
    if ibrav == 0:
        return [
            '# ibrav=0: PAOFLOW needs an explicit band path. Fill these in:',
            "# TODO: list the high-symmetry labels along the path, e.g. 'gG-X-W-K-gG-L'.",
            'BAND_PATH = None',
            "# TODO: map each label to its crystal-coordinate k-point, e.g. {'gG': [0, 0, 0], ...}.",
            'HIGH_SYM = None',
        ]
    if cfg.get('is_2d'):
        band_path, high_sym = _band_path_2d(ibrav)
        if band_path is None:
            return [
                '# 2D system: restrict the band path to the in-plane (kz=0) points.',
                f'# No built-in 2D path for ibrav={ibrav}; fill these in:',
                'BAND_PATH = None',
                'HIGH_SYM = None',
            ]
        return [
            '# 2D system: in-plane band path only (vacuum along c, so kz=0).',
            f'BAND_PATH = {band_path!r}',
            f'HIGH_SYM = {_format_high_sym(high_sym)}',
        ]
    return []


def _uses_projwfc(cfg):
    """True when the driver should read QE ``projwfc.x`` projections."""
    return cfg.get('projector', 'internal') == 'projwfc'


def _projection_lines(
    cfg, var='p', basispath='BASISPATH', configuration='STD_BASIS', indent='    '
):
    """Source lines for the projection step, honouring ``cfg['projector']``.

    ``internal`` builds PAOFLOW's own atomic projections; ``projwfc`` reads
    the projections (and overlaps) written by QE ``projwfc.x`` instead.
    """
    if _uses_projwfc(cfg):
        return [
            indent + '# QE projwfc.x projections: run projwfc.x -in proj.in (written with this',
            indent + '# script, lwrite_overlaps=.true.) after pw.x, before this step.',
            f'{indent}{var}.read_atomic_proj_QE()',
        ]
    return [f'{indent}{var}.projections(basispath={basispath}, configuration={configuration})']


def _nonlinear_constant_lines(cfg):
    """Editable constants of the non-linear (and coupled) optics run in main.py."""
    molecule = bool(cfg.get('nlo_molecule', False))
    two_d = bool(cfg.get('is_2d', False))
    nk = 1 if molecule else int(cfg.get('nlo_nk', 40))
    responses = cfg.get('nlo_responses', ('shift', 'injection', 'shg'))
    # A tight-binding model has a grid of one point along the directions without hoppings.
    grid = tuple(nk if periodic else 1 for periodic in cfg.get('periodic', (True, True, True)))
    if cfg.get('tb_model'):
        about = [
            '# Non-linear optics (nonlinear_optics): dense k-grid, photon window (eV), broadening (eV),',
            '# scissor of the conduction bands (eV), on the real-space Hamiltonian of the model (the',
            '# orbital centres give the position operator: a model has no Löwdin dipoles).',
        ]
    else:
        about = [
            '# Non-linear optics (nonlinear_optics): dense k-grid, photon window (eV), broadening (eV),',
            "# scissor of the conduction bands (eV). It runs on the extended basis of the run's own",
            '# pseudopotentials (BASIS_PS) with the Löwdin position dipoles, the validated setting: the',
            '# dipoles make the SHG independent of the basis (GaAs: 178 / 181 pm/V on two bases, while',
            '# the orbital centres alone give 103 / 218).',
        ]
    lines = about + [
        'NLO_NK = ({}, {}, {})'.format(*grid),
        'NLO_EMIN, NLO_EMAX, NLO_NE = {}, {}, {}'.format(
            cfg.get('nlo_emin', 0.0), cfg.get('nlo_emax', 4.0), cfg.get('nlo_ne', 401)
        ),
        'NLO_ETA = {}'.format(cfg.get('nlo_eta', 0.05)),
        'NLO_SCISSOR = {}'.format(cfg.get('nlo_scissor', 0.0)),
        "NLO_COMPONENTS = {!r}   # 'all', 'diag' or a list such as ['xyz', 'yyy']".format(
            'all' if molecule else cfg.get('nlo_components', 'all')
        ),
        'NLO_RESPONSES = {!r}   # any of shift, injection, shg'.format(tuple(responses)),
        'NLO_DIPOLES = {}   # Löwdin position dipoles in r and r_{{;a}} (needs the internal basis)'.format(
            bool(cfg.get('nlo_dipoles', not _uses_projwfc(cfg)))
        ),
        'NLO_SYMMETRY = True   # irreducible wedge of the dense grid (QE symmetries)',
        'NLO_SHG_TERMS = {}   # SHG split into interband / intraband terms at w and 2w'.format(
            bool(cfg.get('nlo_shg_terms', False))
        ),
        'NLO_TWOD = {}   # sheet units of a 2D material (shift nm uA/V^2, SHG pm^2/V)'.format(
            two_d
        ),
        'NLO_SLAB_HEIGHT = None   # bohr; None = the cell height along c',
        'NLO_MOLECULE = {}   # isolated molecule in a box: Gamma point, beta tensor and beta_HRS'.format(
            molecule
        ),
        "NLO_COUPLING = {!r}   # molecules: 'none', 'monopole', 'hartree', 'hartree+alda'".format(
            cfg.get('nlo_coupling', 'hartree+alda')
        ),
        'NLO_COMPLEMENT_SHIFT = 30.0   # molecules: PAO complement this far above the HOMO (eV)',
        '# Metals: the Fermi-surface terms (nonlinear Drude, Berry-curvature dipole) of the SHG and of',
        "# the zero-frequency photocurrent (pcr_/pci_ files); 'auto' detects a metallic channel. A metal",
        '# needs an electronic temperature (K); tau (fs) is the intraband relaxation (None: hbar/eta).',
        'NLO_FERMI_SURFACE = {!r}'.format(True if cfg.get('nlo_metal') else 'auto'),
        'NLO_TEMPERATURE = {}'.format(
            cfg.get('nlo_temperature', 0.0) if cfg.get('nlo_metal') else 0.0
        ),
        'NLO_TAU = {}'.format(cfg.get('nlo_tau', 20.0) if cfg.get('nlo_metal') else None),
        '# Second-order interband coherences of metals damped with NLO_COHERENCE_DAMPING x eta (1: one',
        '# dephasing rate, the insulator convention; 2: adiabatic switching, = velocity-gauge Kubo).',
        'NLO_COHERENCE_DAMPING = {}'.format(
            cfg.get('nlo_coherence_damping', 1.0) if cfg.get('nlo_metal') else 1.0
        ),
        '',
    ]
    if cfg.get('nlo_coupled'):
        lines += [
            '# Coupled optical response (coupled_optical_response): the dielectric function and the',
            '# SHG with local fields, ALDA and a long-range kernel, level by level (3D crystals,',
            '# one spin channel, norm-conserving pseudopotentials). Each level is a self-consistent',
            '# solve per energy: start from 12^3-16^3, converge the k-grid (GaAs: 24^3-32^3).',
            'COUPLED_NK = ({n}, {n}, {n})'.format(n=int(cfg.get('coupled_nk', 16))),
            'COUPLED_KERNELS = {!r}'.format(
                tuple(
                    cfg.get(
                        'coupled_kernels',
                        ('none', 'hartree', 'hartree+alda', 'hartree+alda+bootstrap'),
                    )
                )
            ),
            'COUPLED_EMIN, COUPLED_EMAX, COUPLED_NE = {}, {}, {}'.format(
                cfg.get('coupled_emin', 0.0),
                cfg.get('coupled_emax', 5.0),
                cfg.get('coupled_ne', 51),
            ),
            'COUPLED_SHG_ENERGIES = {!r}   # fundamental photon energies of the coupled SHG; [] skips it'.format(
                list(cfg.get('coupled_shg_energies', [0.1]))
            ),
            'COUPLED_COMPONENTS = {!r}'.format(cfg.get('coupled_components', ['xyz'])),
            'COUPLED_ETA = {}'.format(cfg.get('coupled_eta', 0.1)),
            'COUPLED_LRC_ALPHA = 0.2   # alpha of the LRC level (Botti et al. 2004)',
            '',
        ]
    return lines


def _nonlinear_run_lines(cfg):
    """run_nonlinear() of main.py: nonlinear_optics and, optionally, coupled_optical_response."""
    lines = [
        '',
        'def run_nonlinear():',
        '    """Shift / injection currents and SHG from the real-space PAO Hamiltonian.',
        '',
        '    nonlinear_optics() (and coupled_optical_response()) interpolate HRs on their own dense',
        '    grids, so they run right after pao_hamiltonian() (before interpolated_hamiltonian /',
        "    pao_eigh release HRs), on the extended basis of the run's pseudopotentials.",
        '    """',
        '    p = PAOFLOW.PAOFLOW(',
        '        workpath=HERE,',
        '        outputdir=OUTPUTDIR,',
        '        savedir=SAVEDIR,',
        '        smearing=SMEARING,',
        '        npool=NPOOL,',
        '        save_overlaps=SAVE_OVERLAPS,',
        '        verbose=False,',
        '    )',
        '',
    ]
    lines.extend(_projection_lines(cfg, configuration="'extended'"))
    lines += [
        '    p.projectability(pthr=PTHR, k_weights=True)',
        '    p.pao_hamiltonian()',
    ]
    lines += _nonlinear_call_lines(cfg)
    lines += ['', '    p.finish_execution()', '']
    return lines


def _spin_response_parts(cfg):
    """Constants and run_spin_response() of main.py (:mod:`PAOFLOW.gen.questions.spin_response`)."""
    from .questions.spin_response import spin_response_lines

    constants, body = spin_response_lines(cfg)
    at = body.index('__PROJECTIONS__')
    return constants, body[:at] + _projection_lines(cfg, configuration='STD_BASIS') + body[at + 1 :]


def _nonlinear_call_lines(cfg):
    """The nonlinear_optics (and coupled_optical_response) calls of run_nonlinear() on ``p``."""
    lines = [
        '    p.nonlinear_optics(',
        '        nk=NLO_NK, emin=NLO_EMIN, emax=NLO_EMAX, ne=NLO_NE, eta=NLO_ETA, scissor=NLO_SCISSOR,',
        "        components=NLO_COMPONENTS, shift_current='shift' in NLO_RESPONSES,",
        "        injection_current='injection' in NLO_RESPONSES,",
        "        second_harmonic='shg' in NLO_RESPONSES, position_dipoles=NLO_DIPOLES,",
        '        symmetry=NLO_SYMMETRY, shg_terms=NLO_SHG_TERMS, twoD=NLO_TWOD,',
        '        slab_height=NLO_SLAB_HEIGHT, molecule=NLO_MOLECULE,',
        '        coupling=(NLO_COUPLING if NLO_MOLECULE else None),',
        '        complement_shift=NLO_COMPLEMENT_SHIFT, fermi_surface=NLO_FERMI_SURFACE,',
        '        temperature=NLO_TEMPERATURE, relaxation_time=NLO_TAU,',
        '        coherence_damping=NLO_COHERENCE_DAMPING,',
        '    )',
    ]
    if cfg.get('nlo_coupled'):
        lines += [
            '    p.coupled_optical_response(',
            '        nk=COUPLED_NK, kernels=COUPLED_KERNELS, emin=COUPLED_EMIN, emax=COUPLED_EMAX,',
            '        ne=COUPLED_NE, second_harmonic=bool(COUPLED_SHG_ENERGIES),',
            '        shg_energies=COUPLED_SHG_ENERGIES, components=COUPLED_COMPONENTS, eta=COUPLED_ETA,',
            '        scissor=NLO_SCISSOR, lrc_alpha=COUPLED_LRC_ALPHA, position_dipoles=NLO_DIPOLES,',
            '        temperature=NLO_TEMPERATURE, relaxation_time=NLO_TAU,',
            '    )',
        ]
    return lines


def build_run_script(cfg: dict) -> str:
    """Assemble a full property-run main.py from the collected config."""
    props = cfg['properties']
    separate = ('optical', 'emissivity', 'nonlinear', 'spin_susceptibility', 'doped_transport')
    has_om = 'orbital_magnetization' in props
    has_separate_om = om.separate_run(cfg)
    if has_separate_om:
        separate += ('orbital_magnetization',)
    # the window of the filtered states would change the other responses of run_properties()
    has_separate_orbital = oc.separate_run(cfg)
    standard_props = [p for p in props if p not in separate and p not in RUN_MODIFIERS]
    has_doped = 'doped_transport' in props
    has_optical = 'optical' in props or 'emissivity' in props
    has_emissivity = 'emissivity' in props
    has_nonlinear = 'nonlinear' in props
    has_spin_response = 'spin_susceptibility' in props
    needs_spin = any(p in SPIN_PROPERTIES for p in props)
    needs_energy_window = any(p in ENERGY_WINDOW_PROPERTIES for p in props)
    # a sparse run solves only the bands its properties ask for: no full range to suggest
    suggests_window = needs_energy_window and 'sparse' not in props

    lines = [HEADER]

    # ---- editable constants ------------------------------------------- #
    lines.append('')
    lines.append('# ----------------------------------------------------------------------- #')
    lines.append('# Configuration  (edit freely)                                            #')
    lines.append('# ----------------------------------------------------------------------- #')
    lines.append('HERE = os.path.dirname(os.path.abspath(__file__))')
    lines.append('SAVEDIR = os.path.join(HERE, {!r})'.format(cfg['savedir']))
    lines.append(_format_upfs_line(cfg['upfs']))
    lines.append('BASISPATH = os.path.join(HERE, {!r}) + os.sep'.format(cfg['basisdir']))
    lines.append('OUTPUTDIR = {!r}'.format(cfg['outputdir']))
    lines.append('')
    lines.append('NPOOL = {}'.format(cfg['npool']))
    lines.append('SMEARING = {!r}'.format(cfg['smearing']))
    lines.append(
        'SPIN_ORBIT = {}   # set True for spin-orbit (noncollinear) runs'.format(cfg['spin_orbit'])
    )
    lines.append(
        'STD_BASIS = {!r}   # basis configuration for standard properties'.format(cfg['std_basis'])
    )
    lines.append('PTHR = 0.95   # projectability threshold')
    lines.append(
        f'SAVE_OVERLAPS = {_uses_projwfc(cfg)}   # True reads QE projwfc.x overlaps (projwfc projector)'
    )
    lines.append('')
    lines.append('IBRAV = {}'.format(cfg['ibrav']))
    lines.append('NK = {}   # k-points along the band path'.format(cfg['nk']))
    lines.extend(_band_path_constant_lines(cfg))
    lines.append('')
    lines.append('# Energy grid for DOS / transport / Hall properties (eV, relative to E_F).')
    if 'sparse' not in props:
        lines.append('# The full PAO band range is printed as a suggestion at run time')
        lines.append('# (see suggest_energy_window); edit these values to match your needs.')
    lines.append('EMIN, EMAX, NE = {}, {}, {}'.format(cfg['emin'], cfg['emax'], cfg['ne']))
    if 'dos' in props:
        lines.append('DO_PDOS = {}'.format(cfg['do_pdos']))
    if 'transport' in props:
        lines.append('TMIN, TMAX, NT = 300.0, 300.0, 1   # temperature grid (K) for transport')
    lines.append('')
    lines.append('# Double-grid interpolation (denser FFT grid). Set to None to skip.')
    if cfg['interpolate'] and cfg.get('is_2d'):
        # a slab: one k-point across the vacuum, nothing to interpolate there
        lines.append('NFFT = ({n}, {n}, 1)'.format(n=cfg['nfft']))
    elif cfg['interpolate']:
        lines.append('NFFT = ({n}, {n}, {n})'.format(n=cfg['nfft']))
    else:
        lines.append('NFFT = None')
    lines.append('')
    lines.extend(extra_constant_lines(cfg))
    if has_nonlinear:
        lines.extend(_nonlinear_constant_lines(cfg))
    if has_spin_response:
        lines.extend(_spin_response_parts(cfg)[0])
    if has_om:
        lines.extend(om.constant_lines(cfg))
    lines.extend(oc.constant_lines(cfg))

    # ---- basis generation --------------------------------------------- #
    lines.append(BASIS_GEN_BLOCK)
    if suggests_window:
        lines.append(ENERGY_RANGE_BLOCK)
    lines.extend(modify_hamiltonian_lines(cfg))

    # ---- standard property run ---------------------------------------- #
    if standard_props:
        lines.append('')
        lines.append('def run_properties():')
        lines.append('    """Standard properties on the {} basis."""'.format(cfg['std_basis']))
        body = ['    p = PAOFLOW.PAOFLOW(']
        body.append('        workpath=HERE,')
        body.append('        outputdir=OUTPUTDIR,')
        body.append('        savedir=SAVEDIR,')
        body.append('        smearing=SMEARING,')
        body.append('        npool=NPOOL,')
        body.append('        save_overlaps=SAVE_OVERLAPS,')
        body.append('        verbose=False,')
        body.append('    )')
        body.append('')
        body.extend(_projection_lines(cfg, configuration='STD_BASIS'))
        body.append('    p.projectability(pthr=PTHR, k_weights=True)')
        body.append('    p.pao_hamiltonian()' if has_separate_orbital else oc.hamiltonian_line(cfg))
        body.append('')
        body.extend(topology_search_lines(cfg))
        body.extend(_emit_standard_properties(standard_props, needs_spin, cfg))
        lines.extend(with_restart(body, cfg))
        lines.append('')
        lines.append('    p.finish_execution()')
        lines.append('')

    # ---- optical run (separate, extended basis) ----------------------- #
    if has_optical:
        lines.append('')
        lines.append('def run_optical():')
        lines.append(
            '    """Optical properties: extended basis + position dipoles in the velocity.'
        )
        lines.append('')
        lines.append(
            '    The dielectric tensor needs the complete velocity operator (position dipoles),'
        )
        lines.append('    so it runs as a separate PAOFLOW instance on the extended basis.')
        if has_emissivity:
            lines.append('')
            lines.append('    Emissivity (Fresnel directional reflectivity, spectral and total')
            lines.append('    hemispherical emissivity) is computed from the diagonal dielectric')
            lines.append('    function in the same call.')
        lines.append('    """')
        lines.append('    p = PAOFLOW.PAOFLOW(')
        lines.append('        workpath=HERE,')
        lines.append('        outputdir=OUTPUTDIR,')
        lines.append('        savedir=SAVEDIR,')
        lines.append('        smearing=SMEARING,')
        lines.append('        npool=NPOOL,')
        lines.append('        save_overlaps=SAVE_OVERLAPS,')
        lines.append('        verbose=False,')
        lines.append('    )')
        lines.append('')
        lines.extend(_projection_lines(cfg, configuration="'extended'"))
        lines.append('    p.projectability(pthr=PTHR, k_weights=True)')
        lines.append('    p.pao_hamiltonian()')
        lines.append('    if NFFT is not None:')
        lines.append(
            '        p.interpolated_hamiltonian(nfft1=NFFT[0], nfft2=NFFT[1], nfft3=NFFT[2]%s)'
            % _interpolation_argument(cfg)
        )
        lines.append('    p.pao_eigh()')
        lines.append('')
        lines.append('    # Position dipoles of the PAO orbitals complete the velocity operator')
        lines.append(
            '    # (the non-local term would double count: PAOFLOW docs, position-dipoles.md).'
        )
        lines.append('    p.gradient_and_momenta(position_dipoles=True)')
        lines.append('    p.adaptive_smearing()')
        if has_emissivity:
            lines.append("    p.dielectric_tensor(emax=10.0, ne=801, d_tensor='diag', delta=0.1,")
            lines.append('                        emissivity=True, emis_angles=(0.0, 30.0, 60.0),')
            lines.append('                        emis_ntheta=90, emis_temperature=300.0)')
        else:
            lines.append("    p.dielectric_tensor(emax=10.0, ne=801, d_tensor='diag', delta=0.1)")
        lines.append('')
        lines.append('    p.finish_execution()')
        lines.append('')

    # ---- non-linear optics (extended basis, needs HRs) ----------------- #
    if has_nonlinear:
        lines.extend(_nonlinear_run_lines(cfg))

    # ---- spin susceptibility (spinors, needs HRs) ---------------------- #
    if has_spin_response:
        lines.extend(_spin_response_parts(cfg)[1])

    # ---- orbital currents with the window (own instance) --------------- #
    if has_separate_orbital:
        lines.extend(
            oc.separate_run_lines(
                _projection_lines(cfg, configuration='STD_BASIS'),
                _interpolation_argument(cfg),
                _orbital_current_calls(cfg),
                cfg,
            )
        )

    # ---- orbital magnetization without dipoles (own instance) ----------- #
    if has_separate_om:
        lines.extend(
            om.separate_run_lines(
                _projection_lines(cfg, configuration='STD_BASIS'), _interpolation_argument(cfg)
            )
        )

    # ---- doped semiconductor (smearing=None) ---------------------------- #
    lines.extend(
        doped_transport_run_lines(
            cfg, _projection_lines(cfg, configuration='STD_BASIS'), _interpolation_argument(cfg)
        )
    )

    # ---- main --------------------------------------------------------- #
    lines.append('')
    lines.append('def main():')
    lines.append('    if not os.path.isdir(SAVEDIR):')
    lines.append('        print("{} not found. Run pw.x (scf then nscf) first.".format(SAVEDIR))')
    lines.append('        sys.exit(1)')
    lines.append('')
    if not _uses_projwfc(cfg):
        lines.append("    ensure_basis(preset='extended')")
    lines.append('    if "MPI" in globals():')
    lines.append('        MPI.COMM_WORLD.Barrier()')
    lines.append('')
    if standard_props:
        lines.append('    run_properties()')
    if has_optical:
        lines.append('    run_optical()')
    if has_nonlinear:
        lines.append('    run_nonlinear()')
    if has_spin_response:
        lines.append('    run_spin_response()')
    if has_separate_orbital:
        lines.append('    run_orbital_currents()')
    if has_separate_om:
        lines.append('    run_orbital_magnetization()')
    if has_doped:
        lines.append('    run_doped_transport()')
    if not (standard_props or has_optical or has_nonlinear or has_spin_response or has_doped):
        lines.append('    pass  # no properties selected')
    lines.append('')
    lines.append('')
    lines.append('if __name__ == "__main__":')
    lines.append('    # An error on one MPI rank stops every rank instead of hanging the job.')
    lines.append('    from PAOFLOW.utils.mpi_guard import run_main')
    lines.append('')
    lines.append('    run_main(main)')
    lines.append('')

    return '\n'.join(apply_modifications(lines, cfg))


def _linear_response_lines(cfg):
    """PAOFLOW call of the linear-response (Kubo-Bastin) property, from the ``lr_*`` keys of ``cfg``.

    Parameters
    ----------
    cfg : dict
        Run configuration (:func:`PAOFLOW.gen.questions.linear_response.assemble_linear_response`).

    Returns
    -------
    list of str
        The lines of ``main.py``: one commented :meth:`PAOFLOW.PAOFLOW.PAOFLOW.kubo_response` call
        (:func:`PAOFLOW.gen.questions.linear_response.linear_response_calls`); it writes
        ``kubo_<observable>_<component>.dat`` with one column per term. With ``lr_frequency``, one
        :meth:`PAOFLOW.PAOFLOW.PAOFLOW.kubo_optical_response` call, which writes
        ``kubo_optical_<observable>_<component>.dat`` against the photon energy.
    """
    from .questions.linear_response import OBSERVABLES, linear_response_calls

    optical = bool(cfg.get('lr_frequency'))
    lines = [
        '    # %s: %s, components %s.'
        % (
            'Optical response (Kubo-Greenwood)'
            if optical
            else 'Linear response (Kubo-Bastin at constant broadening)',
            OBSERVABLES[cfg['lr_observable']][0],
            ', '.join(cfg['lr_components']),
        ),
    ]
    if cfg.get('is_2d'):
        lines.append(
            '    # twoD=True: sheet values in units of e^2/hbar; for an insulator 2 pi sigma_xy is'
        )
        lines.append('    # the Chern number (twice it for spin-degenerate bands).')
    for method, kwargs, comment in linear_response_calls(cfg):
        arguments = ', '.join('%s=%r' % (key, value) for key, value in kwargs.items())
        lines.append('    # %s' % comment)
        if optical:
            lines.append('    p.%s(%s)' % (method, arguments))
        else:
            lines.append('    p.%s(emin=EMIN, emax=EMAX, ne=NE, %s)' % (method, arguments))
    return lines


def _interpolation_argument(cfg):
    """``, interpolation='...'`` of ``bands`` and ``interpolated_hamiltonian`` ('' when standard).

    Parameters
    ----------
    cfg : dict
        Run configuration with ``interpolation`` (:data:`PAOFLOW.gen.questions.run.INTERPOLATION_ROUTES`).

    Returns
    -------
    str
    """
    route = cfg.get('interpolation', 'standard')
    return '' if route == 'standard' else ', interpolation=%r' % route


def _orbital_hall_lines() -> list[str]:
    """The ``p.orbital_Hall(...)`` line of ``main.py``.

    Returns
    -------
    list of str
        One line: the L_z current along x for a field along y.
    """
    return [
        # The orbital (L) operator is built inside orbital_Hall from the PAO shells (or by
        # orbital_operator before it); [[0, 1, 2]] is sigma^{L_z}_{xy}, as for the spin Hall.
        '    p.orbital_Hall(emin=EMIN, emax=EMAX, o_tensor=[[0, 1, 2]])',
    ]


def _orbital_current_calls(cfg: dict) -> list[str]:
    """The orbital-current calls of ``run_orbital_currents()``: orbital Hall, orbital Kubo.

    Parameters
    ----------
    cfg : dict
        Run configuration.

    Returns
    -------
    list of str
    """
    calls = _orbital_hall_lines() if 'orbital_Hall' in cfg['properties'] else []
    if oc.orbital_kubo(cfg):
        calls += _linear_response_lines(cfg)
    return calls


def _emit_standard_properties(props: list[str], needs_spin: bool, cfg: dict) -> list[str]:
    """Emit the ordered PAOFLOW calls for the chosen standard properties."""
    body = []
    selected = set(props)

    # Band structure (and topology) come right after the Hamiltonian.
    if 'bands' in selected:
        if _wants_explicit_band_path(cfg):
            body.append('    p.bands(ibrav=IBRAV, nk=NK, band_path=BAND_PATH,')
            body.append(
                "            high_sym_points=HIGH_SYM, fname='bands'%s)"
                % _interpolation_argument(cfg)
            )
        else:
            body.append(
                "    p.bands(ibrav=IBRAV, nk=NK, fname='bands'%s)" % _interpolation_argument(cfg)
            )
    if 'site_projected_bands' in selected:
        body.append('    p.site_projected_bands(site_proj=SITE_ATOMS)')

    if 'topology' in selected:
        body.append('    p.topology(Berry=True, eff_mass=True, spol=2, ipol=0, jpol=1)')

    body.append('')
    body.append('    if NFFT is not None:')
    body.append(
        '        p.interpolated_hamiltonian(nfft1=NFFT[0], nfft2=NFFT[1], nfft3=NFFT[2]%s)'
        % _interpolation_argument(cfg)
    )
    body.append('    p.pao_eigh()')
    body.append('')
    if 'jdos' in selected:
        body.append('    p.jdos(delta=JDOS_DELTA, emin=0.0, emax=JDOS_EMAX, ne=JDOS_NE)')
        body.append('')

    if selected & ENERGY_WINDOW_PROPERTIES and 'sparse' not in cfg['properties']:
        body.append('    # Print the full PAO band range as a suggested energy window.')
        body.append('    suggest_energy_window(p)')
        body.append('')

    if 'fermi_surface' in selected:
        body.append('    p.fermi_surface()')
    if 'spin_texture' in selected:
        # spin_texture builds the spin operator (from the shells of the save, or the one of a
        # spinful model) when it is not there yet.
        body.append('    p.spin_texture()')

    # the itinerant part of the orbital magnetization reads the velocity of the orbital centres;
    # with other velocity properties (default dipoles) it runs in run_orbital_magnetization()
    om_here = 'orbital_magnetization' in selected and not om.separate_run(cfg)
    no_dipoles = om_here and cfg.get('om_method') != 'aca'
    if 'transport' in selected and cfg.get('do_hall'):
        body.append(
            '    p.gradient_and_momenta(band_curvature=True%s)  # the Hall and Nernst tensors'
            % (', position_dipoles=False' if no_dipoles else '')
        )
    elif no_dipoles:
        body.append(
            '    p.gradient_and_momenta(position_dipoles=False)  # the velocity of the orbital centres'
        )
    else:
        body.append('    p.gradient_and_momenta()')
    body.append('    p.adaptive_smearing()')
    separate_orbital = oc.separate_run(cfg)
    if not separate_orbital:
        body.extend(oc.operator_lines(cfg))
    mesh_start = len(body)

    if 'dos' in selected:
        body.extend(oc.pdos_lines(cfg))
    if 'spin_Hall' in selected:
        # Do not pre-build the spin operator here: spin_Hall builds it
        # internally with the correct do_spin_orbit flag from the DFT data.
        if cfg.get('shc_atoms'):
            body.append(
                '    p.spin_Hall(emin=EMIN, emax=EMAX, s_tensor=[[0, 1, 2]], shc_proj=SHC_ATOMS)'
            )
        else:
            body.append('    p.spin_Hall(emin=EMIN, emax=EMAX, s_tensor=[[0, 1, 2]])')
    if 'orbital_Hall' in selected and not separate_orbital:
        body.extend(_orbital_hall_lines())
    if 'anomalous_Hall' in selected:
        body.append('    p.anomalous_Hall(do_ac=True, emin=EMIN, emax=EMAX, a_tensor=[[0, 1]])')
    if 'linear_response' in selected and not (separate_orbital and oc.orbital_kubo(cfg)):
        body.extend(_linear_response_lines(cfg))
    if 'transport' in selected:
        body.append('    p.transport(tmin=TMIN, tmax=TMAX, nt=NT, emin=EMIN, emax=EMAX,')
        if cfg.get('do_hall'):
            body.append('                ne=NE, do_hall=True, write_to_file=True)')
        else:
            body.append('                ne=NE, write_to_file=True)')
    if 'rashba_edelstein' in selected:
        body.append('    p.rashba_edelstein(emin=EMIN, emax=EMAX, ne=NE)')
    if om_here:
        body.extend(om.call_lines())

    if 'sparse' in cfg['properties'] and len(body) > mesh_start:
        # one mesh pass for all of them; apart, each property the last pass lacks costs a pass
        fused = ['    ' + line for line in body[mesh_start:]]
        body[mesh_start:] = ['    with p.sparse.fused():', *fused]

    return body


def build_acbn0_bond_script(cfg):
    """Assemble the main.acbn0.py of the sACBN0 bond U (tetrahedral sp semiconductors).

    PAOFLOW alone on the save of the working directory (an nscf run on a full, unshifted grid):
    the bond function, its self-interaction (ww|ww) and the self-consistent U = (ww|ww)/eps1(0)
    (:meth:`PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0`). No pw.x runs.
    """
    lines = [HEADER]
    lines.append('')
    lines.append('# ----------------------------------------------------------------------- #')
    lines.append('# Configuration  (edit freely)                                            #')
    lines.append('# ----------------------------------------------------------------------- #')
    lines.append('HERE = os.path.dirname(os.path.abspath(__file__))')
    lines.append('SAVEDIR = {!r}'.format(cfg['savedir']))
    lines.append(_format_upfs_line(cfg['upfs']))
    lines.append('BASISPATH = os.path.join(HERE, {!r}) + os.sep'.format(cfg['basisdir']))
    lines.append('OUT = {!r}'.format(cfg['outputdir']))
    lines.append('')
    lines.append(
        '# sACBN0 bond U of a diamond or zinc-blende crystal: the Hubbard manifold is the four'
    )
    lines.append(
        '# occupied sp bonds of the cell, the correction the scissor -U P_B / 2 on their projector,'
    )
    lines.append(
        '# and U = (ww|ww) / eps1(0), with (ww|ww) the self-interaction of the bond function built'
    )
    lines.append('# from the PAO orbitals, iterated to self-consistency with PAOFLOW alone')
    lines.append(
        '# (PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0). The save must come from an nscf run on a full,'
    )
    lines.append('# unshifted n x n x n grid.')
    lines.append('NFFT = {}   # interpolation grid of the optics (NFFT^3)'.format(cfg['bond_nfft']))
    lines.append(
        'EPS_START = {!r}   # eps_inf of the first corrected run (None: the DFT eps1(0))'.format(
            cfg['bond_eps_start']
        )
    )
    lines.append('TOL = {!r}   # convergence threshold on U (eV)'.format(cfg['bond_tol']))
    lines.append(
        'FLOOR = {!r}   # minimum adaptive width of eps2 (eV; None: the energy step)'.format(
            cfg['bond_floor']
        )
    )
    lines.append(
        'IBRAV = {}   # bands along the standard path of this lattice in every run (0: none)'.format(
            cfg['ibrav']
        )
    )
    lines.append('NK = {}'.format(cfg['nk']))
    lines.append('')
    lines.append(BASIS_GEN_BLOCK)
    lines.append('')
    lines.append('def main():')
    lines.append("    ensure_basis(preset='extended')")
    lines.append('    if "MPI" in globals():')
    lines.append('        MPI.COMM_WORLD.Barrier()')
    lines.append('    p = PAOFLOW.PAOFLOW(')
    lines.append('        workpath=HERE,')
    lines.append('        outputdir=OUT,')
    lines.append('        savedir=os.path.join(HERE, SAVEDIR),')
    lines.append("        smearing='gauss',")
    lines.append('        npool=1,')
    lines.append('        verbose=False,')
    lines.append('    )')
    lines.append(
        '    # the bond function needs the radial tables of the basis (internal projections)'
    )
    lines.append("    p.projections(basispath=BASISPATH, configuration='extended')")
    lines.append('    p.projectability(pthr=0.95, k_weights=True)')
    lines.append('    p.pao_hamiltonian()')
    lines.append(
        '    # DFT reference (U = 0), first corrected run, then U_out = (ww|ww) / eps1(0)[U_in]'
    )
    lines.append('    # until |U_out - U_in| < TOL; every run writes OUT/bond_<tag>_<U>, the loop')
    lines.append('    # OUT/loop.json and the bond function OUT/bond_function.json.')
    lines.append('    res = p.bond_acbn0(')
    lines.append('        eps_start=EPS_START,')
    lines.append('        nfft=NFFT,')
    lines.append('        floor=FLOOR,')
    lines.append('        tol=TOL,')
    lines.append('        ibrav=IBRAV or None,')
    lines.append('        nk=NK,')
    lines.append('    )')
    lines.append('    if RANK == 0 and res is not None:')
    lines.append("        state = 'converged' if res['converged'] else 'NOT converged'")
    lines.append(
        "        print('\\nBond U = {:.4f} eV ({}), (ww|ww) = {:.4f} eV'.format(res['U_sc'], state, "
        "res['wwww_eV']))"
    )
    lines.append('    p.finish_execution()')
    lines.append('')
    lines.append('')
    lines.append('if __name__ == "__main__":')
    lines.append('    # An error on one MPI rank stops every rank instead of hanging the job.')
    lines.append('    from PAOFLOW.utils.mpi_guard import run_main')
    lines.append('')
    lines.append('    run_main(main)')
    lines.append('')
    return '\n'.join(lines)


def build_acbn0_bond_plot_script(cfg):
    """Assemble the plot.acbn0.py of the bond U: bands and eps2 of the DFT and the last run."""
    body = [
        'import json',
        'import numpy as np',
        'import matplotlib.pyplot as plt',
        'from PAOFLOW.inputs.read_pao_output import read_band_path_PAO',
        '',
        "loop = os.path.join(OUTPUTDIR, 'loop.json')",
        'if not os.path.exists(loop) and _missing(None):',
        '    return',
        'with open(loop) as fh:',
        '    res = json.load(fh)',
        "runs = res.get('runs') or []",
        'if not runs and _missing(None):',
        '    return',
        'shown = [runs[0]] if len(runs) == 1 else [runs[0], runs[-1]]',
        'fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))',
        'sym_points = None',
        'for r, col in zip(shown, _SPIN_COLORS):',
        "    folder = os.path.join(OUTPUTDIR, 'bond_%s_%.4f' % (r['tag'], r['U_in']))",
        "    label = 'U = %.3f eV' % r['U_in']",
        "    fb = os.path.join(folder, 'bands_0.dat')",
        '    if os.path.exists(fb):',
        '        b = np.loadtxt(fb)[:, 1:]',
        "        b = b - b[:, res['nocc'] - 1].max()",
        '        ax1.plot(b, color=col, lw=0.8)',
        '        ax1.plot([], color=col, label=label)',
        "        kp = os.path.join(folder, 'kpath_points.txt')",
        '        if os.path.exists(kp):',
        '            sym_points = read_band_path_PAO(kp)',
        "    fe = os.path.join(folder, 'epsi_xx.dat')",
        '    if os.path.exists(fe):',
        '        e, e2 = np.loadtxt(fe, usecols=(0, 1), unpack=True)',
        "        ax2.plot(e, e2, color=col, label='%s, eps1(0) = %.2f' % (label, r['eps1(0)']))",
        'y_lim = _ewin()',
        'ax1.set_ylim(*y_lim)',
        'if sym_points is None:',
        '    ax1.xaxis.set_visible(False)',
        'else:',
        '    ax1.set_xticks(sym_points[0])',
        '    ax1.set_xticklabels(sym_points[1])',
        "    ax1.vlines(sym_points[0], y_lim[0], y_lim[1], color='gray', lw=0.5)",
        "ax1.set_ylabel('E - E(VBM) (eV)')",
        'ax1.legend()',
        "ax2.set_xlabel('photon energy (eV)')",
        "ax2.set_ylabel(r'$\\varepsilon_2$')",
        'ax2.set_xlim(left=0)',
        'ax2.legend()',
        "U = res.get('U_sc', runs[-1]['U_in'])",
        "fig.suptitle('sACBN0 bond U = %.3f eV, (ww|ww) = %.2f eV' % (U, res['wwww_eV']))",
        'plt.tight_layout()',
        'plt.show()',
    ]
    header = PLOT_HEADER.replace('__OUTPUTDIR__', repr(cfg['outputdir']))
    header = header.replace('__EMIN__', repr(float(cfg.get('emin', -8.0))))
    header = header.replace('__EMAX__', repr(float(cfg.get('emax', 4.0))))
    lines = [header, '', '']
    lines.extend(_plot_func('plot_bond_u', body))
    lines.append('')
    lines.append('def main():')
    lines.append('    global EMIN, EMAX')
    lines.append(
        "    parser = argparse.ArgumentParser(description='Bands and eps2 of the sACBN0 bond U.')"
    )
    lines.append("    parser.add_argument('--emin', type=float, default=None,")
    lines.append("                        help='Lower energy-axis limit (eV, rel. VBM).')")
    lines.append("    parser.add_argument('--emax', type=float, default=None,")
    lines.append("                        help='Upper energy-axis limit (eV, rel. VBM).')")
    lines.append('    args = parser.parse_args()')
    lines.append('    EMIN = args.emin if args.emin is not None else EMIN')
    lines.append('    EMAX = args.emax if args.emax is not None else EMAX')
    lines.append('    plot_bond_u()')
    lines.append('')
    lines.append('')
    lines.append('if __name__ == "__main__":')
    lines.append('    main()')
    lines.append('')
    return '\n'.join(lines)


def _sacbn0_lines(options):
    """The SACBN0 constant of the ACBN0 script (keyword arguments of ACBN0)."""
    lines = [
        '',
        '# sACBN0: screened Coulomb interaction of the Hubbard shells (see the parameters of',
        '# PAOFLOW.ACBN0.ACBN0: mapping, screening, rpa_*, screened_shells, screening_constraint).',
        '# The RPA needs the internal projections and the full, unshifted k grid of the nscf run.',
        'SACBN0 = dict(',
    ]
    lines.extend('    {}={!r},'.format(key, value) for key, value in options.items())
    lines.append(')')
    return lines


def build_acbn0_script(cfg):
    """Assemble an ACBN0 / eACBN0 main.py from the collected config."""
    if cfg.get('sacbn0') == 'bond':
        return build_acbn0_bond_script(cfg)
    use_v = cfg['use_intersite_v']
    hubbard = cfg['hubbard']
    sacbn0 = cfg.get('sacbn0_options') or {}

    lines = [HEADER]
    lines.append('')
    lines.append('from PAOFLOW import GPAO')
    if use_v:
        lines.append('from PAOFLOW.ACBN0 import ACBN0, eACBN0')
        lines.append(
            'from PAOFLOW.utils.qe_launch import mpi_prefix, python_bin, qe_bin, qe_options'
        )
    else:
        lines.append('from PAOFLOW.ACBN0 import ACBN0')
        lines.append(
            'from PAOFLOW.utils.qe_launch import mpi_prefix, python_bin, qe_bin, qe_options'
        )
    lines.append('')
    lines.append('# ----------------------------------------------------------------------- #')
    lines.append('# Configuration  (edit freely)                                            #')
    lines.append('# ----------------------------------------------------------------------- #')
    lines.append('HERE = os.path.dirname(os.path.abspath(__file__))')
    lines.append('PREFIX = {!r}'.format(cfg['prefix']))
    lines.append(_format_upfs_line(cfg['upfs']))
    lines.append('BASISPATH = os.path.join(HERE, {!r}) + os.sep'.format(cfg['basisdir']))
    lines.append('OUT = {!r}'.format(cfg['outputdir']))
    lines.append('')
    lines.append(
        '# Parallel launch commands and executable paths (edit the defaults to your machine).'
    )
    lines.append(
        '# PAOFLOW_* variables take precedence: paoflow-studio sets them from its Runs tab'
    )
    lines.append('# (ranks, Quantum ESPRESSO build, pw.x options such as -nk 4).')
    lines.append('MPI_QE = mpi_prefix({!r})'.format(cfg['mpi_qe']))
    lines.append("MPI_PY = mpi_prefix({!r}, 'PAOFLOW_MPI_PY')".format(cfg['mpi_py']))
    lines.append("MPI_HARTREE = mpi_prefix({!r}, 'PAOFLOW_MPI_HARTREE')".format(cfg['mpi_hartree']))
    lines.append('QE_PATH = qe_bin({!r})'.format(cfg['qe_path']))
    lines.append("QE_OPTIONS = qe_options('')   # pw.x options, e.g. -nk 4")
    lines.append('PY_PATH = python_bin({!r})'.format(cfg['py_path']))
    lines.append('')
    lines.append(
        'PROJECTION = {!r}   # ortho-atomic projections fit the Hubbard U'.format(cfg['projection'])
    )
    lines.append('CONV_THR = {}'.format(cfg['conv_thr']))
    lines.append('IBRAV = {}'.format(cfg['ibrav']))
    lines.append('NK = {}'.format(cfg['nk']))
    lines.extend(_band_path_constant_lines(cfg))
    lines.append('')
    lines.append('# Residual tolerance for the Gaussian fit of the pseudo wavefunctions.')
    lines.append('# Loosen (e.g. 0.05 - 0.1) if ACBN0 raises "Could not optimize the wfcs";')
    lines.append('# ONCV / fully-relativistic pseudos often need a looser value than 0.01.')
    lines.append('GAUSSIAN_THRESHOLD = {}'.format(cfg['gaussian_threshold']))
    lines.append('')
    lines.append(
        f'USE_LOCAL_BASIS = {not _uses_projwfc(cfg)}   # False -> QE projwfc.x projectors '
        '(required for eACBN0 V)'
    )
    if sacbn0:
        lines.extend(_sacbn0_lines(sacbn0))
    lines.append('')
    lines.append('# Hubbard manifolds and their initial U (eV).')
    lines.append('HUBBARD_INIT = {')
    for orb, val in hubbard:
        lines.append(f'    {orb!r}: {val},')
    lines.append('}')
    if use_v:
        lines.append('')
        lines.append(
            'V_CUTOFF = {}   # intersite neighbour cutoff (Angstrom)'.format(cfg['v_cutoff'])
        )
        lines.append('V_INIT = {}     # initial intersite V (eV)'.format(cfg['v_init']))
    lines.append('')
    lines.append(BASIS_GEN_BLOCK)
    lines.append('')
    if _uses_projwfc(cfg):
        lines.append(PROJWFC_TEMPLATE_BLOCK)
        lines.append('')
    lines.append('def compute_bands(label):')
    lines.append('    """Reconstruct the PAO band structure from the current <PREFIX>.save')
    lines.append('    using the minimal basis and dump it to OUT/bands_<label>_0.dat.')
    lines.append('    """')
    lines.append('    p = PAOFLOW.PAOFLOW(')
    lines.append('        workpath=HERE,')
    lines.append('        outputdir=OUT,')
    lines.append("        savedir='{}.save'.format(PREFIX),")
    lines.append("        smearing='gauss',")
    lines.append('        npool=1,')
    if _uses_projwfc(cfg):
        lines.append('        save_overlaps=True,')
    lines.append('        verbose=False,')
    lines.append('    )')
    if _uses_projwfc(cfg):
        lines.append('    p.read_atomic_proj_QE()')
    else:
        lines.append('    # Standard basis for the projections, as required for ACBN0.')
        lines.append("    p.projections(basispath=BASISPATH, configuration='standard')")
    lines.append('    p.projectability(pthr=0.95, k_weights=True)')
    lines.append('    p.pao_hamiltonian()')
    if _wants_explicit_band_path(cfg):
        lines.append('    p.bands(ibrav=IBRAV, nk=NK, band_path=BAND_PATH,')
        lines.append("            high_sym_points=HIGH_SYM, fname='bands_{}'.format(label))")
    else:
        lines.append("    p.bands(ibrav=IBRAV, nk=NK, fname='bands_{}'.format(label))")
    lines.append('    p.finish_execution()')
    lines.append('')
    lines.append('')
    lines.append('def main():')
    if _uses_projwfc(cfg):
        lines.append('    ensure_projwfc_template()')
    else:
        lines.append("    ensure_basis(preset='extended')")
    lines.append('    if "MPI" in globals():')
    lines.append('        MPI.COMM_WORLD.Barrier()')
    lines.append('')
    lines.append('    # ------------------------------------------------------------------ #')
    lines.append('    # Plain DFT reference + ACBN0 self-consistent on-site U               #')
    lines.append('    # ------------------------------------------------------------------ #')
    lines.append('    a = ACBN0(')
    lines.append('        PREFIX,')
    lines.append("        workdir='./',")
    lines.append('        mpi_qe=MPI_QE,')
    lines.append('        mpi_python=MPI_PY,')
    lines.append('        mpi_hartree=MPI_HARTREE,')
    lines.append('        qe_options=QE_OPTIONS,')
    lines.append('        qe_path=QE_PATH,')
    lines.append('        python_path=PY_PATH,')
    lines.append('        outputdir=OUT,')
    lines.append('        projection=PROJECTION,')
    lines.append('        use_local_basis=USE_LOCAL_BASIS,')
    lines.append('        basispath=BASISPATH,')
    lines.append("        configuration='standard',")
    lines.append('        gaussian_threshold=GAUSSIAN_THRESHOLD,')
    if sacbn0:
        lines.append('        **SACBN0,')
    lines.append('    )')
    lines.append(
        '    # First QE run: a plain-DFT scf (every U at 1e-4 eV: QE rejects exactly 0) that seeds the'
    )
    lines.append('    # charge density for the loop and gives the uncorrected reference bands.')
    lines.append('    a.set_hubbard_parameters({k: 1.0e-4 for k in HUBBARD_INIT})')
    lines.append('    a.run_dft(PREFIX, a.uspecies, a.uVals)')
    lines.append("    compute_bands('DFT')")
    lines.append('')
    lines.append('    a.set_hubbard_parameters(dict(HUBBARD_INIT))')
    lines.append('    a.optimize_hubbard_U(convergence_threshold=CONV_THR)')
    lines.append("    compute_bands('U')")
    lines.append('    converged_U = dict(a.uVals)')
    lines.append("    print('\\nConverged U values:')")
    lines.append('    for k, v in converged_U.items():')
    lines.append("        print('  {} : {:.4f} eV'.format(k, v))")
    if use_v:
        lines.append('')
        lines.append('    # ------------------------------------------------------------------ #')
        lines.append('    # eACBN0: joint on-site U + intersite V                               #')
        lines.append('    # ------------------------------------------------------------------ #')
        lines.append('    e = eACBN0(')
        lines.append('        PREFIX,')
        lines.append("        workdir='./',")
        lines.append('        mpi_qe=MPI_QE,')
        lines.append('        mpi_python=MPI_PY,')
        lines.append('        mpi_hartree=MPI_HARTREE,')
        lines.append('        qe_options=QE_OPTIONS,')
        lines.append('        qe_path=QE_PATH,')
        lines.append('        python_path=PY_PATH,')
        lines.append('        outputdir=OUT,')
        lines.append('        projection=PROJECTION,')
        lines.append('        use_local_basis=USE_LOCAL_BASIS,')
        lines.append('        basispath=BASISPATH,')
        lines.append("        configuration='standard',")
        lines.append('        gaussian_threshold=GAUSSIAN_THRESHOLD,')
        lines.append('    )')
        lines.append('    e.set_hubbard_parameters(converged_U)')
        lines.append('    e.set_intersite_pairs(cutoff=V_CUTOFF, V_init=V_INIT)')
        lines.append('    e.print_intersite_pairs()')
        lines.append(
            '    e.optimize_hubbard_UV(convergence_threshold=CONV_THR, max_iter=25, mixing=0.7)'
        )
        lines.append('    e.run_dft(PREFIX, e.uspecies, e.uVals)')
        lines.append("    compute_bands('UV')")
        lines.append("    print('\\nFinal U values:')")
        lines.append('    for k, v in e.uVals.items():')
        lines.append("        print('  {} : {:.4f} eV'.format(k, v))")
        lines.append("    print('\\nFinal V values:')")
        lines.append('    for k, v in e.vVals.items():')
        lines.append("        print('  {} : {:.4f} eV'.format(k, v))")
    lines.append('')
    lines.append('')
    lines.append('if __name__ == "__main__":')
    lines.append('    # An error on one MPI rank stops every rank instead of hanging the job.')
    lines.append('    from PAOFLOW.utils.mpi_guard import run_main')
    lines.append('')
    lines.append('    run_main(main)')
    lines.append('')

    return '\n'.join(lines)


# --------------------------------------------------------------------------- #
# Phonon workflow builder
# --------------------------------------------------------------------------- #
def _pp_dir_line(cfg):
    """Render the ``PP_DIR = ...`` constant for the phonon script."""
    ppd = cfg.get('pp_dir', 'HERE')
    if ppd in ('', 'HERE', '.'):
        return 'PP_DIR = HERE   # directory containing the UPF pseudopotentials'
    if os.path.isabs(ppd):
        return f'PP_DIR = {ppd!r}'
    return f'PP_DIR = os.path.join(HERE, {ppd!r})'


def _hubbard_file_line(cfg):
    """Render the ``HUBBARD_FILE = ...`` constant for the phonon script."""
    hf = (cfg.get('hubbard_file', '') or '').strip()
    if not hf:
        return 'HUBBARD_FILE = None   # pw.x input with a HUBBARD card (on-site U injected)'
    if os.path.isabs(hf):
        return f'HUBBARD_FILE = {hf!r}'
    return f'HUBBARD_FILE = os.path.join(HERE, {hf!r})'


def _derive_ph_command(pw_command):
    """Derive a ``ph.x`` command from the user's ``pw.x`` command.

    Keeps any parallelisation flags (e.g. ``-npool 4``, which ``ph.x`` also
    accepts) by swapping only the executable token; falls back to ``ph.x`` when
    no ``pw.x`` token is present.
    """
    pw_command = (pw_command or 'pw.x').strip()
    if 'pw.x' in pw_command:
        return pw_command.replace('pw.x', 'ph.x')
    return 'ph.x'


def build_phonon_script(cfg):
    """Assemble a main.phonon.py harmonic-phonon workflow from the config.

    The generated script drives the finite-displacement phonon workflow in
    three phases (generate displaced supercells -> run pw.x -> analyse forces),
    which can be run together or one at a time (handy on HPC schedulers).
    """
    sc = cfg['supercell']
    mesh = cfg['mesh']

    lines = []
    lines.append('#!/usr/bin/env python3')
    lines.append('"""PAOFLOW harmonic-phonon workflow (generated by paoflow_gen.py).')
    lines.append('')
    lines.append('Finite-displacement phonons via phonopy.  The workflow runs in three')
    lines.append('phases, which can be invoked separately:')
    lines.append('')
    lines.append('    python main.phonon.py generate   # write displaced-supercell QE inputs')
    lines.append('    python main.phonon.py run        # run pw.x on every displaced supercell')
    lines.append('    python main.phonon.py analyse    # forces -> fc2 -> bands / DOS / thermal')
    lines.append('')
    lines.append('When BORN is enabled the same three phases also write, run and harvest the')
    lines.append('Born-charge / dielectric calculation (ph.x DFPT or lelfield pw.x), so the')
    lines.append('phonon bands include the LO-TO splitting (non-analytical correction).')
    lines.append('')
    lines.append('``all`` (the default) runs the three phases in sequence:')
    lines.append('')
    lines.append('    python main.phonon.py')
    lines.append('')
    lines.append('On HPC, run the phases separately so pw.x can go through the scheduler.')
    lines.append('All lengths follow the phonopy QE convention (Bohr).')
    lines.append('"""')
    lines.append('')
    lines.append('import argparse')
    lines.append('import glob')
    lines.append('import os')
    lines.append('import subprocess')
    lines.append('import sys')
    lines.append('')
    lines.append('from PAOFLOW import PAOFLOW')
    lines.append('from PAOFLOW.utils.qe_launch import mpi_prefix, qe_command')
    lines.append('')
    lines.append('# ----------------------------------------------------------------------- #')
    lines.append('# Configuration  (edit freely)                                            #')
    lines.append('# ----------------------------------------------------------------------- #')
    lines.append('HERE = os.path.dirname(os.path.abspath(__file__))')
    lines.append('SAVEDIR = os.path.join(HERE, {!r})'.format(cfg['savedir']))
    lines.append('OUTPUTDIR = {!r}'.format(cfg['outputdir']))
    lines.append("PHONON_DIR = 'phonon'   # sub-directory (under OUTPUTDIR) for the supercells")
    lines.append('PREFIX = {!r}'.format(cfg['prefix']))
    lines.append(_pp_dir_line(cfg))
    lines.append('')
    lines.append('# Finite-displacement settings.')
    lines.append(f'SUPERCELL_MATRIX = {sc}   # scalar, length-3 or 3x3')
    lines.append('DISPLACEMENT = {}   # displacement amplitude (Bohr)'.format(cfg['displacement']))
    lines.append('MESH = [{}, {}, {}]   # q-mesh for DOS / thermal properties'.format(*mesh))
    lines.append('UNITS = {!r}   # frequency units for the outputs'.format(cfg['units']))
    lines.append(
        'DO_THERMAL = {}   # free energy, entropy and heat capacity'.format(cfg['do_thermal'])
    )
    lines.append('')
    lines.append('# Born charges & high-frequency dielectric tensor (LO-TO / NAC).')
    lines.append(
        'BORN = {}   # compute Z* + epsilon_inf and apply the LO-TO correction'.format(
            bool(cfg.get('born', False))
        )
    )
    lines.append(
        "BORN_METHOD = {!r}   # 'dfpt' (ph.x) or 'field' (lelfield pw.x)".format(
            cfg.get('born_method', 'dfpt')
        )
    )
    lines.append("FIELD_STRENGTH = 0.001   # efield (a.u.) for BORN_METHOD='field'")
    lines.append("NBERRYCYC = 3            # Berry-phase cycles for BORN_METHOD='field'")
    lines.append(
        "BORN_FILE = os.path.join(HERE, OUTPUTDIR, PHONON_DIR, 'BORN')   # written by the analyse phase"
    )
    lines.append('')
    lines.append('# Vibrational (ionic) dielectric function eps(w) = eps_inf + ionic')
    lines.append('# (lattice resonances -> reststrahlen band).  Needs the Born charges.')
    lines.append(
        'VIBDIELECTRIC = {}   # compute the ionic dielectric eps(w)'.format(
            bool(cfg.get('vibdielectric', False))
        )
    )
    lines.append(
        'VIBDIELECTRIC_GAMMA = {}   # phonon linewidth (in UNITS) damping eps(w)'.format(
            cfg.get('vibdielectric_gamma', 4.0)
        )
    )
    lines.append(
        "VIBDIELECTRIC_DIR = 'vibdielectric'   # sub-dir (under OUTPUTDIR) for the eps files"
    )
    lines.append(
        'VIBDIELECTRIC_EMISSIVITY = {}   # reststrahlen emissivity (1 - R) from eps(w)'.format(
            bool(cfg.get('vibdielectric_emissivity', False))
        )
    )
    lines.append(
        'VIBDIELECTRIC_EMIS_TEMP = {!r}   # temperature(s) (K) for total hemispherical emissivity'.format(
            cfg.get('vibdielectric_emis_temp', [300.0])
        )
    )
    lines.append('')
    lines.append('# Quasi-harmonic approximation (QHA): isotropic volume scan combining the')
    lines.append('# static E(V) with the harmonic F_vib(T, V) -> V(T), thermal expansion,')
    lines.append('# bulk modulus, Gibbs energy, Cp and the Gruneisen parameter.')
    lines.append(
        'QHA = {}   # run the quasi-harmonic volume scan'.format(bool(cfg.get('qha', False)))
    )
    lines.append(
        'QHA_NVOLUMES = {}   # sampled volumes: 5 (full EOS fit) or 3 (parabolic fit)'.format(
            int(cfg.get('qha_nvolumes', 5))
        )
    )
    lines.append(
        'QHA_STRAIN = {}   # maximum linear strain of the scan'.format(cfg.get('qha_strain', 0.02))
    )
    lines.append(
        "QHA_EOS = {!r}   # 'vinet', 'birch_murnaghan' or 'murnaghan' (QHA_NVOLUMES >= 4)".format(
            cfg.get('qha_eos', 'vinet')
        )
    )
    lines.append('QHA_TMIN = {}   # minimum temperature (K)'.format(cfg.get('qha_tmin', 0.0)))
    lines.append('QHA_TMAX = {}   # maximum temperature (K)'.format(cfg.get('qha_tmax', 1000.0)))
    lines.append('QHA_TSTEP = {}   # temperature step (K)'.format(cfg.get('qha_tstep', 10.0)))
    lines.append(
        'QHA_PRESSURE = {}   # external pressure (GPa) added as a pV term'.format(
            cfg.get('qha_pressure', 0.0)
        )
    )
    lines.append("QHA_DIR = 'qha'   # sub-directory (under OUTPUTDIR) for the volume scan")
    lines.append('')
    lines.append('# HUBBARD card injected into the force (and lelfield) inputs.  Only on-site')
    lines.append('# U parameters are kept; intersite V lines are dropped (their atom indices')
    lines.append('# are not valid for the supercell).')
    lines.append(_hubbard_file_line(cfg))
    lines.append('')
    lines.append('# Dispersion path in fractional reciprocal coordinates.  None derives a')
    lines.append('# high-symmetry path automatically from IBRAV below (falling back to the')
    lines.append('# optional seekpath package when IBRAV is 0).  To override, give a list of')
    lines.append('# segments and matching tick labels, e.g.')
    lines.append('#   Q_PATH = [[[0.5, 0.5, 0.5], [0.0, 0.0, 0.0]],')
    lines.append('#             [[0.0, 0.0, 0.0], [0.5, 0.0, 0.5]]]')
    lines.append("#   Q_LABELS = ['L', '$\\\\Gamma$', 'X']")
    lines.append(
        'IBRAV = {}   # QE Bravais lattice index for the default q-path'.format(cfg['ibrav'])
    )
    lines.append('Q_PATH = None')
    lines.append('Q_LABELS = None')
    lines.append('Q_NPOINTS = 101   # q-points per path segment')
    lines.append('')
    lines.append(
        '# pw.x launch settings for the supercell SCF runs (edit the defaults to your machine;'
    )
    lines.append('# the PAOFLOW_* variables, set by the paoflow-studio Runs tab, take precedence).')
    lines.append('MPI_QE = mpi_prefix({!r})'.format(cfg['mpi_qe']))
    lines.append(
        "QE_PW = qe_command('pw.x', {!r})   # pw.x command (may include flags, e.g. 'pw.x -npool 4')".format(
            cfg.get('qe_pw', 'pw.x')
        )
    )
    lines.append(
        "QE_PH = qe_command('ph.x', {!r})   # ph.x command for the Born DFPT run".format(
            _derive_ph_command(cfg.get('qe_pw', 'pw.x'))
        )
    )
    lines.append('')
    lines.append('')
    lines.append('def _make_paoflow():')
    lines.append('    """Fresh PAOFLOW instance reading the unit-cell structure from SAVEDIR."""')
    lines.append('    return PAOFLOW.PAOFLOW(')
    lines.append('        workpath=HERE,')
    lines.append('        outputdir=OUTPUTDIR,')
    lines.append('        savedir=SAVEDIR,')
    lines.append('        verbose=True,')
    lines.append('    )')
    lines.append('')
    lines.append('')
    lines.append('def generate():')
    lines.append('    """Phase 1: write a QE SCF input for every displaced supercell."""')
    lines.append('    p = _make_paoflow()')
    lines.append('    p.phonons(')
    lines.append('        supercell_matrix=SUPERCELL_MATRIX,')
    lines.append('        displacement_distance=DISPLACEMENT,')
    lines.append('        phonon_dir=PHONON_DIR,')
    lines.append('        pp_dir=PP_DIR,')
    lines.append('        prefix=PREFIX,')
    lines.append('        hubbard_file=HUBBARD_FILE,')
    lines.append('        forces=None,')
    lines.append('    )')
    lines.append('    if BORN:')
    lines.append('        p.born_charges(')
    lines.append('            supercell_matrix=SUPERCELL_MATRIX,')
    lines.append('            method=BORN_METHOD,')
    lines.append('            phonon_dir=PHONON_DIR,')
    lines.append('            pp_dir=PP_DIR,')
    lines.append('            prefix=PREFIX,')
    lines.append('            field_strength=FIELD_STRENGTH,')
    lines.append('            nberrycyc=NBERRYCYC,')
    lines.append('            hubbard_file=HUBBARD_FILE,')
    lines.append('            forces=None,')
    lines.append('        )')
    lines.append('    if QHA:')
    lines.append('        p.quasi_harmonic(')
    lines.append('            supercell_matrix=SUPERCELL_MATRIX,')
    lines.append('            displacement_distance=DISPLACEMENT,')
    lines.append('            nvolumes=QHA_NVOLUMES,')
    lines.append('            strain=QHA_STRAIN,')
    lines.append('            qha_dir=QHA_DIR,')
    lines.append('            pp_dir=PP_DIR,')
    lines.append('            prefix=PREFIX,')
    lines.append('            hubbard_file=HUBBARD_FILE,')
    lines.append('            forces=None,')
    lines.append('        )')
    lines.append('')
    lines.append('')
    lines.append('def _job_done(path):')
    lines.append('    """True when a pw.x output exists and reached JOB DONE."""')
    lines.append('    try:')
    lines.append('        with open(path) as fh:')
    lines.append("            return 'JOB DONE' in fh.read()")
    lines.append('    except OSError:')
    lines.append('        return False')
    lines.append('')
    lines.append('')
    lines.append('def run_supercells():')
    lines.append('    """Phase 2: run pw.x on every displaced-supercell input."""')
    lines.append('    indir = os.path.join(HERE, OUTPUTDIR, PHONON_DIR)')
    lines.append("    inputs = sorted(glob.glob(os.path.join(indir, 'supercell-*.in')))")
    lines.append('    if not inputs:')
    lines.append("        print('No supercell inputs in {}; run the generate phase first.'.format(")
    lines.append('            indir))')
    lines.append('        sys.exit(1)')
    lines.append('    pwx = QE_PW')
    lines.append('    for fin in inputs:')
    lines.append("        fout = fin[:-3] + '.out'")
    lines.append('        if _job_done(fout):')
    lines.append("            print('  skip (already done):', os.path.basename(fout))")
    lines.append('            continue')
    lines.append("        cmd = '{mpi} {pwx} -in {inp} > {out}'.format(")
    lines.append('            mpi=MPI_QE, pwx=pwx,')
    lines.append('            inp=os.path.basename(fin), out=os.path.basename(fout))')
    lines.append("        print('  running:', os.path.basename(fin))")
    lines.append('        subprocess.run(cmd, shell=True, check=True, cwd=indir)')
    lines.append('')
    lines.append('')
    lines.append('def run_born():')
    lines.append('    """Phase 2 (Born): run the ph.x (DFPT) or lelfield pw.x field inputs."""')
    lines.append('    indir = os.path.join(HERE, OUTPUTDIR, PHONON_DIR)')
    lines.append("    if BORN_METHOD == 'dfpt':")
    lines.append('        phx = QE_PH')
    lines.append("        fin = os.path.join(indir, 'ph_epsil.in')")
    lines.append('        if not os.path.isfile(fin):')
    lines.append("            print('No ph_epsil.in in {}; run the generate phase first.'.format(")
    lines.append('                indir))')
    lines.append('            sys.exit(1)')
    lines.append("        fout = os.path.join(indir, 'ph_epsil.out')")
    lines.append('        if _job_done(fout):')
    lines.append("            print('  skip (already done):', os.path.basename(fout))")
    lines.append('            return')
    lines.append("        cmd = '{mpi} {phx} -in ph_epsil.in > ph_epsil.out'.format(")
    lines.append('            mpi=MPI_QE, phx=phx)')
    lines.append("        print('  running: ph_epsil.in')")
    lines.append('        subprocess.run(cmd, shell=True, check=True, cwd=indir)')
    lines.append('    else:')
    lines.append("        inputs = sorted(glob.glob(os.path.join(indir, 'field-*.in')))")
    lines.append('        if not inputs:')
    lines.append("            print('No field-*.in in {}; run the generate phase first.'.format(")
    lines.append('                indir))')
    lines.append('            sys.exit(1)')
    lines.append('        pwx = QE_PW')
    lines.append('        for fin in inputs:')
    lines.append("            fout = fin[:-3] + '.out'")
    lines.append('            if _job_done(fout):')
    lines.append("                print('  skip (already done):', os.path.basename(fout))")
    lines.append('                continue')
    lines.append("            cmd = '{mpi} {pwx} -in {inp} > {out}'.format(")
    lines.append('                mpi=MPI_QE, pwx=pwx,')
    lines.append('                inp=os.path.basename(fin), out=os.path.basename(fout))')
    lines.append("            print('  running:', os.path.basename(fin))")
    lines.append('            subprocess.run(cmd, shell=True, check=True, cwd=indir)')
    lines.append('')
    lines.append('')
    lines.append('def run_qha():')
    lines.append(
        '    """Phase 2 (QHA): run pw.x on every volume\'s scf and displaced supercells."""'
    )
    lines.append('    base = os.path.join(HERE, OUTPUTDIR, QHA_DIR)')
    lines.append("    vol_dirs = sorted(glob.glob(os.path.join(base, 'vol-*')))")
    lines.append('    if not vol_dirs:')
    lines.append(
        "        print('No vol-* directories in {}; run the generate phase first.'.format("
    )
    lines.append('            base))')
    lines.append('        sys.exit(1)')
    lines.append('    pwx = QE_PW')
    lines.append('    for vdir in vol_dirs:')
    lines.append("        inputs = sorted(glob.glob(os.path.join(vdir, 'scf.in')))")
    lines.append("        inputs += sorted(glob.glob(os.path.join(vdir, 'supercell-*.in')))")
    lines.append('        for fin in inputs:')
    lines.append("            fout = fin[:-3] + '.out'")
    lines.append('            if _job_done(fout):')
    lines.append("                print('  skip (already done):', os.path.relpath(fout, base))")
    lines.append('                continue')
    lines.append("            cmd = '{mpi} {pwx} -in {inp} > {out}'.format(")
    lines.append('                mpi=MPI_QE, pwx=pwx,')
    lines.append('                inp=os.path.basename(fin), out=os.path.basename(fout))')
    lines.append("            print('  running:', os.path.relpath(fin, base))")
    lines.append('            subprocess.run(cmd, shell=True, check=True, cwd=vdir)')
    lines.append('')
    lines.append('')
    lines.append('def analyse():')
    lines.append('    """Phase 3: harvest forces, build fc2, write bands / DOS / thermal props."""')
    lines.append('    p = _make_paoflow()')
    lines.append('')
    lines.append('    # Forces: ingest a pre-existing FORCE_SETS when present, otherwise')
    lines.append('    # harvest the QE displaced-supercell outputs.')
    lines.append("    force_sets = os.path.join(HERE, OUTPUTDIR, PHONON_DIR, 'FORCE_SETS')")
    lines.append("    forces = force_sets if os.path.isfile(force_sets) else 'qe'")
    lines.append('')
    lines.append('    # Born charges: reuse an existing BORN file when present; otherwise')
    lines.append('    # (when BORN is enabled) harvest the QE DFPT / field output to create it.')
    lines.append('    have_born = os.path.isfile(BORN_FILE)')
    lines.append('    if BORN and not have_born:')
    lines.append('        p.born_charges(')
    lines.append('            supercell_matrix=SUPERCELL_MATRIX,')
    lines.append('            method=BORN_METHOD,')
    lines.append("            forces='qe',")
    lines.append('            phonon_dir=PHONON_DIR,')
    lines.append('            prefix=PREFIX,')
    lines.append('        )')
    lines.append('        have_born = os.path.isfile(BORN_FILE)')
    lines.append('    nac = BORN and have_born')
    lines.append('')
    lines.append('    p.phonons(')
    lines.append('        supercell_matrix=SUPERCELL_MATRIX,')
    lines.append('        displacement_distance=DISPLACEMENT,')
    lines.append('        forces=forces,')
    lines.append('        phonon_dir=PHONON_DIR,')
    lines.append('        pp_dir=PP_DIR,')
    lines.append('        prefix=PREFIX,')
    lines.append('        ibrav=IBRAV,')
    lines.append('        nac=nac,')
    lines.append('        born_file=(BORN_FILE if nac else None),')
    lines.append('        q_path=Q_PATH,')
    lines.append('        q_labels=Q_LABELS,')
    lines.append('        q_npoints=Q_NPOINTS,')
    lines.append('        mesh=MESH,')
    lines.append('        do_bands=True,')
    lines.append('        do_dos=True,')
    lines.append('        do_thermal=DO_THERMAL,')
    lines.append('        units=UNITS,')
    lines.append("        fname='phonon',")
    lines.append('    )')
    lines.append('')
    lines.append('    # Infrared spectrum (mode effective charges; requires Born charges).')
    lines.append('    if nac:')
    lines.append('        p.ir_spectrum(')
    lines.append('            supercell_matrix=SUPERCELL_MATRIX,')
    lines.append('            forces=forces,')
    lines.append('            phonon_dir=PHONON_DIR,')
    lines.append('            born_file=BORN_FILE,')
    lines.append('            units=UNITS,')
    lines.append("            fname='phonon',")
    lines.append('        )')
    lines.append('')
    lines.append(
        '    # Vibrational (ionic) dielectric eps(w) (reststrahlen; requires Born charges).'
    )
    lines.append('    if nac and VIBDIELECTRIC:')
    lines.append('        p.vibrational_dielectric(')
    lines.append('            supercell_matrix=SUPERCELL_MATRIX,')
    lines.append('            forces=forces,')
    lines.append('            phonon_dir=PHONON_DIR,')
    lines.append('            born_file=BORN_FILE,')
    lines.append('            gamma=VIBDIELECTRIC_GAMMA,')
    lines.append('            units=UNITS,')
    lines.append('            outdir=VIBDIELECTRIC_DIR,')
    lines.append('            emissivity=VIBDIELECTRIC_EMISSIVITY,')
    lines.append('            emis_temperature=VIBDIELECTRIC_EMIS_TEMP,')
    lines.append("            fname='phonon',")
    lines.append('        )')
    lines.append('')
    lines.append('    # Quasi-harmonic approximation: harvest the volume scan and write V(T),')
    lines.append('    # thermal expansion, bulk modulus, Gibbs energy, Cp and Gruneisen.')
    lines.append('    if QHA:')
    lines.append('        p.quasi_harmonic(')
    lines.append('            supercell_matrix=SUPERCELL_MATRIX,')
    lines.append('            displacement_distance=DISPLACEMENT,')
    lines.append('            nvolumes=QHA_NVOLUMES,')
    lines.append('            strain=QHA_STRAIN,')
    lines.append("            forces='qe',")
    lines.append('            qha_dir=QHA_DIR,')
    lines.append('            mesh=MESH,')
    lines.append('            t_min=QHA_TMIN,')
    lines.append('            t_max=QHA_TMAX,')
    lines.append('            t_step=QHA_TSTEP,')
    lines.append('            eos=QHA_EOS,')
    lines.append('            pressure=QHA_PRESSURE,')
    lines.append('            ibrav=IBRAV,')
    lines.append('            q_path=Q_PATH,')
    lines.append('            q_labels=Q_LABELS,')
    lines.append('            q_npoints=Q_NPOINTS,')
    lines.append('            units=UNITS,')
    lines.append("            fname='qha',")
    lines.append('        )')
    lines.append('')
    lines.append('')
    lines.append('def main():')
    lines.append('    parser = argparse.ArgumentParser(')
    lines.append("        description='PAOFLOW harmonic-phonon workflow.')")
    lines.append("    parser.add_argument('phase', nargs='?',")
    lines.append("                        choices=['generate', 'run', 'analyse', 'all'],")
    lines.append("                        default='all',")
    lines.append("                        help='Workflow phase to run (default: all).')")
    lines.append('    args = parser.parse_args()')
    lines.append('')
    lines.append('    if not os.path.isdir(SAVEDIR):')
    lines.append('        print("{} not found. Run pw.x (scf) first.".format(SAVEDIR))')
    lines.append('        sys.exit(1)')
    lines.append('')
    lines.append("    if args.phase in ('generate', 'all'):")
    lines.append('        generate()')
    lines.append("    if args.phase in ('run', 'all'):")
    lines.append('        run_supercells()')
    lines.append('        if BORN:')
    lines.append('            run_born()')
    lines.append('        if QHA:')
    lines.append('            run_qha()')
    lines.append("    if args.phase in ('analyse', 'all'):")
    lines.append('        analyse()')
    lines.append('')
    lines.append('')
    lines.append('if __name__ == "__main__":')
    lines.append('    # An error on one MPI rank stops every rank instead of hanging the job.')
    lines.append('    from PAOFLOW.utils.mpi_guard import run_main')
    lines.append('')
    lines.append('    run_main(main)')
    lines.append('')

    return '\n'.join(lines)


# --------------------------------------------------------------------------- #
# Migdal-Eliashberg post-processing builder
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Plotting-script builder
# --------------------------------------------------------------------------- #
PLOT_HEADER = r'''#!/usr/bin/env python3
"""Plotting helper for the PAOFLOW run (generated by paoflow_gen.py).

This script mirrors the property selection made when the PAOFLOW driver was
generated.  Run it after the PAOFLOW calculation has produced its output files
and pick what to plot from the menu:

    python plot.py

The energy window and property y-axis limits can be set on the command line:

    python plot.py --emin -5 --emax 5 --ymin 0 --ymax 100

Pass ``--all`` to plot every available quantity without any prompting (the
menu and axis-limit prompts are skipped and the generated defaults are used):

    python plot.py --all

and are also asked for interactively when the script runs (press Enter to keep
the default / command-line value).  EMIN/EMAX set the energy axis (vertical for
band plots, horizontal for the energy-resolved property plots) and default to
the window identified when the driver was generated.  YMIN/YMAX set the property
y-axis and default to automatic scaling.  Optical spectra always start at 0 on
the energy axis.

The plots use the helpers in PAOFLOW.GPAO.
"""

import argparse
import glob
import os
import sys

from PAOFLOW import GPAO


HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUTDIR = os.path.join(HERE, __OUTPUTDIR__)

pplt = GPAO.GPAO()

# Default energy window (eV, relative to E_F) identified when the driver was
# generated.  Overridable on the command line via --emin/--emax.  YMIN/YMAX
# default to None (automatic axis limits) and can be set via --ymin/--ymax.
EMIN = __EMIN__
EMAX = __EMAX__
YMIN = None
YMAX = None


def _ewin():
    """Energy-axis window (EMIN, EMAX) used for band / energy-resolved plots."""
    return (EMIN, EMAX)


def _ewin_optical():
    """Energy-axis window for optical spectra (always starts at 0)."""
    return (0.0, EMAX)


def _ylim():
    """Property-axis limits (YMIN, YMAX), or None for automatic scaling."""
    if YMIN is None and YMAX is None:
        return None
    return (YMIN, YMAX)


def _dos_mag_lim(fnames):
    """Magnitude-axis limits for DOS/PDOS plots.

    When the user sets YMIN/YMAX those win.  Otherwise the magnitude axis is
    rescaled to the data that falls inside the chosen energy window [EMIN, EMAX]
    so that limiting the energy range actually zooms the curve (important for
    metals, whose largest DOS peaks may sit far outside the window).
    """
    if YMIN is not None or YMAX is not None:
        return _ylim()
    if isinstance(fnames, str):
        fnames = [fnames]
    import numpy as np

    peak = 0.0
    for fn in fnames:
        if not fn:
            continue
        try:
            data = np.loadtxt(fn)
        except (OSError, ValueError):
            continue
        if data.ndim != 2 or data.shape[1] < 2:
            continue
        es = data[:, 0]
        mag = data[:, 1:]
        mask = (es >= EMIN) & (es <= EMAX)
        if not mask.any():
            continue
        peak = max(peak, float(np.nanmax(np.abs(mag[mask]))))
    if peak <= 0.0:
        return None
    return (0.0, 1.1 * peak)


def _ask_float(prompt, default):
    """Prompt for a float, accepting Enter to keep *default* (may be None)."""
    shown = 'auto' if default is None else default
    try:
        raw = input('{} [{}]: '.format(prompt, shown)).strip()
    except EOFError:
        return default
    if raw == '':
        return default
    if raw.lower() in ('auto', 'none'):
        return None
    try:
        return float(raw)
    except ValueError:
        print('  (invalid number, keeping {})'.format(shown))
        return default


def _one(pattern):
    """Return the first OUTPUTDIR file matching *pattern* (or None).

    Patterns are written with an optional '<prefix>.' in front (e.g.
    '*.bands_0.dat').  PAOFLOW may write the files either with that prefix
    ('Si.bands_0.dat') or without it ('bands_0.dat'), so a '*.' pattern
    falls back to the prefix-less form.
    """
    hits = sorted(glob.glob(os.path.join(OUTPUTDIR, pattern)))
    if not hits and pattern.startswith('*.'):
        hits = sorted(glob.glob(os.path.join(OUTPUTDIR, pattern[2:])))
    return hits[0] if hits else None


def _many(pattern):
    """Return all OUTPUTDIR files matching *pattern* (sorted).

    As with _one, a '*.' pattern also matches prefix-less files.
    """
    hits = sorted(glob.glob(os.path.join(OUTPUTDIR, pattern)))
    if not hits and pattern.startswith('*.'):
        hits = sorted(glob.glob(os.path.join(OUTPUTDIR, pattern[2:])))
    return hits


def _missing(*names):
    """Warn about missing output files; return True if anything is missing."""
    gone = [n for n in names if n is None]
    if gone:
        print("  (output file(s) not found in {}; run PAOFLOW first)".format(OUTPUTDIR))
        return True
    return False


def _file_energy_range(fname):
    """Return (min, max) of the energy column of *fname*, or None."""
    if not fname:
        return None
    import numpy as np

    try:
        data = np.loadtxt(fname)
    except (OSError, ValueError):
        return None
    if data.ndim != 2 or data.shape[0] == 0:
        return None
    es = data[:, 0]
    return (float(np.nanmin(es)), float(np.nanmax(es)))


def _default_energy_window():
    """Default energy window for the prompts.

    When a DOS file is present its energy grid is used so that the DOS fills
    the side-by-side panel (the DOS is usually computed on a narrower grid than
    the bands).  Otherwise the window identified when the driver was generated
    is kept.
    """
    return _file_energy_range(_one('*.dosdk_0.dat'))


_SPIN_COLORS = ['tab:blue', 'tab:red', 'tab:green', 'tab:orange']


def _spin_channels(pattern):
    """Return ([files], [labels]) for the spin channels of *pattern*.

    The generated patterns target the first spin channel through a '_0' tag.
    A spin-polarized (nspin=2) run also writes the '_1' channel; when present
    both files are returned so the two channels can be overlaid in one figure.
    """
    f0 = _one(pattern)
    if f0 is None:
        return [], []
    files, labels = [f0], ['spin up']
    f1 = _one(pattern.replace('_0.', '_1.'))
    if f1 is not None:
        files.append(f1)
        labels.append('spin down')
    return files, labels


def _overlay_transport(files, labels, title, y_label, scale=1.0, min_zero=False):
    """Overlay the diagonal-averaged transport tensor of several files.

    Used for spin-polarized conductivity / Seebeck output, where each spin
    channel is written to its own file: both channels are drawn on a single
    figure (one line per spin and temperature).
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from PAOFLOW.inputs.read_pao_output import read_transport_PAO

    fig = plt.figure()
    fig.suptitle(title)
    ax = fig.add_subplot(111)
    ic = 0
    ymax = 0.0
    for fn, base in zip(files, labels):
        enes, temps, tensors = read_transport_PAO(fn)
        for it, temp in enumerate(temps):
            trace = scale * np.einsum('eii->e', tensors[it]) / 3.0
            lbl = base if len(temps) == 1 else '{}, T={:g}'.format(base, temp)
            ax.plot(enes, trace, color=_SPIN_COLORS[ic % len(_SPIN_COLORS)], label=lbl)
            ymax = max(ymax, float(np.nanmax(np.abs(trace))))
            ic += 1
    ax.set_xlim(*_ewin())
    yl = _ylim()
    if yl is not None:
        ax.set_ylim(*yl)
    elif min_zero and ymax > 0.0:
        ax.set_ylim(0.0, 1.1 * ymax)
    ax.set_xlabel('Energy (eV)')
    ax.set_ylabel(y_label)
    ax.legend()
    plt.show()


def _overlay_bands_dos(band_files, dos_files, labels, sym_file, title):
    """Bands beside DOS with both spin channels overlaid on one figure.

    Reproduces plot_dos_beside_bands but loops over the spin channels so
    that the two channels share a single bands panel and a single DOS panel.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from PAOFLOW.inputs.read_pao_output import (
        read_bands_PAO,
        read_dos_PAO,
        read_band_path_PAO,
    )

    sym_points = read_band_path_PAO(sym_file) if sym_file else None
    y_lim = _ewin()

    fig = plt.figure()
    spec = gridspec.GridSpec(ncols=2, nrows=1, width_ratios=[5, 1])
    fig.suptitle(title)
    ax_b = fig.add_subplot(spec[0])
    ax_d = fig.add_subplot(spec[1])

    nk = 1
    dos_peak = 0.0
    for i, (fb, fd, lbl) in enumerate(zip(band_files, dos_files, labels)):
        col = _SPIN_COLORS[i % len(_SPIN_COLORS)]
        bands = read_bands_PAO(fb)
        nk = bands.shape[1]
        for j, b in enumerate(bands):
            ax_b.plot(b, color=col, label=lbl if j == 0 else None)
        es, dos = read_dos_PAO(fd)
        ax_d.plot(dos, es, color=col, label=lbl)
        mask = (es >= y_lim[0]) & (es <= y_lim[1])
        if mask.any():
            dos_peak = max(dos_peak, float(np.nanmax(np.abs(dos[mask]))))

    ax_b.set_xlim(0, nk - 1)
    ax_b.set_ylim(*y_lim)
    if sym_points is None:
        ax_b.xaxis.set_visible(False)
    else:
        ax_b.set_xticks(sym_points[0])
        ax_b.set_xticklabels(sym_points[1])
        ax_b.vlines(sym_points[0], y_lim[0], y_lim[1], color='gray')
    ax_b.set_ylabel(r'$\epsilon$($\mathbf{k}$) (eV)', fontsize=12)
    ax_b.legend()

    xl = _ylim()
    if xl is not None:
        ax_d.set_xlim(*xl)
    elif dos_peak > 0.0:
        ax_d.set_xlim(0.0, 1.1 * dos_peak)
    ax_d.set_ylim(*y_lim)
    ax_d.yaxis.set_visible(False)
    ax_d.set_xlabel('DOS')

    plt.tight_layout()
    plt.show()
'''


#: ``_pdos_groups`` of plot.py (written with the projected DOS): the PDOS files of the first
#: spin channel grouped by atom and shell (Löwdin orbitals) or by atom and l (atomic spheres).
PDOS_GROUPS_HELPER = r'''def _pdos_groups(kind):
    """PDOS files of the first spin channel, grouped for pplt.plot_pdos.

    kind 'atomic': the Löwdin orbitals summed over m, by atom and shell (Si1 3p).
    kind 'sphere': the atomic spheres by atom and l (Si1 p), and the interstitial;
    the channels below 2% of the largest are left out. Beyond 8 groups the 7 largest
    are kept and the rest summed in 'other'.
    Returns (files, labels, psum_inds, y_lim); files is empty without data.
    """
    import re
    import numpy as np

    names = sorted(
        os.path.basename(f) for f in glob.glob(os.path.join(OUTPUTDIR, '*pdos*_0.dat'))
    )
    adaptive = any('pdosdk' in name for name in names)
    groups = {}
    for name in names:
        if ('pdosdk' in name) != adaptive or '_sum_' in name:
            continue
        if kind == 'sphere':
            match = re.match(r'^([^_]+?)(?:_([a-z]))?_sphere_pdos(?:dk)?_0\.dat$', name)
            if match is None:
                continue
            key = match.group(1) + (' ' + match.group(2) if match.group(2) else '')
        else:
            match = re.match(r'^([^_]+)_(.+?)_pdos(?:dk)?_0\.dat$', name)
            if match is None or '_sphere_' in name:
                continue
            orbital = match.group(2)
            shell = orbital[:2] if re.match(r'\d[a-z]', orbital) else orbital
            key = match.group(1) + ' ' + shell
        groups.setdefault(key, []).append(os.path.join(OUTPUTDIR, name))
    if not groups:
        return [], [], [], None
    data = {f: np.loadtxt(f) for members in groups.values() for f in members}
    energy = next(iter(data.values()))[:, 0]
    mask = (energy >= EMIN) & (energy <= EMAX)
    if not mask.any():
        mask = np.ones_like(energy, dtype=bool)

    def peak(members):
        return float(np.max(np.abs(sum(data[f][:, 1] for f in members)[mask])))

    peaks = {key: peak(members) for key, members in groups.items()}
    if kind == 'sphere':
        top = max(peaks.values())
        groups = {key: files for key, files in groups.items() if peaks[key] >= 0.02 * top}
    if len(groups) > 8:
        ranked = sorted(groups, key=lambda key: -peaks[key])
        rest = ranked[7:]
        other = [f for key in rest for f in groups[key]]
        groups = {key: groups[key] for key in sorted(ranked[:7])}
        groups['other (%d)' % len(rest)] = other
    files, labels, inds = [], [], []
    for key, members in groups.items():
        inds.append(list(range(len(files), len(files) + len(members))))
        files += members
        labels.append(key)
    largest = max(peak(members) for members in groups.values())
    if YMIN is not None or YMAX is not None:
        y_lim = _ylim()
    else:
        y_lim = (0.0, 1.1 * largest) if largest > 0.0 else None
    return files, labels, inds, y_lim

'''


# Plot-function bodies keyed by an internal id.  Each value is a list of source
# lines for a ``plot_<id>()`` function in the generated script.
def _plot_func(name, body_lines):
    return [f'def {name}():'] + ['    ' + ln for ln in body_lines] + ['']


def _nonlinear_plot_entries(cfg, funcs, menu):
    """plot.py functions and menu entries of the non-linear and coupled optics run."""
    two_d = bool(cfg.get('is_2d', False))

    def guarded(call_lines):
        # every GPAO NLO plot raises FileNotFoundError when the run did not write its files
        return (
            ['try:']
            + ['    ' + ln for ln in call_lines]
            + ['except FileNotFoundError:', '    _missing(None)']
        )

    entries = [
        ('Shift current', 'plot_shift_current',
         [f"pplt.plot_nonlinear(OUTPUTDIR, 'shift', two_d={two_d}, y_lim=_ylim())"]),
        ('Injection current', 'plot_injection_current',
         [f"pplt.plot_nonlinear(OUTPUTDIR, 'injectc', two_d={two_d}, y_lim=_ylim())"]),
        ('SHG susceptibility (|chi|, Re, Im)', 'plot_shg',
         [f"pplt.plot_nonlinear(OUTPUTDIR, 'shg', part=part, two_d={two_d}, y_lim=_ylim())"]),
    ]  # fmt: skip
    for label, fname, call in entries:
        body = guarded(call)
        if fname == 'plot_shg':
            body = ["for part in ('abs', 'real', 'imag'):"] + ['    ' + ln for ln in body]
        funcs += _plot_func(fname, body)
        menu.append((label, fname))
    if cfg.get('nlo_metal'):
        funcs += _plot_func(
            'plot_photocurrent_channels',
            [
                '# metals: zero-frequency photocurrent by channel (shift, injection, BCD, Drude)',
                "comps = [os.path.basename(f)[4:-4] for f in _many('pcr_*.dat')]",
                'comps = [c for c in comps if len(c) == 3]',
                'if not comps:',
                '    _missing(None)',
                'for comp in comps:',
                f'    pplt.plot_photocurrent_channels(OUTPUTDIR, comp, two_d={two_d})',
            ],
        )
        menu.append(('Photocurrent of a metal by channel', 'plot_photocurrent_channels'))
    if cfg.get('nlo_shg_terms') or cfg.get('nlo_metal'):
        funcs += _plot_func(
            'plot_shg_terms',
            [
                '# one figure per SHG component: interband / intraband terms at w and 2w',
                "comps = [os.path.basename(f)[5:-4] for f in _many('shgr_*.dat')]",
                'comps = [c for c in comps if len(c) == 3]',
                'if not comps:',
                '    _missing(None)',
                'for comp in comps:',
                f'    pplt.plot_shg_terms(OUTPUTDIR, comp, two_d={two_d})',
            ],
        )
        menu.append(('SHG by term (interband / intraband, w / 2w)', 'plot_shg_terms'))
    if cfg.get('nlo_coupled'):
        funcs += _plot_func(
            'plot_coupled_dielectric',
            guarded(
                [
                    "pplt.plot_coupled_response(OUTPUTDIR, 'epsilon', 'imag')",
                    "pplt.plot_coupled_response(OUTPUTDIR, 'epsilon', 'real')",
                ]
            ),
        )
        menu.append(('Dielectric function at the kernel levels', 'plot_coupled_dielectric'))
        funcs += _plot_func(
            'plot_coupled_shg',
            guarded(["pplt.plot_coupled_response(OUTPUTDIR, 'shg', 'abs')"]),
        )
        menu.append(('SHG at the kernel levels', 'plot_coupled_shg'))
    if cfg.get('nlo_molecule'):
        funcs += _plot_func('plot_molecular_beta', guarded(['pplt.plot_molecular_beta(OUTPUTDIR)']))
        menu.append(('Molecular hyperpolarizability (beta)', 'plot_molecular_beta'))
    return funcs, menu


def build_plot_script(cfg: dict) -> str:
    """Assemble a plot.py that mimics the property selection in *cfg*."""
    props = cfg['properties']
    has_bands = 'bands' in props
    has_dos = 'dos' in props
    has_optical = 'optical' in props or 'emissivity' in props
    has_emissivity = 'emissivity' in props
    do_pdos = cfg.get('do_pdos', False)

    funcs = []  # source for each plot_<id> function
    menu = []  # ordered list of (label, func_name)

    if has_bands:
        funcs += _plot_func(
            'plot_band_structure',
            [
                "files, labels = _spin_channels('*.bands_0.dat')",
                "sp = _one('*.kpath_points.txt')",
                'if not files:',
                '    _missing(None)',
                '    return',
                'if len(files) > 1:',
                "    pplt.plot_bands(files, sym_points=sp, title='Band structure',",
                '                    y_lim=_ewin(), labels=labels, cols=_SPIN_COLORS[:len(files)])',
                'else:',
                "    pplt.plot_bands(files[0], sym_points=sp, title='Band structure', y_lim=_ewin())",
            ],
        )
        menu.append(('Band structure', 'plot_band_structure'))

    if has_dos:
        dos_body = [
            "files, labels = _spin_channels('*.dosdk_0.dat')",
            'if not files:',
            '    _missing(None)',
            '    return',
            'if len(files) > 1:',
            "    pplt.plot_pdos(files, title='Density of states', x_lim=_ewin(),",
            '                   y_lim=_dos_mag_lim(files), labels=labels)',
            'else:',
            "    pplt.plot_dos(files[0], title='Density of states', x_lim=_ewin(), y_lim=_dos_mag_lim(files[0]))",
        ]
        if do_pdos:
            method = cfg.get('pdos_method', 'atomic')
            for kind, title in (
                ('atomic', 'Projected DOS'),
                ('sphere', 'Projected DOS (atomic spheres)'),
            ):
                if method in (kind, 'both'):
                    dos_body += [
                        'pdos, labels, groups, y_lim = _pdos_groups(%r)' % kind,
                        'if pdos:',
                        '    pplt.plot_pdos(pdos, title=%r, x_lim=_ewin(), y_lim=y_lim,' % title,
                        '                   labels=labels, psum_inds=groups)',
                    ]
            funcs += PDOS_GROUPS_HELPER.splitlines()
        funcs += _plot_func('plot_density_of_states', dos_body)
        menu.append(('DOS / projected DOS', 'plot_density_of_states'))

    # Per the workflow: when both bands and DOS are present, offer the combined
    # side-by-side plot via plot_dos_beside_bands.
    if has_bands and has_dos:
        funcs += _plot_func(
            'plot_bands_and_dos',
            [
                "bfiles, blabels = _spin_channels('*.bands_0.dat')",
                "dfiles, _ = _spin_channels('*.dosdk_0.dat')",
                "sp = _one('*.kpath_points.txt')",
                'if not bfiles or not dfiles:',
                '    _missing(None)',
                '    return',
                'if len(bfiles) > 1 and len(dfiles) > 1:',
                '    _overlay_bands_dos(bfiles, dfiles, blabels, sp,',
                "                       title='Bands and DOS')",
                'else:',
                '    pplt.plot_dos_beside_bands(dfiles[0], bfiles[0], sym_points=sp, dos_ticks=True,',
                "                               title='Bands and DOS', x_lim=_dos_mag_lim(dfiles[0]), y_lim=_ewin())",
            ],
        )
        menu.append(('Bands + DOS (side by side)', 'plot_bands_and_dos'))

    if 'transport' in props:
        funcs += _plot_func(
            'plot_conductivity',
            [
                "files, labels = _spin_channels('*sigma*_0.dat')",
                'if not files:',
                '    _missing(None)',
                '    return',
                'if len(files) > 1:',
                "    _overlay_transport(files, labels, 'Electrical conductivity',",
                "                       r'Conductivity $(\\Omega\\, m\\, s)^{-1}$', min_zero=True)",
                'else:',
                "    pplt.plot_electrical_conductivity(files[0], title='Electrical conductivity', x_lim=_ewin(), y_lim=_ylim())",
            ],
        )
        menu.append(('Electrical conductivity', 'plot_conductivity'))
        funcs += _plot_func(
            'plot_seebeck',
            [
                "files, labels = _spin_channels('*Seebeck*_0.dat')",
                'if not files:',
                '    _missing(None)',
                '    return',
                'if len(files) > 1:',
                "    _overlay_transport(files, labels, 'Seebeck coefficient',",
                "                       r'Seebeck ($\\mu$V/K)', scale=1e6)",
                'else:',
                "    pplt.plot_seebeck(files[0], title='Seebeck coefficient', x_lim=_ewin(), y_lim=_ylim())",
            ],
        )
        menu.append(('Seebeck coefficient', 'plot_seebeck'))
        funcs += _plot_func(
            'plot_thermal_conductivity',
            [
                "files, labels = _spin_channels('*kappa*_0.dat')",
                'if not files:',
                '    _missing(None)',
                '    return',
                "_overlay_transport(files, labels, 'Electron thermal conductivity',",
                "                   r'$\\kappa$ (W m$^{-1}$ K$^{-1}$)', min_zero=True)",
            ],
        )
        menu.append(('Thermal conductivity', 'plot_thermal_conductivity'))
        funcs += _plot_func(
            'plot_power_factor',
            [
                "files, labels = _spin_channels('*PF*_0.dat')",
                'if not files:',
                '    _missing(None)',
                '    return',
                "_overlay_transport(files, labels, 'Power factor',",
                "                   r'$S^2\\sigma$ (W m$^{-1}$ K$^{-2}$)', min_zero=True)",
            ],
        )
        menu.append(('Power factor', 'plot_power_factor'))
        funcs += _plot_func(
            'plot_hall_coefficient',
            [
                '# Trace of the Hall coefficient tensor (only present when the run',
                '# enabled do_hall): hall_trace[_<smearing>]_<spin>.dat holds the',
                '# columns T (K), E (eV), R_H (m^3/C); one curve per temperature.',
                'import numpy as np',
                'import matplotlib.pyplot as plt',
                '',
                "files, labels = _spin_channels('hall_trace*_0.dat')",
                'if not files:',
                '    _missing(None)',
                '    return',
                'fig, ax = plt.subplots()',
                "fig.suptitle('Hall coefficient')",
                'for fn, base in zip(files, labels):',
                '    data = np.atleast_2d(np.loadtxt(fn))',
                '    for temp in np.unique(data[:, 0]):',
                '        rows = data[data[:, 0] == temp]',
                "        tag = '{:g} K'.format(temp)",
                '        if len(files) > 1:',
                "            tag = '{}, {}'.format(base, tag)",
                '        ax.plot(rows[:, 1], rows[:, 2], label=tag)',
                'ax.set_xlim(*_ewin())',
                'if _ylim() is not None:',
                '    ax.set_ylim(*_ylim())',
                "ax.set_xlabel('Energy (eV)')",
                "ax.set_ylabel(r'$R_H$ (m$^3$/C)')",
                'ax.legend()',
                'plt.show()',
            ],
        )
        menu.append(('Hall coefficient', 'plot_hall_coefficient'))
        if cfg.get('do_hall'):
            funcs += _plot_func(
                'plot_nernst',
                [
                    '# Nernst tensor over the relaxation time (do_hall): nernst[_<smearing>]_<spin>.dat',
                    '# holds T (K), E (eV) and 27 components, N_xyz first, in V K^-1 T^-1 s^-1.',
                    'import numpy as np',
                    'import matplotlib.pyplot as plt',
                    '',
                    "files, labels = _spin_channels('nernst*_0.dat')",
                    'if not files:',
                    '    _missing(None)',
                    '    return',
                    'fig, ax = plt.subplots()',
                    "fig.suptitle('Nernst coefficient N_xyz / tau')",
                    'for fn, base in zip(files, labels):',
                    '    data = np.atleast_2d(np.loadtxt(fn))',
                    '    for temp in np.unique(data[:, 0]):',
                    '        rows = data[data[:, 0] == temp]',
                    "        tag = '{:g} K'.format(temp)",
                    '        if len(files) > 1:',
                    "            tag = '{}, {}'.format(base, tag)",
                    '        ax.plot(rows[:, 1], rows[:, 2], label=tag)',
                    'ax.set_xlim(*_ewin())',
                    "ax.set_xlabel('Energy (eV)')",
                    "ax.set_ylabel(r'$N_{xyz}/\\tau$ (V K$^{-1}$ T$^{-1}$ s$^{-1}$)')",
                    'ax.legend()',
                    'plt.show()',
                ],
            )
            menu.append(('Nernst coefficient', 'plot_nernst'))

    if 'spin_Hall' in props:
        funcs += _plot_func(
            'plot_spin_hall',
            [
                "files = _many('*.shcEf*.dat')",
                'if not files:',
                '    _missing(None)',
                '    return',
                "pplt.plot_shc(files if len(files) > 1 else files[0], title='Spin Hall conductivity', x_lim=_ewin(), y_lim=_ylim())",
            ],
        )
        menu.append(('Spin Hall conductivity', 'plot_spin_hall'))

    if 'orbital_Hall' in props:
        funcs += _plot_func(
            'plot_orbital_hall',
            [
                "files = _many('*.ohcEf*.dat')",
                'if not files:',
                '    _missing(None)',
                '    return',
                "pplt.plot_ohc(files if len(files) > 1 else files[0], title='Orbital Hall conductivity', x_lim=_ewin(), y_lim=_ylim())",
            ],
        )
        menu.append(('Orbital Hall conductivity', 'plot_orbital_hall'))

    if 'anomalous_Hall' in props:
        funcs += _plot_func(
            'plot_anomalous_hall',
            [
                "files = _many('*.ahcEf*.dat')",
                'if not files:',
                '    _missing(None)',
                '    return',
                "pplt.plot_ahc(files if len(files) > 1 else files[0], title='Anomalous Hall conductivity', x_lim=_ewin(), y_lim=_ylim())",
            ],
        )
        menu.append(('Anomalous Hall conductivity', 'plot_anomalous_hall'))

    if 'topology' in props:
        berry_body = [
            "fb = _one('*.Omega_*.dat')",
            'if _missing(fb):',
            '    return',
            "sp = _one('*.kpath_points.txt')",
            "pplt.plot_berry(fb, sym_points=sp, title='Berry curvature', y_lim=_ylim())",
        ]
        if has_bands:
            berry_body += [
                "fband = _one('*.bands_0.dat')",
                'if fband is not None:',
                '    pplt.plot_berry_under_bands(fb, fband, sym_points=sp, dos_ticks=True,',
                "                                title='Berry curvature under bands', y_lim=_ewin())",
            ]
        funcs += _plot_func('plot_berry_curvature', berry_body)
        menu.append(('Berry curvature', 'plot_berry_curvature'))

    if 'orbital_magnetization' in props:
        funcs += _plot_func(
            'plot_orbital_magnetization',
            [
                '# orbital_magnetization.dat: mu - E_F (eV), then x y z of the total M, the',
                '# atom-centred part, sum f m, sum w Omega (and the inter-site part with',
                '# OM_INTER_SITE), mu_B per cell. The z components; parts the method leaves out',
                '# are zero and not drawn.',
                'import numpy as np',
                'import matplotlib.pyplot as plt',
                '',
                "f = _one('orbital_magnetization.dat')",
                'if _missing(f):',
                '    return',
                'data = np.atleast_2d(np.loadtxt(f))',
                "parts = [('total M', 1, 'k', '-'), ('atom-centred', 4, 'C0', '--'),",
                "         (r'$\\Sigma\\, f m$', 7, 'C1', '-.'), (r'$\\Sigma\\, w \\Omega$', 10, 'C2', ':')]",
                'if data.shape[1] >= 16:',
                "    parts.append(('inter-site', 13, 'C3', (0, (5, 1, 1, 1))))",
                'fig, ax = plt.subplots()',
                "fig.suptitle('Orbital magnetization')",
                'for i, (label, col, color, style) in enumerate(parts):',
                '    mz = data[:, col + 2]',
                '    if i and not np.any(mz):',
                '        continue',
                '    ax.plot(data[:, 0], mz, color=color, ls=style, lw=2.0 if i == 0 else 1.3,',
                '            label=label)',
                "ax.axvline(0.0, color='0.7', lw=0.8, zorder=0)",
                "ax.axhline(0.0, color='0.7', lw=0.8, zorder=0)",
                'ax.set_xlim(*_ewin())',
                'if _ylim() is not None:',
                '    ax.set_ylim(*_ylim())',
                "ax.set_xlabel(r'$\\mu - E_F$ (eV)')",
                "ax.set_ylabel(r'$M_z$ ($\\mu_B$ per cell)')",
                'ax.legend()',
                'plt.show()',
            ],
        )
        menu.append(('Orbital magnetization M_z', 'plot_orbital_magnetization'))

    if has_optical:
        # Each optical quantity written by dielectric_tensor() gets its own
        # top-level menu entry: (menu label, function name, [file globs],
        # y-axis limits). Directional spectra (those with '_th' in the name)
        # are handled separately by the emissivity menu.
        optical_groups = [
            (
                'Dielectric function',
                'plot_dielectric_function',
                ['epsi_*.dat', 'epsr_*.dat'],
                '_ylim()',
            ),
            (
                'Refractive index (n, kappa)',
                'plot_refractive_index',
                ['nref_*.dat', 'kref_*.dat'],
                '_ylim()',
            ),
            ('EELS', 'plot_eels', ['eels_*.dat'], '_ylim()'),
            ('Absorption coefficient', 'plot_absorption', ['alpha_*.dat'], '_ylim()'),
            ('Reflectivity', 'plot_reflectivity', ['refl_*.dat'], '(0.0, 1.0)'),
            (
                'Optical conductivity',
                'plot_optical_conductivity',
                ['sigmar_*.dat', 'sigmai_*.dat'],
                '_ylim()',
            ),
        ]
        for label, fname, globs, ylim in optical_groups:
            glob_calls = ' + '.join(f'_many({gl!r})' for gl in globs)
            funcs += _plot_func(
                fname,
                [
                    f'files = {glob_calls}',
                    "files = [f for f in files if '_th' not in os.path.basename(f)]",
                    'if not files:',
                    '    _missing(None)',
                    '    return',
                    'pplt.plot_dielectric(files if len(files) > 1 else files[0],',
                    f'                     title={label!r}, x_lim=_ewin_optical(), y_lim={ylim})',
                ],
            )
            menu.append((label, fname))

        # Perceived visible color (sRGB) derived from the reflectivity spectrum.
        funcs += _plot_func(
            'plot_visible_color',
            [
                "files = [f for f in _many('refl_*.dat') if '_th' not in os.path.basename(f)]",
                'if not files:',
                '    _missing(None)',
                '    return',
                'pplt.optical_color(path=OUTPUTDIR, component="avg", illuminant="E",',
                "                   title='Perceived color')",
            ],
        )
        menu.append(('Visible color (sRGB swatch)', 'plot_visible_color'))

    if 'nonlinear' in props:
        funcs, menu = _nonlinear_plot_entries(cfg, funcs, menu)

    if has_emissivity:
        funcs += _plot_func(
            'plot_emissivity',
            [
                '# Spectral hemispherical and directional emissivity (energy axis).',
                "files = _many('emish_*.dat') + _many('emis_th*_*.dat')",
                'if not files:',
                '    _missing(None)',
                '    return',
                'pplt.plot_dielectric(files if len(files) > 1 else files[0],',
                "                     title='Emissivity', x_lim=_ewin_optical(), y_lim=(0.0, 1.0),",
                '                     legend_outside=True)',
                '# Total hemispherical emissivity vs temperature: overlay the',
                '# x/y/z tensor components (per spin channel) on one figure.',
                'by_spin = {}',
                "for tf in _many('emist_*.dat'):",
                '    parts = os.path.basename(tf)[:-4].split("_")  # emist_<comp>[_<spin>]',
                '    comp = parts[1]',
                '    sp = int(parts[2]) if len(parts) > 2 else None',
                '    by_spin.setdefault(sp, []).append(comp)',
                'for sp, comps in by_spin.items():',
                "    pplt.plot_optical(['emist'], path=OUTPUTDIR, component=sorted(set(comps)),",
                "                      spin=sp, title='Total hemispherical emissivity', y_lim=(0.0, 1.0))",
            ],
        )
        menu.append(('Emissivity (spectral & directional)', 'plot_emissivity'))

    if 'fermi_surface' in props:
        funcs += _plot_func(
            'plot_fermi_surface',
            [
                "files = _many('FermiSurf_*.bxsf')",
                'if not files:',
                '    _missing(None)',
                '    return',
                "print('Fermi surface BXSF file(s) written; open in XCrySDen:')",
                'for f in files:',
                "    print('  xcrysden --bxsf {}'.format(f))",
            ],
        )
        menu.append(('Fermi surface (XCrySDen)', 'plot_fermi_surface'))

    funcs, menu = extra_plot_entries(cfg, funcs, menu)

    if 'spin_texture' in props:
        funcs += _plot_func(
            'plot_spin_texture',
            [
                "f = _one('spin-texture-bands.dat')",
                'if _missing(f):',
                '    return',
                "print('Spin-texture data written to {}.'.format(f))",
                "print('Visualize the k-resolved spin vectors with your preferred tool.')",
            ],
        )
        menu.append(('Spin texture (data file)', 'plot_spin_texture'))

    header = PLOT_HEADER.replace('__OUTPUTDIR__', repr(cfg['outputdir']))
    header = header.replace('__EMIN__', repr(float(cfg.get('emin', -8.0))))
    header = header.replace('__EMAX__', repr(float(cfg.get('emax', 4.0))))
    lines = [header]
    lines.append('')
    lines.extend(funcs)

    # Menu registry and interactive driver.
    lines.append('# Ordered menu of available plots: (label, function).')
    lines.append('PLOTS = [')
    for label, fname in menu:
        lines.append(f'    ({label!r}, {fname}),')
    lines.append(']')
    lines.append('')
    lines.append('')
    lines.append('def main():')
    lines.append('    global EMIN, EMAX, YMIN, YMAX')
    lines.append('    parser = argparse.ArgumentParser(')
    lines.append("        description='Plot PAOFLOW results with optional axis limits.')")
    lines.append("    parser.add_argument('--emin', type=float, default=None,")
    lines.append("                        help='Lower energy-axis limit (eV, rel. E_F).')")
    lines.append("    parser.add_argument('--emax', type=float, default=None,")
    lines.append("                        help='Upper energy-axis limit (eV, rel. E_F).')")
    lines.append("    parser.add_argument('--ymin', type=float, default=None,")
    lines.append("                        help='Lower property y-axis limit (default: automatic)')")
    lines.append("    parser.add_argument('--ymax', type=float, default=None,")
    lines.append("                        help='Upper property y-axis limit (default: automatic)')")
    lines.append("    parser.add_argument('--all', action='store_true',")
    lines.append("                        help='Plot every available quantity without prompting.')")
    lines.append('    args = parser.parse_args()')
    lines.append('    # Default the energy window to the DOS data range (so the DOS fills the')
    lines.append('    # side-by-side panel) unless it was overridden on the command line.')
    lines.append('    _win = _default_energy_window() or (EMIN, EMAX)')
    lines.append('    EMIN = args.emin if args.emin is not None else _win[0]')
    lines.append('    EMAX = args.emax if args.emax is not None else _win[1]')
    lines.append('    YMIN, YMAX = args.ymin, args.ymax')
    lines.append('    # Ask for the axis limits interactively (Enter keeps the shown default;')
    lines.append('    # any value passed on the command line becomes that default).')
    lines.append('    if not args.all:')
    lines.append("        print('Axis limits (press Enter to accept the default):')")
    lines.append("        EMIN = _ask_float('  Energy axis EMIN (eV, rel. E_F)', EMIN)")
    lines.append("        EMAX = _ask_float('  Energy axis EMAX (eV, rel. E_F)', EMAX)")
    lines.append("        YMIN = _ask_float('  Property axis YMIN (auto for automatic)', YMIN)")
    lines.append("        YMAX = _ask_float('  Property axis YMAX (auto for automatic)', YMAX)")
    lines.append('    if args.all:')
    lines.append('        chosen = list(range(1, len(PLOTS) + 1))')
    lines.append('    else:')
    lines.append("        print('Available plots:')")
    lines.append('        for i, (label, _fn) in enumerate(PLOTS, 1):')
    lines.append("            print('  {}: {}'.format(i, label))")
    lines.append('        try:')
    lines.append(
        '            raw = input("Enter a comma/space separated list (or \'all\'): ").strip()'
    )
    lines.append('        except EOFError:')
    lines.append("            raw = ''")
    lines.append("        if raw.lower() == 'all':")
    lines.append('            chosen = list(range(1, len(PLOTS) + 1))')
    lines.append('        else:')
    lines.append('            chosen = []')
    lines.append("            for tok in raw.replace(',', ' ').split():")
    lines.append('                try:')
    lines.append('                    idx = int(tok)')
    lines.append('                except ValueError:')
    lines.append('                    continue')
    lines.append('                if 1 <= idx <= len(PLOTS) and idx not in chosen:')
    lines.append('                    chosen.append(idx)')
    lines.append('    if not chosen:')
    lines.append("        print('Nothing selected.')")
    lines.append('        return')
    lines.append('    for idx in chosen:')
    lines.append('        label, fn = PLOTS[idx - 1]')
    lines.append("        print('\\n== {} =='.format(label))")
    lines.append('        fn()')
    lines.append('')
    lines.append('')
    lines.append('if __name__ == "__main__":')
    lines.append('    main()')
    lines.append('')

    return '\n'.join(lines)


def build_acbn0_plot_script(cfg):
    """Assemble a plot.acbn0.py that overlays the ACBN0 / eACBN0 band structures.

    The ACBN0 driver writes one band-structure file per converged case
    (``bands_U`` for the on-site-U solution and, for eACBN0, ``bands_UV`` for
    the joint U+V solution).  This script overlays whichever of those cases are
    present so they can be compared directly on a single figure.
    """
    if cfg.get('sacbn0') == 'bond':
        return build_acbn0_bond_plot_script(cfg)
    body = [
        'import numpy as np  # noqa: F401',
        'import matplotlib.pyplot as plt',
        'from PAOFLOW.inputs.read_pao_output import read_bands_PAO, read_band_path_PAO',
        '',
        "files = _many('*.bands_*_0.dat')",
        'if not files:',
        '    _missing(None)',
        '    return',
        '# Parse the case label embedded in each file name (bands_<label>_0.dat).',
        'cases = []',
        'for fn in files:',
        "    stem = os.path.basename(fn)[:-4]  # drop '.dat'",
        "    stem = stem[stem.find('bands_') + len('bands_'):]  # drop prefix + 'bands_'",
        "    if stem.endswith('_0'):",
        '        stem = stem[:-2]',
        '    cases.append((stem, fn))',
        '# Plain DFT first, then DFT+U, then DFT+U+V.',
        'cases.sort(key=lambda kv: (_CASE_ORDER.get(kv[0], 99), kv[0]))',
        "sym = _one('*.kpath_points.txt')",
        'sym_points = read_band_path_PAO(sym) if sym else None',
        'y_lim = _ewin()',
        'fig = plt.figure()',
        'ax = fig.add_subplot(111)',
        'nk = 1',
        'for i, (label, fn) in enumerate(cases):',
        '    col = _SPIN_COLORS[i % len(_SPIN_COLORS)]',
        '    bands = read_bands_PAO(fn)',
        '    nk = bands.shape[1]',
        '    nice = _CASE_LABELS.get(label, label)',
        '    for j, b in enumerate(bands):',
        '        ax.plot(b, color=col, label=nice if j == 0 else None)',
        'ax.set_xlim(0, nk - 1)',
        'ax.set_ylim(*y_lim)',
        'if sym_points is None:',
        '    ax.xaxis.set_visible(False)',
        'else:',
        '    ax.set_xticks(sym_points[0])',
        '    ax.set_xticklabels(sym_points[1])',
        "    ax.vlines(sym_points[0], y_lim[0], y_lim[1], color='gray')",
        "ax.set_ylabel(r'$\\epsilon$($\\mathbf{k}$) (eV)', fontsize=12)",
        "ax.set_title('ACBN0 band-structure comparison')",
        'ax.legend()',
        'plt.tight_layout()',
        'plt.show()',
    ]

    header = PLOT_HEADER.replace('__OUTPUTDIR__', repr(cfg['outputdir']))
    header = header.replace('__EMIN__', repr(float(cfg.get('emin', -8.0))))
    header = header.replace('__EMAX__', repr(float(cfg.get('emax', 4.0))))
    lines = [header]
    lines.append('')
    lines.append('# Human-readable names for the ACBN0 band-structure cases.')
    lines.append('_CASE_LABELS = {')
    lines.append("    'DFT': 'DFT (U = 0)',")
    lines.append("    'U': 'DFT+U (ACBN0)',")
    lines.append("    'UV': 'DFT+U+V (eACBN0)',")
    lines.append('}')
    lines.append("_CASE_ORDER = {'DFT': 0, 'U': 1, 'UV': 2}")
    lines.append('')
    lines.append('')
    lines.extend(_plot_func('plot_acbn0_bands', body))
    lines.append('')
    lines.append('def main():')
    lines.append('    global EMIN, EMAX')
    lines.append('    parser = argparse.ArgumentParser(')
    lines.append("        description='Compare ACBN0 / eACBN0 band structures.')")
    lines.append("    parser.add_argument('--emin', type=float, default=None,")
    lines.append("                        help='Lower energy-axis limit (eV, rel. E_F).')")
    lines.append("    parser.add_argument('--emax', type=float, default=None,")
    lines.append("                        help='Upper energy-axis limit (eV, rel. E_F).')")
    lines.append('    args = parser.parse_args()')
    lines.append('    EMIN = args.emin if args.emin is not None else EMIN')
    lines.append('    EMAX = args.emax if args.emax is not None else EMAX')
    lines.append("    print('Axis limits (press Enter to accept the default):')")
    lines.append("    EMIN = _ask_float('  Energy axis EMIN (eV, rel. E_F)', EMIN)")
    lines.append("    EMAX = _ask_float('  Energy axis EMAX (eV, rel. E_F)', EMAX)")
    lines.append('    plot_acbn0_bands()')
    lines.append('')
    lines.append('')
    lines.append('if __name__ == "__main__":')
    lines.append('    main()')
    lines.append('')
    return '\n'.join(lines)


def build_phonon_plot_script(cfg):
    """Assemble a plot.phonon.py that plots the dispersion, DOS and thermals.

    Reads the ``phonon_band.dat`` / ``phonon_dos.dat`` / ``phonon_band.labels``
    / ``phonon_thermal.dat`` files written by ``main.phonon.py`` and renders
    them through :class:`PAOFLOW.GPAO.GPAO`.
    """
    lines = []
    lines.append('#!/usr/bin/env python3')
    lines.append('"""Plot the PAOFLOW phonon results (generated by paoflow_gen.py).')
    lines.append('')
    lines.append('Plots the phonon dispersion and DOS and, when available, the harmonic')
    lines.append('thermal properties (free energy, entropy, heat capacity).')
    lines.append('')
    lines.append('Run it after main.phonon.py has produced its output files:')
    lines.append('')
    lines.append('    python plot.phonon.py')
    lines.append('')
    lines.append('Restrict the frequency axis or save to a file with:')
    lines.append('')
    lines.append('    python plot.phonon.py --ymin 0 --ymax 550 --save phonon.png')
    lines.append('"""')
    lines.append('')
    lines.append('import argparse')
    lines.append('import os')
    lines.append('')
    lines.append('from PAOFLOW import GPAO')
    lines.append('')
    lines.append('HERE = os.path.dirname(os.path.abspath(__file__))')
    lines.append('OUTPUTDIR = os.path.join(HERE, {!r})'.format(cfg['outputdir']))
    lines.append("FNAME = 'phonon'   # output filename prefix used by main.phonon.py")
    lines.append('UNITS = {!r}'.format(cfg.get('units', 'cm-1')))
    lines.append('')
    lines.append('pplt = GPAO.GPAO()')
    lines.append('')
    lines.append('')
    lines.append('def _path(suffix):')
    lines.append('    return os.path.join(OUTPUTDIR, FNAME + suffix)')
    lines.append('')
    lines.append('')
    lines.append('def main():')
    lines.append('    parser = argparse.ArgumentParser(')
    lines.append("        description='Plot the phonon dispersion, DOS and thermal properties.')")
    lines.append("    parser.add_argument('--ymin', type=float, default=None,")
    lines.append("                        help='Lower frequency-axis limit.')")
    lines.append("    parser.add_argument('--ymax', type=float, default=None,")
    lines.append("                        help='Upper frequency-axis limit.')")
    lines.append("    parser.add_argument('--save', default=None,")
    lines.append(
        "                        help='Save the figure to this file instead of showing it.')"
    )
    lines.append('    args = parser.parse_args()')
    lines.append('')
    lines.append("    band = _path('_band.dat')")
    lines.append('    if not os.path.isfile(band):')
    lines.append('        print("{} not found; run main.phonon.py first.".format(band))')
    lines.append('        return')
    lines.append("    dos = _path('_dos.dat')")
    lines.append("    labels = _path('_band.labels')")
    lines.append('')
    lines.append('    y_lim = None')
    lines.append('    if args.ymin is not None or args.ymax is not None:')
    lines.append('        y_lim = (args.ymin, args.ymax)')
    lines.append('')
    lines.append('    pplt.plot_phonons(')
    lines.append('        band,')
    lines.append('        dos_file=dos if os.path.isfile(dos) else None,')
    lines.append('        labels_file=labels if os.path.isfile(labels) else None,')
    lines.append("        title='Phonon dispersion',")
    lines.append('        units=UNITS,')
    lines.append('        y_lim=y_lim,')
    lines.append('        filename=args.save,')
    lines.append('    )')
    lines.append('')
    lines.append("    thermal = _path('_thermal.dat')")
    lines.append('    if os.path.isfile(thermal):')
    lines.append('        save_thermal = None')
    lines.append('        if args.save:')
    lines.append('            stem, ext = os.path.splitext(args.save)')
    lines.append("            save_thermal = stem + '_thermal' + (ext or '.png')")
    lines.append('        pplt.plot_phonon_thermal(')
    lines.append('            thermal,')
    lines.append("            title='Thermal properties',")
    lines.append('            filename=save_thermal,')
    lines.append('        )')
    lines.append('')
    lines.append('    # Quasi-harmonic quantities: V(T), thermal expansion, bulk modulus, Cp and')
    lines.append('    # the Gruneisen parameter, plus the static E-V curve.')
    lines.append("    qha_volume = os.path.join(OUTPUTDIR, 'qha_volume.dat')")
    lines.append('    if os.path.isfile(qha_volume):')
    lines.append('        save_qha = None')
    lines.append('        if args.save:')
    lines.append('            stem, ext = os.path.splitext(args.save)')
    lines.append("            save_qha = stem + '_qha' + (ext or '.png')")
    lines.append('        pplt.plot_qha(')
    lines.append('            volume_file=qha_volume,')
    lines.append(
        "            thermal_expansion_file=os.path.join(OUTPUTDIR, 'qha_thermal_expansion.dat'),"
    )
    lines.append("            bulk_modulus_file=os.path.join(OUTPUTDIR, 'qha_bulk_modulus.dat'),")
    lines.append("            heat_capacity_file=os.path.join(OUTPUTDIR, 'qha_heat_capacity.dat'),")
    lines.append("            gruneisen_file=os.path.join(OUTPUTDIR, 'qha_gruneisen.dat'),")
    lines.append("            ev_file=os.path.join(OUTPUTDIR, 'qha_ev.dat'),")
    lines.append("            title='Quasi-harmonic approximation',")
    lines.append('            filename=save_qha,')
    lines.append('        )')
    lines.append('')
    lines.append('    # Mode Gruneisen parameters along the q-path (dispersion style).')
    lines.append("    qha_gband = os.path.join(OUTPUTDIR, 'qha_gruneisen_band.dat')")
    lines.append('    if os.path.isfile(qha_gband):')
    lines.append('        save_gband = None')
    lines.append('        if args.save:')
    lines.append('            stem, ext = os.path.splitext(args.save)')
    lines.append("            save_gband = stem + '_gruneisen_band' + (ext or '.png')")
    lines.append("        gband_labels = os.path.join(OUTPUTDIR, 'qha_gruneisen_band.labels')")
    lines.append('        pplt.plot_gruneisen_band(')
    lines.append('            qha_gband,')
    lines.append('            labels_file=gband_labels if os.path.isfile(gband_labels) else None,')
    lines.append("            title='Mode Gruneisen parameters',")
    lines.append('            filename=save_gband,')
    lines.append('        )')
    lines.append('')
    lines.append("    ir = _path('_ir_spectrum.dat')")
    lines.append('    if os.path.isfile(ir):')
    lines.append('        save_ir = None')
    lines.append('        if args.save:')
    lines.append('            stem, ext = os.path.splitext(args.save)')
    lines.append("            save_ir = stem + '_ir' + (ext or '.png')")
    lines.append('        pplt.plot_ir_spectrum(')
    lines.append('            ir,')
    lines.append("            modes_file=_path('_ir_modes.dat'),")
    lines.append("            title='Infrared spectrum',")
    lines.append('            units=UNITS,')
    lines.append('            filename=save_ir,')
    lines.append('        )')
    lines.append('')
    lines.append('    # Vibrational (ionic) dielectric eps(w): overlay Re/Im eps to show the')
    lines.append('    # reststrahlen band (Re eps < 0 between the TO and LO frequencies).')
    lines.append("    vibdir = os.path.join(OUTPUTDIR, 'vibdielectric')")
    lines.append("    if os.path.isfile(os.path.join(vibdir, 'epsr_xx.dat')):")
    lines.append('        pplt.plot_optical(')
    lines.append("            ['epsr', 'epsi'],")
    lines.append('            path=vibdir,')
    lines.append("            component='xx',")
    lines.append("            title='Vibrational dielectric function',")
    lines.append('        )')
    lines.append('')
    lines.append('    # Reststrahlen (phonon) emissivity (1 - R), when computed.')
    lines.append("    if os.path.isfile(os.path.join(vibdir, 'emish_xx.dat')):")
    lines.append('        pplt.plot_optical(')
    lines.append("            ['emish'],")
    lines.append('            path=vibdir,')
    lines.append("            component='xx',")
    lines.append("            title='Vibrational (reststrahlen) emissivity',")
    lines.append('        )')
    lines.append('')
    lines.append('')
    lines.append('if __name__ == "__main__":')
    lines.append('    main()')
    lines.append('')
    return '\n'.join(lines)


def build_raman_script(cfg):
    """Assemble a main.raman.py non-resonant (Placzek) Raman workflow.

    The generated script displaces the primitive cell by ``+/-delta`` along
    every optical zone-centre eigenvector (read from the harmonic-phonon
    ``FORCE_SETS``), writes an SCF-only QE input per displacement, and -- in the
    analyse phase -- runs the PAOFLOW internal-projection optical pipeline on
    each displaced cell to finite-difference the Raman tensor.
    """
    nbnd = int(cfg.get('raman_nbnd', 0) or 0)
    nfft = int(cfg.get('raman_nfft', 0) or 0)
    method = cfg.get('raman_method', 'static')
    title = {
        'static': 'non-resonant (Placzek)',
        'resonance': 'resonance',
        'all': 'static + resonance',
    }.get(method, 'non-resonant (Placzek)')
    laser = cfg.get('raman_laser_nm', None)
    if laser is None:
        laser_repr = 'None'
    elif isinstance(laser, (list, tuple)):
        laser_repr = repr([float(x) for x in laser])
    else:
        laser_repr = repr(float(laser))

    lines = []
    lines.append('#!/usr/bin/env python3')
    lines.append(f'"""PAOFLOW {title} Raman workflow (generated by paoflow_gen.py).')
    lines.append('')
    lines.append('Finite-difference Raman spectrum: the primitive cell is displaced by')
    lines.append('``+/-delta`` along every optical zone-centre eigenvector and the static')
    lines.append('dielectric tensor of each displaced cell is computed with PAOFLOW internal')
    lines.append('projections (a fast SCF-only optical run -- no NSCF, no projwfc).  The Raman')
    lines.append('tensor of each mode follows from a central difference of the dielectric tensor.')
    lines.append('')
    lines.append('Three phases, which can be invoked separately:')
    lines.append('')
    lines.append('    python main.raman.py generate   # write displaced primitive-cell SCF inputs')
    lines.append('    python main.raman.py run        # run pw.x (SCF) on every displaced cell')
    lines.append('    python main.raman.py analyse    # PAOFLOW epsilon per cell -> Raman spectrum')
    lines.append('')
    lines.append('``all`` (the default) runs the three phases in sequence:')
    lines.append('')
    lines.append('    python main.raman.py')
    lines.append('')
    lines.append('The harmonic force constants (zone-centre eigenvectors) are read from the')
    lines.append('``FORCE_SETS`` produced by the harmonic-phonon workflow (main.phonon.py), so')
    lines.append('run that first (at least its ``analyse`` phase).  All lengths follow the')
    lines.append('phonopy QE convention (Bohr).')
    lines.append('"""')
    lines.append('')
    lines.append('import argparse')
    lines.append('import glob')
    lines.append('import os')
    lines.append('import subprocess')
    lines.append('import sys')
    lines.append('')
    lines.append('from PAOFLOW import PAOFLOW')
    lines.append('from PAOFLOW.utils.qe_launch import mpi_prefix, qe_command')
    lines.append('from PAOFLOW.basis_gen import generate_basis_for_pseudo')
    lines.append('from PAOFLOW.basis_gen.driver import _default_shells')
    lines.append('from PAOFLOW.inputs.read_upf import UPF as _UPFParser')
    lines.append('')
    lines.append('# ----------------------------------------------------------------------- #')
    lines.append('# Configuration  (edit freely)                                            #')
    lines.append('# ----------------------------------------------------------------------- #')
    lines.append('HERE = os.path.dirname(os.path.abspath(__file__))')
    lines.append('SAVEDIR = os.path.join(HERE, {!r})'.format(cfg['savedir']))
    lines.append(_format_upfs_line(cfg['upfs']))
    lines.append('BASISPATH = os.path.join(HERE, {!r}) + os.sep'.format(cfg['basisdir']))
    lines.append('OUTPUTDIR = {!r}'.format(cfg['outputdir']))
    lines.append("PHONON_DIR = 'phonon'   # harmonic-phonon sub-directory (holds FORCE_SETS)")
    lines.append("RAMAN_DIR = 'raman'     # sub-directory (under OUTPUTDIR) for displaced cells")
    lines.append('PREFIX = {!r}'.format(cfg['prefix']))
    lines.append(_pp_dir_line(cfg))
    lines.append('')
    lines.append('# Finite-displacement settings.')
    lines.append(
        'SUPERCELL_MATRIX = {}   # must match the harmonic-phonon FORCE_SETS'.format(
            cfg['supercell']
        )
    )
    lines.append(
        'DELTA = {}   # mass-weighted normal-coordinate step (Bohr*sqrt(amu))'.format(
            cfg.get('raman_delta', 0.05)
        )
    )
    if nbnd > 0:
        lines.append(f'NBND = {nbnd}   # bands for the displaced SCF (empty states for optics)')
    else:
        lines.append('NBND = None   # bands for the displaced SCF (None = QE default)')
    lines.append(
        'UNITS = {!r}   # frequency units for the outputs'.format(cfg.get('units', 'cm-1'))
    )
    lines.append('')
    lines.append('# PAOFLOW optical-pipeline settings for the per-cell dielectric tensor.')
    lines.append('SMEARING = {!r}'.format(cfg.get('raman_smearing', 'gauss')))
    lines.append('NPOOL = {}'.format(cfg.get('raman_npool', 4)))
    lines.append('PTHR = {}   # projectability threshold'.format(cfg.get('raman_pthr', 0.95)))
    lines.append(
        'CONFIGURATION = {!r}   # PAO basis configuration for optics'.format(
            cfg.get('raman_configuration', 'extended')
        )
    )
    if nfft > 0:
        lines.append(f'NFFT = ({nfft}, {nfft}, {nfft})   # double-grid interpolation; None to skip')
    else:
        lines.append('NFFT = None   # double-grid interpolation; None to skip')
    lines.append(
        'E_STATIC = {}   # eV; upper bound of the 2-point grid for epsilon(0)'.format(
            cfg.get('raman_e_static', 0.05)
        )
    )
    lines.append('')
    lines.append('# Raman flavour: "static" (non-resonant Placzek) or "resonance".')
    lines.append('# Resonance evaluates eps at the laser frequency and needs LASER_NM set.')
    lines.append('METHOD = {!r}'.format(cfg.get('raman_method', 'static')))
    lines.append(
        'LIFETIME = {}   # eV; Lorentzian broadening of eps(omega_L) (resonance)'.format(
            cfg.get('raman_lifetime', 0.1)
        )
    )
    lines.append(
        'E_WINDOW = None   # eV; upper bound of the per-cell eps grid (resonance; None=auto)'
    )
    lines.append('E_NE = None       # points on the per-cell eps grid (resonance; None=auto)')
    lines.append('')
    lines.append('# Raman cross-section options.')
    lines.append(
        f'LASER_NM = {laser_repr}   # excitation wavelength(s) in nm; None, a float, or a list.'
    )
    lines.append(
        'TEMPERATURE = {}   # K, Bose (n+1) Stokes factor'.format(
            cfg.get('raman_temperature', 300.0)
        )
    )
    lines.append('GAMMA = {}   # Lorentzian FWHM (in UNITS)'.format(cfg.get('raman_gamma', 4.0)))
    lines.append('')
    lines.append('# Force constants for the zone-centre eigenvectors.')
    lines.append("FORCE_SETS = os.path.join(HERE, OUTPUTDIR, PHONON_DIR, 'FORCE_SETS')")
    lines.append('')
    lines.append(
        '# pw.x launch settings for the displaced-cell SCF runs (edit the defaults to your'
    )
    lines.append(
        '# machine; the PAOFLOW_* variables, set by the paoflow-studio Runs tab, take precedence).'
    )
    lines.append('MPI_QE = mpi_prefix({!r})'.format(cfg['mpi_qe']))
    lines.append(
        "QE_PW = qe_command('pw.x', {!r})   # pw.x command (may include flags, e.g. 'pw.x -npool 4')".format(
            cfg.get('qe_pw', 'pw.x')
        )
    )
    lines.append('')
    lines.append('')
    lines.append("def ensure_basis(preset='extended'):")
    lines.append('    """Generate the pseudo-atom basis under BASISPATH for every species."""')
    lines.append('    for upf_path in UPFS:')
    lines.append('        upf = _UPFParser(upf_path)')
    lines.append('        element = upf.element.strip()')
    lines.append('        elem_dir = os.path.join(BASISPATH, element)')
    lines.append('        expected = _default_shells(upf, preset=preset)')
    lines.append('        missing = [')
    lines.append('            s for s in expected')
    lines.append("            if not os.path.exists(os.path.join(elem_dir, '{}.dat'.format(s)))")
    lines.append('        ]')
    lines.append('        if missing:')
    lines.append("            print('Generating pseudo-atom basis for {} under {} ...'.format(")
    lines.append('                element, BASISPATH))')
    lines.append('            generate_basis_for_pseudo(')
    lines.append('                upf_path, BASISPATH.rstrip(os.sep), preset=preset, verbose=True')
    lines.append('            )')
    lines.append('')
    lines.append('')
    lines.append('def _make_paoflow():')
    lines.append('    """Fresh PAOFLOW instance reading the unit-cell structure from SAVEDIR."""')
    lines.append('    return PAOFLOW.PAOFLOW(')
    lines.append('        workpath=HERE,')
    lines.append('        outputdir=OUTPUTDIR,')
    lines.append('        savedir=SAVEDIR,')
    lines.append('        smearing=SMEARING,')
    lines.append('        npool=NPOOL,')
    lines.append('        verbose=True,')
    lines.append('    )')
    lines.append('')
    lines.append('')
    lines.append('def _forces():')
    lines.append('    """Force source: a pre-existing FORCE_SETS when present, else QE harvest."""')
    lines.append("    return FORCE_SETS if os.path.isfile(FORCE_SETS) else 'qe'")
    lines.append('')
    lines.append('')
    lines.append('def generate():')
    lines.append('    """Phase 1: write a QE SCF input for every +/- displaced primitive cell."""')
    lines.append('    p = _make_paoflow()')
    lines.append('    p.raman_spectrum(')
    lines.append('        supercell_matrix=SUPERCELL_MATRIX,')
    lines.append('        forces=_forces(),')
    lines.append('        phonon_dir=PHONON_DIR,')
    lines.append('        raman_dir=RAMAN_DIR,')
    lines.append('        delta=DELTA,')
    lines.append('        nbnd=NBND,')
    lines.append('        units=UNITS,')
    lines.append('        generate=True,')
    lines.append('    )')
    lines.append('')
    lines.append('')
    lines.append('def _job_done(path):')
    lines.append('    """True when a pw.x output exists and reached JOB DONE."""')
    lines.append('    try:')
    lines.append('        with open(path) as fh:')
    lines.append("            return 'JOB DONE' in fh.read()")
    lines.append('    except OSError:')
    lines.append('        return False')
    lines.append('')
    lines.append('')
    lines.append('def run_cells():')
    lines.append('    """Phase 2: run pw.x (SCF) in every displaced-cell directory."""')
    lines.append('    base = os.path.join(HERE, OUTPUTDIR, RAMAN_DIR)')
    lines.append("    inputs = sorted(glob.glob(os.path.join(base, 'mode-*', PREFIX + '.scf.in')))")
    lines.append('    if not inputs:')
    lines.append(
        "        print('No displaced-cell inputs in {}; run the generate phase first.'.format(base))"
    )
    lines.append('        sys.exit(1)')
    lines.append('    pwx = QE_PW')
    lines.append('    for fin in inputs:')
    lines.append('        cell_dir = os.path.dirname(fin)')
    lines.append("        fout = os.path.join(cell_dir, PREFIX + '.scf.out')")
    lines.append('        if _job_done(fout):')
    lines.append("            print('  skip (already done):', os.path.relpath(fout, base))")
    lines.append('            continue')
    lines.append("        cmd = '{mpi} {pwx} -in {inp} > {out}'.format(")
    lines.append('            mpi=MPI_QE, pwx=pwx,')
    lines.append("            inp=PREFIX + '.scf.in', out=PREFIX + '.scf.out')")
    lines.append("        print('  running:', os.path.relpath(fin, base))")
    lines.append('        subprocess.run(cmd, shell=True, check=True, cwd=cell_dir)')
    lines.append('')
    lines.append('')
    lines.append('def analyse():')
    lines.append('    """Phase 3: PAOFLOW dielectric per cell -> Raman tensor -> spectrum."""')
    lines.append('    p = _make_paoflow()')
    lines.append('    p.raman_spectrum(')
    lines.append('        supercell_matrix=SUPERCELL_MATRIX,')
    lines.append('        forces=_forces(),')
    lines.append('        phonon_dir=PHONON_DIR,')
    lines.append('        raman_dir=RAMAN_DIR,')
    lines.append('        delta=DELTA,')
    lines.append('        basispath=BASISPATH,')
    lines.append('        configuration=CONFIGURATION,')
    lines.append('        pthr=PTHR,')
    lines.append('        nfft=NFFT,')
    lines.append('        e_static=E_STATIC,')
    lines.append('        method=METHOD,')
    lines.append('        lifetime=LIFETIME,')
    lines.append('        e_window=E_WINDOW,')
    lines.append('        e_ne=E_NE,')
    lines.append('        laser_nm=LASER_NM,')
    lines.append('        temperature=TEMPERATURE,')
    lines.append('        gamma=GAMMA,')
    lines.append('        units=UNITS,')
    lines.append("        fname='phonon',")
    lines.append('        generate=False,')
    lines.append('    )')
    lines.append('    p.finish_execution()')
    lines.append('')
    lines.append('')
    lines.append('def main():')
    lines.append('    parser = argparse.ArgumentParser(')
    lines.append('        description=__doc__,')
    lines.append('        formatter_class=argparse.RawDescriptionHelpFormatter)')
    lines.append("    parser.add_argument('phase', nargs='?', default='all',")
    lines.append("                        choices=['generate', 'run', 'analyse', 'all'],")
    lines.append("                        help='workflow phase to execute (default: all)')")
    lines.append('    args = parser.parse_args()')
    lines.append('')
    lines.append('    if not os.path.isdir(SAVEDIR):')
    lines.append(
        "        print('{} not found. Run the SCF for the primitive cell first.'.format(SAVEDIR))"
    )
    lines.append('        sys.exit(1)')
    lines.append('')
    lines.append("    if args.phase in ('generate', 'analyse', 'all'):")
    lines.append("        ensure_basis(preset='extended')")
    lines.append('')
    lines.append("    if args.phase in ('generate', 'all'):")
    lines.append('        generate()')
    lines.append("    if args.phase in ('run', 'all'):")
    lines.append('        run_cells()')
    lines.append("    if args.phase in ('analyse', 'all'):")
    lines.append('        analyse()')
    lines.append('')
    lines.append('')
    lines.append("if __name__ == '__main__':")
    lines.append('    # An error on one MPI rank stops every rank instead of hanging the job.')
    lines.append('    from PAOFLOW.utils.mpi_guard import run_main')
    lines.append('')
    lines.append('    run_main(main)')
    lines.append('')
    return '\n'.join(lines)


def build_raman_plot_script(cfg):
    """Assemble a plot.raman.py that overlays the broadened Raman spectra."""
    lines = []
    lines.append('#!/usr/bin/env python3')
    lines.append('"""Plot the PAOFLOW Raman spectrum (generated by paoflow_gen.py).')
    lines.append('')
    lines.append('Run it after main.raman.py has produced its output files:')
    lines.append('')
    lines.append('    python plot.raman.py')
    lines.append('')
    lines.append('Every spectrum written by main.raman.py is overlaid on a single plot, so a')
    lines.append("method='all' run or a laser excitation profile (laser_nm=[...]) appears as one")
    lines.append('figure with a legend rather than many separate windows.')
    lines.append('')
    lines.append('Restrict the frequency axis, normalise each curve to unit peak, draw the mode')
    lines.append('sticks, or save to a file with:')
    lines.append('')
    lines.append(
        '    python plot.raman.py --xmin 0 --xmax 600 --normalize --sticks --save raman.png'
    )
    lines.append('')
    lines.append('With several laser energies (resonance/all with laser_nm=[...]) pass')
    lines.append('--excitation to instead plot the Raman intensity of each active mode versus')
    lines.append('the laser energy (eV) -- the resonance excitation profile:')
    lines.append('')
    lines.append('    python plot.raman.py --excitation --save excitation.png')
    lines.append('"""')
    lines.append('')
    lines.append('import argparse')
    lines.append('import glob')
    lines.append('import os')
    lines.append('')
    lines.append('import matplotlib.pyplot as plt')
    lines.append('import numpy as np')
    lines.append('')
    lines.append('HERE = os.path.dirname(os.path.abspath(__file__))')
    lines.append('OUTPUTDIR = os.path.join(HERE, {!r})'.format(cfg['outputdir']))
    lines.append("FNAME = 'phonon'   # output filename prefix used by main.raman.py")
    lines.append('UNITS = {!r}'.format(cfg.get('units', 'cm-1')))
    lines.append('EV_NM = 1239.841984   # E(eV) = EV_NM / lambda(nm)')
    ylabel = "'Raman intensity (normalised)' if args.normalize else 'Raman intensity (arb. units)'"
    lines.append('')
    lines.append('')
    lines.append('def _label(path):')
    lines.append('    """Excitation label taken from the file name (static or e.g. 532nm)."""')
    lines.append('    base = os.path.basename(path)[len(FNAME):]')
    lines.append("    base = base[:-len('_raman_spectrum.dat')].strip('_')")
    lines.append("    return base or 'static'")
    lines.append('')
    lines.append('')
    lines.append('def _sort_key(path):')
    lines.append('    """static first, then by ascending laser wavelength (nm)."""')
    lines.append('    label = _label(path)')
    lines.append("    if label.endswith('nm'):")
    lines.append('        try:')
    lines.append('            return (1, float(label[:-2]))')
    lines.append('        except ValueError:')
    lines.append("            return (1, float('inf'))")
    lines.append('    return (0, 0.0)')
    lines.append('')
    lines.append('')
    lines.append('def _laser_ev(label):')
    lines.append('    """Laser energy (eV) from a label like \'532nm\'; None for \'static\'."""')
    lines.append("    if label.endswith('nm'):")
    lines.append('        try:')
    lines.append('            return EV_NM / float(label[:-2])')
    lines.append('        except ValueError:')
    lines.append('            return None')
    lines.append('    return None')
    lines.append('')
    lines.append('')
    lines.append('def plot_excitation(args):')
    lines.append('    """Resonance excitation profile: mode intensity vs laser energy (eV)."""')
    lines.append('    # Columns of <FNAME>*_raman_modes.dat: mode(0) freq(1) ... intensity(4)')
    lines.append('    # ... active(7); the trailing irrep column is a string so we use usecols.')
    lines.append("    files = glob.glob(os.path.join(OUTPUTDIR, FNAME + '*_raman_modes.dat'))")
    lines.append('    points = []   # (laser_eV, mode_index, frequency, intensity, active)')
    lines.append('    for path in files:')
    lines.append('        base = os.path.basename(path)[len(FNAME):]')
    lines.append("        label = base[:-len('_raman_modes.dat')].strip('_') or 'static'")
    lines.append('        ev = _laser_ev(label)')
    lines.append('        if ev is None:')
    lines.append('            continue   # static channel has no laser energy')
    lines.append('        rows = np.atleast_2d(np.loadtxt(path, usecols=(0, 1, 4, 7)))')
    lines.append('        for row in rows:')
    lines.append('            points.append((ev, int(row[0]), row[1], row[2], row[3]))')
    lines.append('    if not points:')
    lines.append(
        "        print('No resonance modes files (<FNAME>_<nm>nm_raman_modes.dat) found; '"
    )
    lines.append("              'run a resonance/all workflow with laser_nm=[...] first.')")
    lines.append('        return')
    lines.append('')
    lines.append('    fig, ax = plt.subplots()')
    lines.append("    fig.suptitle('Resonance Raman excitation profile')")
    lines.append('    plotted = False')
    lines.append('    for mi in sorted({p[1] for p in points}):')
    lines.append('        pts = sorted((p for p in points if p[1] == mi), key=lambda p: p[0])')
    lines.append('        if not any(p[4] > 0.5 for p in pts):')
    lines.append('            continue   # mode is Raman-silent at every laser energy')
    lines.append('        energies = np.array([p[0] for p in pts])')
    lines.append('        inten = np.array([p[3] for p in pts])')
    lines.append('        if args.normalize and inten.max() > 0.0:')
    lines.append('            inten = inten / inten.max()')
    lines.append(
        "        ax.plot(energies, inten, marker='o', label='%.1f %s' % (pts[0][2], UNITS))"
    )
    lines.append('        plotted = True')
    lines.append('    if not plotted:')
    lines.append("        print('No Raman-active modes to plot.')")
    lines.append('        return')
    lines.append('')
    lines.append("    ax.set_xlabel('Laser energy (eV)', fontsize=12)")
    lines.append(f'    ax.set_ylabel({ylabel}, fontsize=12)')
    lines.append('    ax.set_ylim(0.0, ax.get_ylim()[1])')
    lines.append('    ax.grid(alpha=0.3)')
    lines.append("    ax.legend(title='mode', fontsize=9)")
    lines.append('    if args.save is not None:')
    lines.append("        plt.savefig(args.save, dpi=300, bbox_inches='tight')")
    lines.append('    plt.show()')
    lines.append('')
    lines.append('')
    lines.append('def main():')
    lines.append("    parser = argparse.ArgumentParser(description='Plot the Raman spectrum.')")
    lines.append("    parser.add_argument('--xmin', type=float, default=None,")
    lines.append("                        help='Lower frequency-axis limit.')")
    lines.append("    parser.add_argument('--xmax', type=float, default=None,")
    lines.append("                        help='Upper frequency-axis limit.')")
    lines.append("    parser.add_argument('--normalize', action='store_true',")
    lines.append(
        "                        help='Scale each curve to unit peak (compare line shapes).')"
    )
    lines.append("    parser.add_argument('--sticks', action='store_true',")
    lines.append(
        "                        help='Also draw the discrete mode intensities as sticks.')"
    )
    lines.append("    parser.add_argument('--excitation', action='store_true',")
    lines.append(
        "                        help='Plot mode intensity vs laser energy (resonance profile).')"
    )
    lines.append("    parser.add_argument('--save', default=None,")
    lines.append(
        "                        help='Save the figure to this file instead of showing it.')"
    )
    lines.append('    args = parser.parse_args()')
    lines.append('')
    lines.append('    if args.excitation:')
    lines.append('        plot_excitation(args)')
    lines.append('        return')
    lines.append('')
    lines.append('    # Discover every spectrum written by main.raman.py: the plain')
    lines.append("    # '<FNAME>_raman_spectrum.dat' (static/single resonance) plus any")
    lines.append(
        "    # '<FNAME>_static_*' / '<FNAME>_<nm>nm_*' (method='all' / excitation profile)."
    )
    lines.append("    spectra = glob.glob(os.path.join(OUTPUTDIR, FNAME + '*_raman_spectrum.dat'))")
    lines.append('    if not spectra:')
    lines.append(
        "        print('No *_raman_spectrum.dat in {}; run main.raman.py first.'.format(OUTPUTDIR))"
    )
    lines.append('        return')
    lines.append('    spectra = sorted(spectra, key=_sort_key)')
    lines.append('    multi = len(spectra) > 1')
    lines.append('')
    lines.append('    fig, ax = plt.subplots()')
    lines.append("    fig.suptitle('Raman spectrum')")
    lines.append('    xmins, xmaxs = [], []')
    lines.append('    for spectrum in spectra:')
    lines.append('        data = np.loadtxt(spectrum)')
    lines.append('        freq, inten = data[:, 0], data[:, 1]')
    lines.append('        if args.normalize and inten.max() > 0.0:')
    lines.append('            inten = inten / inten.max()')
    lines.append('        label = _label(spectrum)')
    lines.append('        line, = ax.plot(freq, inten, label=label)')
    lines.append('        if args.sticks:')
    lines.append(
        "            modes_file = spectrum.replace('_raman_spectrum.dat', '_raman_modes.dat')"
    )
    lines.append('            if os.path.isfile(modes_file):')
    lines.append('                m = np.loadtxt(modes_file, usecols=(1, 4))')
    lines.append('                m = np.atleast_2d(m)')
    lines.append('                stick = m[:, 1]')
    lines.append('                if args.normalize and stick.max() > 0.0:')
    lines.append('                    stick = stick / stick.max()')
    lines.append('                ax.vlines(m[:, 0], 0.0, stick, color=line.get_color(),')
    lines.append('                          linewidth=1.0, alpha=0.5)')
    lines.append('        xmins.append(freq[0])')
    lines.append('        xmaxs.append(freq[-1])')
    lines.append('')
    lines.append('    x_lim = (min(xmins), max(xmaxs))')
    lines.append('    if args.xmin is not None:')
    lines.append('        x_lim = (args.xmin, x_lim[1])')
    lines.append('    if args.xmax is not None:')
    lines.append('        x_lim = (x_lim[0], args.xmax)')
    lines.append('    ax.set_xlim(*x_lim)')
    lines.append('    ax.set_ylim(0.0, ax.get_ylim()[1])')
    lines.append("    ax.set_xlabel('Frequency (%s)' % UNITS, fontsize=12)")
    lines.append(f'    ax.set_ylabel({ylabel}, fontsize=12)')
    lines.append('    ax.grid(alpha=0.3)')
    lines.append('    if multi:')
    lines.append("        ax.legend(title='excitation', fontsize=9)")
    lines.append('')
    lines.append('    if args.save is not None:')
    lines.append("        plt.savefig(args.save, dpi=300, bbox_inches='tight')")
    lines.append('    plt.show()')
    lines.append('')
    lines.append('')
    lines.append("if __name__ == '__main__':")
    lines.append('    main()')
    lines.append('')
    return '\n'.join(lines)


# --------------------------------------------------------------------------- #
# Config collection
# --------------------------------------------------------------------------- #
def collect_common(args, workdir):
    """Prompt for the configuration shared by the run, ACBN0 and phonon workflows.

    The questions are :data:`PAOFLOW.gen.questions.common.COMMON_ITEMS` (shared with the GUI).

    Parameters
    ----------
    args : argparse.Namespace
        ``savedir``, ``prefix`` and ``upf`` overrides.
    workdir : str
        Directory scanned for the QE artefacts.

    Returns
    -------
    dict
    """
    from .questions.common import COMMON_ITEMS, COMMON_OVERRIDES, assemble_common
    from .questions.model import Context
    from .questions.prompt import ask_items

    context = Context.from_args(args, workdir, COMMON_OVERRIDES)
    return assemble_common(ask_items(COMMON_ITEMS, context), context)


def collect_run(common):
    """Prompt for the full property-run configuration (:data:`PAOFLOW.gen.questions.run.RUN_ITEMS`).

    Parameters
    ----------
    common : dict
        The common configuration (:func:`collect_common`).

    Returns
    -------
    dict or None
        The run configuration; ``None`` when no property is selected.
    """
    from .questions.model import Context
    from .questions.prompt import ask_items
    from .questions.run import RUN_ITEMS, assemble_run_from_common

    answers = ask_items(RUN_ITEMS, Context(workdir=common.get('workdir', '.')), dict(common))
    if answers is None:
        return None
    return assemble_run_from_common(common, answers)


def collect_nonlinear(cfg):
    """Prompt for the non-linear (and coupled) optics run; fills the ``nlo_*`` / ``coupled_*`` keys.

    The questions are :data:`PAOFLOW.gen.questions.run.NONLINEAR_ITEMS` (shared with the GUI).

    Parameters
    ----------
    cfg : dict
        Run configuration (``is_2d`` and the projection mode already set); modified in place.

    Returns
    -------
    dict
        ``cfg``.
    """
    from .questions.model import Context
    from .questions.prompt import ask_items
    from .questions.run import NONLINEAR_ITEMS, assemble_nonlinear

    answers = ask_items(NONLINEAR_ITEMS, Context(workdir=cfg.get('workdir', '.')), dict(cfg))
    return assemble_nonlinear(cfg, answers)


def collect_phonon(common):
    """Prompt for the harmonic-phonon configuration (:data:`PAOFLOW.gen.questions.phonon.PHONON_ITEMS`).

    Parameters
    ----------
    common : dict
        The common configuration (:func:`collect_common`).

    Returns
    -------
    dict
    """
    from .questions.model import Context
    from .questions.phonon import PHONON_ITEMS, assemble_phonon_from_common
    from .questions.prompt import ask_items

    answers = ask_items(PHONON_ITEMS, Context(workdir=common.get('workdir', '.')), dict(common))
    return assemble_phonon_from_common(common, answers)


def collect_acbn0(common):
    """Prompt for the ACBN0 / eACBN0 configuration (:data:`PAOFLOW.gen.questions.acbn0.ACBN0_ITEMS`).

    Parameters
    ----------
    common : dict
        The common configuration (:func:`collect_common`).

    Returns
    -------
    dict or None
        The configuration; ``None`` when no Hubbard manifold is entered.
    """
    from .questions.acbn0 import ACBN0_ITEMS, assemble_acbn0_from_common
    from .questions.model import Context
    from .questions.prompt import ask_items

    answers = ask_items(ACBN0_ITEMS, Context(workdir=common.get('workdir', '.')), dict(common))
    if answers is None:
        return None
    return assemble_acbn0_from_common(common, answers)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def start_from_example(args: argparse.Namespace) -> int:
    """``paoflow-gen --example NAME``: copy a case, write its drivers, print the steps.

    Parameters
    ----------
    args : argparse.Namespace
        ``example`` (a case name, or ``list``), ``workdir`` (the destination when not ``.``),
        ``force`` (replace files that differ), ``with_data`` (extract the data of the case, its
        precomputed DFT output, so that the steps start at the PAOFLOW drivers).

    Returns
    -------
    int
        Exit status.
    """
    from .cases import case_plan, copy_case, fetch_case_data, find_case, list_cases
    from .outputs import workflow_outputs
    from .questions import WORKFLOWS
    from .questions.model import Context
    from .questions.resolve import resolve_form

    if args.example == 'list':
        cases = list_cases()
        if not cases:
            print('No example cases: they come with a source checkout of PAOFLOW (examples/cases).')
            return 1
        width = max(len(case.name) for case in cases)
        for case in cases:
            data = ', data' if case.data else ''
            print('%-*s  %s  [%s%s]' % (width, case.name, case.title, case.workflow, data))
        return 0
    try:
        case = find_case(args.example)
    except KeyError as error:
        sys.stderr.write('%s\n' % error.args[0])
        return 1
    with_data = getattr(args, 'with_data', False)
    if with_data and not case.data:
        sys.stderr.write(
            'The case %s has no data (--example list marks the cases that have).\n' % case.name
        )
        return 1
    destination = os.path.abspath(
        os.path.expanduser(args.workdir if args.workdir != '.' else case.name)
    )
    try:
        written = copy_case(case, Path(destination), overwrite=args.force)
    except FileExistsError as error:
        sys.stderr.write(
            'Files of the case differ in %s: %s (use --force to replace them).\n'
            % (destination, ', '.join(error.args[1]))
        )
        return 1
    print('%s\n%s\n' % (case.title, case.summary))
    print('Copied %d file(s) into %s' % (len(written), destination))
    if with_data:
        try:
            fetched = fetch_case_data(case, Path(destination), overwrite=args.force)
        except FileExistsError as error:
            sys.stderr.write(
                'Files of the case data differ in %s: %s (use --force to replace them).\n'
                % (destination, ', '.join(error.args[1]))
            )
            return 1
        except (OSError, ValueError) as error:
            sys.stderr.write('Could not fetch the data of %s: %s\n' % (case.name, error))
            return 1
        print('Extracted %d file(s) of %s' % (len(fetched), case.data['file']))
    plan = case_plan(case, with_data=with_data)
    nqe = len(plan) - len(case.steps) - (0 if case.scripts else 1)  # QE steps left in the plan
    if case.scripts:
        print('\nSteps, in %s (see README.md):' % destination)
        for index, step in enumerate(plan, 1):
            print('  %d. %s: %s' % (index, step.label, step.command(4)))
        return 0
    form = resolve_form(WORKFLOWS[case.workflow], case.answers, Context(workdir=destination))
    if not form.complete:
        sys.stderr.write('The answers of the case do not resolve: %s\n' % form.errors)
        return 1
    for generated in workflow_outputs(case.workflow, form.config):
        target = os.path.join(destination, generated.path)
        if os.path.exists(target) and not args.force:
            print('Kept %s (use --force to rewrite it)' % generated.path)
            continue
        print('Wrote %s' % generated.write(destination))
    print('\nSteps, in %s:' % destination)
    for index, step in enumerate(plan[:nqe], 1):
        print('  %d. %s: %s' % (index, step.label, step.command(4)))
    print(
        '  %d. the drivers written above (see README.md), e.g. mpirun -np 4 python main.py'
        % (nqe + 1)
    )
    for index, step in enumerate(plan[nqe + 1 :], nqe + 2):
        print('  %d. %s: %s' % (index, step.label, step.command(4)))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the interactive generator.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; ``sys.argv[1:]`` by default.

    Returns
    -------
    int
        Exit status (0 on success).  Writes the selected driver and its
        companion scripts; the electron-phonon workflow writes a system folder
        instead (:func:`PAOFLOW.gen.elphon_system.main_elphon`) and the SSCHA
        workflow ``main.sscha.py`` (:mod:`PAOFLOW.gen.sscha_driver`).
    """
    parser = argparse.ArgumentParser(
        description='Generate a PAOFLOW main.py driver script interactively.'
    )
    parser.add_argument(
        '-d',
        '--workdir',
        default='.',
        help='Working directory to scan for QE artifacts (default: .)',
    )
    parser.add_argument('--prefix', default=None, help='QE prefix override')
    parser.add_argument('--savedir', default=None, help='<prefix>.save override')
    parser.add_argument(
        '--upf',
        default=None,
        help='Pseudopotential file override (comma-separated for multiple species)',
    )
    parser.add_argument(
        '-o',
        '--out',
        default=None,
        help='Output script path (default: main.py for the run workflow, '
        'main.acbn0.py for the acbn0 workflow, main.sscha.py for sscha); the system folder for elphon',
    )
    parser.add_argument(
        '--plot',
        action='store_true',
        help='Force generation of a plotting script (run and tb_model workflows)',
    )
    parser.add_argument(
        '--plot-out',
        default=None,
        help='Plotting-script output path (default: plot.py for the run '
        'workflow, plot.acbn0.py for the acbn0 workflow)',
    )
    parser.add_argument(
        '-f', '--force', action='store_true', help='Overwrite an existing output file'
    )
    parser.add_argument(
        '--gui',
        action='store_true',
        help='Open the same questions in the browser (paoflow-studio on the working directory)',
    )
    parser.add_argument(
        '--example',
        default=None,
        metavar='NAME',
        help='Copy the example case NAME (examples/cases) into ./NAME, or into -d/--workdir when '
        'given, write its drivers and print the steps; --example list shows the cases',
    )
    parser.add_argument(
        '--with-data',
        action='store_true',
        help='With --example: also download and extract the data of the case (its precomputed '
        'DFT output, from the release case-data), so that the steps start at the PAOFLOW drivers',
    )
    args = parser.parse_args(argv)
    if args.example:
        return start_from_example(args)

    workdir = os.path.abspath(os.path.expanduser(args.workdir))
    if args.gui:
        from ..gui.cli import main as gui_main

        return gui_main(['--root', workdir])

    workflow = ask_choice(
        'Which workflow?',
        [
            'acbn0',
            'run',
            'tb_model',
            'phonon',
            'elphon',
            'ep_model',
            'sscha',
            'pyskeaf',
            'landauer',
        ],
        'run',
    )

    if workflow == 'elphon':
        # The electron-phonon workflow writes a system folder (-o/--out: its path).
        from .elphon_system import main_elphon

        return main_elphon(args, workdir)

    from .outputs import DRIVER_NAMES, workflow_outputs

    # Each non-default workflow gets its own main.<workflow>.py name so it is
    # not confused with a regular PAOFLOW main.py; an explicit -o/--out wins.
    out_path = args.out or DRIVER_NAMES[workflow]
    if os.path.exists(out_path) and not args.force:
        sys.stderr.write(f'Refusing to overwrite {out_path} (use --force).\n')
        return 1

    if workflow == 'sscha':
        # Anharmonic phonons (python-sscha): main.sscha.py with its own prompts.
        from .sscha_driver import collect_sscha

        cfg = collect_sscha(args, workdir)
    elif workflow in ('pyskeaf', 'tb_model', 'ep_model', 'landauer'):
        # Quantum oscillations from the BXSF files of a Property run, a property run on a
        # tight-binding model or the electron-phonon run of a model crystal (no QE save needed),
        # and Landauer transport from a save: the declarative questions.
        from .questions import collect

        cfg = collect(workflow, args, workdir)
        if cfg is None:
            return 1
    else:
        common = collect_common(args, workdir)
        collect = {'acbn0': collect_acbn0, 'phonon': collect_phonon, 'run': collect_run}[workflow]
        cfg = collect(common)
        if cfg is None:
            return 1

    driver, *companions = workflow_outputs(
        workflow, cfg, plot=args.plot, out=out_path, plot_out=args.plot_out
    )
    print(f'\nWrote {driver.write(os.curdir)}')
    # The ACBN0 driver always comes with plot.acbn0.py (the band structures of the DFT+U and,
    # for eACBN0, DFT+U+V cases); the others with their plot and Raman scripts when asked.
    for companion in companions:
        if os.path.exists(companion.path) and not args.force:
            sys.stderr.write(f'Refusing to overwrite {companion.path} (use --force).\n')
            continue
        print(f'Wrote {companion.write(os.curdir)}')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
