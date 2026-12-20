"""Questions of the ``acbn0`` workflow: self-consistent Hubbard U and intersite V (ACBN0 / eACBN0),
and the screened Coulomb interaction of sACBN0 (RPA screening of the Hubbard shells, bond U of sp
semiconductors)."""

from __future__ import annotations

from .common import COMMON_ITEMS, COMMON_OVERRIDES, assemble_common, save_summary
from .model import Answers, Context, Note, Question, Workflow, number

HUBBARD = 'Hubbard manifolds'
SCF = 'Self-consistency'
LAUNCH = 'Launch commands'
SCREENING = 'Screening (sACBN0)'
BOND = 'Bond U (sACBN0)'

#: The Coulomb interaction of the Hubbard shells: ACBN0 as published, or a preset of sACBN0.
SACBN0_PRESETS = ('acbn0', 'metals', 'selective', 'bond', 'custom')
SACBN0_PROMPT = (
    'Coulomb interaction (acbn0 = bare, as published; metals = sACBN0 RPA screening of the '
    'Hubbard shells; selective = sACBN0 RPA screening of chosen shells, insulators; bond = sACBN0 '
    'bond U of a tetrahedral sp semiconductor, PAOFLOW only; custom = every sACBN0 option)'
)
#: The ACBN0 keyword arguments of the RPA presets (README of the campaign: metals 'rpa_ex',
#: insulators 's_ex' with the screened shells added by the selective preset).
SACBN0_RPA = {
    'mapping': 'self_free',
    'screening': 'rpa',
    'rpa_local_fields': True,
    'rpa_matrix_elements': 'exact',
}
SCREENING_MODELS = ('none', 'lindhard', 'thomas_fermi', 'rpa')


def _preset(answers: Answers) -> str:
    return answers.get('sacbn0', 'acbn0')


def _bond(answers: Answers) -> bool:
    return _preset(answers) == 'bond'


def _custom(answers: Answers) -> bool:
    return _preset(answers) == 'custom'


def _screens(answers: Answers) -> bool:
    """A preset that screens the monopole of the Hubbard shells."""
    return _preset(answers) in ('metals', 'selective') or (
        _custom(answers) and answers.get('screening', 'rpa') != 'none'
    )


def _rpa(answers: Answers) -> bool:
    return _preset(answers) in ('metals', 'selective') or (
        _custom(answers) and answers.get('screening', 'rpa') == 'rpa'
    )


def _hubbard_run(answers: Answers) -> bool:
    """The Hubbard manifolds and pw.x in the loop (every preset but the bond U)."""
    return not _bond(answers)


def optional_number(text: str):
    """A number, or ``None`` for a blank answer."""
    text = str(text).strip()
    return None if not text or text.lower() == 'none' else number(text)


def shell_list(text: str) -> list[str]:
    """Comma- or space-separated Hubbard manifolds (``'Zn-3d, O-2p'``)."""
    return list(
        dict.fromkeys(x.strip().strip('\'"') for x in text.replace(',', ' ').split() if x.strip())
    )


def _manifolds(answers: Answers, context: Context) -> list[str]:
    return [row[0] for row in answers.get('hubbard') or []]


def _default_screened(answers: Answers, context: Context) -> list[str]:
    """The d and f manifolds among the Hubbard ones (the cation shells of an insulator); none in a
    custom run (every shell screened)."""
    if not _preset(answers) == 'selective':
        return []
    return [m for m in _manifolds(answers, context) if m[-1:].lower() in ('d', 'f')]


def _validate_screened(value, answers: Answers, context: Context) -> str | None:
    unknown = [s for s in value if s not in _manifolds(answers, context)]
    if unknown:
        return '  not among the Hubbard manifolds: %s' % ', '.join(unknown)
    if _preset(answers) == 'selective' and not value:
        return '  the selective preset needs at least one screened shell'
    return None


def _bond_save_problem(answers: Answers, context: Context) -> str | None:
    """Why the save cannot carry the bond U, or ``None`` (also without a readable save)."""
    summary = save_summary(answers, context)
    if summary is None:
        return None
    problems = []
    if summary.get('nat') != 2:
        problems.append(
            '%s atoms per cell (the bond U needs 2: diamond or zinc blende)' % summary.get('nat')
        )
    grid = summary.get('kgrid')
    if not grid or len(set(grid)) != 1 or any(summary.get('kshift') or []):
        problems.append('k grid %s (the bond U needs a full, unshifted n n n 0 0 0 grid)' % (grid,))
    if summary.get('lsda') or summary.get('noncolin'):
        problems.append('spin-polarized or noncollinear run')
    return '; '.join(problems) or None


def _rpa_template_problem(answers: Answers, context: Context) -> str | None:
    """Why the nscf template cannot carry the RPA screening, or ``None``."""
    import os
    import re

    prefix = answers.get('prefix') or ''
    path = os.path.join(context.workdir, '%s.nscf.in' % prefix)
    if not os.path.isfile(path):
        path = os.path.join(context.workdir, '%s.scf.in' % prefix)
        if not os.path.isfile(path):
            return None
    with open(path) as handle:
        text = handle.read()
    match = re.search(
        r'K_POINTS\s*[({]?\s*automatic\s*[)}]?\s*\n\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d)\s+(\d)\s+(\d)',
        text,
        re.I,
    )
    if match is None:
        return '%s has no automatic K_POINTS grid' % os.path.basename(path)
    if any(int(s) for s in match.groups()[3:]):
        return '%s has a shifted k grid (%s)' % (os.path.basename(path), ' '.join(match.groups()))
    return None


def manifold_row(line: str) -> tuple[str, float]:
    """One Hubbard manifold ``'<species>-<nl> <initU>'`` (initial U 0.5 eV when missing).

    Parameters
    ----------
    line : str
        The entered line, e.g. ``'Si-3p 0.5'``.

    Returns
    -------
    tuple of (str, float)
        The manifold label and the initial U (eV).
    """
    parts = line.split()
    orbital = parts[0].strip().strip('\'"')
    try:
        value = float(parts[1]) if len(parts) > 1 else 0.5
    except ValueError:
        value = 0.5
    return (orbital, value)


def _intersite(answers: Answers) -> bool:
    return bool(answers.get('use_intersite_v'))


def _default_v_cutoff(answers: Answers, context: Context) -> str:
    from ..paoflow_driver import detect_v_cutoff

    cutoff = context.cached('v_cutoff', lambda: detect_v_cutoff(context.workdir))
    return repr(cutoff or 2.6)


ACBN0_ITEMS = (
    Question(
        'use_intersite_v',
        'Include intersite V (eACBN0)? (No = on-site U only, ACBN0)',
        kind='bool',
        default=False,
        label='Intersite V (eACBN0)',
        section=SCF,
    ),
    Note(
        '\nNote: intersite V (eACBN0) requires the true non-orthogonal atomic\n'
        '  overlap S(k), which only the projwfc.x projector provides. The\n'
        '  internal ortho-atomic projection dumps S(k)=I and gives wrong V.\n'
        '  Switching the projector to projwfc for this workflow.',
        when=lambda a, c: _intersite(a) and a.get('projector', 'internal') != 'projwfc',
        section=SCF,
    ),
    Question(
        'sacbn0',
        SACBN0_PROMPT,
        kind='choice',
        choices=list(SACBN0_PRESETS),
        default='acbn0',
        when=lambda a, c: not _intersite(a),
        label='Coulomb interaction',
        help='acbn0: the bare Coulomb interaction of ACBN0 (PRX 5, 011006). metals: self-free '
        'mapping and the static RPA screening of the Hubbard monopole, with local fields and the '
        'exact matrix elements of the PAO Bloch functions. selective: the same with only the '
        'chosen shells screened and constrained (cation d of an insulator; the other shells keep '
        'their bare U). bond: the bond U = (ww|ww)/eps_inf of the occupied sp bonds of a diamond or '
        'zinc-blende crystal, self-consistent in PAOFLOW on the save (no pw.x runs). custom: every '
        'option.',
        section=SCREENING,
    ),
    Note(
        '\nNote: sACBN0 needs the internal projection (the radial tables of the\n'
        '  basis); switching the projector to internal for this workflow.',
        when=lambda a, c: _preset(a) != 'acbn0' and a.get('projector', 'internal') != 'internal',
        section=SCREENING,
    ),
    Note(
        lambda a, c: '\nNote: this save cannot carry the bond U: %s.' % _bond_save_problem(a, c),
        when=lambda a, c: _bond(a) and _bond_save_problem(a, c) is not None,
        section=BOND,
    ),
    Question(
        'projection',
        'Projection scheme',
        default='ortho-atomic',
        when=lambda a, c: _hubbard_run(a),
        section=SCF,
    ),
    Question(
        'conv_thr',
        'U/V convergence threshold (eV)',
        default='0.05',
        parse=number,
        when=lambda a, c: _hubbard_run(a),
        unit='eV',
        section=SCF,
    ),
    Question('nk', 'Band path k-points (NK)', kind='int', default=400, section=SCF),
    Question(
        'gaussian_threshold',
        'Gaussian-fit tolerance (loosen for ONCV/SOC pseudos)',
        default='0.05',
        parse=number,
        when=lambda a, c: _hubbard_run(a),
        section=SCF,
    ),
    # ---- bond U (sACBN0, sp semiconductors): PAOFLOW.bond_acbn0 on the save
    Question(
        'bond_nfft',
        'Bond U: interpolation grid of the optics (nfft per axis)',
        kind='int',
        default=24,
        when=lambda a, c: _bond(a),
        label='Interpolation (nfft)',
        doc='PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0:nfft',
        section=BOND,
    ),
    Question(
        'bond_eps_start',
        'Bond U: eps_inf of the first corrected run (blank = the DFT eps1(0))',
        default='',
        parse=optional_number,
        when=lambda a, c: _bond(a),
        label='Starting eps_inf',
        help='U of the first corrected run = (ww|ww) / this value, e.g. the experimental eps_inf; '
        'blank starts from eps1(0) of the DFT run.',
        doc='PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0:eps_start',
        section=BOND,
    ),
    Question(
        'bond_tol',
        'Bond U: convergence threshold (eV)',
        kind='float',
        default=0.01,
        when=lambda a, c: _bond(a),
        unit='eV',
        doc='PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0:tol',
        section=BOND,
    ),
    Question(
        'bond_floor',
        'Bond U: minimum adaptive width of eps2 (eV, blank = the energy step)',
        default='',
        parse=optional_number,
        when=lambda a, c: _bond(a),
        label='Minimum adaptive width',
        unit='eV',
        doc='PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0:floor',
        section=BOND,
        level='advanced',
    ),
    # ---- custom sACBN0 (every option of ACBN0)
    Question(
        'mapping',
        'Mapping of the Hartree-Fock energy on U and J',
        kind='choice',
        choices=['published', 'self_free'],
        default='self_free',
        when=lambda a, c: _custom(a),
        doc='PAOFLOW.ACBN0.ACBN0.__init__:mapping',
        section=SCREENING,
    ),
    Question(
        'screening',
        'Screening of the monopole F0 (none = bare)',
        kind='choice',
        choices=list(SCREENING_MODELS),
        default='rpa',
        when=lambda a, c: _custom(a),
        doc='PAOFLOW.ACBN0.ACBN0.__init__:screening',
        section=SCREENING,
    ),
    Question(
        'rpa_local_fields',
        "RPA with local fields (full eps_GG')?",
        kind='bool',
        default=True,
        when=lambda a, c: _custom(a) and _rpa(a),
        label='Local fields',
        doc='PAOFLOW.ACBN0.ACBN0.__init__:rpa_local_fields',
        section=SCREENING,
    ),
    Question(
        'rpa_matrix_elements',
        'RPA matrix elements',
        kind='choice',
        choices=['one_centre', 'exact'],
        default='exact',
        when=lambda a, c: _custom(a) and _rpa(a),
        doc='PAOFLOW.ACBN0.ACBN0.__init__:rpa_matrix_elements',
        section=SCREENING,
    ),
    Question(
        'rpa_intraband',
        'RPA intraband response',
        kind='choice',
        choices=['lindhard', 'rpa'],
        default='lindhard',
        when=lambda a, c: _custom(a) and _rpa(a),
        doc='PAOFLOW.ACBN0.ACBN0.__init__:rpa_intraband',
        section=SCREENING,
        level='advanced',
    ),
    Question(
        'screening_constraint',
        'Manifolds of the screening constraint',
        kind='choice',
        choices=['hubbard', 'screened'],
        default='hubbard',
        when=lambda a, c: _custom(a) and _screens(a),
        doc='PAOFLOW.ACBN0.ACBN0.__init__:screening_constraint',
        section=SCREENING,
    ),
    Question(
        'screening_smearing',
        'Width of the density of states at E_F (eV, blank = degauss of the template)',
        default='',
        parse=optional_number,
        when=lambda a, c: _custom(a) and _screens(a),
        label='Screening smearing',
        unit='eV',
        doc='PAOFLOW.ACBN0.ACBN0.__init__:screening_smearing',
        section=SCREENING,
        level='advanced',
    ),
    Question(
        'hubbard_J',
        'Pass U and J separately to pw.x (Liechtenstein)?',
        kind='bool',
        default=False,
        when=lambda a, c: _custom(a),
        label='Separate J',
        doc='PAOFLOW.ACBN0.ACBN0.__init__:hubbard_J',
        section=SCREENING,
    ),
    Question(
        'rpa_qstep',
        'RPA q mesh: nscf grid divided by',
        kind='int',
        default=2,
        when=lambda a, c: _rpa(a),
        doc='PAOFLOW.ACBN0.ACBN0.__init__:rpa_qstep',
        section=SCREENING,
        level='advanced',
    ),
    Question(
        'rpa_qmax',
        'RPA cutoff of |q + G| (bohr^-1)',
        kind='float',
        default=6.0,
        when=lambda a, c: _rpa(a),
        unit='bohr⁻¹',
        doc='PAOFLOW.ACBN0.ACBN0.__init__:rpa_qmax',
        section=SCREENING,
        level='advanced',
    ),
    Note(
        lambda a, c: (
            '\nNote: the RPA screening needs the full, unshifted k grid of the nscf run: %s.'
            % _rpa_template_problem(a, c)
        ),
        when=lambda a, c: _rpa(a) and _rpa_template_problem(a, c) is not None,
        section=SCREENING,
    ),
    Note(
        "\nEnter the Hubbard manifolds, one per line, as '<species>-<nl> <initU>'\n"
        "  e.g. 'Si-3p 0.5'.  Leave blank to finish.",
        when=lambda a, c: _hubbard_run(a),
        section=HUBBARD,
    ),
    Question(
        'hubbard',
        'Hubbard manifolds',
        kind='rows',
        row_prompt='  manifold: ',
        parse=manifold_row,
        abort_if_empty='No Hubbard manifolds entered; nothing to generate.',
        when=lambda a, c: _hubbard_run(a),
        columns=('manifold (e.g. Si-3p)', 'initial U (eV)'),
        section=HUBBARD,
    ),
    Question(
        'screened_shells',
        'Screened shells, comma-separated (blank = every Hubbard shell)',
        kind='names',
        choices=_manifolds,
        default=_default_screened,
        parse=shell_list,
        validate=_validate_screened,
        when=lambda a, c: _preset(a) == 'selective' or (_custom(a) and _screens(a)),
        label='Screened shells',
        doc='PAOFLOW.ACBN0.ACBN0.__init__:screened_shells',
        section=HUBBARD,
    ),
    Question(
        'v_cutoff',
        'Intersite V neighbour cutoff (Angstrom)',
        default=_default_v_cutoff,
        parse=number,
        when=lambda a, c: _intersite(a),
        unit='Å',
        section=HUBBARD,
    ),
    Question(
        'v_init',
        'Initial intersite V (eV)',
        default='0.5',
        parse=number,
        when=lambda a, c: _intersite(a),
        unit='eV',
        section=HUBBARD,
    ),
    # The launch commands are asked by the CLI only: paoflow-studio sets them in its Runs tab
    # (ranks, Quantum ESPRESSO build, pw.x options) and the driver reads them at run time.
    # The bond U runs PAOFLOW alone (no pw.x): no launch commands.
    Note(
        '\nParallel launch commands (edit later in the script if unsure):',
        when=lambda a, c: _hubbard_run(a),
        section=LAUNCH,
        gui=False,
    ),
    Question(
        'mpi_qe',
        'MPI command for pw.x',
        default='mpirun -np 4',
        when=lambda a, c: _hubbard_run(a),
        section=LAUNCH,
        gui=False,
    ),
    Question(
        'mpi_py',
        'MPI command for python',
        default='mpirun -np 1',
        when=lambda a, c: _hubbard_run(a),
        section=LAUNCH,
        gui=False,
    ),
    Question(
        'mpi_hartree',
        'MPI command for the Hartree step',
        default='mpirun -np 4',
        when=lambda a, c: _hubbard_run(a),
        section=LAUNCH,
        gui=False,
    ),
    Question(
        'qe_path',
        'Quantum ESPRESSO bin path',
        default='',
        when=lambda a, c: _hubbard_run(a),
        section=LAUNCH,
        gui=False,
    ),
    Question(
        'py_path',
        'Python bin path',
        default='',
        when=lambda a, c: _hubbard_run(a),
        section=LAUNCH,
        gui=False,
    ),
    Question(
        'emin',
        'Lowest energy of the band plots (eV, relative to E_F)',
        kind='float',
        default=-8.0,
        unit='eV',
        section='Plots',
        level='advanced',
        cli=False,
    ),
    Question(
        'emax',
        'Highest energy of the band plots (eV, relative to E_F)',
        kind='float',
        default=4.0,
        unit='eV',
        section='Plots',
        level='advanced',
        cli=False,
    ),
)


def sacbn0_options(preset: str, answers: Answers) -> dict:
    """The keyword arguments of :class:`PAOFLOW.ACBN0.ACBN0` of an sACBN0 preset.

    Parameters
    ----------
    preset : str
        ``'metals'``, ``'selective'`` or ``'custom'``.
    answers : dict
        Answers of :data:`ACBN0_ITEMS`.

    Returns
    -------
    dict
        Only the options that differ from the ACBN0 defaults, in the order of its signature.
    """
    if preset in ('metals', 'selective'):
        options = dict(SACBN0_RPA)
        options['rpa_qstep'] = answers.get('rpa_qstep', 2)
        options['rpa_qmax'] = answers.get('rpa_qmax', 6.0)
        if preset == 'selective':
            options['screened_shells'] = list(answers['screened_shells'])
            options['screening_constraint'] = 'screened'
    else:
        screening = answers['screening']
        options = {
            'hubbard_J': answers['hubbard_J'],
            'mapping': answers['mapping'],
            'screening': None if screening == 'none' else screening,
        }
        if screening != 'none':
            options['screening_smearing'] = answers['screening_smearing']
        if screening == 'rpa':
            options['rpa_qstep'] = answers['rpa_qstep']
            options['rpa_qmax'] = answers['rpa_qmax']
            options['rpa_intraband'] = answers['rpa_intraband']
            options['rpa_local_fields'] = answers['rpa_local_fields']
            options['rpa_matrix_elements'] = answers['rpa_matrix_elements']
        if screening != 'none':
            options['screened_shells'] = list(answers['screened_shells']) or None
            options['screening_constraint'] = answers['screening_constraint']
    defaults = {
        'hubbard_J': False,
        'mapping': 'published',
        'screening': None,
        'screening_smearing': None,
        'rpa_qstep': 2,
        'rpa_qmax': 6.0,
        'rpa_intraband': 'lindhard',
        'rpa_local_fields': False,
        'rpa_matrix_elements': 'one_centre',
        'screened_shells': None,
        'screening_constraint': 'hubbard',
    }
    order = list(defaults)
    kept = {k: v for k, v in options.items() if v != defaults[k]}
    return {k: kept[k] for k in order if k in kept}


def assemble_acbn0_from_common(common: dict, answers: Answers) -> dict:
    """Configuration of the ACBN0 driver on top of the common configuration.

    Parameters
    ----------
    common : dict
        The common configuration.
    answers : dict
        Answers of :data:`ACBN0_ITEMS`.

    Returns
    -------
    dict
    """
    cfg = dict(common)
    cfg['use_intersite_v'] = answers['use_intersite_v']
    if cfg['use_intersite_v'] and cfg.get('projector', 'internal') != 'projwfc':
        cfg['projector'] = 'projwfc'
    preset = _preset(answers) if not cfg['use_intersite_v'] else 'acbn0'
    cfg['sacbn0'] = preset
    if preset != 'acbn0':
        cfg['projector'] = 'internal'  # sACBN0 needs the radial tables of the basis
    if preset == 'bond':
        cfg['nk'] = answers['nk']
        cfg['bond_nfft'] = answers['bond_nfft']
        cfg['bond_eps_start'] = answers['bond_eps_start']
        cfg['bond_tol'] = answers['bond_tol']
        cfg['bond_floor'] = answers['bond_floor']
        for key in ('emin', 'emax'):  # GUI-only, when changed
            if key in answers:
                cfg[key] = answers[key]
        return cfg
    cfg['projection'] = answers['projection']
    cfg['conv_thr'] = answers['conv_thr']
    cfg['nk'] = answers['nk']
    cfg['gaussian_threshold'] = answers['gaussian_threshold']
    cfg['hubbard'] = [tuple(row) for row in answers['hubbard']]
    if preset != 'acbn0':
        cfg['sacbn0_options'] = sacbn0_options(preset, answers)
    if cfg['use_intersite_v']:
        cfg['v_cutoff'] = answers['v_cutoff']
        cfg['v_init'] = answers['v_init']
    for key in ('mpi_qe', 'mpi_py', 'mpi_hartree', 'qe_path', 'py_path'):
        cfg[key] = answers[key]
    for key in ('emin', 'emax'):  # GUI-only, when changed
        if key in answers:
            cfg[key] = answers[key]
    return cfg


def assemble_acbn0(answers: Answers, context: Context) -> dict:
    """Configuration of the ACBN0 driver (:func:`PAOFLOW.gen.paoflow_driver.build_acbn0_script`).

    Parameters
    ----------
    answers : dict
        Answers of :data:`COMMON_ITEMS` and :data:`ACBN0_ITEMS`.
    context : Context
        The session context.

    Returns
    -------
    dict
    """
    return assemble_acbn0_from_common(assemble_common(answers, context), answers)


ACBN0 = Workflow(
    name='acbn0',
    title='ACBN0 / eACBN0',
    description='Self-consistent Hubbard U (and intersite V) with pw.x in the loop '
    '(main.acbn0.py and plot.acbn0.py).',
    items=COMMON_ITEMS + ACBN0_ITEMS,
    assemble=assemble_acbn0,
    overrides=COMMON_OVERRIDES,
)
