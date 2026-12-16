"""Questions of the orbital currents and of the PDOS partition (16 December 2026).

Three refinements of the ``run`` workflow, each under *advanced* and each at the default of the API, so
a driver generated without them is unchanged:

====================  =================================================================================
key                   ``main.py``
====================  =================================================================================
``pdos_method``       ``dos(..., pdos_method='sphere')``: the charge of every state inside an atomic
                      sphere, by atom and l, and the interstitial; ``both`` adds the sphere PDOS to
                      the atomic one (:meth:`~PAOFLOW.PAOFLOW.PAOFLOW.dos`)
``orbital_operator``  ``orbital_operator(method='sphere')`` before the orbital currents: L inside the
                      atomic spheres, projected on the PAO space
                      (:meth:`~PAOFLOW.PAOFLOW.PAOFLOW.orbital_operator`)
``filtered_states``   ``pao_hamiltonian(filtered_states='window', window_margin=WINDOW_MARGIN)``: the
                      decaying and resonant sums stop below the shift of the filtered states, the
                      geometric terms keep every state (:meth:`~PAOFLOW.PAOFLOW.PAOFLOW.pao_hamiltonian`)
====================  =================================================================================

The orbital currents are those of ``orbital_Hall`` and of the orbital observables of the linear
response (:data:`~PAOFLOW.gen.questions.linear_response.ORBITAL_OBSERVABLES`). The window is a setting
of the PAOFLOW instance: it also changes the spin Hall conductivity, the circular dichroism of the
anomalous Hall run, the Rashba-Edelstein response and the other linear responses, which keep every
state by default. When the run has one of them, the orbital currents get their own instance,
``run_orbital_currents()``, as the orbital magnetization and the optics do.

The sphere routes need the internal projections and the all-electron partial waves of augmented
species: ultrasoft data and fully relativistic PAW runs cannot use them (ad hoc spin-orbit can),
and neither can a doubled cell (the spheres are built from the basis of the DFT cell).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .common import save_summary
from .linear_response import ORBITAL_OBSERVABLES
from .model import Answers, Context, Note, Question

ORBITAL_CURRENTS = 'Orbital currents'

#: Partitions of the projected DOS (``both`` writes the atomic and the sphere PDOS).
PDOS_METHODS: tuple[str, ...] = ('atomic', 'sphere', 'both')

#: Operators of the orbital currents (:meth:`PAOFLOW.PAOFLOW.PAOFLOW.orbital_operator`).
ORBITAL_OPERATORS: tuple[str, ...] = ('atomic', 'sphere')

#: States of the orbital-current sums (:meth:`PAOFLOW.PAOFLOW.PAOFLOW.pao_hamiltonian`).
FILTERED_STATES: tuple[str, ...] = ('keep', 'window')

#: Properties of the standard run whose result changes with the window of the filtered states.
WINDOW_SENSITIVE = ('spin_Hall', 'anomalous_Hall', 'rashba_edelstein')

PDOS_METHOD_PROMPT = 'PDOS partition (atomic: Löwdin orbitals; sphere: atomic spheres by l; both)'
ORBITAL_OPERATOR_PROMPT = (
    'Orbital currents: operator (atomic: L of the PAO shells; sphere: L inside the atomic spheres)'
)
FILTERED_STATES_PROMPT = (
    'Orbital currents: states of the sums (keep: every PAO state; window: below the shift)'
)
WINDOW_MARGIN_PROMPT = '  window top below the shift of the filtered states (eV)'

PAO = 'PAOFLOW.PAOFLOW.PAOFLOW.'


def orbital_kubo(values: dict[str, Any]) -> bool:
    """Whether the linear response of a run is that of an orbital observable.

    Parameters
    ----------
    values : dict
        Answers or run configuration: ``properties`` and ``lr_observable``.

    Returns
    -------
    bool
    """
    props = values.get('properties') or []
    return 'linear_response' in props and values.get('lr_observable') in ORBITAL_OBSERVABLES


def orbital_routes(values: dict[str, Any]) -> bool:
    """Whether a run computes orbital currents.

    Parameters
    ----------
    values : dict
        Answers or run configuration: ``properties`` and, with the linear response,
        ``lr_observable``.

    Returns
    -------
    bool
        ``orbital_Hall``, or the linear response of an orbital observable.
    """
    return 'orbital_Hall' in (values.get('properties') or []) or orbital_kubo(values)


def window_sensitive(values: dict[str, Any]) -> list[str]:
    """Properties of the standard run that the window of the filtered states would change.

    Parameters
    ----------
    values : dict
        Answers or run configuration.

    Returns
    -------
    list of str
        :data:`WINDOW_SENSITIVE` entries of the run, and ``linear_response`` when its observable
        is not an orbital one.
    """
    props = values.get('properties') or []
    found = [p for p in WINDOW_SENSITIVE if p in props]
    if 'linear_response' in props and not orbital_kubo(values):
        found.append('linear_response')
    return found


def sphere_obstacle(summary: dict | None, spin_orbit: bool, projector: str) -> str | None:
    """Why the sphere routes (operator and PDOS) cannot run on a save.

    Parameters
    ----------
    summary : dict or None
        :func:`PAOFLOW.gen.system_summary.read_save_summary` (``None``: no readable save).
    spin_orbit : bool
        The save is fully relativistic.
    projector : str
        ``'internal'`` or ``'projwfc'``.

    Returns
    -------
    str or None
        The reason, ``None`` when they can run.
    """
    if projector == 'projwfc':
        return 'the sphere routes need the internal projections'
    if summary is None:
        return None
    if summary.get('ultrasoft'):
        return 'ultrasoft pseudopotentials carry no all-electron partial waves'
    if summary.get('paw') and spin_orbit:
        return 'PAW datasets with spin-orbit coupling: the one-centre term has no spinor version'
    return None


def _sphere_available(answers: Answers, context: Context) -> bool:
    """Whether the sphere routes can run on the answered save (:func:`sphere_obstacle`)."""
    summary = save_summary(answers, context)
    projector = answers.get('projector', 'internal')
    return sphere_obstacle(summary, bool(answers.get('spin_orbit')), projector) is None


def pdos_method_question(when: Callable[[Answers, Context], bool], section: str) -> Question:
    """The partition of the projected DOS.

    Parameters
    ----------
    when : callable
        ``when(answers, context)``: the run writes the projected DOS.
    section : str
        GUI section.

    Returns
    -------
    Question
        Key ``pdos_method``, one of :data:`PDOS_METHODS`; asked when the sphere routes can run.
    """
    return Question(
        'pdos_method',
        PDOS_METHOD_PROMPT,
        kind='choice',
        choices=lambda a, c: list(PDOS_METHODS),
        default='atomic',
        when=lambda a, c: when(a, c) and _sphere_available(a, c),
        label='PDOS partition',
        help='atomic: the Löwdin orbitals of the basis (<atom>_<orbital>_pdos files), which move '
        'with the basis. sphere: the charge of every state inside an atomic sphere, by atom and '
        'l, and the interstitial (<atom>_<l>_sphere_pdos files; the bonds split where the '
        'free-atom densities cross), which add up to the DOS; the run prints the electrons in '
        'every sphere and in the interstitial. both: the two sets.',
        doc=PAO + 'dos:pdos_method',
        section=section,
        level='advanced',
    )


def _separate_note(answers: Answers, context: Context) -> str:
    """Note of the form when the orbital currents get their own instance."""
    return (
        '  The window would change %s: the orbital currents run on their own PAOFLOW instance, '
        'run_orbital_currents().' % ', '.join(window_sensitive(answers))
    )


def orbital_current_items(section: str = ORBITAL_CURRENTS) -> tuple:
    """The questions of the orbital currents.

    Parameters
    ----------
    section : str, optional
        GUI section.

    Returns
    -------
    tuple of Question and Note
        Keys ``orbital_operator``, ``filtered_states`` and ``window_margin``.
    """

    def chosen(answers: Answers, context: Context) -> bool:
        return orbital_routes(answers)

    def window(answers: Answers, context: Context) -> bool:
        return chosen(answers, context) and answers.get('filtered_states') == 'window'

    return (
        Question(
            'orbital_operator',
            ORBITAL_OPERATOR_PROMPT,
            kind='choice',
            choices=lambda a, c: list(ORBITAL_OPERATORS),
            default='atomic',
            when=lambda a, c: chosen(a, c) and _sphere_available(a, c),
            label='Orbital operator',
            help='atomic: the on-site L of the PAO shells, assigned to the Löwdin orbitals. sphere: '
            'L about every atom inside a sphere, projected on the PAO space, which does not depend '
            'on the basis (orbital Hall of MoS2 within 2% from the standard to the extended basis, '
            'with the window). Sparse runs: while the orbital basis fits dense_n_max.',
            doc=PAO + 'orbital_operator:method',
            section=section,
            level='advanced',
        ),
        Question(
            'filtered_states',
            FILTERED_STATES_PROMPT,
            kind='choice',
            choices=lambda a, c: list(FILTERED_STATES),
            default='keep',
            when=chosen,
            label='States of the orbital sums',
            help='keep: the sums run over every PAO state, the filtered ones included. window: the '
            'decaying and resonant terms stop below the shift of the filtered states and the '
            'orbital current is J_W = (L P_W v + v P_W L)/2; the geometric (Berry-curvature) terms '
            'keep every state.',
            doc=PAO + 'pao_hamiltonian:filtered_states',
            section=section,
            level='advanced',
        ),
        Question(
            'window_margin',
            WINDOW_MARGIN_PROMPT,
            kind='float',
            default=0.3,
            unit='eV',
            when=window,
            label='Window margin',
            doc=PAO + 'pao_hamiltonian:window_margin',
            section=section,
            level='advanced',
        ),
        Note(
            _separate_note,
            when=lambda a, c: window(a, c) and bool(window_sensitive(a)),
            section=section,
        ),
    )


def assemble_orbital_currents(cfg: dict, answers: Answers) -> dict:
    """Add ``orbital_operator``, ``filtered_states`` and ``window_margin`` to ``cfg``.

    Parameters
    ----------
    cfg : dict
        Run configuration (``properties`` and the linear-response keys set); modified in place.
    answers : dict
        Answers of :func:`orbital_current_items`.

    Returns
    -------
    dict
        ``cfg``; unchanged without orbital currents.
    """
    if not orbital_routes(cfg):
        return cfg
    cfg['orbital_operator'] = answers.get('orbital_operator', 'atomic')
    cfg['filtered_states'] = answers.get('filtered_states', 'keep')
    if cfg['filtered_states'] == 'window':
        cfg['window_margin'] = float(answers.get('window_margin', 0.3))
    return cfg


def doubling_conflict(value: tuple, answers: Answers, context: Context) -> str | None:
    """Error of a supercell doubling with a sphere route (validator of ``doubling``).

    Parameters
    ----------
    value : tuple of int
        The doubling.
    answers : dict
        Answers so far.
    context : Context
        The session context (unused).

    Returns
    -------
    str or None
    """
    if not any(value or ()):
        return None
    pdos = 'dos' in (answers.get('properties') or []) and answers.get('do_pdos', True)
    sphere = [
        name
        for name, used in (
            ('the sphere PDOS', pdos and answers.get('pdos_method', 'atomic') != 'atomic'),
            (
                'the sphere orbital operator',
                orbital_routes(answers) and answers.get('orbital_operator') == 'sphere',
            ),
        )
        if used
    ]
    if not sphere:
        return None
    return '%s need%s the DFT cell: no doubling, or the atomic partition.' % (
        ' and '.join(sphere),
        's' if len(sphere) == 1 else '',
    )


# ------------------------------------------------------------------------------ main.py lines
def uses_sphere(cfg: dict) -> bool:
    """Whether ``main.py`` calls a sphere route (it then has ``SPHERE_RADII``).

    Parameters
    ----------
    cfg : dict
        Run configuration.

    Returns
    -------
    bool
        The sphere PDOS or the sphere orbital operator is chosen.
    """
    pdos = cfg.get('do_pdos') and cfg.get('pdos_method', 'atomic') != 'atomic'
    return bool(pdos) or cfg.get('orbital_operator') == 'sphere'


def separate_run(cfg: dict) -> bool:
    """Whether the orbital currents need their own PAOFLOW instance.

    Parameters
    ----------
    cfg : dict
        Run configuration.

    Returns
    -------
    bool
        True with the window of the filtered states when another property of the standard run
        (:func:`window_sensitive`) would change with it.
    """
    return (
        cfg.get('filtered_states') == 'window'
        and orbital_routes(cfg)
        and bool(window_sensitive(cfg))
    )


def constant_lines(cfg: dict) -> list[str]:
    """``SPHERE_RADII`` and ``WINDOW_MARGIN`` of ``main.py``.

    Parameters
    ----------
    cfg : dict
        Run configuration.

    Returns
    -------
    list of str
        The constants and their comments, then a blank line; empty at the defaults.
    """
    lines = []
    if uses_sphere(cfg):
        lines += [
            '# Atomic spheres of the sphere PDOS and orbital operator: {species: radius} in bohr;',
            '# None splits every bond where the free-atom densities cross (touching spheres).',
            'SPHERE_RADII = None',
        ]
    if cfg.get('filtered_states') == 'window':
        lines += [
            "# pao_hamiltonian(filtered_states='window'): the decaying and resonant sums of the",
            '# responses stop WINDOW_MARGIN (eV) below the shift of the filtered states; the',
            '# geometric (Berry-curvature) terms keep every state.',
            'WINDOW_MARGIN = {!r}'.format(float(cfg.get('window_margin', 0.3))),
        ]
    return lines + [''] if lines else []


def hamiltonian_line(cfg: dict) -> str:
    """``p.pao_hamiltonian(...)`` of the instance that computes the orbital currents.

    Parameters
    ----------
    cfg : dict
        Run configuration.

    Returns
    -------
    str
        With the window arguments when ``filtered_states`` is ``'window'``.
    """
    if cfg.get('filtered_states') == 'window':
        return "    p.pao_hamiltonian(filtered_states='window', window_margin=WINDOW_MARGIN)"
    return '    p.pao_hamiltonian()'


def operator_lines(cfg: dict) -> list[str]:
    """``p.orbital_operator(method='sphere', ...)`` before the orbital currents.

    Parameters
    ----------
    cfg : dict
        Run configuration.

    Returns
    -------
    list of str
        A comment and the call, with ``adhoc_SO`` when the Hamiltonian changes may add ad hoc
        spin-orbit; empty with the atomic operator.
    """
    if cfg.get('orbital_operator') != 'sphere' or not orbital_routes(cfg):
        return []
    adhoc = ', adhoc_SO=bool(ADHOC_SOC)' if 'hamiltonian_changes' in cfg['properties'] else ''
    return [
        '    # L inside the atomic spheres for the orbital currents (orbital_Hall, kubo_response)',
        "    p.orbital_operator(method='sphere', radii=SPHERE_RADII%s)" % adhoc,
    ]


def pdos_lines(cfg: dict) -> list[str]:
    """The ``p.dos(...)`` calls of the chosen PDOS partition.

    Parameters
    ----------
    cfg : dict
        Run configuration.

    Returns
    -------
    list of str
        The atomic call, the sphere call, or both (the second without the DOS).
    """
    atomic = '    p.dos(do_dos=True, do_pdos=DO_PDOS, emin=EMIN, emax=EMAX, ne=NE)'
    method = cfg.get('pdos_method', 'atomic') if cfg.get('do_pdos') else 'atomic'
    if method == 'atomic':
        return [atomic]
    sphere = ", pdos_method='sphere', radii=SPHERE_RADII)"
    if method == 'sphere':
        return [atomic[:-1] + sphere]
    return [atomic, atomic.replace('do_dos=True', 'do_dos=False')[:-1] + sphere]


def separate_run_lines(
    projection_lines: list[str], interpolation: str, calls: list[str], cfg: dict
) -> list[str]:
    """``run_orbital_currents()`` of ``main.py``: the orbital currents with the window.

    Parameters
    ----------
    projection_lines : list of str
        The projection step on the standard basis.
    interpolation : str
        The ``interpolation=`` argument of ``interpolated_hamiltonian`` (or ``''``).
    calls : list of str
        The ``orbital_Hall`` and linear-response lines.
    cfg : dict
        Run configuration.

    Returns
    -------
    list of str
    """
    body = list(calls)
    if 'sparse' in cfg['properties'] and body:
        body = ['    with p.sparse.fused():', *('    ' + line for line in body)]
    return [
        '',
        'def run_orbital_currents():',
        '    """Orbital currents on the STD_BASIS basis, on their own PAOFLOW instance.',
        '',
        "    pao_hamiltonian(filtered_states='window') applies to every response of an instance,",
        '    and the other responses of run_properties() keep every state.',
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
        *projection_lines,
        '    p.projectability(pthr=PTHR, k_weights=True)',
        hamiltonian_line(cfg),
        '    if NFFT is not None:',
        f'        p.interpolated_hamiltonian(nfft1=NFFT[0], nfft2=NFFT[1], nfft3=NFFT[2]{interpolation})',
        '    p.pao_eigh()',
        '    p.gradient_and_momenta()',
        '    p.adaptive_smearing()',
        *operator_lines(cfg),
        *body,
        '',
        '    p.finish_execution()',
        '',
    ]
