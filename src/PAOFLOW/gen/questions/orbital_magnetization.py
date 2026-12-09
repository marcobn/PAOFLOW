"""Questions of the orbital-magnetization property (7 December 2026).

``main.py`` calls :meth:`PAOFLOW.PAOFLOW.PAOFLOW.orbital_magnetization` on the energy window
(EMIN, EMAX, NE: the chemical potentials, relative to E_F) after ``pao_eigh`` and the gradients:

=============  ================================================================================
method         what it is
=============  ================================================================================
modern         the atom-centred moment -mu_B <L> of the on-site blocks plus the itinerant
               (Berry-phase) part with the velocity of the orbital centres
aca            the atom-centred moment only (the atom-centred approximation of all-electron codes)
itinerant      the Berry-phase part only (the whole magnetization of point orbitals)
=============  ================================================================================

The itinerant part is computed with ``gradient_and_momenta(position_dipoles=False)``: the
intra-atomic dipoles would count part of the atomic circulation a second time. When another
property of the run reads the velocity with the default dipoles (internal projections), the
orbital magnetization runs on its own PAOFLOW instance, ``run_orbital_magnetization()``: the
gradients delete the k-space Hamiltonian, so they cannot be recomputed in place. The
atom-centred part needs the projection basis and the eigenvectors of every k-point: with
``projwfc.x`` projections or the sparse backend only the itinerant part is available.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .common import save_summary
from .model import Answers, Context, Note, Question

ORBITAL_MAGNETIZATION = 'Orbital magnetization'

#: Menu entry, appended after :data:`PAOFLOW.gen.questions.run_extras.EXTRA_PROPERTY_MENU`.
MENU_ENTRY = (
    'orbital_magnetization',
    'Orbital magnetization vs chemical potential (modern theory, atom-centred moments)',
)

#: The methods of :meth:`PAOFLOW.PAOFLOW.PAOFLOW.orbital_magnetization`.
OM_METHODS: tuple[str, ...] = ('modern', 'aca', 'itinerant')

#: Standard properties computed after the gradients that read the interband velocity (with the
#: position dipoles of the internal projections by default).
VELOCITY_PROPERTIES = frozenset(
    {
        'transport',
        'spin_Hall',
        'orbital_Hall',
        'anomalous_Hall',
        'linear_response',
        'rashba_edelstein',
    }
)

PAO = 'PAOFLOW.PAOFLOW.PAOFLOW.orbital_magnetization:'


def _properties(answers: Answers) -> list[str]:
    return answers.get('properties') or []


def _atom_centred_available(answers: Answers) -> bool:
    """The atom-centred moment needs the projection basis and the dense eigenvectors."""
    internal = answers.get('projector', 'internal') != 'projwfc'
    return internal and 'sparse' not in _properties(answers)


def optional_radius(text: str) -> float | None:
    """``'2.2'`` -> ``2.2``; blank -> None (the whole orbitals).

    Raises
    ------
    ValueError
        Unless blank or a positive number.
    """
    text = str(text).strip()
    if not text:
        return None
    try:
        radius = float(text)
    except ValueError:
        raise ValueError('the sphere radius is a number of bohr (blank: whole orbitals)') from None
    if radius <= 0.0:
        raise ValueError('the sphere radius must be positive')
    return radius


def save_warning(summary: dict[str, Any] | None) -> str | None:
    """Why the orbital magnetization of a save vanishes by symmetry (``None`` if it need not).

    Parameters
    ----------
    summary : dict or None
        :func:`PAOFLOW.gen.system_summary.read_save_summary`.

    Returns
    -------
    str or None
    """
    if summary is None:
        return None
    if not (summary.get('lsda') or summary.get('noncolin')):
        return (
            '  Warning: the save is spin-degenerate (neither lsda nor noncolin): the orbital '
            'magnetization vanishes by time-reversal symmetry, M = 0.'
        )
    if not summary.get('magnetic', True):
        return (
            '  Warning: the save is non-magnetic (noncolin without magnetization): the orbital '
            'magnetization vanishes by time-reversal symmetry, M = 0.'
        )
    if not summary.get('spinorbit'):
        return (
            '  Warning: the save has no spin-orbit coupling: the orbital magnetization of a '
            'collinear magnet vanishes (only a non-coplanar spin texture gives one).'
        )
    return None


def _warning(answers: Answers, context: Context) -> str:
    return save_warning(save_summary(answers, context)) or ''


def _default_method(answers: Answers, context: Context) -> str:
    return 'modern' if _atom_centred_available(answers) else 'itinerant'


def _augmented(answers: Answers, context: Context) -> bool:
    summary = save_summary(answers, context)
    return bool(summary and summary.get('augmented'))


def orbital_magnetization_items(when: Callable[[Answers, Context], bool]) -> tuple:
    """The questions of the property, shown when ``when(answers, context)``."""

    def atomic(answers: Answers, context: Context) -> bool:
        return (
            when(answers, context)
            and _atom_centred_available(answers)
            and answers.get('om_method', 'modern') != 'itinerant'
        )

    return (
        Note(
            '\nOrbital magnetization against the chemical potential (EMIN..EMAX, NE points):',
            when=when,
            section=ORBITAL_MAGNETIZATION,
        ),
        Note(
            _warning,
            when=lambda a, c: when(a, c) and bool(_warning(a, c)),
            section=ORBITAL_MAGNETIZATION,
        ),
        Note(
            '  projwfc.x projections or the sparse backend: the itinerant (Berry-phase) part only.',
            when=lambda a, c: when(a, c) and not _atom_centred_available(a),
            section=ORBITAL_MAGNETIZATION,
        ),
        Question(
            'om_method',
            '  method (modern = atom-centred + itinerant; aca; itinerant)',
            kind='choice',
            choices=list(OM_METHODS),
            default=_default_method,
            when=lambda a, c: when(a, c) and _atom_centred_available(a),
            label='Method',
            help='modern: atom-centred moment -mu_B <L> plus the itinerant (Berry-phase) part; '
            'aca: the atom-centred moment only; itinerant: the Berry-phase part only. The '
            'itinerant part uses the velocity of the orbital centres (no position dipoles).',
            doc=PAO + 'method',
            section=ORBITAL_MAGNETIZATION,
        ),
        Question(
            'om_temperature',
            '  electronic temperature (K; 0 = step occupations)',
            kind='float',
            default=0.0,
            unit='K',
            when=when,
            label='Temperature',
            doc=PAO + 'temperature',
            section=ORBITAL_MAGNETIZATION,
        ),
        Question(
            'om_sphere_radius',
            '  sphere radius of the atom-centred moment (bohr; blank: whole orbitals)',
            default='',
            parse=optional_radius,
            when=atomic,
            unit='bohr',
            label='ACA sphere radius',
            help='The muffin-tin ACA: the atom-centred moment inside spheres of this radius, with '
            'the radial densities of the projection basis. Blank keeps the whole orbitals.',
            doc=PAO + 'sphere_radius',
            section=ORBITAL_MAGNETIZATION,
            level='advanced',
        ),
        Question(
            'om_inter_site',
            '  angular momentum of the Löwdin orbitals with the inter-site terms?',
            kind='bool',
            default=False,
            when=lambda a, c: (
                atomic(a, c) and a.get('om_sphere_radius') in (None, '') and not _augmented(a, c)
            ),
            label='Inter-site (Löwdin) terms',
            help='L of the Löwdin orbitals about their centres from two-centre tables; adds the '
            'inter-site column. Norm-conserving pseudopotentials, whole orbitals only.',
            doc=PAO + 'inter_site',
            section=ORBITAL_MAGNETIZATION,
            level='advanced',
        ),
    )


def assemble_orbital_magnetization(cfg: dict, answers: Answers) -> dict:
    """Add the ``om_*`` keys of the property to ``cfg`` (modified in place and returned)."""
    atom_centred = _atom_centred_available({**answers, 'properties': cfg['properties']})
    method = answers.get('om_method') or ('modern' if atom_centred else 'itinerant')
    if not atom_centred:
        method = 'itinerant'
    cfg['om_method'] = method
    cfg['om_temperature'] = float(answers.get('om_temperature', 0.0) or 0.0)
    radius = answers.get('om_sphere_radius')
    if isinstance(radius, str):
        radius = optional_radius(radius)
    cfg['om_sphere_radius'] = radius if method != 'itinerant' else None
    cfg['om_inter_site'] = (
        bool(answers.get('om_inter_site', False))
        and method != 'itinerant'
        and cfg['om_sphere_radius'] is None
    )
    return cfg


def separate_run(cfg: dict) -> bool:
    """Whether the orbital magnetization needs its own PAOFLOW instance.

    It does when another property of the standard run reads the velocity with the default
    position dipoles (internal projections) and the method uses the itinerant part.
    """
    props = set(cfg['properties'])
    if 'orbital_magnetization' not in props or cfg.get('om_method') == 'aca':
        return False
    internal = cfg.get('projector', 'internal') != 'projwfc'
    return internal and bool(props & VELOCITY_PROPERTIES)


def constant_lines(cfg: dict) -> list[str]:
    """The ``OM_*`` constants of ``main.py``."""
    radius = cfg.get('om_sphere_radius')
    radius = None if radius is None else float(radius)
    return [
        '# Orbital magnetization per cell (mu_B) at the chemical potentials EMIN..EMAX (NE points,',
        "# relative to E_F). 'modern' = atom-centred moment -mu_B <L> + itinerant (Berry-phase) part,",
        "# 'aca' = atom-centred only, 'itinerant' = Berry-phase part only; the itinerant part uses",
        '# the velocity of the orbital centres (gradient_and_momenta(position_dipoles=False)).',
        '# M = 0 by symmetry without magnetism, and for a collinear magnet without spin-orbit.',
        f'OM_METHOD = {cfg["om_method"]!r}',
        f'OM_TEMPERATURE = {float(cfg["om_temperature"])}   # K; 0 = step occupations',
        f'OM_SPHERE_RADIUS = {radius}   # bohr: muffin-tin ACA; None = whole orbitals',
        f'OM_INTER_SITE = {bool(cfg["om_inter_site"])}   # L of the Löwdin orbitals with the inter-site terms',
        '',
    ]


def call_lines(indent: str = '    ') -> list[str]:
    """The ``orbital_magnetization`` call (writes ``orbital_magnetization.dat``)."""
    return [
        indent + 'p.orbital_magnetization(',
        indent + '    emin=EMIN, emax=EMAX, ne=NE, temperature=OM_TEMPERATURE, method=OM_METHOD,',
        indent + '    sphere_radius=OM_SPHERE_RADIUS, inter_site=OM_INTER_SITE,',
        indent + ')',
    ]


def separate_run_lines(projection_lines: list[str], interpolation: str) -> list[str]:
    """``run_orbital_magnetization()`` of ``main.py``: its own instance, gradients without dipoles.

    Parameters
    ----------
    projection_lines : list of str
        The projection step on the standard basis.
    interpolation : str
        The ``interpolation=`` argument of ``interpolated_hamiltonian`` (or ``''``).
    """
    return [
        '',
        'def run_orbital_magnetization():',
        '    """Orbital magnetization on the STD_BASIS basis, on its own PAOFLOW instance.',
        '',
        '    Its itinerant part needs the velocity of the orbital centres (no position dipoles),',
        '    while the other properties of run_properties() use the default velocity; the',
        '    gradients delete the k-space Hamiltonian, so they cannot be recomputed in place.',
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
        '    p.pao_hamiltonian()',
        '    if NFFT is not None:',
        f'        p.interpolated_hamiltonian(nfft1=NFFT[0], nfft2=NFFT[1], nfft3=NFFT[2]{interpolation})',
        '    p.pao_eigh()',
        '    p.gradient_and_momenta(position_dipoles=False)',
        *call_lines(),
        '',
        '    p.finish_execution()',
        '',
    ]
