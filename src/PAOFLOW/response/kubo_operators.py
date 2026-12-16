r"""Operators of the Kubo-Bastin linear response: observables, components, units.

The field is an electric field, coupled through the velocity. The responding observable is one of:

=================== ==================== ============================ ===============================
observable          component            operator                     unit (bulk; sheet)
=================== ==================== ============================ ===============================
``charge_current``  (current, field)     :math:`\hbar v_a`            S/cm; e^2/hbar
``spin_current``    (spin, current,      :math:`\{S_s, \hbar v_a\}/2` (hbar/e) S/cm; (hbar/e) e^2/hbar
                    field)
``orbital_current`` (l, current, field)  :math:`\{L_l, \hbar v_a\}/2` (hbar/e) S/cm; (hbar/e) e^2/hbar
``spin_density``    (spin, field)        :math:`S_s`                  hbar cm/V per cell
``orbital_density`` (l, field)           :math:`L_l`                  hbar cm/V per cell
``spin_torque``     (spin, field)        :math:`i[H, S_s]/\hbar`      e a0 per cell (torkance)
``custom``          (field,)             a user matrix :math:`O`      [O] a0/V per cell
=================== ==================== ============================ ===============================

:math:`S = \sigma/2` and :math:`L` are in units of :math:`\hbar`. Every response but the charge
current carries the sign of the electron charge (:func:`charge_sign`). The velocity is
:math:`\hbar v = \partial H/\partial k`; PAOFLOW's ``dHksp`` is :math:`-\partial H/\partial k`
(the :math:`e^{-ik\cdot R}` convention of ``HRs``, verified on the models), so :math:`\hbar v =`
``-dHksp``. An orbital projector :math:`P` (``projector``) acts as :math:`(PO + OP)/2`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from numpy.typing import NDArray

from ..utils.perturb_split import perturb_split
from .kubo_units import BOHR_TO_CM, conductivity_conversion

if TYPE_CHECKING:
    from ..DataController import DataController

AXES = 'xyz'


@dataclass(frozen=True)
class Observable:
    """How an observable enters the Kubo-Bastin response.

    Attributes
    ----------
    name : str
    indices : tuple of str
        Meaning of the component indices, the field direction last.
    base : str or None
        DataController array of the angular-momentum operator (``'Sj'``, ``'Lj'``), if any.
    current : bool
        The operator is a current (anticommutator with the velocity).
    unit : str
        Bulk unit of the output.
    sheet_unit : str
        Unit of the sheet (two-dimensional) output.
    """

    name: str
    indices: tuple[str, ...]
    base: str | None
    current: bool
    unit: str
    sheet_unit: str


OBSERVABLES: dict[str, Observable] = {
    o.name: o
    for o in (
        Observable('charge_current', ('current', 'field'), None, True, 'S/cm', 'e^2/hbar, sheet'),
        Observable(
            'spin_current',
            ('spin', 'current', 'field'),
            'Sj',
            True,
            '(hbar/e) S/cm',
            '(hbar/e) e^2/hbar, sheet',
        ),  # fmt: skip
        Observable(
            'orbital_current',
            ('orbital', 'current', 'field'),
            'Lj',
            True,
            '(hbar/e) S/cm',
            '(hbar/e) e^2/hbar, sheet',
        ),  # fmt: skip
        Observable(
            'spin_density',
            ('spin', 'field'),
            'Sj',
            False,
            'hbar cm/V per cell',
            'hbar cm/V per cell',
        ),  # fmt: skip
        Observable(
            'orbital_density',
            ('orbital', 'field'),
            'Lj',
            False,
            'hbar cm/V per cell',
            'hbar cm/V per cell',
        ),  # fmt: skip
        Observable('spin_torque', ('spin', 'field'), 'Sj', False, 'e a0 per cell', 'e a0 per cell'),
        Observable('custom', ('field',), None, False, '[O] a0/V per cell', '[O] a0/V per cell'),
    )
}


def parse_component(
    observable: str, component: str | tuple[int, ...] | list[int]
) -> tuple[int, ...]:
    """Component indices of an observable from ``'zxy'``-like strings or integer tuples.

    Parameters
    ----------
    observable : str
        Key of :data:`OBSERVABLES`.
    component : str or sequence of int
        ``'xy'`` / ``(0, 1)`` for the charge current, ``'zxy'`` / ``(2, 0, 1)`` for the spin current
        (spin, current, field), ``'yx'`` for a spin density (spin, field), ``'x'`` for ``custom``.

    Returns
    -------
    tuple of int

    Raises
    ------
    KeyError
        Unknown observable.
    ValueError
        Wrong number of indices or an index outside x, y, z.
    """
    spec = OBSERVABLES[observable]
    if isinstance(component, str):
        if any(c not in AXES for c in component):
            raise ValueError(f'component {component!r}: use the letters x, y, z')
        indices = tuple(AXES.index(c) for c in component)
    else:
        indices = tuple(int(i) for i in component)
    if len(indices) != len(spec.indices) or any(i not in (0, 1, 2) for i in indices):
        raise ValueError(
            f'{observable} needs {len(spec.indices)} indices ({", ".join(spec.indices)}), got {component!r}'
        )
    return indices


def component_label(observable: str, indices: tuple[int, ...]) -> str:
    """File label of a component: ``'xy'``, ``'z_xy'`` (spin, current, field), ``'yx'``, ``'x'``."""
    letters = ''.join(AXES[i] for i in indices)
    if OBSERVABLES[observable].current and len(indices) == 3:
        return letters[0] + '_' + letters[1:]
    return letters


def charge_sign(observable: str) -> float:
    """Sign of the carrier charge in the response: -1 for every observable but the charge current.

    Parameters
    ----------
    observable : str

    Returns
    -------
    float
        +1 for ``charge_current`` (:math:`\\sigma = q^2K`), -1 otherwise.

    Notes
    -----
    The field couples to the charge :math:`q = -|e|` of the electrons, so
    :math:`\\delta\\langle A\\rangle = (q/|e|)\\,K(A,\\hbar v)\\,|e|E`: a response linear in the charge
    (spin and orbital currents and densities, torques, user operators) carries the sign of
    :math:`q`; the charge current :math:`qv` carries :math:`q^2`. This is the convention of
    G. Y. Guo et al., PRL 100, 096401 (2008), Eq. (1) with :math:`e < 0` (the spin Hall conductivity
    of Pt is positive), and of the tutorial03 spin Hall routes.
    """
    return 1.0 if observable == 'charge_current' else -1.0


def physical_bands(
    data_controller: 'DataController',
    bands: int | None = None,
    observable: str | None = None,
    dynamic: bool = False,
) -> int:
    """Number of bands, from the lowest, that enter the band sums of the Kubo engines.

    Parameters
    ----------
    data_controller : DataController
        Reads ``E_k``, ``bnd``, ``shift`` and the window of the filtered states
        (:func:`window_top`).
    bands : int, optional
        Explicit number of bands; ``None`` selects the default.
    observable : str, optional
        Key of :data:`OBSERVABLES`; with ``dynamic``, selects the window of the term
        (:func:`term_window_top`) when the run restricts the filtered states.
    dynamic : bool
        The term is an optical (finite-frequency) response.

    Returns
    -------
    int
        ``bands`` if given. Otherwise, with ``pao_hamiltonian(filtered_states='window')`` and a finite
        shift, the largest number of states below the window top at a local k-point (the states
        above it are masked per k-point by :func:`band_matrices`), or every band for the geometric
        terms (the static charge current). Otherwise, for a DFT run (finite projectability
        ``shift``), ``bnd``, the bands below the shift; for a model (``shift = inf``), every band.

    Notes
    -----
    The PAO Hamiltonian places the complement of the projected subspace at the energy ``shift``: the bands
    above ``bnd`` are not physical states. Their interband matrix elements with the occupied bands are
    artefacts. With them, the static dielectric constant of Si changes by 20 % and the spin Hall
    conductivity of Pt by 2.5 % (November 2026). ``dielectric_tensor`` (``do_epsilon``) uses the same limit.
    The window of the filtered states (``docs/internals/response-engine.md``, step 2a) replaces this
    limit by the kind of term.
    """
    arry, attr = data_controller.data_dicts()
    total = arry['E_k'].shape[1]
    if bands is not None:
        return max(1, min(int(bands), total))
    if observable is not None and window_top(data_controller) is not None:
        top = term_window_top(data_controller, observable, dynamic)
        if top is None:
            return total
        inside = np.count_nonzero(np.asarray(arry['E_k']) < top, axis=1)
        return max(1, min(int(inside.max(initial=1)), total))
    if np.isfinite(attr.get('shift', np.inf)) and attr.get('bnd'):
        return max(1, min(int(attr['bnd']), total))
    return total


#: Values of ``pao_hamiltonian(filtered_states=...)``: ``'keep'``, every PAO state in every band sum
#: (the default); ``'window'``, the terms that depend on the energy of the filtered states stop at the
#: window top :math:`W` (:func:`window_top`).
FILTERED_STATES = ('keep', 'window')
#: Default distance (eV) of the window top below the projectability shift.
WINDOW_MARGIN = 0.3


def window_top(data_controller: 'DataController', energy_zero: str = 'E_k') -> float | None:
    """Top :math:`W` of the window of the filtered states, or ``None`` when every state is kept.

    Parameters
    ----------
    data_controller : DataController
        Reads the attributes ``filtered_states``, ``window_margin``, ``shift`` and
        ``eigenvalue_offset`` (set by ``pao_eigh`` when it refers ``E_k`` to the valence-band top).
    energy_zero : {'E_k', 'HRs'}
        Energy zero of the result: that of the eigenvalues ``E_k`` of ``pao_eigh``, or that of the
        Hamiltonian ``HRs`` (the DFT one, for the routes that diagonalise ``HRs`` themselves).

    Returns
    -------
    float or None
        :math:`W = \\kappa - ` ``window_margin`` in the chosen energy zero (eV) when the run set
        ``pao_hamiltonian(filtered_states='window')`` and has a finite shift :math:`\\kappa`;
        ``None`` otherwise (the default ``'keep'``, models with ``shift = inf``).

    Notes
    -----
    The PAO Hamiltonian is :math:`H = AEA^\\dagger + \\kappa Q`. Its filtered eigenstates are degenerate
    at :math:`\\kappa` on the DFT grid and spread around it at interpolated k; the projectable ones keep
    their energies. The margin separates the two sets.
    """
    attr = data_controller.data_attributes
    if attr.get('filtered_states', 'keep') != 'window':
        return None
    shift = attr.get('shift')
    if not isinstance(shift, (int, float, np.floating)) or not np.isfinite(shift):
        return None
    top = float(shift) - float(attr.get('window_margin', WINDOW_MARGIN))
    if energy_zero == 'E_k':
        return top - float(attr.get('eigenvalue_offset', 0.0))
    if energy_zero == 'HRs':
        return top
    raise ValueError(f"energy_zero={energy_zero!r}: use 'E_k' or 'HRs'")


def windowed_term(observable: str, dynamic: bool = False) -> bool:
    """Whether the band sums of a response stop at the window of the filtered states.

    Parameters
    ----------
    observable : str
        Key of :data:`OBSERVABLES`.
    dynamic : bool
        The term is an optical (finite-frequency) response.

    Returns
    -------
    bool
        ``False`` for the static charge current, ``True`` otherwise.

    Notes
    -----
    Each term of a band sum carries a power of the shift :math:`\\kappa`: one positive power for
    every velocity element between a projectable state :math:`n` and a filtered state :math:`q`,
    :math:`v_{nq} = (\\kappa - E_n)\\langle n|\\partial q\\rangle`, and one negative power for every energy
    difference with a filtered state in a denominator
    (``validation/projection_window_2026-12-15/REPORT.md``):

    - geometric (the powers cancel): the Berry curvature of the static charge current (anomalous
      Hall, the intrinsic term of ``kubo_response``). The filtered states are part of the
      derivative of the occupied projector and stay;
    - growing: the currents :math:`\\{O, v\\}` of an on-site operator (spin and orbital Hall), formed
      as :math:`J_W` (:func:`window_current`) with the sums below :math:`W`;
    - decaying and resonant: the densities, torques and custom operators (the energy denominators
      win) and every optical response (the filtered states are final states of transitions at
      :math:`\\hbar\\omega = \\kappa - E_n`): sums below :math:`W`.
    """
    return observable != 'charge_current' or bool(dynamic)


def term_window_top(
    data_controller: 'DataController', observable: str, dynamic: bool = False
) -> float | None:
    """:func:`window_top` for the terms that stop there (:func:`windowed_term`), else ``None``.

    Parameters
    ----------
    data_controller : DataController
    observable : str
        Key of :data:`OBSERVABLES`.
    dynamic : bool
        The term is an optical (finite-frequency) response.

    Returns
    -------
    float or None
        The window top (eV), or ``None`` when the sums run over every state.
    """
    top = window_top(data_controller)
    if top is None or not windowed_term(observable, dynamic):
        return None
    return top


def states_in_window(energies: NDArray[np.float64], top: float | None) -> NDArray[np.bool_] | None:
    """Mask of the eigenstates below the window top, or ``None`` without a window.

    Parameters
    ----------
    energies : ndarray, shape ``(m,)``
        Eigenvalues of one k-point (eV).
    top : float or None
        From :func:`window_top` or :func:`term_window_top`.

    Returns
    -------
    ndarray of bool, shape ``(m,)``, or None
    """
    if top is None:
        return None
    return np.asarray(energies) < top


def window_current(
    operator: Any,
    gradient: Any,
    window_states: NDArray[np.complex128],
    legacy_matmul: bool = False,
) -> NDArray[np.complex128]:
    """Current of an on-site operator restricted to the window, :math:`J_W`.

    Parameters
    ----------
    operator : ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``
        Hermitian :math:`O` in the PAO basis (``Sj[s]``, ``Lj[l]``).
    gradient : ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``
        :math:`\\partial H/\\partial k_a` in the PAO basis (``dHksp`` of one k-point), Hermitian.
    window_states : ndarray, shape ``(nawf, n_W)``, complex
        The eigenvectors below the window top (columns).
    legacy_matmul : bool
        Products with ``@`` instead of ``np.dot`` (:func:`_product`).

    Returns
    -------
    ndarray, shape ``(nawf, nawf)``, complex
        :math:`J_W`, in the ``dHksp`` convention of :func:`current_operator`.

    Notes
    -----
    .. math::

        J_W = \\tfrac12\\big(O P_W \\partial_a H + \\partial_a H P_W O\\big),\\qquad
        P_W = \\sum_{n < W} |n\\rangle\\langle n| .

    In the whole PAO space :math:`(O\\,\\partial_a H)_{nm}` contains :math:`O_{nq}\\,(\\partial_a H)_{qm}
    \\propto (E_m - \\kappa)`, which grows with the shift; between two states below :math:`W` the
    matrix elements of :math:`J_W` do not depend on :math:`\\kappa`. With Hermitian :math:`O` and
    :math:`\\partial_a H`, :math:`O P_W \\partial_a H = (O V_W)(\\partial_a H V_W)^\\dagger` and the second
    term is its adjoint.
    """
    operator_states = _product(operator, window_states, legacy_matmul)
    gradient_states = _product(gradient, window_states, legacy_matmul)
    product = np.dot(np.asarray(operator_states), np.asarray(gradient_states).conj().T)
    return 0.5 * (product + product.conj().T)


def restrict_pairs(
    response: NDArray[np.complex128], field: NDArray[np.complex128], inside: NDArray[np.bool_]
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Band matrices with every element outside the window set to zero.

    Parameters
    ----------
    response, field : ndarray, shape ``(m, m)``, complex
        Band matrices of one k-point.
    inside : ndarray of bool, shape ``(m,)``
        From :func:`states_in_window`.

    Returns
    -------
    response, field : ndarray, shape ``(m, m)``, complex
        Only the pairs with both states below the window top are kept.
    """
    keep = inside[:, None] & inside[None, :]
    return np.where(keep, response, 0.0), np.where(keep, field, 0.0)


def unit_factor(data_controller: 'DataController', observable: str, two_dimensional: bool) -> float:
    """Factor from the k-averaged kernel sum (eV, bohr) to the unit of :data:`OBSERVABLES`.

    Parameters
    ----------
    data_controller : DataController
    observable : str
    two_dimensional : bool
        Sheet values for the currents.

    Returns
    -------
    float
        Includes the sign of the electron charge (:func:`charge_sign`).
    """
    spec = OBSERVABLES[observable]
    if spec.current:
        factor = conductivity_conversion(data_controller, two_dimensional)
    elif observable in ('spin_density', 'orbital_density'):
        factor = BOHR_TO_CM
    else:
        factor = 1.0
    return charge_sign(observable) * factor


def _product(left: Any, right: Any, legacy_matmul: bool = False) -> Any:
    """Matrix product of two operators, dense or ``scipy.sparse``.

    Parameters
    ----------
    left, right : ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``
    legacy_matmul : bool
        Multiply two ndarrays with ``@`` instead of ``np.dot`` (see Notes).

    Returns
    -------
    ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``

    Notes
    -----
    Two ndarrays go through ``np.dot``, as in :func:`~PAOFLOW.utils.perturb_split.perturb_split`.
    The slices ``dHksp[ik, a, :, :, ispin]`` of a DFT run are strided (``dHksp`` is stored with
    the k index fastest): ``np.dot`` copies them before the BLAS call, while ``@`` multiplies them
    outside BLAS, with a different rounding (1e-15 relative per element). Before the response
    engine (15 Dec 2026) ``orbital_Hall`` and ``linear_response('shc')`` formed their currents with
    ``np.dot``, ``spin_Hall`` and the Kubo engines with ``@``; ``legacy_matmul=True`` keeps the
    latter bit for bit until step 2 of ``docs/internals/response-engine.md``. A sparse operand
    (the sparse backend) always goes through ``@``.
    """
    from scipy.sparse import issparse

    if legacy_matmul or issparse(left) or issparse(right):
        return left @ right
    return np.dot(left, right)


def current_operator(operator: Any, gradient: Any, legacy_matmul: bool = False) -> Any:
    """Symmetrized current :math:`\\tfrac12\\{O, \\partial_a H\\}` of an operator.

    Parameters
    ----------
    operator : ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``
        :math:`O` in the PAO basis (``Sj[s]``, ``Lj[l]``).
    gradient : ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``
        :math:`\\partial H/\\partial k_a` in the PAO basis (``dHksp`` of one k-point).
    legacy_matmul : bool
        Products with ``@`` instead of ``np.dot`` (:func:`_product`).

    Returns
    -------
    ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``
        :math:`(O\\,\\partial_a H + \\partial_a H\\,O)/2`, in the ``dHksp`` convention (minus the
        current of :math:`\\hbar v`).
    """
    return 0.5 * (
        _product(operator, gradient, legacy_matmul) + _product(gradient, operator, legacy_matmul)
    )


def project_operator(projector: Any, operator: Any) -> Any:
    """Orbital (site) projection :math:`\\tfrac12(PO + OP)` of an operator.

    Parameters
    ----------
    projector : ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``
        :math:`P`, e.g. ``do_projection_operator`` of a list of sites.
    operator : ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``

    Returns
    -------
    ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``
    """
    return 0.5 * (_product(projector, operator) + _product(operator, projector))


def response_operator(
    observable: str,
    indices: tuple[int, ...],
    gradient: Sequence[Any],
    base_operator: Sequence[Any] | None = None,
    projector: Any | None = None,
    operator: NDArray[np.complex128] | None = None,
    legacy_matmul: bool = False,
    window_states: NDArray[np.complex128] | None = None,
) -> tuple[Any, float]:
    """Response operator of an observable in the PAO basis, in the ``dHksp`` convention.

    Parameters
    ----------
    observable : str
        Key of :data:`OBSERVABLES`.
    indices : tuple of int
        From :func:`parse_component`.
    gradient : sequence of 3 matrices, shape ``(nawf, nawf)``
        ``dHksp`` of one k-point (:math:`-\\partial H/\\partial k_l`, eV bohr).
    base_operator : sequence of 3 matrices, optional
        ``Sj`` or ``Lj``, for the observables built on one.
    projector : matrix, shape ``(nawf, nawf)``, optional
        Orbital projector applied as :func:`project_operator`.
    operator : ndarray or scipy.sparse matrix, shape ``(nawf, nawf)``, optional
        The matrix of ``observable='custom'``.
    legacy_matmul : bool
        Form the spin and orbital currents with ``@`` (:func:`_product`).
    window_states : ndarray, shape ``(nawf, n_W)``, optional
        Eigenvectors below the window top: the spin and orbital currents become
        :func:`window_current`.

    Returns
    -------
    response : matrix, shape ``(nawf, nawf)``
        ``dHksp[a]`` (charge current), :func:`current_operator` (or :func:`window_current`) of
        ``base_operator[s]`` and ``dHksp[a]`` (spin and orbital currents), ``base_operator[s]``
        (densities and torques) or ``operator``, projected when ``projector`` is given.
    sign : float
        Sign that turns ``response`` into the operator of :data:`OBSERVABLES`: -1 for the
        currents (:math:`\\hbar v = -` ``dHksp``), +1 otherwise.

    Raises
    ------
    ValueError
        ``observable='custom'`` without ``operator``.
    KeyError
        An observable built on ``Sj`` / ``Lj`` without ``base_operator``.
    """
    from scipy.sparse import issparse

    spec = OBSERVABLES[observable]
    if observable == 'custom':
        if operator is None:
            raise ValueError("observable='custom' needs operator")
        response = operator if issparse(operator) else np.asarray(operator, dtype=complex)
        sign = 1.0
    elif spec.base is None:
        response, sign = gradient[indices[0]], -1.0
    else:
        if base_operator is None:
            raise KeyError(
                f'{observable} needs {spec.base} (PAOFLOW.spin_operator / orbital_operator)'
            )
        momentum = base_operator[indices[0]]
        if spec.current:
            direction = gradient[indices[1]]
            if window_states is None:
                response = current_operator(momentum, direction, legacy_matmul)
            else:
                response = window_current(momentum, direction, window_states, legacy_matmul)
            sign = -1.0
        else:
            response, sign = momentum, 1.0
    if projector is not None:
        response = project_operator(projector, response)
    return response, sign


def band_pair_k(
    observable: str,
    indices: tuple[int, ...],
    gradient: Sequence[Any],
    eigenvectors: NDArray[np.complex128],
    degeneracies: Sequence[Any],
    base_operator: Sequence[Any] | None = None,
    projector: Any | None = None,
    operator: NDArray[np.complex128] | None = None,
    legacy_matmul: bool = False,
    inside_window: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Response and field operators in the band basis at one k-point, ``dHksp`` convention.

    The single provider of band matrices of the linear-response routes: ``do_Hall`` (anomalous,
    spin and orbital Hall), the ``linear_response_eqn*`` modules, ``do_conductivity``, the
    intraband ``do_rashba_edelstein``, the Kubo-Bastin engines (through :func:`band_matrices_k`)
    and their sparse properties. Matrices may be ndarrays or scipy sparse matrices.

    Parameters
    ----------
    observable : str
        Key of :data:`OBSERVABLES`.
    indices : tuple of int
        From :func:`parse_component`; the last index is the field direction.
    gradient : sequence of 3 matrices, shape ``(nawf, nawf)``
        ``dHksp`` of this k-point (eV bohr).
    eigenvectors : ndarray, shape ``(nawf, m)``, complex
        Eigenvectors of :math:`H(\\mathbf k)` (columns).
    degeneracies : sequence of index arrays
        Degenerate groups of this k-point (``degen[ispin][ik]``).
    base_operator : sequence of 3 matrices, optional
        ``Sj`` or ``Lj``, for the observables built on one.
    projector : matrix, shape ``(nawf, nawf)``, optional
        Orbital projector of the response operator.
    operator : ndarray, shape ``(nawf, nawf)``, optional
        The matrix of ``observable='custom'``.
    legacy_matmul : bool
        Form the spin and orbital currents with ``@``, the floating-point order of ``spin_Hall``
        and the Kubo engines before 15 Dec 2026 (:func:`_product`).
    inside_window : ndarray of bool, shape ``(m,)``, optional
        Eigenstates below the window top (:func:`states_in_window`): the spin and orbital
        currents become :func:`window_current` and the pairs outside the window are set to zero
        (:func:`restrict_pairs`). ``None`` keeps every state.

    Returns
    -------
    response, field : ndarray, shape ``(m, m)``, complex
        :func:`response_operator` and ``dHksp[indices[-1]]`` in the band basis, the degenerate
        groups rotated to diagonalise the response (:func:`perturb_split`). No sign is applied:
        these are the matrices the older routes multiply (``jksp``, ``pksp``).

    Raises
    ------
    ValueError, KeyError
        As :func:`response_operator`.

    Notes
    -----
    This is the one place where the band matrices of every route are formed; a change of the
    states entering the band sums (``docs/internals/response-engine.md``) goes here. The window
    of the filtered states (step 2a) enters through ``inside_window``; the caller selects it by
    the kind of term (:func:`term_window_top`).
    """
    window_states = None if inside_window is None else eigenvectors[:, inside_window]
    response, _ = response_operator(
        observable,
        indices,
        gradient,
        base_operator,
        projector,
        operator,
        legacy_matmul,
        window_states,
    )
    pairs = perturb_split(response, gradient[indices[-1]], eigenvectors, degeneracies)
    if inside_window is None:
        return pairs
    return restrict_pairs(pairs[0], pairs[1], inside_window)


#: Values of ``gradient_and_momenta(dipole_curvature=...)``: the geometric terms with position
#: dipoles in the derivative form (the default) or as the Kubo products of the dipole velocity.
DIPOLE_CURVATURE_FORMS = ('derivative', 'kubo')

#: Observables whose Berry curvature takes the derivative form (step 2e of
#: ``docs/internals/response-engine.md``): the charge current exactly, the spin current
#: :math:`\tfrac12\{S_a, v\}` exactly for a conserved spin. The orbital current is not here:
#: :math:`L` does not commute with the position.
DIPOLE_CURVATURE_OBSERVABLES = ('charge_current', 'spin_current')


def dipole_curvature_applies(
    attributes: dict, observable: str, dipoles: bool | None = None
) -> bool:
    """Whether the Berry curvature of ``observable`` takes the derivative form of the dipoles.

    Parameters
    ----------
    attributes : dict
        ``data_attributes`` of the run: ``dipole_curvature`` (default ``'derivative'``) and,
        unless ``dipoles`` is given, ``velocity_dipoles``.
    observable : str
        Key of :data:`OBSERVABLES`.
    dipoles : bool, optional
        Whether the velocity carries the position dipoles; ``None`` reads
        ``attributes['velocity_dipoles']`` (the dense pipeline). The sparse backend passes its
        mesh plan.

    Returns
    -------
    bool
        Dipoles in the velocity, ``dipole_curvature == 'derivative'`` and an observable of
        :data:`DIPOLE_CURVATURE_OBSERVABLES`.
    """
    if dipoles is None:
        dipoles = bool(attributes.get('velocity_dipoles', False))
    form = attributes.get('dipole_curvature', 'derivative')
    return bool(dipoles) and form == 'derivative' and observable in DIPOLE_CURVATURE_OBSERVABLES


def orbital_centres(offsets: NDArray[np.float64] | None, n: int) -> NDArray[np.float64]:
    """Orbital centres of the ``i[H, tau]`` term of the gradient, relative to the first orbital.

    Parameters
    ----------
    offsets : ndarray, shape ``(n, n, 3)``, or None
        ``Dnm``, :math:`\\tau_n - \\tau_m` (bohr): ``arrays['Dnm']`` in the dense pipeline, the
        copy the sparse engine keeps (``SparseEngine._Dnm``).
    n : int
        Size of the basis of ``dHksp``.

    Returns
    -------
    ndarray, shape ``(n, 3)``
        :math:`\\tau_n - \\tau_0` (bohr); zeros without ``Dnm`` (the gradient then carries no
        centre term either). A constant shift of the centres drops out of the curvature.
    """
    if offsets is None:
        return np.zeros((n, 3))
    centres = np.asarray(offsets, dtype=float)[:, 0, :]
    if centres.shape[0] != n:
        raise ValueError('Dnm (%d orbitals) does not match dHksp (%d)' % (centres.shape[0], n))
    return centres


def position_pair_k(
    observable: str,
    indices: tuple[int, ...],
    eigenvectors: NDArray[np.complex128],
    centres: NDArray[np.float64],
    dipoles: NDArray[np.complex128],
    curl: NDArray[np.complex128],
    base_operator: Sequence[Any] | None = None,
    projector: Any | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], NDArray[np.float64]]:
    """Position matrices of the derivative form of the Berry curvature, one k-point.

    Parameters
    ----------
    observable : {'charge_current', 'spin_current'}
        Key of :data:`DIPOLE_CURVATURE_OBSERVABLES`.
    indices : tuple of int
        From :func:`parse_component`: ``(current, field)`` or ``(spin, current, field)``.
    eigenvectors : ndarray, shape ``(n, m)``, complex
        Eigenvectors of :math:`H(\\mathbf k)` (columns): every state of the sum, not
        necessarily all ``n``.
    centres : ndarray, shape ``(n, 3)``
        :func:`orbital_centres` (bohr).
    dipoles, curl : ndarray, shape ``(3, n, n)``, complex
        :math:`\\mathbf d(\\mathbf k)` (bohr) and :math:`\\nabla_{\\mathbf k}\\times\\mathbf d`
        (bohr\\ :sup:`2`) of :func:`~PAOFLOW.hamiltonian.position_dipoles.position_dipole_geometry`.
    base_operator : sequence of 3 matrices, optional
        ``Sj``, for the spin current.
    projector : matrix, optional
        An orbital projector of the current: not supported.

    Returns
    -------
    response_position : ndarray, shape ``(m, m)``, complex
        :math:`p^i = \\tfrac12 U^\\dagger\\{O, X^i\\}U`, :math:`O = S_a` or 1.
    field_position : ndarray, shape ``(m, m)``, complex
        :math:`c^j = U^\\dagger X^j U`.
    curl_diagonal : ndarray, shape ``(m,)``
        :math:`\\mathrm{Re}\\,[U^\\dagger\\tfrac12\\{O, \\partial_i d_j - \\partial_j d_i\\}U]_{nn}`.
    product_diagonal : ndarray, shape ``(m,)``
        :math:`2\\,\\mathrm{Im}\\,[U^\\dagger\\tfrac12\\{O, X^i\\}X^jU]_{nn}`, the product
        :math:`2\\,\\mathrm{Im}(p^ic^j)_{nn}` over the whole PAO space.

    Raises
    ------
    NotImplementedError
        With ``projector``: the derivative form has no counterpart for a site-projected
        current; ``gradient_and_momenta(dipole_curvature='kubo')`` keeps the Kubo products.
    ValueError
        Another observable.

    Notes
    -----
    :math:`X = -(\\hat\\tau + \\mathbf d)` is the position of the basis in the variable of
    ``dHksp`` (which is :math:`-v`): with it the dipole velocity is
    :math:`G_{nm} = i(\\varepsilon_n - \\varepsilon_m)(\\mathcal A + c)_{nm}`, with
    :math:`\\mathcal A` the connection of the eigenvectors. The products with :math:`O` are
    formed in the orbital basis, that is over the whole PAO space whatever columns
    ``eigenvectors`` holds; :math:`O` commutes with the position and maps the basis into itself,
    so they do not depend on the energies of the states outside the sum.
    """
    from ..hamiltonian.position_dipoles import curl_component

    if projector is not None:
        raise NotImplementedError(
            'the derivative form of the position dipoles has no counterpart for a projected '
            "current; use gradient_and_momenta(dipole_curvature='kubo') for the Kubo products"
        )
    if observable not in DIPOLE_CURVATURE_OBSERVABLES:
        raise ValueError(f'no derivative form for {observable!r}')
    i, j = indices[-2], indices[-1]
    m = eigenvectors.shape[1]
    if i == j:
        zeros = np.zeros((m, m), dtype=complex)
        return zeros, zeros.copy(), np.zeros(m), np.zeros(m)
    x_i = -(dipoles[i] + np.diag(centres[:, i]))
    x_j = -(dipoles[j] + np.diag(centres[:, j]))
    component, sign = curl_component(i, j)
    curl_ij = sign * curl[component]
    if observable == 'spin_current':
        if base_operator is None:
            raise KeyError('spin_current needs Sj (PAOFLOW.spin_operator)')
        weight = base_operator[indices[0]]
        weight = weight.toarray() if hasattr(weight, 'toarray') else np.asarray(weight)
        x_i = 0.5 * (weight @ x_i + x_i @ weight)
        curl_ij = 0.5 * (weight @ curl_ij + curl_ij @ weight)
    left = eigenvectors.conj().T
    response_position = left @ x_i @ eigenvectors
    field_position = left @ x_j @ eigenvectors
    curl_diagonal = np.real(np.einsum('in,ij,jn->n', eigenvectors.conj(), curl_ij, eigenvectors))
    product = x_i @ x_j
    product_diagonal = 2.0 * np.imag(
        np.einsum('in,ij,jn->n', eigenvectors.conj(), product, eigenvectors)
    )
    return response_position, field_position, curl_diagonal, product_diagonal


def position_curvature_k(
    observable: str,
    indices: tuple[int, ...],
    energies: NDArray[np.float64],
    eigenvectors: NDArray[np.complex128],
    centres: NDArray[np.float64],
    dipoles: NDArray[np.complex128],
    curl: NDArray[np.complex128],
    regulariser: float,
    cutoff: float,
    base_operator: Sequence[Any] | None = None,
    projector: Any | None = None,
    inside_window: NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """Correction of the derivative form at one k-point, for the states of a Berry sum.

    Parameters
    ----------
    observable, indices, centres, dipoles, curl, base_operator, projector
        As :func:`position_pair_k`.
    energies : ndarray, shape ``(m,)``
        Energies of the states at hand (eV): every state of the basis in the dense pipeline,
        the solved ones in the sparse backend.
    eigenvectors : ndarray, shape ``(n, m)``, complex
        Their eigenvectors.
    regulariser, cutoff : float
        Those of the Kubo sum (:func:`~PAOFLOW.response.kubo_kernels.berry_curvature`).
    inside_window : ndarray of bool, shape ``(m,)``, optional
        The states of the sum (:func:`states_in_window`): the correction of the others is set to
        zero. ``None`` keeps every state.

    Returns
    -------
    ndarray, shape ``(m,)``
        :math:`\\Delta_n` of :func:`~PAOFLOW.response.kubo_kernels.position_curvature_correction`,
        to be added to the Berry curvature of the same sum, in the convention of the matrices
        of :func:`band_pair_k` (and of :func:`band_matrices_k`, whose two signs cancel).

    Notes
    -----
    :math:`\\Delta_n` is the contribution of the space outside the PAO basis, the same with and
    without a window or a band limit: these act on the sum over the basis as they do without
    dipoles (the Kubo terms of the states above them drop out, position products included). The
    products over the basis are subtracted over every state, those not at hand at weight 1. The
    per-band values depend on the rotation of degenerate states; the sums over a degenerate
    group, and every occupation-weighted quantity, do not.
    """
    from .kubo_kernels import position_curvature_correction

    response_position, field_position, curl_diagonal, product_diagonal = position_pair_k(
        observable, indices, eigenvectors, centres, dipoles, curl, base_operator, projector
    )
    correction = position_curvature_correction(
        energies,
        response_position,
        field_position,
        curl_diagonal,
        regulariser,
        cutoff,
        product_diagonal,
    )
    if inside_window is not None:
        correction = np.where(inside_window, correction, 0.0)
    return correction


def position_curvature(
    data_controller: 'DataController',
    observable: str,
    indices: tuple[int, ...],
    ik: int,
    ispin: int,
    regulariser: float,
    cutoff: float,
    projector: Any | None = None,
    window_top: float | None = None,
    nb: int | None = None,
) -> NDArray[np.float64] | None:
    """:func:`position_curvature_k` from the arrays of the DataController, at one local k-point.

    Parameters
    ----------
    data_controller : DataController
        Reads ``E_k``, ``v_k``, ``Dnm``, ``Sj`` and the cache of
        :func:`~PAOFLOW.hamiltonian.position_dipoles.position_dipole_geometry` (built on the
        first call).
    observable : str
        Key of :data:`OBSERVABLES`.
    indices : tuple of int
        From :func:`parse_component`.
    ik, ispin : int
        Local k-point and spin channel.
    regulariser, cutoff : float
        Those of the Kubo sum.
    projector : matrix, optional
        Orbital projector of the current (raises, see :func:`position_pair_k`).
    window_top : float, optional
        Window top of the term (:func:`term_window_top`, eV).
    nb : int, optional
        The sum runs over the first ``nb`` states (the band limit of ``kubo_response``);
        ``None``: every state.

    Returns
    -------
    ndarray, shape ``(nb,)``, or None
        :math:`\\Delta_n` of the states of the sum, computed with every state of the basis and
        set to zero above the window top; ``None`` when the derivative form does not apply
        (:func:`dipole_curvature_applies`), and the Kubo sum stays as it is.
    """
    from ..hamiltonian.position_dipoles import position_dipole_geometry

    arry, attr = data_controller.data_dicts()
    if not dipole_curvature_applies(attr, observable):
        return None
    dipoles, curl = position_dipole_geometry(data_controller)
    energies = arry['E_k'][ik, :, ispin]
    vectors = arry['v_k'][ik, :, :, ispin]
    correction = position_curvature_k(
        observable,
        indices,
        energies,
        vectors,
        orbital_centres(arry.get('Dnm'), vectors.shape[0]),
        dipoles[ik],
        curl[ik],
        regulariser,
        cutoff,
        arry.get(OBSERVABLES[observable].base),
        projector,
        states_in_window(energies, window_top),
    )
    return correction if nb is None else correction[:nb]


def base_operator_at(
    data_controller: 'DataController', observable: str, ik: int
) -> Sequence[Any] | None:
    """The angular-momentum operator of ``observable`` at one local k-point.

    Parameters
    ----------
    data_controller : DataController
        Reads ``Sj`` / ``Lj`` and, after ``orbital_operator(method='sphere')``, the sphere
        operator of the local k-points
        (:func:`~PAOFLOW.hamiltonian.sphere_angular_momentum.orbital_operator_geometry`).
    observable : str
        Key of :data:`OBSERVABLES`.
    ik : int
        Local k-point.

    Returns
    -------
    sequence of 3 matrices or None
        ``arrays['Sj']`` / ``arrays['Lj']`` (k-independent), the ``(3, n, n)`` sphere operator
        at ``ik`` for the orbital observables of a run with ``method='sphere'``, or ``None`` for
        an observable without one (or an operator not built).
    """
    arry = data_controller.data_arrays
    attr = getattr(data_controller, 'data_attributes', {})
    base = OBSERVABLES[observable].base
    if base is None:
        return None
    if base == 'Lj' and attr.get('orbital_operator') == 'sphere':
        from ..hamiltonian.sphere_angular_momentum import orbital_operator_geometry

        return orbital_operator_geometry(data_controller)[ik]
    return arry.get(base)


def band_pair(
    data_controller: 'DataController',
    observable: str,
    indices: tuple[int, ...],
    ik: int,
    ispin: int,
    projector: Any | None = None,
    operator: NDArray[np.complex128] | None = None,
    base_operator: Sequence[Any] | None = None,
    legacy_matmul: bool = False,
    window_top: float | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """:func:`band_pair_k` from the arrays of the DataController, at one local k-point.

    Parameters
    ----------
    data_controller : DataController
        Reads ``dHksp``, ``v_k``, ``degen``, the operator of :func:`base_operator_at` and, with
        ``window_top``, ``E_k``.
    observable : str
        Key of :data:`OBSERVABLES`.
    indices : tuple of int
        From :func:`parse_component`.
    ik, ispin : int
        Local k-point and spin channel.
    projector : matrix, shape ``(nawf, nawf)``, optional
        Orbital projector of the response operator.
    operator : ndarray, shape ``(nawf, nawf)``, optional
        The matrix of ``observable='custom'``.
    base_operator : sequence of 3 matrices, optional
        Replaces the ``Sj`` / ``Lj`` array of the DataController.
    legacy_matmul : bool
        As :func:`band_pair_k`.
    window_top : float, optional
        Window top of the term (:func:`term_window_top`, eV); ``None`` keeps every state.

    Returns
    -------
    response, field : ndarray, shape ``(nawf, nawf)``, complex
        As :func:`band_pair_k`.
    """
    arry = data_controller.data_arrays
    if base_operator is None:
        base_operator = base_operator_at(data_controller, observable, ik)
    inside = None
    if window_top is not None:
        inside = states_in_window(arry['E_k'][ik, :, ispin], window_top)
    return band_pair_k(
        observable,
        indices,
        arry['dHksp'][ik, :, :, :, ispin],
        arry['v_k'][ik, :, :, ispin],
        arry['degen'][ispin][ik],
        base_operator,
        projector,
        operator,
        legacy_matmul,
        inside,
    )


def band_pair_arrays(
    data_controller: 'DataController',
    observable: str,
    indices: tuple[int, ...],
    projector: Any | None = None,
    spins: Sequence[int] | None = None,
    legacy_matmul: bool = False,
    window_top: float | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """:func:`band_pair` of every local k-point, stacked.

    Parameters
    ----------
    data_controller : DataController
        As :func:`band_pair`.
    observable : str
        Key of :data:`OBSERVABLES`.
    indices : tuple of int
        From :func:`parse_component`.
    projector : matrix, shape ``(nawf, nawf)``, optional
        Orbital projector of the response operator.
    spins : sequence of int, optional
        Spin channels to compute, in order; default every channel.
    legacy_matmul : bool
        As :func:`band_pair_k`.
    window_top : float, optional
        As :func:`band_pair`.

    Returns
    -------
    response, field : ndarray, shape ``(nk_local, nawf, nawf, len(spins))``, complex
        The arrays the older routes stored (``jksp``/``pksp``, ``oper_matrix1``/``oper_matrix2``).
    """
    dHksp = data_controller.data_arrays['dHksp']
    nk_local, _, nawf, _, nspin = dHksp.shape
    spins = list(range(nspin)) if spins is None else list(spins)
    response = np.empty((nk_local, nawf, nawf, len(spins)), dtype=complex)
    field = np.empty_like(response)
    for ik in range(nk_local):
        for i, ispin in enumerate(spins):
            response[ik, :, :, i], field[ik, :, :, i] = band_pair(
                data_controller,
                observable,
                indices,
                ik,
                ispin,
                projector,
                legacy_matmul=legacy_matmul,
                window_top=window_top,
            )
    return response, field


def band_matrices(
    data_controller: 'DataController',
    observable: str,
    indices: tuple[int, ...],
    ik: int,
    ispin: int,
    projector: NDArray[np.complex128] | None = None,
    operator: NDArray[np.complex128] | None = None,
    window_top: float | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Response and field operators in the band basis at one local k-point.

    Parameters
    ----------
    data_controller : DataController
        Reads ``dHksp``, ``v_k``, ``degen``, ``E_k`` and ``Sj`` / ``Lj``.
    observable : str
        Key of :data:`OBSERVABLES`.
    indices : tuple of int
        From :func:`parse_component`.
    ik, ispin : int
        Local k-point and spin channel.
    projector : ndarray, shape ``(nawf, nawf)``, optional
        Orbital projector applied as :math:`(PO + OP)/2` to the response operator.
    operator : ndarray, shape ``(nawf, nawf)``, optional
        The matrix of ``observable='custom'`` (PAO basis, k-independent).
    window_top : float, optional
        Window top of the term (:func:`term_window_top`, eV); ``None`` keeps every state.

    Returns
    -------
    response : ndarray, shape ``(nb, nb)``, complex
        :math:`A_{nm}`.
    field : ndarray, shape ``(nb, nb)``, complex
        :math:`B_{nm} = \\hbar v^{b}_{nm}` (eV bohr).

    Notes
    -----
    Degenerate subspaces are rotated to diagonalise the response operator (:func:`perturb_split`, as
    the tutorial03 routes do); the Kubo-Bastin terms do not depend on that choice, the split into
    intraband and interband parts does.
    """
    arry, _ = data_controller.data_dicts()
    return band_matrices_k(
        observable,
        indices,
        arry['dHksp'][ik, :, :, :, ispin],
        arry['v_k'][ik, :, :, ispin],
        arry['degen'][ispin][ik],
        arry['E_k'][ik, :, ispin],
        base_operator_at(data_controller, observable, ik),
        projector,
        operator,
        states_in_window(arry['E_k'][ik, :, ispin], window_top),
    )


def band_matrices_k(
    observable: str,
    indices: tuple[int, ...],
    gradient: Sequence[Any],
    eigenvectors: NDArray[np.complex128],
    degeneracies: Sequence[Any],
    energies: NDArray[np.float64],
    base_operator: Sequence[Any] | None = None,
    projector: Any | None = None,
    operator: NDArray[np.complex128] | None = None,
    inside_window: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Response and field operators in the band basis from the data of one k-point.

    The body of :func:`band_matrices`, shared with the sparse backend
    (:mod:`PAOFLOW.sparse.properties.kubo`); matrices may be ndarrays or scipy sparse matrices.
    The matrices of :func:`band_pair_k` with the signs of :data:`OBSERVABLES` applied; the
    currents are formed with ``@`` (``legacy_matmul``), as before 15 Dec 2026.

    Parameters
    ----------
    observable : str
        Key of :data:`OBSERVABLES`.
    indices : tuple of int
        From :func:`parse_component`.
    gradient : sequence of 3 matrices, shape ``(nawf, nawf)``
        :math:`\\partial H/\\partial k_l` in the PAO basis (``dHksp`` of this k-point, eV bohr).
    eigenvectors : ndarray, shape ``(nawf, m)``, complex
        Eigenvectors of :math:`H(\\mathbf k)` (columns).
    degeneracies : sequence of index arrays
        Degenerate groups of this k-point (``degen[ispin][ik]``).
    energies : ndarray, shape ``(m,)``
        Band energies (eV); read for ``spin_torque`` only.
    base_operator : sequence of 3 matrices, optional
        ``Sj`` or ``Lj``, for the observables built on one.
    projector : matrix, shape ``(nawf, nawf)``, optional
        Orbital projector applied as :math:`(PO + OP)/2` to the response operator.
    operator : ndarray, shape ``(nawf, nawf)``, optional
        The matrix of ``observable='custom'``.
    inside_window : ndarray of bool, shape ``(m,)``, optional
        As :func:`band_pair_k`.

    Returns
    -------
    response, field : ndarray, shape ``(m, m)``, complex
        As :func:`band_matrices`.

    Raises
    ------
    ValueError
        ``observable='custom'`` without ``operator``.
    KeyError
        An observable built on ``Sj`` / ``Lj`` without ``base_operator``.
    """
    # The operators are built from dHksp (= -hbar v) and rotated in the degenerate subspaces as the
    # tutorial03 / do_Hall routes do (same eigh ordering, hence the same gauge); the signs of the
    # true velocity are applied afterwards.
    # legacy_matmul: the currents of the Kubo engines were formed with @ (step 2 drops it)
    window_states = None if inside_window is None else eigenvectors[:, inside_window]
    response, response_sign = response_operator(
        observable,
        indices,
        gradient,
        base_operator,
        projector,
        operator,
        legacy_matmul=True,
        window_states=window_states,
    )
    a, b = perturb_split(response, gradient[indices[-1]], eigenvectors, degeneracies)
    if inside_window is not None:
        a, b = restrict_pairs(a, b, inside_window)
    if observable == 'spin_torque':
        a = 1j * (energies[:, None] - energies[None, :]) * a
    return response_sign * a, -b
