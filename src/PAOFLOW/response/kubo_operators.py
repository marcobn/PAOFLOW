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


def physical_bands(data_controller: 'DataController', bands: int | None = None) -> int:
    """Number of bands, from the lowest, that enter the band sums of the Kubo engines.

    Parameters
    ----------
    data_controller : DataController
        Reads ``E_k``, ``bnd`` and ``shift``.
    bands : int, optional
        Explicit number of bands; ``None`` selects the default.

    Returns
    -------
    int
        ``bands`` if given; otherwise, for a DFT run (finite projectability ``shift``), ``bnd``, the bands
        below the shift; for a model (``shift = inf``), every band.

    Notes
    -----
    The PAO Hamiltonian places the complement of the projected subspace at the energy ``shift``: the bands
    above ``bnd`` are not physical states. Their interband matrix elements with the occupied bands are
    artefacts. With them, the static dielectric constant of Si changes by 20 % and the spin Hall
    conductivity of Pt by 2.5 % (November 2026). ``dielectric_tensor`` (``do_epsilon``) uses the same limit.
    """
    arry, attr = data_controller.data_dicts()
    total = arry['E_k'].shape[1]
    if bands is not None:
        return max(1, min(int(bands), total))
    if np.isfinite(attr.get('shift', np.inf)) and attr.get('bnd'):
        return max(1, min(int(attr['bnd']), total))
    return total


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

    Returns
    -------
    response : matrix, shape ``(nawf, nawf)``
        ``dHksp[a]`` (charge current), :func:`current_operator` of ``base_operator[s]`` and
        ``dHksp[a]`` (spin and orbital currents), ``base_operator[s]`` (densities and torques) or
        ``operator``, projected when ``projector`` is given.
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
            response, sign = current_operator(momentum, direction, legacy_matmul), -1.0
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
    states entering the band sums (``docs/internals/response-engine.md``) goes here.
    """
    response, _ = response_operator(
        observable, indices, gradient, base_operator, projector, operator, legacy_matmul
    )
    return perturb_split(response, gradient[indices[-1]], eigenvectors, degeneracies)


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
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """:func:`band_pair_k` from the arrays of the DataController, at one local k-point.

    Parameters
    ----------
    data_controller : DataController
        Reads ``dHksp``, ``v_k``, ``degen`` and ``Sj`` / ``Lj``.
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

    Returns
    -------
    response, field : ndarray, shape ``(nawf, nawf)``, complex
        As :func:`band_pair_k`.
    """
    arry = data_controller.data_arrays
    if base_operator is None:
        base_operator = arry.get(OBSERVABLES[observable].base)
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
    )


def band_pair_arrays(
    data_controller: 'DataController',
    observable: str,
    indices: tuple[int, ...],
    projector: Any | None = None,
    spins: Sequence[int] | None = None,
    legacy_matmul: bool = False,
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
        arry.get(OBSERVABLES[observable].base),
        projector,
        operator,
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
    response, response_sign = response_operator(
        observable, indices, gradient, base_operator, projector, operator, legacy_matmul=True
    )
    a, b = perturb_split(response, gradient[indices[-1]], eigenvectors, degeneracies)
    if observable == 'spin_torque':
        a = 1j * (energies[:, None] - energies[None, :]) * a
    return response_sign * a, -b
