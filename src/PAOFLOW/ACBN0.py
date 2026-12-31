"""ACBN0 self-consistent Hubbard U driver.

This module implements the ACBN0 pseudo-hybrid self-consistent
determination of on-site Hubbard U corrections from first principles,
following

    L. A. Agapito, S. Curtarolo and M. Buongiorno Nardelli,
    *Reformulation of DFT+U as a pseudo-hybrid Hubbard density
    functional for accelerated materials discovery*,
    Phys. Rev. X **5**, 011006 (2015).

The driver is exposed through the :class:`ACBN0` class.  An instance
orchestrates the full self-consistent cycle:

1. Parse a user-supplied Quantum ESPRESSO ``<prefix>.scf.in`` template
   (and the matching ``<prefix>.nscf.in``; a ``<prefix>.projwfc.in`` is
   only needed on the ``projwfc.x`` route, ``use_local_basis=False``).
2. Fit each pseudopotential's atomic wavefunctions to a contracted
   Gaussian basis (:mod:`PAOFLOW.projection.upf_gaussfit`) so the Coulomb
   integrals required by the ACBN0 formula can be evaluated
   analytically.
3. On every outer iteration, inject the current ``HUBBARD`` card into
   the SCF/NSCF templates and run ``pw.x`` (scf), ``pw.x`` (nscf),
   PAOFLOW (whose internal projection on the atomic orbitals replaces
   ``projwfc.x`` when ``use_local_basis=True``, the setting of the
   examples) and finally :class:`ACBN0_Hartree` (under MPI).
4. Recompute U for every Hubbard-active orbital from the ACBN0
   numerator (renormalized two-electron integrals) and denominator
   (occupation-matrix invariants).
5. Iterate until ``max |Δ U| < convergence_threshold``.

The class is also the base of :class:`eACBN0`, which
adds intersite Hubbard V to the same workflow.

Typical usage
-------------
::

    from PAOFLOW.ACBN0 import ACBN0

    a = ACBN0('MgO', workdir='./',
              mpi_qe='mpirun -np 8',
              mpi_python='mpirun -np 1',
              mpi_hartree='mpirun -np 8',
              qe_path='/path/to/qe/bin',
              python_path='/path/to/python/bin',
              outputdir='./tmp/')

    # Equivalent ways to declare Hubbard-active orbitals:
    a.set_hubbard_parameters(['Mg-3s', 'O-2p'])             # default U
    a.set_hubbard_parameters({'Mg-3s': 1.0, 'O-2p': 8.0})   # custom U
    a.set_hubbard_parameters({'O-2p': (8.0, 4.0)})          # +occupation

    a.optimize_hubbard_U(convergence_threshold=0.01)

    print(a.uVals)   # {'Mg-3s': ..., 'O-2p': ...}

Public API
----------
- :meth:`ACBN0.set_hubbard_parameters` — declare Hubbard-active
  orbitals.  Accepts a list of ``'species-orbital'`` labels (default
  seed U), a dict mapping labels to seed U (eV), or a dict with
  ``(U, occupation)`` tuples to also fix ``hubbard_occ`` in the
  ``&system`` namelist.
- :meth:`ACBN0.set_intersite_V_parameters` — seed entries in
  :attr:`vVals` so the ``HUBBARD`` card emits ``V`` lines; used by
  :class:`eACBN0` and for fixed-V runs.
- :meth:`ACBN0.optimize_hubbard_U` — outer self-consistent loop.
- :meth:`ACBN0.optimize_bond_hubbard_U` — the same loop coupled with the bond
  U of a tetrahedral sp semiconductor (sACBN0, :mod:`PAOFLOW.acbn0_bond`).
- :meth:`ACBN0.run_dft` — one shot of pw.x (scf) + pw.x (nscf) with the
  current ``HUBBARD`` card injected (+ projwfc.x on the ``projwfc.x`` route).
- :meth:`ACBN0.run_paoflow` — invoke PAOFLOW on the QE save folder to
  produce the PAO Hamiltonian/overlap and k-point dumps consumed by
  the ACBN0 numerator/denominator.
- :meth:`ACBN0.run_acbn0` — single ACBN0 evaluation pass on the
  current PAOFLOW dump.
- :meth:`ACBN0.hubbard_card` — render the current
  ``self.uVals`` / ``self.vVals`` into a QE ``HUBBARD`` card.
- :meth:`ACBN0.read_cell_atoms`, :meth:`ACBN0.read_ham_data` —
  helpers for parsing QE ``scf.out`` and the PAOFLOW dumps.

Internal helpers (prefixed with an underscore convention via their
naming) handle Gaussian basis assembly per atom
(:meth:`ACBN0.getbasis`), construction of the k-resolved density
matrix (:meth:`ACBN0.Dk`), the back-Fourier transform to real space
(:meth:`ACBN0.DR`) and the on-site occupation invariants used in the
ACBN0 denominator (:meth:`ACBN0.Nmm`).

External tools
--------------
The driver shells out to several commands.  The launchers are
configured at construction time:

- ``pw.x`` (and ``projwfc.x`` when ``use_local_basis=False``) from ``qe_path``, optionally prefixed by
  ``mpi_qe`` (e.g. ``'mpirun -np 8'``) with extra options in
  ``qe_options`` (e.g. ``'-npool 4'``).
- PAOFLOW is launched as a separate Python process under
  ``mpi_python`` (typically ``'mpirun -np 1'`` because PAOFLOW's MPI
  scaling is workflow-dependent and the call here is short).
- The Hartree integrals (:class:`ACBN0_Hartree`) are launched
  as a separate Python process under ``mpi_hartree``, which defaults
  to ``mpi_python`` but can be overridden — typically with a *larger*
  ``-np`` because the pure-Python four-centre Coulomb integrals
  dominate the wall time for heavy d/f shells.

Conventions
-----------
- Energies are in eV; the input ``celldm(1)`` / lattice quantities are
  read in their native QE units (Bohr / Å) and converted internally
  where required.
- Atom indices follow the QE convention: 1-based, ordered as they
  appear in the ``ATOMIC_POSITIONS`` card.
- Orbital labels are written as ``'<element>-<n><l>'``, e.g.
  ``'Mn-3d'``, ``'O-2p'``.  In magnetic AFM cells with distinct
  sublattices, the element symbol in the input may be tagged
  (``'MnA'``, ``'MnB'``) and the same tag must be used in the U keys.
- The class respects an existing ``HUBBARD`` card in the template:
  any U/V entries already present are loaded into ``self.uVals`` and
  ``self.vVals`` at construction time.

Attributes set at construction
------------------------------
- :attr:`uVals` (``dict[str, float]``) — current U values, keyed by
  ``'species-orbital'``.
- :attr:`vVals` (``dict[tuple, float]``) — current intersite V values
  (populated by :class:`eACBN0`).
- :attr:`uspecies` (``list[str]``) — atomic species discovered in the
  ``ATOMIC_SPECIES`` card.
- :attr:`basis` (``dict[str, list]``) — per-species fitted Gaussian
  basis from :func:`PAOFLOW.projection.upf_gaussfit.gaussian_fit`.
- :attr:`blocks` / :attr:`cards` — parsed namelists / cards of the
  SCF input template, as returned by
  :func:`PAOFLOW.inputs.file_io.struct_from_inputfile_QE`.
- :attr:`nspin` — read from the ``&system`` block (defaults to 1).
- :attr:`hubbard_tag` — header line of the ``HUBBARD`` card
  (e.g. ``'HUBBARD (atomic)'``).
- :attr:`hubbard_occ` — fixed ``hubbard_occ(i,j)`` entries to be
  written back into the ``&system`` namelist.

Notes
-----
- The first thing :meth:`__init__` does after parsing the template is
  to write ``compute_hartree.py`` into the current directory; this
  small launcher is what gets executed under ``mpi_hartree`` for the
  Coulomb integrals.
- The PAOFLOW step launched by :meth:`run_paoflow` calls
  ``pao_hamiltonian(write_binary=True, expand_wedge=False)``: ``Hks``
  is kept on whichever k-grid QE produced (IBZ when symmetries are on,
  full BZ when ``nosym = noinv = .true.``) and is written to disk
  without any FFT to real space.  The reshape to
  ``(nawf, nawf, nk1, nk2, nk3, nspin)`` in
  :func:`PAOFLOW.hamiltonian.do_build_pao_hamiltonian.do_build_pao_hamiltonian`
  is therefore skipped for ACBN0; both IBZ and full-BZ k-grids are
  accepted.
- :func:`PAOFLOW.hamiltonian.do_build_pao_hamiltonian.build_Hks` now applies a
  *per-k* projectability filter (``pthr_local``, defaulting to
  ``0.5 * pthr``) in addition to the global ``pthr``.  Bands whose
  local PAO projection at a given k vanishes (typically one of a
  degenerate set at high-symmetry points such as Γ, where QE's gauge
  choice can leave it with near-zero atomic-orbital content) are
  dropped from the construction at that k-point only.  Without this
  guard the previous code renormalised the vanishing projection vector
  to unit norm, corrupting ``H(k)`` at high-symmetry points and, in
  turn, the occupations entering the ACBN0 numerator/denominator.
"""

import itertools
import pickle
import re
import subprocess
import warnings
from os.path import expanduser, isdir, isfile, join

import numpy as np
from mpi4py import MPI

from . import acbn0_native as _acbn0_native

BOHR_RADIUS_ANGS = 0.529177210903
ANGS_TO_BOHR = 1.0 / BOHR_RADIUS_ANGS
HARTREE_TO_EV = 27.211396132
RYDBERG_TO_EV = 0.5 * HARTREE_TO_EV

#: U/J mappings of the on-site Hartree-Fock energy (the ``mapping`` option of :class:`ACBN0`).
ACBN0_MAPPINGS = ('published', 'self_free')
#: Screening models of the monopole F0 (the ``screening`` option of :class:`ACBN0`).
ACBN0_SCREENINGS = (None, 'lindhard', 'thomas_fermi', 'rpa')

# generic directions for the angular average in shell_radial_density
_RADIAL_DIRECTIONS = np.array(
    [[0.3, 0.5, 0.81], [0.9, -0.2, 0.38], [-0.5, 0.7, 0.5], [0.1, -0.95, 0.3]]
)


def shell_radial_density(gauss, r: np.ndarray) -> np.ndarray:
    """Radial density :math:`\\rho(r) = r^2 R(r)^2` of one shell from its contracted Gaussians.

    Parameters
    ----------
    gauss : sequence of :class:`PAOFLOW.utils.pyints.CGBF`
        The ``2l+1`` functions of the shell (one radial function times the real harmonics),
        with a common origin.
    r : ndarray
        Radial grid (bohr), starting at 0.

    Returns
    -------
    ndarray
        :math:`\\rho(r)`, normalized as the fit is (:math:`\\int \\rho\\, dr \\simeq 1`). By
        Unsöld's theorem :math:`\\sum_m Y_m^2 = (2l+1)/4\\pi` in every direction, so
        :math:`R^2 = 4\\pi/(2l+1) \\sum_a \\phi_a^2`; the sum is averaged over a few directions.
    """
    gauss = list(gauss)
    total = np.zeros_like(r, dtype=float)
    dirs = _RADIAL_DIRECTIONS / np.linalg.norm(_RADIAL_DIRECTIONS, axis=1)[:, None]
    for u in dirs:
        x, y, z = (r * c for c in u)
        for g in gauss:
            phi = np.zeros_like(r, dtype=float)
            for norm, coef, zeta, (lx, ly, lz) in zip(g.pnorms, g.pcoefs, g.pexps, g.powers):
                phi += norm * coef * x**lx * y**ly * z**lz * np.exp(-zeta * r**2)
            total += phi**2
    return 4.0 * np.pi / len(gauss) * r**2 * total / len(dirs)


def monopole_coulomb(r: np.ndarray, rho: np.ndarray) -> float:
    """Bare Slater :math:`F^0 = \\iint \\rho(r_1)\\rho(r_2)/r_>` (Hartree) of a radial density."""
    from scipy.integrate import cumulative_trapezoid, trapezoid

    inner = cumulative_trapezoid(rho, r, initial=0.0)
    safe = np.where(r > 0, r, 1.0)
    return float(2.0 * trapezoid(np.where(r > 0, rho * inner / safe, 0.0), r))


def lindhard_static(x: np.ndarray) -> np.ndarray:
    """Static Lindhard function :math:`F(x)`, :math:`x = q/2k_F`: :math:`F(0) = 1`, :math:`F(1) = 1/2`.

    :math:`F(x) = 1/2 + (1 - x^2)/(4x) \\ln|(1+x)/(1-x)|`, so that the static RPA dielectric
    function of the electron gas is :math:`\\epsilon(q) = 1 + \\lambda^2 F(q/2k_F)/q^2`.

    Above x = 100 the series :math:`1/3x^2 + 1/15x^4 + 1/35x^6` is used (relative error below
    1e-13): the closed form loses ``0.5 + term`` to cancellation there, returns 1/2 once
    :math:`(1+x)/(1-x)` rounds to -1, and NaN once :math:`x^2` overflows (``inf * 0``), which
    happens for the vanishing :math:`k_F` of an insulator. :math:`F(\\infty) = 0`.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.ones_like(x)
    mid = (x > 1e-6) & (x <= 100.0)
    xs = x[mid]
    with np.errstate(divide='ignore', invalid='ignore'):
        term = (1.0 - xs**2) / (4.0 * xs) * np.log(np.abs((1.0 + xs) / (1.0 - xs)))
    out[mid] = 0.5 + np.where(np.abs(1.0 - xs) < 1e-12, 0.0, term)
    large = x > 100.0
    y = (1.0 / x[large]) ** 2
    out[large] = y / 3.0 + y**2 / 15.0 + y**3 / 35.0
    return out


def screened_monopole_shift(
    r: np.ndarray,
    rho: np.ndarray,
    lam: float,
    kind: str = 'lindhard',
    q_max: float = 40.0,
    nq: int = 2001,
) -> float:
    """:math:`F^0 - F^0_{\\rm scr}` (Hartree) of a radial density for a metallic dielectric function.

    Parameters
    ----------
    r, rho : ndarray
        Radial grid (bohr) and density :math:`\\rho(r) = r^2 R^2` (:func:`shell_radial_density`).
    lam : float
        Thomas-Fermi wave vector :math:`\\lambda` (bohr⁻¹); 0 gives 0.
    kind : {'lindhard', 'thomas_fermi'}
        :math:`\\epsilon(q) = 1 + \\lambda^2 F(q/2k_F)/q^2` with :math:`k_F = \\pi\\lambda^2/4` (the
        free-electron gas with the same density of states), or :math:`1 + \\lambda^2/q^2` (the
        Yukawa kernel :math:`e^{-\\lambda r}/r`).

    Returns
    -------
    float
        :math:`(2/\\pi)\\int_0^\\infty \\tilde\\rho(q)^2 [1 - 1/\\epsilon(q)]\\, dq`, with the form factor
        :math:`\\tilde\\rho(q) = \\int \\rho(r) j_0(qr)\\, dr`. The integrand falls off as
        :math:`\\lambda^2\\tilde\\rho^2/q^2`, so a finite ``q_max`` suffices.
    """
    from scipy.integrate import trapezoid

    if lam <= 0.0:
        return 0.0
    q = np.linspace(0.0, q_max, nq)
    ff = np.empty_like(q)
    for start in range(0, nq, 256):
        qs = q[start : start + 256]
        ff[start : start + 256] = trapezoid(
            rho[None, :] * np.sinc(np.outer(qs, r) / np.pi), r, axis=1
        )
    if kind == 'thomas_fermi':
        screen = lam**2 / (q**2 + lam**2)
    elif kind == 'lindhard':
        k_f = np.pi * lam**2 / 4.0
        chi = lam**2 * lindhard_static(q / (2.0 * k_f))
        screen = chi / (q**2 + chi)
    else:
        raise ValueError(f'unknown screening kernel {kind!r}')
    return float(2.0 / np.pi * trapezoid(ff**2 * screen, q))


def thomas_fermi_lambda(dos_per_ev: float, volume_bohr3: float) -> float:
    """Thomas-Fermi wave vector :math:`\\lambda = \\sqrt{4\\pi N(E_F)/\\Omega}` (bohr⁻¹).

    ``dos_per_ev`` is the density of states at the Fermi level per cell (both spins, states/eV)
    and ``volume_bohr3`` the cell volume; Hartree atomic units, :math:`e^2 = 1`.
    """
    n_ha = max(float(dos_per_ev), 0.0) * HARTREE_TO_EV
    return float(np.sqrt(4.0 * np.pi * n_ha / volume_bohr3))


class _HartreeKernel:
    """Common MPI scaffolding shared by :class:`ACBN0_Hartree` and
    :class:`eACBN0_Hartree`.

    Provides:

    - ``__init__(datafile)`` — initialises ``self.comm`` / ``self.rank`` /
      ``self.size``, unpickles ``datafile`` on rank 0, and broadcasts the
      dictionary to all ranks (stored as ``self.data``).
    - ``coulomb(a, b, c, d)`` — chemist's-notation four-centre Coulomb
      integral ``(ab|cd)`` between contracted Cartesian Gaussians,
      delegating to :func:`PAOFLOW.utils.pyints.contr_coulomb`.

    Subclasses implement the kernel-specific accumulation
    (:meth:`ACBN0_Hartree.hartree_energy`,
    :meth:`eACBN0_Hartree.intersite_energy`).
    """

    def __init__(self, datafile):
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()

        if self.rank == 0:
            with open(datafile, 'rb') as f:
                data = pickle.load(f)
        else:
            data = None
        self.data = self.comm.bcast(data, root=0)

    def coulomb(self, a, b, c, d):
        """Coulomb integral ``(ab|cd)`` (chemist's notation) between
        four contracted Gaussian basis functions."""
        from .utils.pyints import contr_coulomb

        return contr_coulomb(
            a.pexps,
            a.pcoefs,
            a.pnorms,
            a.origin,
            a.powers,
            b.pexps,
            b.pcoefs,
            b.pnorms,
            b.origin,
            b.powers,
            c.pexps,
            c.pcoefs,
            c.pnorms,
            c.origin,
            c.powers,
            d.pexps,
            d.pcoefs,
            d.pnorms,
            d.origin,
            d.powers,
        )

    def _scatter_indices(self, *iterables):
        """Build the Cartesian product of ``iterables`` on rank 0, split
        into ``self.size`` chunks with :func:`numpy.array_split`, and
        scatter the per-rank chunk to every rank.

        Returns the local ``(n_local, len(iterables))`` integer array of
        index tuples on every rank.
        """
        if self.rank == 0:
            ind_all = np.array(list(itertools.product(*iterables)))
            ind = np.array_split(ind_all, self.size, 0)
        else:
            ind = None
        return self.comm.scatter(ind, root=0)

    def _reduce_and_dump(self, payload, outputdir, filename):
        """Reduce ``payload`` (dict of complex scalars) with ``MPI.SUM``
        and pickle the reduced dict to ``<outputdir>/<filename>`` on
        rank 0 only.
        """
        reduced = {k: self.comm.reduce(v, op=MPI.SUM, root=0) for k, v in payload.items()}
        if self.rank == 0:
            with open(join(outputdir, filename), 'wb') as f:
                pickle.dump(reduced, f)


class ACBN0_Hartree(_HartreeKernel):
    """MPI worker for the ACBN0 on-site Hartree / exchange integrals.

    Invoked by :class:`ACBN0` as a standalone MPI Python program
    (typically through the auto-generated ``compute_hartree.py`` launcher)
    to evaluate the four-centre Coulomb sums that make up the ACBN0
    numerator for a single Hubbard site.

    Given the renormalized real-space density matrix ``D(R=0)`` per spin
    channel (built by :meth:`ACBN0.DR` from the PAOFLOW dump)
    and the contracted-Gaussian basis fitted to the pseudopotential atomic
    wavefunctions, the kernel accumulates

    .. math::

        U_{\\text{num}} = \\sum_{abcd} (ab|cd)\\,
            D^{\\text{tot}}_{ab}\\, D^{\\text{tot}}_{cd},
            \\qquad D^{\\text{tot}} = D^{\\uparrow} + D^{\\downarrow}

        J_{\\text{num}} = \\sum_{abcd} (ac|bd)\\,
            \\bigl[ D^{\\uparrow}_{ab}\\, D^{\\uparrow}_{cd}
                  + D^{\\downarrow}_{ab}\\, D^{\\downarrow}_{cd} \\bigr]

    where the four indices run over ``basis_2e`` (the Hubbard-active
    subshell), the two-electron integrals
    ``(ab|cd) = ∫∫ φ_a(r₁) φ_b(r₁) (1/r₁₂) φ_c(r₂) φ_d(r₂) dr₁ dr₂`` are
    evaluated analytically by :func:`PAOFLOW.utils.pyints.contr_coulomb`
    over contracted Cartesian Gaussians, and the spin pre-factors follow
    the ACBN0 decomposition
    (Agapito *et al.*, Phys. Rev. X **5**, 011006 (2015)).  The U sum
    factorises through ``D^{tot} = D↑ + D↓`` (Hartree-like, full σσ'
    sum); the J sum carries only the like-spin pieces under the
    ``(ac|bd)`` index permutation.

    No self-exchange exclusion is applied to the J sum: empirically the
    no-exclusion form reproduces the published ACBN0 / Lee – Son
    benchmark U values (e.g. ZnO Zn-3d ≈ 15.47 eV, O-2p ≈ 7.33 eV with
    ortho-atomic projection), whereas the strict Eq. (11) form with the
    ``(m,n) = (k,l)`` term removed does not.  The same-spin, same-orbital
    terms are returned separately (``'X'``, :meth:`_shell_extras`), so the
    driver can apply either mapping (``ACBN0(mapping=...)``).

    With ``'delta_F0'`` in the input the monopole is screened before the
    contractions, ``(ab|cd) -> (ab|cd) - delta_F0 * delta_ab * delta_cd``
    (mACBN0, ``ACBN0(screening=...)``).

    Parallelization
    ---------------
    Only the unique 4-tuples ``(a, b, c, d)`` under the 8-fold permutation
    symmetry ``(ab|cd) = (ba|cd) = (ab|dc) = (cd|ab)`` of real Cartesian
    Gaussians are enumerated (canonical form: ``a ≤ b``, ``c ≤ d``,
    ``(a, b) ≤ (c, d)``).  These are split into ``self.size`` chunks with
    :func:`numpy.array_split`, scattered with ``comm.scatter``, evaluated
    locally and ``allgather``-ed so every rank holds the full ``eri_dict``.
    Each rank unfolds the dict into the full ``(n_2e)^4`` ``ERI`` tensor
    and contracts it with the density-matrix sub-blocks via
    :func:`numpy.einsum`.  The result is replicated on every rank, so
    **no ``MPI.SUM`` reduce is performed** — the pickle
    ``<outputdir>/tmp_uj.pkl`` is written from rank 0 only.

    Cost scales as ``len(basis_2e) ** 4`` times the (primitive count) ** 4
    inside :func:`contr_coulomb`.  For light p-shells (e.g. O-2p,
    ``len(basis_2e) = 3``) the kernel finishes in milliseconds even at
    ``-np 1``; for heavy d-shells (e.g. Mn-3d, ``len(basis_2e) = 5`` with
    up to 15 primitives per basis function) the cost runs into tens of
    millions of Boys-function evaluations and benefits substantially from
    running under ``mpirun -np N`` with ``N`` matching the number of
    physical cores — hence the dedicated ``mpi_hartree`` knob in
    :class:`ACBN0`.

    Input format
    ------------
    The driver writes a pickle file at ``datafile`` (broadcast to all
    ranks in :meth:`__init__`) containing:

    - ``'DR_up'``, ``'DR_dn'`` — ``(nbasis, nbasis)`` complex arrays, the
      renormalized real-space density matrices (R=0) per spin channel.
    - ``'basis'`` — list of :class:`PAOFLOW.utils.pyints.CGBF` contracted
      Gaussian basis functions covering the entire site.
    - ``'basis_2e'`` — list of integer indices into ``basis`` selecting
      the Hubbard-active subshell over which the four-index sum is
      taken (e.g. the 5 d-orbitals of a transition-metal site).
    - optional ``'DR_up_bare'``, ``'DR_dn_bare'`` — the bare (not renormalized)
      density matrices; the output then also holds their numerators
      ``'U_bare_P'``, ``'J_bare_P'``, ``'X_bare_P'``, ``'mono_bare_P'`` (a diagnostic of
      ``screening='rpa'``).

    Output
    ------
    ``<outputdir>/tmp_uj.pkl`` (rank 0 only): a dictionary
    ``{'U': float, 'J': float}`` holding the unnormalized numerator
    sums as real Python floats, plus the entries of :meth:`_shell_extras`.
    The driver divides these by the denominator (:meth:`ACBN0.Nmm`) to
    obtain the final U and J in eV.

    The real-valued type is load-bearing: QE's ``card_hubbard`` parser
    rejects complex-formatted Hubbard values, so the ERI tensor is
    allocated ``dtype=float``, the density-matrix sub-blocks are
    ``.real``-coerced, and the einsum results are wrapped in ``float(…)``
    before pickling.

    Notes
    -----
    The class imports :mod:`mpi4py` at module level, so simply importing it
    in a non-MPI Python process is harmless (it initialises a singleton
    communicator with size 1).  In that mode the kernel runs serially and
    takes the full ``basis_2e ** 4`` cost on a single core.
    """

    def hartree_energy(self, outputdir):
        # collinear: DR_up / DR_dn; noncollinear: D_spin (see below)
        DR_up = self.data.get('DR_up')
        DR_dn = self.data.get('DR_dn')
        basis = self.data['basis']
        basis_2e = self.data['basis_2e']

        # ------------------------------------------------------------------
        # P6: exploit 8-fold permutation symmetry of (ab|cd) for real
        # Gaussians, evaluate each unique ERI once, then carry out the U
        # and J sums as pure ``np.einsum`` contractions.
        #
        # ``basis_2e`` is an array of indices into ``basis``; we work in
        # local indices ``a,b,c,d ∈ [0, n_2e)`` for the ERI tensor and
        # density-matrix sub-blocks, mapping back to ``basis`` only when
        # calling :meth:`coulomb`.
        # ------------------------------------------------------------------
        n_2e = int(np.asarray(basis_2e).size)
        idx = np.asarray(basis_2e)

        # Enumerate unique 4-tuples under (ab|cd) = (ba|cd) = (ab|dc)
        # = (cd|ab) and combinations thereof.  Canonical form:
        #   a <= b,  c <= d,  (a, b) <= (c, d)  (lexicographic).
        unique_keys = []
        for a in range(n_2e):
            for b in range(a, n_2e):
                for c in range(n_2e):
                    for d in range(c, n_2e):
                        if (a, b) <= (c, d):
                            unique_keys.append((a, b, c, d))

        # MPI-scatter the unique tuples across ranks; each rank evaluates
        # only its local chunk.  Use ``allgather`` so every rank ends up
        # with the full ERI dict (and can do the cheap contraction
        # locally, no extra communication for the final reduce).
        if self.rank == 0:
            chunks = np.array_split(np.asarray(unique_keys, dtype=int), self.size, 0)
        else:
            chunks = None
        my_keys = self.comm.scatter(chunks, root=0)

        # ``contr_coulomb`` of real Cartesian Gaussians returns a real
        # scalar; coerce to ``float`` so the gathered dict and downstream
        # ERI tensor stay real.
        if _acbn0_native.available():
            # Batched Rust path: evaluate the whole rank-local chunk in one
            # FFI call over the Hubbard-active sub-basis (local indices).
            active = [basis[i] for i in idx]
            vals = _acbn0_native.eri_batch(active, my_keys)
            local_vals = {
                (int(a), int(b), int(c), int(d)): float(v) for (a, b, c, d), v in zip(my_keys, vals)
            }
        else:
            local_vals = {
                (int(a), int(b), int(c), int(d)): float(
                    self.coulomb(basis[idx[a]], basis[idx[b]], basis[idx[c]], basis[idx[d]])
                )
                for a, b, c, d in my_keys
            }

        all_local = self.comm.allgather(local_vals)
        eri_dict = {}
        for d_ in all_local:
            eri_dict.update(d_)

        # Unfold the unique values into the full (n_2e)^4 tensor via the
        # 8-fold symmetry.  Cost is n_2e^4 dict lookups — negligible next
        # to a single contr_coulomb call.  ``contr_coulomb`` of real
        # Cartesian Gaussians returns a real scalar, so the ERI tensor
        # is purely real; keep it as ``float`` so the contractions below
        # do not spuriously promote ``tmp_U`` / ``tmp_J`` to complex (the
        # downstream HUBBARD-card writer expects real Python floats).
        ERI = np.empty((n_2e, n_2e, n_2e, n_2e), dtype=float)
        for a in range(n_2e):
            for b in range(n_2e):
                a1, b1 = (a, b) if a <= b else (b, a)
                for c in range(n_2e):
                    for d in range(n_2e):
                        c1, d1 = (c, d) if c <= d else (d, c)
                        if (a1, b1) <= (c1, d1):
                            ERI[a, b, c, d] = eri_dict[(a1, b1, c1, d1)]
                        else:
                            ERI[a, b, c, d] = eri_dict[(c1, d1, a1, b1)]

        # Metallic screening of the monopole (mACBN0): (ab|cd) -> (ab|cd) - dF0 delta_ab delta_cd,
        # i.e. F0 -> F0_scr with F2, F4, ... unchanged (ACBN0._monopole_shift).
        ERI_bare = ERI
        delta_F0 = float(self.data.get('delta_F0', 0.0))
        if delta_F0:
            ERI = ERI_bare.copy()
            i = np.arange(n_2e)
            ERI[i[:, None], i[:, None], i[None, :], i[None, :]] -= delta_F0

        if 'D_spin' in self.data:
            # Spinor (noncollinear / fully relativistic) density matrix, see
            # ACBN0._run_acbn0_noncollinear: D[s, t, a, b] in real harmonics
            # times spin, with the convention of ACBN0.Dk (D = rho^T).
            D_spin = np.asarray(self.data['D_spin'])
            payload = self._noncollinear_numerators(ERI, D_spin)
            payload.update(self._shell_extras(ERI_bare, ERI, [D_spin[0, 0], D_spin[1, 1]]))
            if self.rank == 0:
                with open(join(outputdir, 'tmp_uj.pkl'), 'wb') as f:
                    pickle.dump(payload, f)
            return

        # Sub-block the density matrices to the Hubbard-active shell and
        # exploit the factorisation of the spin sum for U:
        #   U_num = Σ_{abcd} (ab|cd) D^tot_{ab} D^tot_{cd},   D^tot = D↑ + D↓
        # For J we need (ac|bd) = ERI.transpose(0, 2, 1, 3); only the
        # like-spin terms contribute:
        #   J_num = Σ_{abcd} (ac|bd) [D↑_{ab} D↑_{cd} + D↓_{ab} D↓_{cd}].
        # ``DR()`` already takes ``.real`` of the k-summed density, but be
        # explicit here so the sub-block is unambiguously real-valued and
        # the contractions stay in float-precision arithmetic.
        D_up = np.asarray(DR_up[np.ix_(idx, idx)]).real
        D_dn = np.asarray(DR_dn[np.ix_(idx, idx)]).real
        D_tot = D_up + D_dn

        ERI_J = ERI.transpose(0, 2, 1, 3)  # (ac|bd) layout
        tmp_U = float(np.einsum('abcd,ab,cd->', ERI, D_tot, D_tot, optimize=True))
        tmp_J = float(
            np.einsum('abcd,ab,cd->', ERI_J, D_up, D_up, optimize=True)
            + np.einsum('abcd,ab,cd->', ERI_J, D_dn, D_dn, optimize=True)
        )

        # Contraction already replicated on every rank — write from rank 0
        # without an MPI.SUM reduce (would over-count by ``self.size``).
        # Store as real Python floats: the downstream HUBBARD-card writer
        # interpolates them into ``scf.in`` with ``'{}'.format(v)`` and a
        # complex value of the form ``(10.55+0j)`` makes QE's
        # ``card_hubbard`` parser bail out.
        payload = {'U': tmp_U, 'J': tmp_J}
        payload.update(self._shell_extras(ERI_bare, ERI, [D_up, D_dn]))
        if 'DR_up_bare' in self.data:
            # Diagnostic (screening='rpa'): the same numerators with the bare (not renormalized)
            # density matrix, from the same integrals.
            B_up = np.asarray(self.data['DR_up_bare'][np.ix_(idx, idx)]).real
            B_dn = np.asarray(self.data['DR_dn_bare'][np.ix_(idx, idx)]).real
            B_tot = B_up + B_dn
            extras = self._shell_extras(ERI_bare, ERI, [B_up, B_dn])
            payload.update(
                {
                    'U_bare_P': float(np.einsum('abcd,ab,cd->', ERI, B_tot, B_tot, optimize=True)),
                    'J_bare_P': float(
                        np.einsum('abcd,ab,cd->', ERI_J, B_up, B_up, optimize=True)
                        + np.einsum('abcd,ab,cd->', ERI_J, B_dn, B_dn, optimize=True)
                    ),
                    'X_bare_P': extras['X'],
                    'mono_bare_P': extras['mono'],
                }
            )
        if self.rank == 0:
            with open(join(outputdir, 'tmp_uj.pkl'), 'wb') as f:
                pickle.dump(payload, f)

    @staticmethod
    def _shell_extras(ERI_bare: np.ndarray, ERI: np.ndarray, d_same: list) -> dict[str, float]:
        """Self-pair term, monopole pair count and bare Slater parameters of the shell.

        Parameters
        ----------
        ERI_bare, ERI : ndarray, shape (n, n, n, n)
            Bare and (possibly monopole-screened) integrals ``(ab|cd)`` of the shell, real harmonics.
        d_same : list of ndarray
            The same-spin blocks ``D^{ss}`` (up, down) of the renormalized density matrix.

        Returns
        -------
        dict
            ``'X'``: the same-spin, same-orbital terms that both numerators contain,
            :math:`\\sum_{s,m} (mm|mm) |D^{ss}_{mm}|^2` (with ``ERI``); the self-free mapping
            removes them. ``'mono'``: :math:`(\\mathrm{Tr}\\, n)^2 - \\sum_{s,m} |D^{ss}_{mm}|^2`,
            the factor of :math:`F^0` in the self-free U numerator. ``'F0'``: the bare monopole,
            the average of ``(aa|bb)``. ``'J_S_bare'``: the bare Slater J,
            :math:`F^0 - \\langle (aa|bb) - (ab|ba) \\rangle_{a \\ne b}` ((F2+F4)/14 for d).
            ``'kappa'``: :math:`\\langle (ab|ba) \\rangle_{a \\ne b} / J_S` (5/7 for d, 3/5 for p),
            which converts the self-free J to the Slater J.
        """
        n = ERI.shape[0]
        diag2 = [np.abs(np.diag(np.asarray(d))) ** 2 for d in d_same]
        self_eri = np.einsum('aaaa->a', ERI)
        X = float(sum(np.sum(self_eri * w) for w in diag2))
        trace = float(sum(np.real(np.trace(np.asarray(d))) for d in d_same))
        mono = trace**2 - float(sum(np.sum(w) for w in diag2))
        u_mm = np.einsum('aabb->ab', ERI_bare)
        k_mm = np.einsum('abba->ab', ERI_bare)
        F0 = float(u_mm.mean())
        J_S = kappa = 0.0
        if n > 1:
            off = ~np.eye(n, dtype=bool)
            J_S = float(F0 - (u_mm[off] - k_mm[off]).mean())
            kappa = float(k_mm[off].mean() / J_S) if abs(J_S) > 1e-14 else 0.0
        return {'X': X, 'mono': mono, 'F0': F0, 'J_S_bare': J_S, 'kappa': kappa}

    @staticmethod
    def _noncollinear_numerators(ERI: np.ndarray, D: np.ndarray) -> dict[str, float]:
        """ACBN0 numerators for a spinor density matrix.

        Parameters
        ----------
        ERI : ndarray, shape (n, n, n, n)
            Real two-electron integrals ``(ab|cd)`` of the Hubbard shell (real harmonics).
        D : ndarray, shape (2, 2, n, n), complex
            Renormalized on-site density matrix ``D[s, t, a, b]`` of the shell, spin blocks
            ``s, t`` (up, down along the quantization axis), in the convention of
            :meth:`ACBN0.Dk`, ``D = rho^T`` with ``rho_{ab} = sum_v N_v c_{av} c_{bv}^*``.

        Returns
        -------
        dict
            ``'U'``: :math:`\\sum_{abcd} (ab|cd)\\, n_{ab} n_{cd}`, with the charge matrix
            :math:`n = D^{\\uparrow\\uparrow} + D^{\\downarrow\\downarrow}`;
            ``'J'``: the Fock exchange of the spinor density matrix,
            :math:`\\mathrm{Re} \\sum_{st} \\sum_{abcd} (ab|cd)\\, D^{st}_{ad} D^{ts}_{cb}`;
            ``'J_like'``: its like-spin part (``s = t``); ``'J_flip'``: the rest.

        Notes
        -----
        For a real, spin-diagonal ``D`` the like-spin part is the collinear
        ``sum (ac|bd) [D^up_ab D^up_cd + D^dn_ab D^dn_cd]`` of :meth:`hartree_energy`.
        With spin-orbit coupling the density matrix in real harmonics is complex: its
        imaginary part carries the orbital moment, and enters the exchange through
        ``-Im D Im D``, which the collinear form (``.real``) drops. The sum over ``s, t``
        keeps the spin off-diagonal blocks, so J does not depend on the spin quantization
        axis. The imaginary part of the charge matrix drops out of the U sum exactly
        (``(ab|cd) = (ba|cd)``).
        """
        D = np.asarray(D, dtype=complex)
        n_tot = (D[0, 0] + D[1, 1]).real
        num_U = float(np.einsum('abcd,ab,cd->', ERI, n_tot, n_tot, optimize=True))
        like = 0.0 + 0.0j
        flip = 0.0 + 0.0j
        for s in range(2):
            for t in range(2):
                term = np.einsum('abcd,ad,cb->', ERI, D[s, t], D[t, s], optimize=True)
                if s == t:
                    like += term
                else:
                    flip += term
        return {
            'U': num_U,
            'J': float((like + flip).real),
            'J_like': float(like.real),
            'J_flip': float(flip.real),
        }


class eACBN0_Hartree(_HartreeKernel):
    """MPI-parallel evaluator of the intersite Hubbard V numerator.

    Companion class to :class:`eACBN0`.  Implements the spin-summed
    Coulomb sum that appears in the numerator of Eq. (8) of

        S.-H. Lee and Y.-W. Son, *First-principles approach with a
        pseudo-hybrid density functional for extended Hubbard
        interactions*, Phys. Rev. Research **2**, 043410 (2020),

    .. math::

        V^{IJ}(R) = \\tfrac{1}{2}\\,\\frac{\\text{num}}{\\text{den}}

    with the numerator

    .. math::

        \\text{num} = \\sum_{\\sigma\\sigma'}\\sum_{ikjl}
            \\Bigl[
                P^{II\\sigma}_{ik}\\, P^{JJ\\sigma'}_{jl}
                - \\delta_{\\sigma\\sigma'}\\,
                  P^{IJ\\sigma}_{il}\\, P^{JI\\sigma}_{jk}
            \\Bigr]\\,(ik|jl).

    The renormalized pair density matrices ``P^{II}``, ``P^{JJ}``,
    ``P^{IJ}(R)``, ``P^{JI}(-R)`` are built by
    :meth:`eACBN0._pair_density_matrices` from the PAOFLOW
    Hamiltonian/overlap dump (Eqs. (4)–(5) of the reference); the
    two-electron integral ``(ik|jl) = ∫∫ φ_i^I(r₁) φ_k^I(r₁) (1/r₁₂)
    φ_j^J(r₂) φ_l^J(r₂) dr₁ dr₂`` is evaluated analytically over
    contracted Cartesian Gaussians by
    :func:`PAOFLOW.utils.pyints.contr_coulomb`.

    The denominator of Eq. (8) is built directly on the driver side in
    :meth:`eACBN0.run_eacbn0_V` from the bare occupation
    matrices ``n^{II}``, ``n^{JJ}``, ``n^{IJ}``, ``n^{JI}`` and combined
    with the numerator returned by this kernel to obtain V in eV.

    Geometry convention
    -------------------
    The basis functions ``gauss_I`` are centred at the home-cell position
    of atom I, while ``gauss_J`` are centred at ``r_J + R*``, where ``R*``
    is the *minimum-image* lattice translation selected by
    :meth:`eACBN0.run_eacbn0_V`.  As a result, indices
    ``i, k`` run over the Gaussians on atom I and ``j, l`` over the
    translated Gaussians on atom J; no further phase factors are required
    inside the kernel.

    Parallelization
    ---------------
    Only the unique 4-tuples ``(i, k, j, l)`` under the 4-fold permutation
    symmetry ``(ik|jl) = (ki|jl) = (ik|lj)`` are enumerated (canonical
    form: ``i ≤ k``, ``j ≤ l``).  Because atoms I and J are distinct,
    the electron-swap symmetry ``(ik|jl) = (jl|ik)`` does *not* apply
    — only 4-fold (not 8-fold) reduction is available.  The unique keys
    are split into ``self.size`` chunks with :func:`numpy.array_split`,
    scattered with ``comm.scatter``, evaluated locally and
    ``allgather``-ed so every rank holds the full ``eri_dict``.  Each
    rank unfolds it into the ``(n_I, n_I, n_J, n_J)`` ``ERI`` tensor and
    contracts via :func:`numpy.einsum` (direct via ``PII_sum``/``PJJ_sum``;
    same-spin exchange via ``P_IJ``/``P_JI``).  The result is replicated
    on every rank, so **no ``MPI.SUM`` reduce is performed** — the pickle
    ``<outputdir>/tmp_v.pkl`` is written from rank 0 only.

    Cost scales as ``n_I² × n_J² × (primitive count)⁴`` inside
    :func:`contr_coulomb`.  For two p-shells (``n_I = n_J = 3``) the
    kernel finishes in a few seconds even at ``-np 1``; for a d–p pair
    (e.g. Mn-3d to O-2p, ``n_I = 5``, ``n_J = 3``) with the full
    multi-zeta Gaussian fits the cost runs into tens of millions of
    Boys-function evaluations and benefits substantially from running
    under ``mpirun -np N`` with ``N`` matching the number of physical
    cores — hence the dedicated ``mpi_hartree`` knob in :class:`ACBN0`,
    which is reused here.

    Input format
    ------------
    The driver writes a pickle file at ``datafile`` (broadcast to all
    ranks in :meth:`__init__`) containing one entry per pair:

    - ``'gauss_I'``, ``'gauss_J'`` — lists of
      :class:`PAOFLOW.utils.pyints.CGBF` contracted Gaussian basis
      functions covering the Hubbard-active shells on atoms I and J,
      with origins in Bohr (J already translated by ``R*``).
    - ``'P_II_up'``, ``'P_II_dn'`` — ``(n_I, n_I)`` complex on-site
      renormalized DMs on atom I, per spin channel.
    - ``'P_JJ_up'``, ``'P_JJ_dn'`` — ``(n_J, n_J)`` complex on-site
      renormalized DMs on atom J, per spin channel.
    - ``'P_IJ_up'``, ``'P_IJ_dn'`` — ``(n_I, n_J)`` complex intersite
      renormalized DMs at displacement ``+R*``.
    - ``'P_JI_up'``, ``'P_JI_dn'`` — ``(n_J, n_I)`` complex intersite
      renormalized DMs at displacement ``-R*``.

    For spin-restricted runs (``nspin == 1``) the driver passes identical
    up/down halves so that the spin pre-factors below reduce to the
    spin-restricted form automatically.

    Output
    ------
    ``<outputdir>/tmp_v.pkl`` (rank 0 only): a dictionary
    ``{'num': complex}`` holding the unnormalized numerator sum (no
    1/2 prefactor — that factor is applied on the driver side together
    with the denominator).

    Spin structure
    --------------
    The bracket ``[direct − exchange]`` inside the four-index sum
    factorises into two pieces:

    - **Direct (Hartree)** — full ``σ × σ'`` double sum, equal to
      ``(P^{II}_up + P^{II}_dn)_{ik} × (P^{JJ}_up + P^{JJ}_dn)_{jl}``.
      Pre-computed once outside the inner loop as ``PII_sum`` /
      ``PJJ_sum``.
    - **Exchange** — same-spin only (``δ_{σσ'}``), summing
      ``P^{IJ}_{σ}_{il} × P^{JI}_{σ}_{jk}`` over ``σ ∈ {up, dn}``.

    Notes
    -----
    The class imports :mod:`mpi4py` at module level, so simply importing it
    in a non-MPI Python process is harmless (it initialises a singleton
    communicator with size 1).  In that mode the kernel runs serially and
    takes the full ``n_I² × n_J²`` cost on a single core.
    """

    def intersite_energy(self, outputdir):
        """Evaluate the numerator of Eq. (8) and pickle the result to
        ``<outputdir>/tmp_v.pkl``."""
        gauss_I = self.data['gauss_I']
        gauss_J = self.data['gauss_J']

        P_II_up = self.data['P_II_up']
        P_II_dn = self.data['P_II_dn']
        P_JJ_up = self.data['P_JJ_up']
        P_JJ_dn = self.data['P_JJ_dn']
        P_IJ_up = self.data['P_IJ_up']
        P_IJ_dn = self.data['P_IJ_dn']
        P_JI_up = self.data['P_JI_up']
        P_JI_dn = self.data['P_JI_dn']

        # Spin-summed prefactors.
        PII_sum = P_II_up + P_II_dn  # (n_I, n_I)
        PJJ_sum = P_JJ_up + P_JJ_dn  # (n_J, n_J)

        n_I = len(gauss_I)
        n_J = len(gauss_J)

        # ----------------------------------------------------------------- #
        # P5: exploit the 4-fold permutation symmetry of (ik|jl) for real   #
        # Cartesian Gaussians.  Because atoms I and J are distinct (and    #
        # the gauss_I / gauss_J basis lists are independent) the           #
        # electron-swap (ik|jl) = (jl|ik) does NOT apply, but               #
        # (ik|jl) = (ki|jl) = (ik|lj) does — giving 4× fewer unique         #
        # integrals.  Canonical form: i <= k, j <= l.                       #
        # ----------------------------------------------------------------- #
        unique_keys = [
            (i, k, j, l)
            for i in range(n_I)
            for k in range(i, n_I)
            for j in range(n_J)
            for l in range(j, n_J)
        ]

        if self.rank == 0:
            chunks = np.array_split(np.asarray(unique_keys, dtype=int), self.size, 0)
        else:
            chunks = None
        my_keys = self.comm.scatter(chunks, root=0)

        # ``contr_coulomb`` of real Cartesian Gaussians returns a real
        # scalar; coerce to ``float`` so the gathered dict and ERI
        # tensor stay real (densities are complex, so contractions will
        # naturally promote to complex without spurious imaginary noise
        # from the integral side).
        if _acbn0_native.available():
            # Batched Rust path: i,k index gauss_I and j,l index gauss_J.
            vals = _acbn0_native.eri_batch_2c(gauss_I, gauss_J, my_keys)
            local_vals = {
                (int(i), int(k), int(j), int(l)): float(v) for (i, k, j, l), v in zip(my_keys, vals)
            }
        else:
            local_vals = {
                (int(i), int(k), int(j), int(l)): float(
                    self.coulomb(gauss_I[i], gauss_I[k], gauss_J[j], gauss_J[l])
                )
                for i, k, j, l in my_keys
            }

        all_local = self.comm.allgather(local_vals)
        eri_dict = {}
        for d_ in all_local:
            eri_dict.update(d_)

        # Unfold to full (n_I, n_I, n_J, n_J) ERI tensor via the 4-fold
        # symmetry.  Cost is n_I^2 * n_J^2 dict lookups — negligible.
        ERI = np.empty((n_I, n_I, n_J, n_J), dtype=float)
        for i in range(n_I):
            for k in range(n_I):
                i1, k1 = (i, k) if i <= k else (k, i)
                for j in range(n_J):
                    for l in range(n_J):
                        j1, l1 = (j, l) if j <= l else (l, j)
                        ERI[i, k, j, l] = eri_dict[(i1, k1, j1, l1)]

        # Direct (Hartree) term: full σ,σ' double sum.
        #   Σ (ik|jl) PII_sum[i,k] PJJ_sum[j,l]
        direct = np.einsum('ikjl,ik,jl->', ERI, PII_sum, PJJ_sum, optimize=True)
        # Exchange term: same-spin only (δ_{σσ'}).
        #   Σ (ik|jl) [P_IJ_up[i,l] P_JI_up[j,k] + (down term)]
        exchange = np.einsum('ikjl,il,jk->', ERI, P_IJ_up, P_JI_up, optimize=True) + np.einsum(
            'ikjl,il,jk->', ERI, P_IJ_dn, P_JI_dn, optimize=True
        )

        tmp = complex(direct - exchange)

        # Contraction already replicated on every rank — write from rank 0
        # without an MPI.SUM reduce (which would over-count by ``self.size``).
        if self.rank == 0:
            with open(join(outputdir, 'tmp_v.pkl'), 'wb') as f:
                pickle.dump({'num': tmp}, f)


class ACBN0:
    def __init__(
        self,
        prefix,
        pthr=0.95,
        workdir='./',
        mpi_qe='',
        nproc=1,
        qe_path='',
        qe_options='',
        mpi_python='',
        python_path='',
        outputdir='./output/',
        projection='ortho-atomic',
        mpi_hartree=None,
        use_local_basis=False,
        basispath=None,
        configuration='standard',
        gaussian_threshold=0.01,
        hubbard_J=False,
        mapping='published',
        screening=None,
        screening_smearing=None,
        rpa_qstep=2,
        rpa_qmax=6.0,
        rpa_intraband='lindhard',
        rpa_local_fields=False,
        rpa_matrix_elements='one_centre',
        screened_shells=None,
        screening_constraint='hubbard',
        bond_U=None,
    ):
        """Initialize the ACBN0 self-consistent U driver.

        A noncollinear template (``noncolin = .true.``, with or without
        ``lspinorb``) is supported with ``use_local_basis=True``: the Hubbard
        shell is rotated from the spinor PAO basis to real harmonics times
        spin and U, J come from the full spinor density matrix
        (:meth:`_run_acbn0_noncollinear`).

        Parameters
        ----------
        hubbard_J : bool, optional
            ``False`` (default): QE receives ``U_eff = U - J`` as ``U`` (the
            Dudarev form, the ACBN0 convention). ``True``: QE receives ``U``
            and ``J`` on separate ``U``/``J`` lines of the HUBBARD card (the
            Liechtenstein form, ``lda_plus_u_kind = 1``), and the
            self-consistent loop converges both.
        mapping : {'published', 'self_free'}, optional
            How the on-site Hartree-Fock energy of the renormalized density
            matrix is split into U and J.

            - ``'published'`` (default): Agapito et al., PRX 5, 011006 (2015),
              Eqs. 12-13. The numerators keep the same-spin, same-orbital
              terms, which the denominators exclude.
            - ``'self_free'``: those terms are removed from both numerators,
              so numerators and denominators count the same pairs (they
              cancel in the energy). J then contains no F0. With
              ``hubbard_J`` QE receives the Slater parameters
              ``U_S = F0_eff`` (the monopole part of U) and
              ``J_S = J / kappa`` (``kappa`` = 5/7 for d, 3/5 for p).
        screening : {None, 'lindhard', 'thomas_fermi', 'rpa'}, optional
            Screening of the monopole F0 (mACBN0, with
            ``mapping='self_free'``). F0 is replaced by
            ``(2/pi) ∫ rho~(q)^2 / eps(q) dq``, with ``rho~`` the form factor of
            the shell density. ``eps`` is Lindhard or Thomas-Fermi, with
            ``lambda^2 = 4 pi N_r(E_F) / Omega``. ``N_r`` is the density of states
            at E_F weighted by the states' weight outside the Hubbard
            manifolds, so the Hubbard shells do not screen themselves.
            ``lambda = 0`` in a gapped system. F2, F4, ... are not screened.
            ``'rpa'``: the static constrained RPA dielectric function of the
            PAO bands, interband transitions included, diagonal in G unless
            ``rpa_local_fields`` (:mod:`PAOFLOW.acbn0_rpa`); needs ``use_local_basis`` with the
            radial tables of ``basispath`` and the full, unshifted nscf grid,
            and also reports U, J with the bare density matrix
            (``U_bare_P``, ``J_bare_P``, ``U_eff_bare_P``).
            Default ``None``: bare Coulomb.
        rpa_qstep : int, optional
            The q mesh of ``'rpa'`` is the nscf grid divided by ``rpa_qstep``
            in each direction (default 2).
        rpa_qmax : float, optional
            Cutoff (bohr⁻¹) of the ``|q + G|`` sum of ``'rpa'`` (default 6).
        rpa_intraband : {'lindhard', 'rpa'}, optional
            ``'lindhard'`` (default): the intraband (n = m) response of ``'rpa'``
            is the Lindhard function of the constrained Fermi-level density of
            states, the interband one comes from the PAO bands. ``'rpa'``: both
            from the PAO bands (their one-centre densities underestimate the
            intraband response of itinerant electrons).
        rpa_local_fields : bool, optional
            ``True``: ``'rpa'`` inverts the full matrix eps_GG'(q) (local fields,
            README section 6 "v2"; :mod:`PAOFLOW.acbn0_rpa`). Default ``False``:
            diagonal in G.
        rpa_matrix_elements : {'one_centre', 'exact'}, optional
            Matrix elements of ``'rpa'``. ``'one_centre'`` (default): the form
            factors of the orbitals of each site, products of orbitals on
            different sites dropped. ``'exact'``: those of the PAO Bloch functions
            themselves, rebuilt on the plane waves of the run
            (:class:`PAOFLOW.acbn0_rpa.PlaneWaveStates`; the cutoffs come from
            ``scf.out``, and the rebuilt orbitals are checked against S(k)). About
            ten times slower; needs a basis built from ``basispath`` alone.
        screened_shells : iterable of str, optional
            Hubbard shells (keys of :meth:`set_hubbard_parameters`) whose monopole
            is screened; the others keep the bare :math:`F^0` of the mapping.
            Default ``None``: every shell, as before. ``['Zn-3d']`` in ZnO screens
            the cation d and leaves the anion p at its unscreened ACBN0 value
            (selective screening: the KS gap follows the anion-p U, the d depth
            the cation-d U). With ``'rpa'`` the shifts of every shell are
            computed and reported (``delta_F0_rpa``); only these are applied.
        screening_constraint : {'hubbard', 'screened'}, optional
            Manifolds of the constraint (the transitions removed from the
            polarisability, and the Hubbard part of the density of states of the
            Thomas-Fermi and Lindhard models): ``'hubbard'`` (default) all
            Hubbard shells, ``'screened'`` the screened ones only (the correlated
            subspace of a constrained RPA for those shells).
        bond_U : float, optional
            Bond U (eV) of a diamond or zinc-blende crystal (sACBN0,
            :meth:`PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0`), seen by
            ``screening='rpa'``: the four occupied sp bands ``nocc-4 .. nocc-1``
            of the PAO spectrum (``nocc`` from the electrons of ``scf.out``, or
            :attr:`bond_nocc`) are lowered by ``bond_U/2`` in the energies of the
            RPA, and the zero is moved to the mid-gap of the shifted bands
            (:func:`PAOFLOW.acbn0_bond.rpa_scissor`). The bond U is the scissor
            ``-U P_B/2`` of the PAO Hamiltonian, so the eigenvectors, the density
            matrices and the QE runs do not see it. Set at every cycle by
            :meth:`optimize_bond_hubbard_U`. Default ``None``: no shift.
        screening_smearing : float, optional
            Width (eV) of the Gaussian that samples the density of states at
            E_F for ``screening``. Default: ``degauss`` of the template, else
            0.1 eV. The nscf grid of a typical ACBN0 run is coarse: below about
            0.2 eV the sampling noise dominates. On FR Fe at 12³, 0.27 eV gives
            lambda 0.72 bohr⁻¹ against 0.69-0.71 on an interpolated 36³ grid.
        use_local_basis : bool, optional
            When ``True`` the Hubbard occupations are obtained from
            PAOFLOW's internal projection onto the local atomic basis
            (:meth:`PAOFLOW.PAOFLOW.PAOFLOW.projections`) instead of from
            ``projwfc.x``.  ``projwfc.x`` is then never run and no
            ``<prefix>.projwfc.in`` template is required.

            With this option PAOFLOW automatically computes and stores the
            true non-orthogonal atomic-orbital overlap
            :math:`S_{\\mu\\nu}(\\mathbf{k})` so that the non-orthogonal
            correction :math:`H \\to S^{1/2} H S^{1/2}` is applied
            correctly and the genuine :math:`S(k)` is written to
            ``kovp.npy``.  Both the on-site ACBN0 U and the intersite
            eACBN0 V therefore work correctly with the internal basis.
            The recommended ``configuration`` for ACBN0/eACBN0 is
            ``'minimal'`` (UPF pseudo-atomic wavefunctions), which matches
            the ``projwfc.x`` projectors most closely and gives the best
            agreement with the reference values.  ``'standard'`` and
            ``'extended'`` are also supported but may yield slightly
            different U/V due to the larger Löwdin-orthogonalized basis.
        basispath : str, optional
            Directory containing the per-element ``<elem>/*.dat`` all-electron
            radial basis files.  Required when ``use_local_basis`` is
            ``True`` and ``configuration`` is ``'standard'`` or
            ``'extended'``.
        configuration : {'minimal', 'standard', 'extended'} or dict, optional
            Projection-basis preset forwarded to
            :meth:`PAOFLOW.PAOFLOW.PAOFLOW.projections` when
            ``use_local_basis`` is ``True``.  ``'minimal'`` uses the UPF
            pseudo-atomic wavefunctions (the closest drop-in replacement
            for ``projwfc.x``); ``'standard'`` / ``'extended'`` augment the
            valence shells with polarization channels built from
            ``basispath``.  A custom ``{element: [shell_labels]}`` dict
            (e.g. ``{'Ga': ['3S', '3P', '4S', '4P', '3D', ...]}``) selects
            an explicit all-electron basis from ``basispath``; this is the
            way to include semicore shells (such as ``3S`` / ``3P``) that
            the preset rules would not add.  The Hubbard manifold is always
            selected by its shell *label* (e.g. ``'3P'``) so that
            polarization shells sharing the same angular momentum are
            excluded.
        projection : {'ortho-atomic', 'atomic'}, optional
            Hubbard projector type written to the QE ``HUBBARD`` card.

            - ``'ortho-atomic'`` (default): Löwdin-orthogonalized atomic
              orbitals.  Matches the QE+U literature standard
              (``hubbard_projectors = 'ortho-atomic'``) and reproduces
              the Lee-Son eACBN0 values (PRR 2, 043410 (2020)).
            - ``'atomic'``: bare atomic orbitals.  Retained for
              reproducing pre-2018 ACBN0 results; typically yields U
              values 20-40% lower than ortho-atomic on the same system.

            The choice must be self-consistent: the same projector type
            is used to build the occupations entering the ACBN0 numerator
            *and* the +U Hamiltonian in QE.
        gaussian_threshold : float, optional
            Residual-norm tolerance for the contracted-Gaussian fit of the
            pseudo-atomic wavefunctions
            (:func:`PAOFLOW.projection.upf_gaussfit.gaussian_fit`).  The
            fit adds Gaussians (up to 5) until the per-shell residual falls
            below this value.  The default ``0.01`` is appropriate for most
            norm-conserving pseudos; harder-to-fit shells (e.g. some ONCV
            sets) may need a looser value such as ``0.05``.
        """
        from os import chdir

        from .inputs.file_io import struct_from_inputfile_QE
        from .projection.upf_gaussfit import gaussian_fit
        from .utils.header import header

        header(style='small')
        print('\nPerforming ACBN0 self-consistent determination of Hubbard U corrections.\n')

        datafilepath = join(outputdir, 'data.pkl')
        with open('compute_hartree.py', 'w') as f:
            f.write('from PAOFLOW.ACBN0 import ACBN0_Hartree\n')
            f.write(f"H = ACBN0_Hartree('{datafilepath}')\n")
            f.write(f"H.hartree_energy('{outputdir}')")

        self.prefix = prefix
        self.pthr = pthr
        self.workdir = workdir
        self.mpi_qe = mpi_qe
        self.nproc = nproc
        self.qpath = qe_path
        self.mpi_python = mpi_python
        self.mpi_hartree = mpi_hartree if mpi_hartree is not None else mpi_python
        self.ppath = python_path
        self.qoption = qe_options
        self.projection = projection
        self.outputdir = outputdir

        self.use_local_basis = bool(use_local_basis)
        self.basispath = basispath
        self.configuration = configuration
        self.gaussian_threshold = float(gaussian_threshold)
        # Per-iteration cache of the PAO basis metadata dumped by the
        # local-basis PAOFLOW driver (populated by ``_load_pao_basis_meta``).
        self._pao_meta = None
        # Whether a converged charge density from a previous ``run_dft``
        # call is available on disk.  When True, the next scf reuses it as
        # its starting potential (``startingpot='file'``) instead of the
        # superposition of atomic densities, so each self-consistent
        # iteration restarts from the previous step's density.
        self._scf_density_available = False

        if self.use_local_basis:
            cfg = self.configuration
            if isinstance(cfg, dict):
                # An explicit {element: [shells]} mapping builds the AE
                # basis and therefore always needs the radial basis files.
                needs_basis = True
                cfg_name = 'custom dict'
            else:
                cfg = (cfg or 'standard').lower()
                needs_basis = cfg in ('standard', 'extended')
                cfg_name = cfg
            if needs_basis and not self.basispath:
                msg = (
                    'use_local_basis with configuration=%r requires '
                    "'basispath' pointing to the per-element radial basis "
                    'files.' % cfg_name
                )
                raise ValueError(msg)

        self.uVals = {}
        self.jVals = {}
        self.hubbard_J = bool(hubbard_J)
        if mapping not in ACBN0_MAPPINGS:
            raise ValueError(f'mapping must be one of {ACBN0_MAPPINGS}, got {mapping!r}')
        if screening not in ACBN0_SCREENINGS:
            raise ValueError(f'screening must be one of {ACBN0_SCREENINGS}, got {screening!r}')
        self.mapping = mapping
        self.screening = screening
        self.screening_smearing = None if screening_smearing is None else float(screening_smearing)
        if rpa_intraband not in ('lindhard', 'rpa'):
            raise ValueError(f"rpa_intraband must be 'lindhard' or 'rpa', got {rpa_intraband!r}")
        if int(rpa_qstep) < 1 or float(rpa_qmax) <= 0.0:
            raise ValueError('rpa_qstep must be >= 1 and rpa_qmax > 0')
        self.rpa_qstep = int(rpa_qstep)
        self.rpa_qmax = float(rpa_qmax)
        self.rpa_intraband = rpa_intraband
        if rpa_local_fields not in (False, True):
            raise ValueError(f'rpa_local_fields must be True or False, got {rpa_local_fields!r}')
        self.rpa_local_fields = bool(rpa_local_fields)
        if rpa_matrix_elements not in ('one_centre', 'exact'):
            raise ValueError(
                f"rpa_matrix_elements must be 'one_centre' or 'exact', got {rpa_matrix_elements!r}"
            )
        self.rpa_matrix_elements = rpa_matrix_elements
        self.screened_shells = None if screened_shells is None else tuple(screened_shells)
        if self.screened_shells is not None and not self.screened_shells:
            raise ValueError('screened_shells must name at least one Hubbard shell (or be None)')
        if screening_constraint not in ('hubbard', 'screened'):
            raise ValueError(
                f"screening_constraint must be 'hubbard' or 'screened', got {screening_constraint!r}"
            )
        self.screening_constraint = screening_constraint
        if bond_U is not None and screening != 'rpa':
            raise ValueError("bond_U shifts the bands of screening='rpa' only")
        self.bond_U = None if bond_U is None else float(bond_U)
        # Occupied bands of the bond scissor; None: half the electrons of scf.out.
        self.bond_nocc = None
        if screening == 'rpa':
            if not self.use_local_basis or not self.basispath:
                raise ValueError(
                    "screening='rpa' needs use_local_basis=True and basispath (the radial tables "
                    'of every PAO orbital)'
                )
            with open('compute_rpa.py', 'w') as f:
                f.write('from PAOFLOW.acbn0_rpa import run_worker\n')
                f.write(
                    f"run_worker('{join(outputdir, 'rpa_in.pkl')}', '{join(outputdir, 'rpa_out.pkl')}')\n"
                )
        # Screening wave vector, densities of states (and RPA diagnostics) of the last run_acbn0 call.
        self.screening_info = {}
        # Monopole shifts (Hartree) of screening='rpa', per Hubbard orbital, of the last run_acbn0 call.
        self._rpa_delta = {}
        # Per-orbital U, J (eV) and diagnostics of the last run_acbn0 call.
        self.last_UJ = {}
        self.vVals = {}
        self.occ_states = {}
        self.occ_values = {}
        self.hubbard_occ = {}
        self.hubbard_tag = 'HUBBARD (' + self.projection + ')'

        chdir(self.workdir)

        # Get structure information
        self.blocks, self.cards = struct_from_inputfile_QE(f'{self.prefix}.scf.in')
        if 'nspin' in self.blocks['system']:
            self.nspin = int(self.blocks['system']['nspin'])
        else:
            self.nspin = 1
        noncolin = str(self.blocks['system'].get('noncolin', '.false.'))
        self.noncolin = noncolin.strip().rstrip(',').strip().lower().strip('.') in ('t', 'true')
        if self.noncolin and not self.use_local_basis:
            raise NotImplementedError(
                'ACBN0 with a noncollinear template needs use_local_basis=True (the projwfc.x '
                'route reads one channel per spin).'
            )
        if self.noncolin and self.screening == 'rpa':
            raise NotImplementedError("screening='rpa' is implemented for collinear templates only")

        # Decide whether PAOFLOW must expand the IBZ wedge to the full BZ.
        # If the nscf was run with nosym=.true. and noinv=.true., QE already
        # wrote the full BZ and no expansion is needed.  Otherwise, ask the
        # symmetry expander to fill the full BZ from the wedge; both Hks
        # and Sks are expanded (see open_grid_wrapper).
        #
        # The nscf step is optional: when ``<prefix>.nscf.in`` is absent the
        # driver runs the scf alone (with whatever bands the scf template
        # requests) and reads the symmetry flags from the scf input instead.
        self._has_nscf = isfile(f'{self.prefix}.nscf.in')
        sym_file = f'{self.prefix}.nscf.in' if self._has_nscf else f'{self.prefix}.scf.in'
        sym_blocks, _ = struct_from_inputfile_QE(sym_file)
        nscf_sys = sym_blocks.get('system', {})

        def _qe_true(v):
            # Accept any QE logical-true shorthand: .true., .t., true, t
            # (with arbitrary case and trailing commas/whitespace).
            return str(v).strip().rstrip(',').strip().lower().strip('.') in (
                't',
                'true',
            )

        nosym = _qe_true(nscf_sys.get('nosym', '.false.'))
        noinv = _qe_true(nscf_sys.get('noinv', '.false.'))
        self.expand_wedge = not (nosym and noinv)
        print(f'ACBN0: nscf nosym={nosym}, noinv={noinv} -> expand_wedge={self.expand_wedge}\n')

        # Generate gaussian fits
        print('Generating gaussian fits for pseudopotential basis states.\n')
        # The ATOMIC_SPECIES card only stores the UPF file name; the
        # directory holding the pseudopotentials is given by ``pseudo_dir``
        # in the &control namelist.  Resolve the full path so the Gaussian
        # fitter can open the file regardless of the current working dir.
        pseudo_dir = self.blocks.get('control', {}).get('pseudo_dir', '')
        pseudo_dir = expanduser(pseudo_dir.strip().strip('"').strip("'"))
        self.basis = {}
        self.basis_labels = {}
        self.uspecies = []
        for s in self.cards['ATOMIC_SPECIES'][1:]:
            ele, _, pp = s.split()
            self.uspecies.append(ele)
            pp_path = pp
            if not isfile(pp_path) and pseudo_dir:
                pp_path = join(pseudo_dir, pp)
            # j_average: a fully relativistic UPF lists every l > 0 shell twice
            # (j = l -/+ 1/2); the two-electron integrals take one radial
            # function per shell, averaged as pw.x does (no effect otherwise).
            atno, basis, labels = gaussian_fit(
                pp_path, threshold=self.gaussian_threshold, j_average=True
            )
            self.basis[ele] = basis
            self.basis_labels[ele] = labels

        # Store U values from input template
        if 'HUBBARD' in self.cards:
            self.hubbard_tag = self.cards['HUBBARD'][0]
            for h in self.cards['HUBBARD'][1:]:
                tokens = h.split()
                kind = tokens[0]
                if kind == 'U':
                    _, sym, uval = tokens
                    self.uVals[sym] = float(uval)

                    ele, occ = sym.split('-')
                    if ele not in self.occ_states:
                        self.occ_states[ele] = []
                    self.occ_states[ele].append(occ)

                elif kind == 'V':
                    # V <label1> <label2> <atom_idx1> <atom_idx2> <value>
                    _, sym1, sym2, idx1, idx2, vval = tokens
                    if int(idx1) == int(idx2) and sym1 == sym2:
                        # On-site U in the V syntax (QE's form for a second manifold in
                        # DFT+U+V): a U of the manifold, written back by hubbard_card.
                        if sym1 not in self.uVals:
                            self.uVals[sym1] = float(vval)
                            ele, occ = sym1.split('-')
                            self.occ_states.setdefault(ele, []).append(occ)
                        continue
                    self.vVals[(sym1, sym2, int(idx1), int(idx2))] = float(vval)

                elif kind == 'J' and self.hubbard_J:
                    _, sym, jval = tokens
                    self.jVals[sym] = float(jval)

                else:
                    # Other HUBBARD entries (J, J0, B, E, ...) are preserved
                    # verbatim via self.hubbard_card() only if added by the
                    # user; not parsed here.
                    pass

            # Store occupations from input template
            nat = len(self.uspecies)
            for s in self.blocks['system']:
                if 'hubbard_occ' in s:
                    i, j = map(int, re.findall(r'\(([^\)]+),([^\)]+)\)', s)[0])
                    if i > nat:
                        msg = f'hubbard_occ index 1 (value:{i}) out of range for {nat} species.'
                        raise ValueError(msg)

                    spec = self.uspecies[i - 1]
                    nstates = len(self.occ_states[spec])
                    if j > nstates:
                        msg = f'hubbard_occ index 2 (value:{j}) out of range, {nstates} states listed for {spec}.'
                        raise ValueError(msg)

                    state = self.occ_states[spec][j - 1]
                    self.occ_values[f'{spec}-{state}'] = float(self.blocks['system'][s])
                    self.hubbard_occ[s] = self.blocks['system'][s]

    def set_hubbard_parameters(self, hubbard):
        htype = type(hubbard)
        if htype in [list, tuple]:
            for h in hubbard:
                ele, occ = h.split('-')
                self.uVals[h] = 0.01
                if ele not in self.occ_states:
                    self.occ_states[ele] = []
                self.occ_states[ele].append(occ)

        elif htype is dict:
            for k, v in hubbard.items():
                self.uVals[k] = 0.01
                if v is None:
                    continue

                try:
                    vtype = type(v)
                    if vtype not in [list, tuple]:
                        self.uVals[k] = float(v)

                    else:
                        if len(v) >= 1 and v[0] is not None:
                            self.uVals[k] = v[0]

                        if len(v) >= 2 and v[1] is not None:
                            ele, occ = k.split('-')
                            if ele not in self.occ_states:
                                self.occ_states[ele] = [occ]

                            elif occ not in self.occ_states[ele]:
                                self.occ_states[ele].append(occ)

                            i = 1 + self.uspecies.index(ele)
                            j = 1 + self.occ_states[ele].index(occ)

                            key = f'hubbard_occ({i},{j})'
                            self.hubbard_occ[key] = float(v[1])

                except Exception as e:
                    print(
                        'Dictionary values should either be the initial U value, or a list/tuple containing (initial U, hubbard occupation).'
                    )
                    raise e

        else:
            msg = 'Input type should be either list or dict.'
            raise TypeError(msg)

    def set_intersite_V_parameters(self, vpairs):
        """Register intersite Hubbard V pairs and their initial values.

        Parameters
        ----------
        vpairs : list, tuple, or dict
            Either an iterable of ``(label1, label2, atom_idx1, atom_idx2,
            V_init)`` tuples, or a dict mapping
            ``(label1, label2, atom_idx1, atom_idx2)`` to ``V_init``.
            ``label*`` follow the QE ``species-orbital`` convention (e.g.
            ``'Ni-3d'``); ``atom_idx*`` are 1-based atom indices as used in
            the QE ``HUBBARD`` card.  ``V_init`` may be ``None``, in which
            case 0.01 eV is used as a seed.
        """
        if isinstance(vpairs, dict):
            items = vpairs.items()
        elif isinstance(vpairs, (list, tuple)):
            items = []
            for entry in vpairs:
                if len(entry) != 5:
                    msg = 'Each V entry must be (label1, label2, atom_idx1, atom_idx2, V_init).'
                    raise ValueError(msg)
                key = (entry[0], entry[1], int(entry[2]), int(entry[3]))
                items.append((key, entry[4]))
        else:
            msg = 'Input type should be either list/tuple of tuples or dict.'
            raise TypeError(msg)

        for key, v_init in items:
            self.vVals[key] = 0.01 if v_init is None else float(v_init)

    def optimize_hubbard_U(self, convergence_threshold=0.01, maxiter=None):
        """Self-consistent U: pw.x, PAOFLOW and ACBN0 until ``max |Delta U| < convergence_threshold``.

        Parameters
        ----------
        convergence_threshold : float, optional
            Threshold (eV) on every U (and J with ``hubbard_J``).
        maxiter : int, optional
            Stop after this many iterations even if not converged. Default ``None``: no limit.

        Returns
        -------
        bool
            Whether the loop converged. :attr:`u_history` keeps, per iteration, the input and output
            U of every shell and the scalar entries of :attr:`last_UJ` (and the :attr:`bond_U` of the
            RPA, if set). :attr:`uVals` holds the output U of the last iteration.
        """
        print('\nBeginning self-consistent loop.\n')
        itr = 0
        converged = False
        self.u_history = []
        while not converged and (maxiter is None or itr < maxiter):
            itr += 1
            print(f'Iteration #{itr}\n')

            self.run_dft(self.prefix, self.uspecies, self.uVals)

            save_prefix = self._save_prefix()
            self.run_paoflow(self.prefix, save_prefix)

            new_U = self.run_acbn0(self.prefix)

            row = {'iteration': itr}
            if getattr(self, 'bond_U', None) is not None:
                row['bond_U'] = self.bond_U
            for k, v in new_U.items():
                info = self.last_UJ.get(k, {})
                row[k] = {'U_in': float(self.uVals[k]), 'U_out': float(v)}
                row[k].update(
                    {n: x for n, x in info.items() if not isinstance(x, (list, dict, np.ndarray))}
                )
            self.u_history.append(row)

            converged = True
            print('\nNew U values:')
            for k, v in new_U.items():
                print(f'  {k} : {v}')
                if converged and np.abs(self.uVals[k] - v) > convergence_threshold:
                    converged = False
            if self.hubbard_J:
                # Liechtenstein form: run_acbn0 returned U; J converges too.
                new_J = {k: self.last_UJ[k]['J_card'] for k in new_U}
                for k, v in new_J.items():
                    print(f'  J {k} : {v}')
                    if np.abs(self.jVals.get(k, 0.0) - v) > convergence_threshold:
                        converged = False
                self.jVals = new_J
            print(flush=True)

            self.uVals = new_U
        return converged

    def _save_prefix(self):
        """``prefix`` of the ``&control`` namelist of the template (the name of the QE save)."""
        return self.blocks['control']['prefix'].strip('"').strip("'")

    def _savedir(self):
        """The QE save folder of the template (``outdir/<prefix>.save``), relative to the working directory."""
        outdir = self.blocks.get('control', {}).get('outdir', '')
        outdir = outdir.strip().strip('"').strip("'")
        savedir = f'{self._save_prefix()}.save'
        return join(outdir, savedir) if outdir else savedir

    @staticmethod
    def _read_nelec(fname):
        """Number of electrons of a ``pw.x`` output."""
        with open(fname) as f:
            for line in f:
                if 'number of electrons' in line:
                    return float(line.split('=')[1].split()[0])
        raise RuntimeError(f'no number of electrons in {fname}')

    def _rpa_bands(self, eig_sets):
        """The band energies handed to the RPA: with :attr:`bond_U` set, those of the bond scissor.

        :func:`PAOFLOW.acbn0_bond.rpa_scissor` with ``nocc`` = :attr:`bond_nocc`, or half the electrons of
        ``scf.out``. Without a bond U, ``eig_sets`` unchanged.
        """
        U = getattr(self, 'bond_U', None)
        if U is None:
            return eig_sets
        from .acbn0_bond import rpa_scissor

        nocc = getattr(self, 'bond_nocc', None)
        if nocc is None:
            nelec = self._read_nelec('scf.out')
            if len(eig_sets) != 1 or abs(nelec / 2 - round(nelec / 2)) > 1e-6:
                raise ValueError(
                    f'bond_U: {nelec:g} electrons in {len(eig_sets)} spin channel(s); set bond_nocc'
                )
            nocc = round(nelec / 2)
        new, info = rpa_scissor(eig_sets, U, nocc)
        e0 = np.asarray(eig_sets[0][0][0], dtype=float)
        lo, hi = max(nocc - 6, 0), min(nocc + 2, e0.size)
        print(
            f'ACBN0 bond scissor in the RPA: -{info["shift"]:.4f} eV on bands {nocc - 4}..{nocc - 1}, '
            f'zero moved by {info["zero"]:+.4f} eV (shifted gap {info["gap"]:.3f} eV); first k, '
            f'bands {lo}..{hi - 1}: ' + ' '.join(f'{x:.3f}' for x in e0[lo:hi]),
            flush=True,
        )
        self.screening_info['bond_scissor'] = dict(info, U=U, nocc=nocc)
        return new

    def optimize_bond_hubbard_U(
        self,
        bond_U=None,
        convergence_threshold=0.02,
        maxiter=15,
        bond_threshold=0.02,
        maxcycles=4,
        kgrid=None,
        nfft=24,
        eps_start=None,
        bond_tol=0.01,
        floor=None,
        midgap='auto',
        ibrav=None,
        nk=801,
        nocc=None,
        k_weights=True,
        bond_basispath=None,
        mpi_bond=None,
        summary='bond_hubbard.json',
    ):
        """sACBN0 of a tetrahedral sp semiconductor: the bond U coupled with the on-site U of the template.

        The on-site U is that of the Hubbard shells of the template or of :meth:`set_hubbard_parameters`,
        typically the semicore d of the cation alone, with ``screening='rpa'``, ``screened_shells`` those
        shells and ``screening_constraint='screened'``; the anion p gets no U, the bond U takes its place. The
        two corrections see each other in one way each:

        - the on-site U comes from the RPA of the PAO bands with the bond scissor (:attr:`bond_U`,
          :meth:`_rpa_bands`): the bond U opens the gap that screens the d;
        - the bond U, ``U_b = (ww|ww) / eps1(0)``, comes from the DFT+U ground state of the on-site U, by
          :meth:`PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0` (PAOFLOW alone on the nscf of that ground state; QE never
          sees the bond U).

        Each cycle runs :meth:`optimize_hubbard_U` at fixed ``U_b`` (until ``convergence_threshold``, at most
        ``maxiter`` iterations), the DFT+U ground state at the converged U (scf and nscf), and the bond loop on
        it in ``bond_<cycle>/`` of the working directory: on the save of that nscf, or on a fresh nscf on a
        ``kgrid`` grid (same template, Hubbard card and charge density; only the k grid changes). The bond loop
        starts from the ``U_b`` of the cycle, after the reference run at ``U_b = 0`` (the on-site U alone). The
        cycles stop when the bond U changes by less than ``bond_threshold``, at most ``maxcycles``.

        Parameters
        ----------
        bond_U : float, optional
            Starting bond U (eV). Default ``None``: a bond loop (cycle 0) on the DFT+U ground state of the
            starting on-site U, from ``eps_start`` or from the eps1(0) of that ground state.
        convergence_threshold, maxiter : float, int, optional
            Of the on-site loop (eV; iterations per cycle).
        bond_threshold, maxcycles : float, int, optional
            Of the outer loop (eV; cycles).
        kgrid : int or tuple of 3 int, optional
            k grid of the nscf of the bond loop (needs ``<prefix>.nscf.in`` with ``K_POINTS automatic``).
            Default ``None``: the nscf of the on-site loop. The bond U needs a denser grid than the RPA of the
            on-site U (18^3 against 8^3 in the sACBN0 semiconductors).
        nfft, eps_start, floor, midgap, ibrav, nk : optional
            Of :meth:`PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0` (``eps_start`` only in cycle 0).
        bond_tol : float, optional
            Convergence threshold (eV) of the bond loop of each cycle (``tol`` of ``bond_acbn0``).
        nocc : int, optional
            Occupied bands of the bond scissor and of the bond loop. Default: half the electrons of
            ``scf.out``.
        k_weights : bool, optional
            ``k_weights`` of the projectability of the bond loop
            (:meth:`PAOFLOW.PAOFLOW.PAOFLOW.projectability`): on an nscf in the irreducible wedge, the
            band count and shift of the full grid (default ``True``); ``False``, the plain mean over the
            stored k points (the sACBN0 campaign). A small effect on the bond U: GaAs, DFT+U_d, 18^3
            wedge, 24 or 25 bands kept and eps1(0) 13.883 or 13.898 with one set of radial tables, the
            same 12.4877 with PAOFLOW's BASIS.
        bond_basispath : str, optional
            Radial tables of the projections of the bond loop (``configuration='extended'``). Default
            ``basispath``. eps1(0) and (ww|ww) depend on them through the diffuse shells of the preset:
            GaAs, DFT+U_d, eps1(0) 13.90 and (ww|ww) 11.65 eV with the tables of the on-site loop of
            the sACBN0 campaign, 12.49 and 11.51 eV with PAOFLOW's BASIS, which that campaign used for
            the bond U (U_b 0.97 against 1.09 eV).
        mpi_bond : str, optional
            Launcher of the bond loop (PAOFLOW under MPI). Default ``mpi_python``.
        summary : str, optional
            JSON report written to the working directory after every cycle.

        Returns
        -------
        dict
            The report: per cycle the input and output bond U, the converged on-site U, its iterations
            (:attr:`u_history`), (ww|ww), the reference run of the bond loop ('d_only', U_b = 0) and its last
            run ('final'); 'converged', 'U_b' and 'U' (the on-site U) at the end. :attr:`bond_U` holds the last
            bond U and :attr:`uVals` the on-site U converged with the bond U before it.
        """
        import json
        import time

        if self.screening != 'rpa':
            raise ValueError(
                "optimize_bond_hubbard_U needs screening='rpa' (the bond U enters the RPA)"
            )
        if self.nspin != 1 or self.noncolin:
            raise NotImplementedError(
                'the bond U is implemented for spin-unpolarized templates only'
            )
        if kgrid is not None and not self._has_nscf:
            raise ValueError(f'kgrid needs the nscf template {self.prefix}.nscf.in')
        self.bond_nocc = None if nocc is None else int(nocc)
        mpi_bond = self.mpi_python if mpi_bond is None else mpi_bond
        bond_args = {'kgrid': kgrid, 'nfft': nfft, 'tol': bond_tol, 'floor': floor, 'midgap': midgap,
                     'ibrav': ibrav, 'nk': nk, 'nocc': self.bond_nocc, 'k_weights': bool(k_weights),
                     'basispath': self.basispath if bond_basispath is None else bond_basispath,
                     'mpi_bond': mpi_bond}  # fmt: skip
        t0 = time.time()
        report = {'prefix': self.prefix, 'shells': list(self.uVals), 'U_b_start': bond_U,
                  'U_start': {k: float(v) for k, v in self.uVals.items()}, 'kgrid': kgrid, 'nfft': nfft,
                  'floor': floor, 'k_weights': bool(k_weights), 'basispath': bond_args['basispath'],
                  'cycles': []}  # fmt: skip

        def write():
            with open(summary, 'w') as f:
                json.dump(report, f, indent=1, default=float)

        def bond_record(loop):
            return {'wwww_eV': loop['wwww_eV'], 'U_b_out': loop['U_sc'],
                    'bond_converged': loop.get('converged'), 'd_only': loop['runs'][0],
                    'final': loop['runs'][-1]}  # fmt: skip

        U_b = None if bond_U is None else float(bond_U)
        if U_b is None:
            print(
                '\nsACBN0 cycle 0: bond loop on the DFT+U ground state of the starting U\n',
                flush=True,
            )
            self.run_dft(self.prefix, self.uspecies, self.uVals)
            loop = self._bond_loop(0, None, eps_start=eps_start, **bond_args)
            report['cycles'].append({'cycle': 0, 'U_b_in': None, 'U': dict(self.uVals),
                                     **bond_record(loop)})  # fmt: skip
            U_b = float(loop['U_sc'])
            report['U_b_start'] = U_b
            write()
        done = False
        for cyc in range(1, maxcycles + 1):
            self.bond_U = U_b
            print(f'\nsACBN0 cycle {cyc}: on-site U with the RPA bond scissor of U_b = {U_b:.4f} eV\n',
                  flush=True)  # fmt: skip
            conv = self.optimize_hubbard_U(convergence_threshold, maxiter=maxiter)
            self.run_dft(self.prefix, self.uspecies, self.uVals)  # ground state at the converged U
            loop = self._bond_loop(cyc, U_b, eps_start=None, **bond_args)
            report['cycles'].append({'cycle': cyc, 'U_b_in': U_b, 'U': dict(self.uVals),
                                     'U_converged': conv, 'U_history': self.u_history,
                                     **bond_record(loop)})  # fmt: skip
            done = abs(loop['U_sc'] - U_b) < bond_threshold
            print(f'sACBN0 cycle {cyc}: U {dict(self.uVals)} ({"converged" if conv else "NOT converged"}, '
                  f'{len(self.u_history)} it); U_b {U_b:.4f} -> {loop["U_sc"]:.4f} eV', flush=True)  # fmt: skip
            U_b = float(loop['U_sc'])
            report.update(converged=done, U_b=U_b, U=dict(self.uVals), wall_s=time.time() - t0)
            write()
            if done:
                break
        self.bond_U = U_b
        report.update(converged=done, U_b=U_b, U=dict(self.uVals), wall_s=time.time() - t0)
        write()
        print(f'\nsACBN0: U_b = {U_b:.4f} eV, U = {dict(self.uVals)} '
              f'({"converged" if done else "NOT converged"})\n', flush=True)  # fmt: skip
        return report

    def _bond_nscf(self, d, kgrid):
        """A fresh nscf of the current DFT+U ground state on a ``kgrid`` grid, in ``d``; returns its save.

        The input is the nscf template with the current Hubbard card, the k grid replaced and ``outdir`` set
        to ``d``; the save starts from the charge density, the Hubbard occupations (``occup.txt``) and the
        pseudopotentials of the save of the working directory.
        """
        import glob
        import shutil
        from os import makedirs
        from os.path import abspath, isabs

        from .inputs.file_io import create_atomic_inputfile, struct_from_inputfile_QE

        k = (int(kgrid),) * 3 if np.isscalar(kgrid) else tuple(int(x) for x in kgrid)
        if len(k) != 3 or min(k) < 1:
            raise ValueError(f'kgrid must be an int or three ints, got {kgrid!r}')
        blocks, cards = struct_from_inputfile_QE(f'{self.prefix}.nscf.in')
        head = cards.get('K_POINTS', [''])[0]
        if 'automatic' not in head.lower():
            raise ValueError(
                f'kgrid needs K_POINTS automatic in {self.prefix}.nscf.in, got {head!r}'
            )
        cards['K_POINTS'] = [head, f'  {k[0]} {k[1]} {k[2]} 0 0 0']
        cards['HUBBARD'] = self.hubbard_card()
        for key, v in self.hubbard_occ.items():
            blocks['system'][key] = v
        ctrl = blocks.setdefault('control', {})
        ctrl['outdir'] = f"'{d}'"
        pdir = expanduser(ctrl.get('pseudo_dir', '').strip('"').strip("'"))
        if pdir and not isabs(pdir):
            ctrl['pseudo_dir'] = f"'{abspath(pdir)}'"
        src = abspath(self._savedir())
        dst = join(d, f'{self._save_prefix()}.save')
        if isdir(dst):
            shutil.rmtree(dst)
        makedirs(dst)
        for name in ('charge-density.dat', 'data-file-schema.xml', 'occup.txt'):
            if isfile(join(src, name)):
                shutil.copy(join(src, name), dst)
        for upf in glob.glob(join(src, '*.upf')) + glob.glob(join(src, '*.UPF')):
            shutil.copy(upf, dst)
        create_atomic_inputfile(join(d, 'nscf'), blocks, cards)
        self.exec_QE('pw.x', 'nscf.in', cwd=d)
        return dst

    def _bond_loop(
        self,
        tag,
        U_start,
        kgrid,
        nfft,
        eps_start,
        tol,
        floor,
        midgap,
        ibrav,
        nk,
        nocc,
        k_weights,
        basispath,
        mpi_bond,
    ):
        """The bond loop of one cycle in ``bond_<tag>/`` (``compute_bond.py`` under ``mpi_bond``); its loop.json."""
        import json
        from os import getcwd, makedirs, sep
        from os.path import abspath

        d = join(getcwd(), f'bond_{tag}')
        makedirs(d, exist_ok=True)
        savedir = self._bond_nscf(d, kgrid) if kgrid is not None else abspath(self._savedir())
        loop = {'U_start': U_start, 'eps_start': eps_start, 'nfft': int(nfft), 'tol': float(tol),
                'floor': floor, 'midgap': midgap, 'ibrav': ibrav, 'nk': int(nk)}  # fmt: skip
        if nocc is not None:
            loop.update(nocc=int(nocc), nsemi=int(nocc) - 4)
        cfg = {'workpath': d, 'savedir': savedir, 'outputdir': 'output', 'configuration': 'extended',
               'basispath': abspath(basispath) + sep, 'pthr': self.pthr, 'k_weights': bool(k_weights),
               'loop': loop}  # fmt: skip
        with open(join(d, 'bond_in.json'), 'w') as f:
            json.dump(cfg, f, indent=1)
        with open(join(d, 'compute_bond.py'), 'w') as f:
            f.write('from PAOFLOW.acbn0_bond import run_bond_worker\n')
            f.write("run_bond_worker('bond_in.json')\n")
        command = f'{mpi_bond} {self._python_exec()} compute_bond.py'
        print(f'Starting Process: {command} > bond.out (in {d})', flush=True)
        with open(join(d, 'bond.out'), 'w') as out:
            subprocess.run([tok for tok in command.split(' ') if tok], stdout=out, stderr=subprocess.STDOUT,
                           check=True, cwd=d)  # fmt: skip
        with open(join(d, 'output', 'loop.json')) as f:
            return json.load(f)

    def exec_QE(self, executable, fname, cwd=None):
        exe = expanduser(join(self.qpath, executable))
        fout = fname.replace('in', 'out')

        command = f'{self.mpi_qe} {exe} {self.qoption}'
        where = f' (in {cwd})' if cwd else ''
        print(
            f'Starting Process: {self.mpi_qe} {exe} {self.qoption} < {fname} > {fout}{where}',
            flush=True,
        )
        base = cwd or ''
        with open(join(base, fname), 'r') as qe_in, open(join(base, fout), 'w') as qe_out:
            subprocess.run(
                [tok for tok in command.split(' ') if tok],
                stdin=qe_in,
                stdout=qe_out,
                stderr=subprocess.STDOUT,
                check=True,
                cwd=cwd,
            )

    def _python_exec(self):
        # ``python_path`` may point either at the directory containing the
        # python interpreter (the historical convention) or directly at the
        # interpreter executable.  Detect the latter so both forms work.
        ppath = expanduser(self.ppath)
        if ppath and isfile(ppath):
            return ppath
        return join(ppath, 'python')

    def exec_PAOFLOW(self):
        python_exec = self._python_exec()
        command = f'{self.mpi_python} {python_exec} acbn0.py'
        print(f'Starting Process: {command} > paoflow.out', flush=True)
        with open('paoflow.out', 'w') as paoflow_out:
            subprocess.run(
                [tok for tok in command.split(' ') if tok],
                stdout=paoflow_out,
                stderr=subprocess.STDOUT,
                check=True,
            )

    #: Smallest |U| (eV) written to the HUBBARD card: QE stops on a Hubbard_U of exactly zero.
    MIN_HUBBARD_VALUE = 1.0e-4

    @classmethod
    def _qe_value(cls, value: float) -> str:
        """Hubbard value as QE text: fixed point, never rounded or floored to zero.

        Parameters
        ----------
        value : float
            U or V in eV.

        Returns
        -------
        str
            ``value`` with six decimals; ``|value|`` below :attr:`MIN_HUBBARD_VALUE`
            (including 0) is replaced by that minimum, with the sign kept (positive for 0).
        """
        value = float(value)
        if abs(value) < cls.MIN_HUBBARD_VALUE:
            value = -cls.MIN_HUBBARD_VALUE if value < 0 else cls.MIN_HUBBARD_VALUE
        return f'{value:.6f}'

    def _manifolds_by_species(self):
        """Hubbard manifolds of each species, in the order of :attr:`uVals`.

        The first manifold of a species is QE's *standard* one, the second its *background*
        one (``Hubbard_n/l`` and ``Hubbard_n2/l2`` of ``card_hubbard``); then come the species
        that carry only V entries, in the order of :attr:`vVals`.
        """
        manifolds = {}
        for k in self.uVals:
            manifolds.setdefault(k.split('-', 1)[0], []).append(k)
        for sym1, sym2, _, _ in self.vVals:
            for sym in (sym1, sym2):
                ele = sym.split('-', 1)[0]
                if sym not in manifolds.setdefault(ele, []):
                    manifolds[ele].append(sym)
        return manifolds

    def _atom_species(self):
        """Species of each atom (1-based order of ``ATOMIC_POSITIONS``), or ``None``."""
        cards = getattr(self, 'cards', None) or {}
        lines = cards.get('ATOMIC_POSITIONS')
        if not lines:
            return None
        return [ln.split()[0] for ln in lines[1:] if len(ln.split()) >= 4]

    def hubbard_card(self):
        """The QE ``HUBBARD`` card of the current U (and V) values.

        In DFT+U+V (any V entry) QE reads the V lines of one ordered atom pair ``(i, j)`` by
        their order of appearance, not by their labels (``card_hubbard`` in
        ``Modules/read_cards.f90``, QE 7.4-7.5): the 1st is standard-standard, the 2nd
        standard-background, the 3rd background-background, the 4th background-standard. A
        ``U`` line becomes the on-site term only for a species with a single ``U`` line: with
        two, the first manifold's U is never applied and the second only when the first is
        nonzero (the test reads ``Hubbard_U`` for ``Hubbard_U2``). So, with V entries:

        - the on-site U of a species with two manifolds is written, for every atom of the
          species, as the three on-site lines ``V a a i i U_a``, ``V a b i i``,
          ``V b b i i U_b``;
        - the intersite lines of each atom pair are written with ``i <= j`` and in the order
          above, a missing lower channel being written with :attr:`MIN_HUBBARD_VALUE` so that
          the count stays aligned.

        Without V entries (DFT+U) the card is unchanged: one ``U`` (and ``J``) line per
        manifold, the second being QE's ``Hubbard_U_back``.
        """
        if len(self.uVals) == 0 and len(self.vVals) == 0:
            msg = (
                'No U or V found. Add them to the template inputfiles or '
                'with set_hubbard_parameters / set_intersite_V_parameters.'
            )
            raise ValueError(msg)

        manifolds = self._manifolds_by_species()
        uv = len(self.vVals) > 0
        multi = {
            e
            for e, m in manifolds.items()
            if uv and len(m) == 2 and all(s in self.uVals for s in m)
        }
        for e, m in manifolds.items():
            if uv and len(m) > 2:
                warnings.warn(
                    f'{e} has {len(m)} Hubbard manifolds: in DFT+U+V the HUBBARD card is written '
                    'as before, and QE may not apply the on-site U of every manifold.',
                    stacklevel=2,
                )
        atoms = self._atom_species() if uv and multi else None
        if uv and multi and atoms is None:
            warnings.warn(
                'No ATOMIC_POSITIONS card: the on-site U of the two-manifold species '
                f'{sorted(multi)} is written as U lines, which QE does not apply in DFT+U+V.',
                stacklevel=2,
            )
            multi = set()

        card = [self.hubbard_tag]
        for k, v in self.uVals.items():
            if k.split('-', 1)[0] in multi:
                if self.hubbard_J and k in self.jVals:
                    warnings.warn(f'J of {k} is not written in DFT+U+V.', stacklevel=2)
                continue
            card.append(f' U {k} {self._qe_value(v)}')
            if self.hubbard_J and k in self.jVals:
                card.append(f' J {k} {self._qe_value(self.jVals[k])}')

        # On-site terms of the two-manifold species, as the first three V lines of (i, i).
        for i, ele in enumerate(atoms or [], start=1):
            if ele not in multi:
                continue
            a, b = manifolds[ele]
            cross = self.vVals.get((a, b, i, i), self.vVals.get((b, a, i, i), 0.0))
            card.append(f' V {a} {a} {i} {i} {self._qe_value(self.uVals[a])}')
            card.append(f' V {a} {b} {i} {i} {self._qe_value(cross)}')
            card.append(f' V {b} {b} {i} {i} {self._qe_value(self.uVals[b])}')

        # Emit each undirected V channel only once.  QE's HUBBARD card
        # check (PW/src/read_cards.f90, card_hubbard) considers two V
        # entries to be the same channel whenever they share the same
        # unordered atom-index pair AND the same unordered (n,l)
        # manifold pair -- because internally the manifold key strips
        # the species prefix.  Concretely:
        #   ``V Ga-4s As-4p 1 2``  and  ``V Ga-4p As-4s 1 2``
        # both reduce to atom-pair {1,2} with manifold-set {4s,4p} and
        # are rejected by QE even though they couple physically
        # different orbital pairs.  We canonicalise on
        #   (frozenset(atom_indices), frozenset(orbital_labels))
        # where ``orbital_labels`` is the manifold name stripped of the
        # species prefix.  When two ACBN0-computed V values collapse
        # to the same canonical channel we emit their *average* (this
        # is a QE limitation, not an ACBN0 one).
        def _orb(sym):
            return sym.split('-', 1)[1] if '-' in sym else sym

        grouped = {}  # canonical -> (representative entry, [values])
        for (sym1, sym2, idx1, idx2), v in self.vVals.items():
            canonical = (
                frozenset((idx1, idx2)),
                frozenset((_orb(sym1), _orb(sym2))),
            )
            if canonical in grouped:
                grouped[canonical][1].append(v)
            else:
                grouped[canonical] = ((sym1, sym2, idx1, idx2), [v])

        # QE's channel of a line: 1 standard-standard, 2 standard-background,
        # 3 background-background, 4 background-standard (first manifold of a
        # species = standard).
        def _ele(sym):
            return sym.split('-', 1)[0]

        def _rank(sym1, sym2):
            std = (sym1 == manifolds[_ele(sym1)][0], sym2 == manifolds[_ele(sym2)][0])
            return {(True, True): 1, (True, False): 2, (False, False): 3, (False, True): 4}[std]

        pairs = {}  # (i, j) with i <= j -> {rank: [sym1, sym2, [values]]}
        for (sym1, sym2, idx1, idx2), vals in grouped.values():
            if idx1 == idx2 and _ele(sym1) in multi:
                continue  # on-site: written above
            if idx1 > idx2:
                sym1, sym2, idx1, idx2 = sym2, sym1, idx2, idx1
            lines = pairs.setdefault((idx1, idx2), {})
            rank = _rank(sym1, sym2)
            if rank == 4 and 2 not in lines and _ele(sym1) == _ele(sym2):
                # Homonuclear pair: the merged s-p / p-s channel is standard-background.
                sym1, sym2, rank = sym2, sym1, 2
            if rank in lines:
                lines[rank][2].extend(vals)
            else:
                lines[rank] = [sym1, sym2, list(vals)]
        for (idx1, idx2), lines in pairs.items():
            ele1, ele2 = _ele(next(iter(lines.values()))[0]), _ele(next(iter(lines.values()))[1])
            m1, m2 = manifolds[ele1], manifolds[ele2]
            filler = {1: (m1[0], m2[0]), 2: (m1[0], m2[1] if len(m2) > 1 else None),
                      3: (m1[1] if len(m1) > 1 else None, m2[1] if len(m2) > 1 else None)}  # fmt: skip
            for rank in range(1, max(lines) + 1):
                if rank in lines:
                    sym1, sym2, vals = lines[rank]
                    v_emit = sum(vals) / len(vals)
                elif None not in filler.get(rank, (None,)):
                    (sym1, sym2), v_emit = filler[rank], 0.0
                else:
                    continue  # no such channel: QE stops on the misaligned line
                card.append(f' V {sym1} {sym2} {idx1} {idx2} {self._qe_value(v_emit)}')

        return card

    def run_dft(self, prefix, species, uVals):
        from .inputs.file_io import create_atomic_inputfile, struct_from_inputfile_QE

        blocks, cards = struct_from_inputfile_QE(f'{prefix}.scf.in')
        cards['HUBBARD'] = self.hubbard_card()
        for k, v in self.hubbard_occ.items():
            blocks['system'][k] = v
        # Restart the scf from the charge density converged in the
        # previous iteration.  Across the self-consistent U/U+V loop the
        # only thing that changes between successive scf runs is the
        # (small) update to the Hubbard parameters, so the previous
        # density is an excellent starting guess and dramatically cuts
        # the number of scf steps.  The first run has no density on disk
        # and therefore starts from the atomic superposition.
        if self._scf_density_available:
            blocks.setdefault('electrons', {})
            blocks['electrons']['startingpot'] = "'file'"
        create_atomic_inputfile('scf', blocks, cards)

        blocks, cards = (
            struct_from_inputfile_QE(f'{prefix}.nscf.in') if self._has_nscf else (None, None)
        )
        if self._has_nscf:
            cards['HUBBARD'] = self.hubbard_card()
            for k, v in self.hubbard_occ.items():
                blocks['system'][k] = v
            create_atomic_inputfile('nscf', blocks, cards)

        if self.use_local_basis:
            # The local-basis projection (PAOFLOW.projections) replaces
            # projwfc.x entirely, so no <prefix>.projwfc.in is read and
            # projwfc.x is never launched.
            executables = {'scf': 'pw.x', 'nscf': 'pw.x'}
            calcs = ['scf', 'nscf'] if self._has_nscf else ['scf']
        else:
            blocks, cards = struct_from_inputfile_QE(f'{prefix}.projwfc.in')
            create_atomic_inputfile('projwfc', blocks, cards)

            executables = {'scf': 'pw.x', 'nscf': 'pw.x', 'projwfc': 'projwfc.x -nd 1'}
            calcs = ['scf', 'nscf', 'projwfc'] if self._has_nscf else ['scf', 'projwfc']
        for c in calcs:
            self.exec_QE(executables[c], f'{c}.in')

        # The scf has now written a converged charge density to
        # ``outdir/<prefix>.save``; subsequent iterations can reuse it.
        self._scf_density_available = True

    def run_paoflow(self, prefix, save_prefix):
        from .inputs.file_io import create_acbn0_inputfile

        fstr = f'{prefix}_PAO_bands' + '{}.in'
        calcs = []
        if self.nspin == 1:
            calcs.append(fstr.format(''))
        else:
            calcs.append(fstr.format('_up'))
            calcs.append(fstr.format('_down'))

        # QE writes the wavefunction save folder to ``outdir/<prefix>.save``.
        # PAOFLOW resolves ``savedir`` relative to its workpath ("./"), so the
        # QE ``outdir`` (if any) must be folded into the save path, otherwise
        # PAOFLOW would look for ``<prefix>.save`` in the run directory.
        outdir = self.blocks.get('control', {}).get('outdir', '')
        outdir = outdir.strip().strip('"').strip("'")
        savedir = f'{save_prefix}.save'
        if outdir:
            savedir = join(outdir, savedir)

        create_acbn0_inputfile(
            savedir,
            self.pthr,
            self.outputdir,
            expand_wedge=self.expand_wedge,
            use_local_basis=self.use_local_basis,
            basispath=self.basispath,
            configuration=self.configuration,
        )
        self.exec_PAOFLOW()

    def read_cell_atoms(self, fname):
        lines = None
        with open(fname, 'r') as f:
            lines = f.readlines()

        il = 0
        while 'lattice parameter' not in lines[il]:
            il += 1
        alat = float(lines[il].split()[4])

        while 'number of atoms/cell' not in lines[il]:
            il += 1
        nat = int(lines[il].split()[4])

        while 'crystal axes:' not in lines[il]:
            il += 1
        il += 1
        lattice = np.array([[float(v) for v in lines[il + i].split()[3:6]] for i in range(3)])

        while 'site n.' not in lines[il]:
            il += 1
        il += 1
        # species = []
        positions = np.empty((nat, 3), dtype=float)
        for i in range(nat):
            ls = lines[il + i].split()
            # species.append(ls[1])
            positions[i, :] = np.array([float(v) for v in ls[6:9]])

        lattice *= alat
        positions *= alat
        return lattice, positions

    def hubbard_orbital(self, ele):
        orb = ele[-1]
        orbitals = {'s': 0, 'p': 1, 'd': 2}

        if orb in orbitals:
            return orbitals[orb]

        else:
            raise Exception(f'Element {ele} has no defined Hubbard orbital')

    @staticmethod
    def _acbn0_denominator(nlm_up, nlm_dn):
        """Compute the U and J denominators of Agapito PRX 5, 011006 (2015),
        Eqs. (10–11), for arbitrary spin polarization.

        For ``nspin == 1`` pass ``nlm_dn = nlm_up``: ``Nbb == Naa`` and the
        result reduces to ``den_U = 2*(Naa + Nab)`` and ``den_J = 2*Naa``.
        """
        Naa = Nbb = 0.0
        Nab = 0.0
        n = nlm_up.shape[0]
        for i1 in range(n):
            for i2 in range(n):
                Nab += nlm_up[i1] * nlm_dn[i2]
                if i1 != i2:
                    Naa += nlm_up[i1] * nlm_up[i2]
                    Nbb += nlm_dn[i1] * nlm_dn[i2]
        den_U = Naa.real + Nbb.real + 2 * Nab.real
        den_J = Naa.real + Nbb.real
        return den_U, den_J

    def _projwfc_hubbard_manifolds(
        self, state_lines: list[str]
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Build the Hubbard manifolds from ``projwfc.x`` ``state #`` lines.

        Returns a dict mapping each Hubbard orbital key to
        ``(basis_dm, basis_2e)`` PAO-index arrays, where ``basis_dm`` is the
        density-matrix manifold (all atoms of the species, matching L) and
        ``basis_2e`` is the single representative shell used for the
        two-electron integrals: the shell on the first atom of the species,
        selected by the atom index of the ``state #`` lines.

        Selection is label-aware: the projwfc ``wfc N`` index is mapped to
        the pseudo's N-th ``PP_PSWFC`` shell label (via
        :attr:`self.basis_labels`) so that a semicore shell of the same L as
        the Hubbard valence shell (e.g. Mg ``2s`` alongside the ``3s``
        valence) is excluded.  Without this filter the first (semicore)
        shell would be picked, giving an unphysically large U.
        """
        manifolds = {}
        for orb in self.uVals:
            ostates = []
            ustates = []
            atom_of_state = {}
            species_label = orb.split('-')[0]
            horb = self.hubbard_orbital(orb)
            shell_label = self._shell_label(orb)
            labels = self.basis_labels.get(species_label)
            for n, sl in enumerate(state_lines):
                mat = re.search(
                    r'atom\s+(\d+)\s*\(\s*(\S+)\s*\)\s*,\s*wfc\s+(\d+)\s*\(\s*l\s*=\s*(\d+)',
                    sl,
                )
                if mat is None:
                    continue
                atom_idx = int(mat.group(1))
                oele = mat.group(2).strip()
                wfc_idx = int(mat.group(3))
                oL = int(mat.group(4))
                if oL != horb:
                    continue
                # Map wfc index -> pseudo shell label and keep only the
                # Hubbard valence shell, excluding same-L semicore shells.
                if labels is not None and 0 <= wfc_idx - 1 < len(labels):
                    if labels[wfc_idx - 1].upper() != shell_label:
                        continue
                if species_label in oele:
                    ostates.append(n)
                    if species_label == oele:
                        ustates.append(n)
                        atom_of_state[n] = atom_idx
            if not ustates:
                raise RuntimeError(
                    f'No projwfc states matched Hubbard manifold {orb!r} '
                    f'(species {species_label!r}, shell {shell_label!r}).'
                )
            first_atom = atom_of_state[ustates[0]]
            sstates = [state for state in ustates if atom_of_state[state] == first_atom]
            manifolds[orb] = (np.array(ostates), np.array(sstates))
        return manifolds

    def _load_pao_basis_meta(self):
        """Read the per-orbital PAO metadata dumped by the local-basis
        projection driver (``<outputdir>/pao_basis.dat``).

        Returns a list of dicts (sorted by PAO index) with keys
        ``index`` (0-based PAO index), ``atom`` (1-based atom index),
        ``elem`` (species label), ``l``, ``m`` and ``label`` (shell label,
        e.g. ``'3P'``).
        """
        if self._pao_meta is not None:
            return self._pao_meta
        path = join(self.outputdir, 'pao_basis.dat')
        meta = []
        with open(path, 'r') as f:
            for line in f:
                parts = line.split()
                if len(parts) < 6:
                    continue
                meta.append(
                    {
                        'index': int(parts[0]),
                        'atom': int(parts[1]),
                        'elem': parts[2],
                        'l': int(parts[3]),
                        'm': int(parts[4]),
                        'label': parts[5],
                        # spinor record label (fully relativistic basis); absent in old dumps
                        'jm': int(parts[6]) if len(parts) > 6 else None,
                    }
                )
        meta.sort(key=lambda d: d['index'])
        self._pao_meta = meta
        return meta

    @staticmethod
    def _shell_label(orb):
        """Return the upper-case shell label of a Hubbard orbital key.

        ``'Si-3p' -> '3P'``, ``'Fe-3d' -> '3D'``.
        """
        return orb.split('-')[1].upper()

    def _local_hubbard_manifolds(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Build the Hubbard manifolds from the local-basis PAO metadata.

        Selection is by shell *label* (not merely by angular momentum), so
        polarization shells that share the Hubbard L (e.g. ``4P`` alongside
        the ``3P`` valence shell in the ``standard`` basis) are excluded.

        Returns
        -------
        dict
            Maps each Hubbard orbital key to ``(basis_dm, basis_2e)`` PAO-index
            arrays: ``basis_dm`` is the shell on every atom of the species,
            ``basis_2e`` the shell on the first atom of the species.

        Notes
        -----
        The site of ``basis_2e`` is chosen by the ``atom`` column of
        ``pao_basis.dat``. Selecting the first contiguous run of PAO indices
        instead (the rule before November 2026) merged two atoms of the species
        whenever their Hubbard shells were adjacent in the PAO list.
        """
        meta = self._load_pao_basis_meta()
        manifolds = {}
        for orb in self.uVals:
            species_label = orb.split('-')[0]
            horb = self.hubbard_orbital(orb)
            shell_label = self._shell_label(orb)

            ostates = []
            ustates = []
            atom_of_state = {}
            for e in meta:
                if e['l'] != horb or e['label'].upper() != shell_label:
                    continue
                if species_label in e['elem']:
                    ostates.append(e['index'])
                    if species_label == e['elem']:
                        ustates.append(e['index'])
                        atom_of_state[e['index']] = e['atom']
            if not ustates:
                raise RuntimeError(
                    f'No PAO orbitals matched Hubbard manifold {orb!r} '
                    f'(species {species_label!r}, shell {shell_label!r}) in '
                    f'{join(self.outputdir, "pao_basis.dat")}.'
                )
            first_atom = atom_of_state[ustates[0]]
            sstates = [state for state in ustates if atom_of_state[state] == first_atom]
            manifolds[orb] = (np.array(ostates), np.array(sstates))
        return manifolds

    def _local_gauss_basis(self, nawf, coords):
        """Build a length-``nawf`` Gaussian-basis list aligned with the PAO
        ordering of the local-basis Hamiltonian.

        Only the Hubbard valence-shell positions are populated with the
        UPF-derived contracted Gaussians (the only entries indexed by the
        two-electron / density-matrix code); all other positions hold an
        inert placeholder so that index access remains valid.
        """
        from collections import defaultdict

        from .utils.pyints import CGBF

        meta = self._load_pao_basis_meta()
        placeholder = CGBF(np.zeros(3), 'X')
        placeholder.pnorms.append(1.0)
        placeholder.pexps.append(1.0)
        placeholder.pcoefs.append(1.0)
        placeholder.powers.append((0, 0, 0))

        gauss_basis = [placeholder] * nawf
        for orb in self.uVals:
            species_label = orb.split('-')[0]
            horb = self.hubbard_orbital(orb)
            shell_label = self._shell_label(orb)

            by_atom = defaultdict(list)
            for e in meta:
                if e['l'] != horb or e['label'].upper() != shell_label:
                    continue
                if species_label == e['elem']:
                    by_atom[e['atom']].append(e)

            for atom_idx, entries in by_atom.items():
                entries.sort(key=lambda d: d['index'])
                pos = coords[atom_idx - 1]
                gs = self._atom_shell_gaussians(species_label, pos, horb, shell_label)
                if len(gs) != len(entries):
                    raise RuntimeError(
                        f'Gaussian shell mismatch for {orb!r} on atom '
                        f'{atom_idx}: {len(gs)} Gaussians vs {len(entries)} '
                        f'PAO orbitals. The UPF must provide exactly one '
                        f'l={horb} shell labelled {shell_label!r} for '
                        f'species {species_label!r}.'
                    )
                for e, bf in zip(entries, gs):
                    gauss_basis[e['index']] = bf
        return gauss_basis

    def _atom_shell_gaussians(self, ele, pos_angstrom, L, shell_label=None):
        """Build the CGBFs of the ``(ele, L)`` shell centred at
        ``pos_angstrom`` (Cartesian Ångström).  Returns a list with one
        CGBF per magnetic component (``2L+1`` Gaussians).

        When ``shell_label`` is given (e.g. ``'2S'``) only the UPF
        pseudo-wavefunction carrying that label is used.  This is required
        for pseudopotentials that include semicore states of the same
        angular momentum as the Hubbard valence shell (e.g. Li ``1s`` +
        ``2s``), where selecting purely by ``L`` would return more Gaussian
        shells than the single label-selected PAO valence orbital.
        """
        from .utils.pyints import CGBF

        gauss = []
        origin_bohr = np.asarray(pos_angstrom) * ANGS_TO_BOHR
        labels = self.basis_labels.get(ele)
        wanted = None if shell_label is None else shell_label.upper()
        for ishell, shell in enumerate(self.basis[ele]):
            if wanted is not None and labels is not None:
                if labels[ishell].upper() != wanted:
                    continue
            for subshell in shell:
                lx, ly, lz, _, _ = subshell[0]
                if lx + ly + lz != L:
                    continue
                bf = CGBF(origin_bohr, ele)
                for lx, ly, lz, coeff, zeta in subshell:
                    bf.pnorms.append(1.0)
                    bf.pexps.append(zeta)
                    bf.pcoefs.append(coeff)
                    bf.powers.append((lx, ly, lz))
                gauss.append(bf)
        return gauss

    def run_acbn0(self, prefix):
        BOHR_RADIUS_ANGS = 0.529177e0

        lattice, coords = self.read_cell_atoms('scf.out')
        volume_bohr3 = abs(float(np.linalg.det(lattice)))
        lattice_bohr, coords_bohr = lattice.copy(), coords.copy()
        lattice *= BOHR_RADIUS_ANGS
        coords *= BOHR_RADIUS_ANGS
        nspin = self.nspin

        if self.noncolin:
            return self._run_acbn0_noncollinear(coords, volume_bohr3)

        kpnts, kwght, Sks, Hks_up, Hks_dw = self.read_ham_data(nspin)

        if self.use_local_basis:
            # Local-basis path: the Hubbard manifolds and the index-aligned
            # Gaussian basis are derived from the PAO metadata dumped by the
            # projection driver (pao_basis.dat) rather than from projwfc.out.
            manifolds = self._local_hubbard_manifolds()
            gauss_basis = self._local_gauss_basis(Hks_up.shape[0], coords)
        else:
            sind = 0
            state_lines = open('projwfc.out', 'r').readlines()
            while 'state #' not in state_lines[sind]:
                sind += 1
            send = sind
            while 'state #' in state_lines[send]:
                send += 1
            state_lines = state_lines[sind:send]

            species = []
            # for s in list(set(species)):
            for k, v in self.uVals.items():
                species_label = k.split('-')[0]
                species.append(species_label)

            gauss_basis = self.getbasis(self.basis, species, lattice, coords)
            manifolds = self._projwfc_hubbard_manifolds(state_lines)

        uVals = {}

        # Cache the per-k generalized eigendecomposition once per spin
        # channel; reused across every Hubbard orbital below so we don't
        # re-diagonalize H(k), S(k) for each species.
        eigvec_up = self._eigh_all_k(Hks_up, Sks)
        eigvec_dn = self._eigh_all_k(Hks_dw, Sks) if nspin == 2 else None

        spin_sets = [eigvec_up] if nspin == 1 else [eigvec_up, eigvec_dn]
        if self.screening is not None:
            hub_idx = np.unique(
                np.concatenate([manifolds[o][0] for o in self._constraint_shells(self.uVals)])
            )
            self._screening_length(
                spin_sets, Sks, kwght, hub_idx, 2.0 if nspin == 1 else 1.0, volume_bohr3
            )
        if self.screening == 'rpa':
            self._rpa_screening(
                spin_sets,
                Sks,
                kpnts,
                hub_idx,
                {o: [gauss_basis[i] for i in manifolds[o][1]] for o in self.uVals},
                lattice_bohr,
                coords_bohr,
                volume_bohr3,
            )
            # bare density matrices of the U-with-bare-P diagnostic (the same for every shell)
            bare_up = self.DR(self._bare_density(eigvec_up), kwght)
            bare_dm = (
                bare_up,
                bare_up if nspin == 1 else self.DR(self._bare_density(eigvec_dn), kwght),
            )

        for orb, v in self.uVals.items():
            basis_dm, basis_2e = manifolds[orb]

            dk, nlm = self.Dk(basis_dm, basis_2e, Hks_up, Sks, eigvec_cache=eigvec_up)
            nlm = self.Nmm(nlm, Hks_up, kwght)

            if nspin == 1:
                dk_dn = None
                nlmd = nlm
            else:
                dk_dn, nlmd = self.Dk(basis_dm, basis_2e, Hks_dw, Sks, eigvec_cache=eigvec_dn)
                nlmd = self.Nmm(nlmd, Hks_dw, kwght)

            den_U, den_J = self._acbn0_denominator(nlm, nlmd)

            DR_up = self.DR(dk, kwght)

            DR_dn = DR_up
            if nspin == 2:
                DR_dn = self.DR(dk_dn, kwght)

            delta_F0, F0_radial = self._monopole_shift([gauss_basis[i] for i in basis_2e], orb)
            data = {
                'DR_up': DR_up,
                'DR_dn': DR_dn,
                'basis': gauss_basis,
                'basis_2e': basis_2e,
                'delta_F0': delta_F0,
            }
            if self.screening == 'rpa':
                data['DR_up_bare'], data['DR_dn_bare'] = bare_dm
            uj = self._hartree_numerators(data)
            info = self._map_UJ(uj, den_U, den_J, delta_F0, F0_radial)
            if self.screening is not None:
                info['screened'] = self._is_screened(orb)
            if self.screening == 'rpa':
                info['F0_rpa_discrete'] = self.HARTREE_TO_EV * self._rpa_result['F0_discrete'][orb]
                info['delta_F0_rpa'] = self.HARTREE_TO_EV * self._rpa_delta[orb]
            self.last_UJ[orb] = info
            self._write_UJ(orb, info)
            uVals[orb] = self._card_value(info)

        return uVals

    @staticmethod
    def _bare_density(eig_cache: list) -> np.ndarray:
        """``D(k) = sum_occ c^* c^T`` per k (the convention of :meth:`Dk`) without the renormalization.

        Parameters
        ----------
        eig_cache : list of (eig, vec)
            :meth:`_eigh_all_k` (eV, E_F = 0; occupied: ``eig <= 0``).

        Returns
        -------
        ndarray, shape (nbasis, nbasis, nk), complex
        """
        nb = eig_cache[0][1].shape[0]
        D_k = np.zeros((nb, nb, len(eig_cache)), dtype=complex)
        for ik, (eig, vec) in enumerate(eig_cache):
            occ = vec[:, eig <= 0.0]
            D_k[:, :, ik] = np.conj(occ) @ occ.T
        return D_k

    @staticmethod
    def _read_alat(fname: str) -> float:
        """Lattice parameter (bohr) of a ``pw.x`` output."""
        with open(fname) as f:
            for line in f:
                if 'lattice parameter (alat)' in line:
                    return float(line.split()[4])
        raise RuntimeError(f'no lattice parameter in {fname}')

    @staticmethod
    def _read_cutoffs(fname: str) -> tuple[float, float]:
        """Wave-function and charge-density cutoffs (Ry) of a ``pw.x`` output."""
        ecutwfc = ecutrho = None
        with open(fname) as f:
            for line in f:
                if 'kinetic-energy cutoff' in line:
                    ecutwfc = float(line.split('=')[1].split()[0])
                elif 'charge density cutoff' in line:
                    ecutrho = float(line.split('=')[1].split()[0])
        if ecutwfc is None or ecutrho is None:
            raise RuntimeError(f'no cutoffs in {fname}')
        return ecutwfc, ecutrho

    def _rpa_screening(
        self,
        eig_sets: list,
        Sks: np.ndarray,
        kpnts: np.ndarray,
        hub_idx: np.ndarray,
        shells: dict,
        lattice_bohr: np.ndarray,
        coords_bohr: np.ndarray,
        volume_bohr3: float,
    ) -> dict:
        """Monopole shifts of ``screening='rpa'`` (:func:`PAOFLOW.acbn0_rpa.evaluate`).

        Builds the input of the worker (band energies, Löwdin coefficients :math:`S^{1/2}c`, the
        crystal coordinates of the grid, the PAO metadata and the radial densities of the Hubbard
        shells), runs ``compute_rpa.py`` under ``mpi_hartree`` and stores the shifts per
        Hubbard orbital (:attr:`_rpa_delta`). :attr:`screening_info` keeps the Thomas-Fermi
        entries of :meth:`_screening_length` (``'lambda'`` becomes ``'lambda_tf'``) and adds the
        constrained :math:`\\lambda_c` (``'lambda'``), ``'eps_inf'``, ``'q_c'``, ``'q_min'``,
        ``'n_q'``, ``'n_G'`` and ``'singular_weight'``.

        Parameters
        ----------
        eig_sets : list
            One :meth:`_eigh_all_k` result per spin channel (with :attr:`bond_U`, shifted by
            :meth:`_rpa_bands` first).
        Sks : ndarray, shape (n, n, nk)
        kpnts : ndarray, shape (nk, 3)
            ``k.txt``: Cartesian, units of :math:`2\\pi/a`.
        hub_idx : ndarray
            PAO indices of all Hubbard manifolds (the constraint).
        shells : dict
            ``orb -> list of CGBF`` of the shell on the first atom of the species.
        lattice_bohr, coords_bohr : ndarray
            Rows :math:`\\mathbf a_i` and atomic positions (bohr).
        volume_bohr3 : float
        """
        eig_sets = self._rpa_bands(eig_sets)
        alat = self._read_alat('scf.out')
        kcrys = np.asarray(kpnts, dtype=float) @ np.asarray(lattice_bohr).T / alat
        sqrt_s = []
        for ik in range(Sks.shape[2]):
            w, v = np.linalg.eigh(Sks[:, :, ik])
            sqrt_s.append((v * np.sqrt(np.maximum(w, 0.0))) @ np.conj(v).T)
        eigs, cts = [], []
        for cache in eig_sets:
            eigs.append(np.array([eig for eig, _ in cache]))
            cts.append(np.array([sqrt_s[ik] @ vec for ik, (_, vec) in enumerate(cache)]))
        meta = self._load_pao_basis_meta()
        r = self._RADIAL_GRID
        data = {
            'eig': eigs,
            'ct': cts,
            'kcrys': kcrys,
            'lattice': np.asarray(lattice_bohr, dtype=float),
            'positions': np.asarray(coords_bohr, dtype=float),
            'orbitals': [
                (m['index'], m['atom'], m['elem'], m['l'], m['m'], m['label']) for m in meta
            ],
            'basispath': self.basispath,
            'hub_idx': np.asarray(hub_idx, dtype=int),
            'sigma_eV': self._screening_sigma(),
            'g_s': 2.0 if len(eig_sets) == 1 else 1.0,
            'volume': float(volume_bohr3),
            'shells': {orb: (r, shell_radial_density(g, r)) for orb, g in shells.items()},
            'qstep': self.rpa_qstep,
            'qmax': self.rpa_qmax,
            'intraband': self.rpa_intraband,
            'local_fields': self.rpa_local_fields,
            'matrix_elements': getattr(self, 'rpa_matrix_elements', 'one_centre'),
        }
        if data['matrix_elements'] == 'exact':
            data['ecutwfc'], data['ecutrho'] = self._read_cutoffs('scf.out')
            data['overlap'] = np.ascontiguousarray(np.moveaxis(np.asarray(Sks), 2, 0))
        with open(join(self.outputdir, 'rpa_in.pkl'), 'wb') as f:
            pickle.dump(data, f)
        command = f'{self.mpi_hartree} {self._python_exec()} compute_rpa.py'
        subprocess.run([tok for tok in command.split(' ') if tok], check=True)
        with open(join(self.outputdir, 'rpa_out.pkl'), 'rb') as f:
            result = pickle.load(f)
        self._rpa_result = result
        self._rpa_delta = dict(result['delta_F0'])
        info = dict(self.screening_info)
        info['lambda_tf'] = info.pop('lambda', 0.0)
        info.update(
            {
                'lambda': result['lambda_c'],
                'k_F': np.pi * result['lambda_c'] ** 2 / 4.0,
                'eps_inf': result['eps_inf'],
                'q_c': result['q_c'],
                'q_min': result['q_min'],
                'n_q': result['n_q'],
                'n_G': result['n_G'],
                'singular_weight': result['singular_weight'],
                'intraband': result['intraband'],
                'local_fields': result.get('local_fields', False),
                'eps_q_min': result.get('eps_q_min'),
                'matrix_elements': result.get('matrix_elements', 'one_centre'),
                'eps_inf_velocity_one_centre': result.get('eps_inf_velocity_one_centre'),
                'overlap_deviation': result.get('overlap_deviation'),
                'eps_inf_fd': result['eps_inf_fd'],
                'head': result['head'],
                'shift_eV': result['shift_eV'],
                'gap_reference_eV': result['gap_reference_eV'],
            }
        )
        self.screening_info = info
        print(
            f'ACBN0 screening (rpa, intraband {result["intraband"]}, local fields '
            f'{result.get("local_fields", False)}, matrix elements '
            f'{result.get("matrix_elements", "one_centre")}): lambda_c '
            f'{result["lambda_c"]:.4f} bohr^-1, eps_inf {result["eps_inf"]:.3f}, '
            + ', '.join(f'dF0 {o} {HARTREE_TO_EV * d:.3f} eV' for o, d in self._rpa_delta.items()),
            flush=True,
        )
        return info

    def _map_UJ(
        self,
        uj: dict,
        den_U: float,
        den_J: float,
        delta_F0: float = 0.0,
        F0_radial: float | None = None,
    ) -> dict:
        """U, J (eV) of the chosen ``mapping`` from the numerators of :class:`ACBN0_Hartree`.

        Parameters
        ----------
        uj : dict
            ``tmp_uj.pkl``: numerators ``'U'``, ``'J'`` (Hartree) and, from
            :meth:`ACBN0_Hartree._shell_extras`, ``'X'``, ``'mono'``, ``'F0'``,
            ``'J_S_bare'``, ``'kappa'``.
        den_U, den_J : float
            Denominators (:meth:`_acbn0_denominator`).
        delta_F0 : float
            Monopole shift applied to the integrals (Hartree, :meth:`_monopole_shift`).
        F0_radial : float or None
            Bare F0 of the radial density (Hartree), a check of ``delta_F0``'s density.

        Returns
        -------
        dict
            ``'U'``, ``'J'``, ``'U_eff'`` of the mapping; ``'U_card'``, ``'J_card'``, the values
            QE receives in the Liechtenstein form (``hubbard_J``); the published and self-free
            values and the monopole diagnostics when available.

        Notes
        -----
        Self-free: :math:`U = (N_U - X)/D_U`, :math:`J = (N_J - X)/D_J`. For a diagonal density
        matrix the monopole part of :math:`N_J - X` vanishes, so J holds F2, F4 only, and the
        monopole part of U is :math:`U_S = F^0_{\\rm scr}\\, \\mathrm{mono}/D_U` (the
        renormalized F0). The Slater J is :math:`J_S = J/\\kappa`. A one-orbital shell has no
        same-spin pair: J = 0. The published J of such a shell is infinite and ``U_eff = U``.
        """
        h = self.HARTREE_TO_EV
        U_pub = h * uj['U'] / den_U
        J_pub = h * uj['J'] / den_J if den_J != 0 else float('inf')
        info = {'U_published': U_pub, 'J_published': J_pub}
        if 'X' in uj:
            U_sf = h * (uj['U'] - uj['X']) / den_U
            J_sf = h * (uj['J'] - uj['X']) / den_J if den_J != 0 else 0.0
            F0_scr = uj['F0'] - delta_F0
            kappa = uj['kappa']
            info.update(
                {
                    'U_self_free': U_sf,
                    'J_self_free': J_sf,
                    'U_S': h * F0_scr * uj['mono'] / den_U,
                    'J_S': J_sf / kappa if (den_J != 0 and kappa) else 0.0,
                    'X': uj['X'],
                    'rho_pairs': uj['mono'] / den_U,
                    'F0_bare': h * uj['F0'],
                    'F0_screened': h * F0_scr,
                    'J_S_bare': h * uj['J_S_bare'],
                    'kappa': kappa,
                }
            )
            if F0_radial is not None:
                info['F0_radial'] = h * F0_radial
        if self.mapping == 'self_free':
            if 'X' not in uj:
                raise RuntimeError(
                    'mapping="self_free" needs the self-pair term X from ACBN0_Hartree.'
                )
            U, J = info['U_self_free'], info['J_self_free']
            info['U_card'], info['J_card'] = info['U_S'], info['J_S']
        else:
            U, J = U_pub, J_pub
            info['U_card'], info['J_card'] = U, J
        if 'U_bare_P' in uj:
            # the same mapping with the bare density matrix in the numerators (diagnostic)
            if self.mapping == 'self_free':
                ub = h * (uj['U_bare_P'] - uj['X_bare_P']) / den_U
                jb = h * (uj['J_bare_P'] - uj['X_bare_P']) / den_J if den_J != 0 else 0.0
            else:
                ub = h * uj['U_bare_P'] / den_U
                jb = h * uj['J_bare_P'] / den_J if den_J != 0 else float('inf')
            info.update(
                {
                    'U_bare_P': ub,
                    'J_bare_P': jb,
                    'U_eff_bare_P': ub - jb if np.isfinite(jb) else ub,
                    'rho_pairs_bare_P': uj['mono_bare_P'] / den_U,
                }
            )
        info.update({'U': U, 'J': J, 'U_eff': U - J if np.isfinite(J) else U})
        if self.screening is not None:
            info.update({f'screening_{k}': v for k, v in self.screening_info.items()})
        return info

    def _card_value(self, info: dict) -> float:
        """The U that QE receives: ``U_eff`` (Dudarev) or ``U_card`` (Liechtenstein, ``hubbard_J``)."""
        if self.hubbard_J and np.isfinite(info['J_card']):
            return info['U_card']
        return info['U_eff']

    #: diagnostics written to ``<orb>_UJ.txt`` after U, J, U_eff
    _UJ_DIAGNOSTICS = (
        'U_published',
        'J_published',
        'U_self_free',
        'J_self_free',
        'U_S',
        'J_S',
        'rho_pairs',
        'F0_bare',
        'F0_radial',
        'F0_screened',
        'J_S_bare',
        'kappa',
        'screening_lambda',
        'screening_k_F',
        'screening_dos_total',
        'screening_dos_hubbard',
        'screening_dos_screening',
        'screening_sigma',
        'screening_volume',
        'screening_lambda_tf',
        'screening_eps_inf',
        'screening_q_c',
        'screening_q_min',
        'screening_n_q',
        'screening_n_G',
        'screening_singular_weight',
        'screening_intraband',
        'screening_eps_inf_fd',
        'screening_head',
        'screening_shift_eV',
        'screening_gap_reference_eV',
        'F0_rpa_discrete',
        'U_bare_P',
        'J_bare_P',
        'U_eff_bare_P',
        'rho_pairs_bare_P',
    )

    def _write_UJ(self, orb: str, info: dict, extra: list[str] | None = None) -> None:
        """Write ``<orb>_UJ.txt``: U, J, U_eff, then ``extra`` lines and the diagnostics.

        The diagnostics are written only when the mapping or the screening is not the default,
        so the published ACBN0 file keeps its three lines (plus ``extra``).
        """
        with open(f'{orb}_UJ.txt', 'w') as f:
            f.write(f'U : {info["U"]}\nJ : {info["J"]}\nU_eff : {info["U_eff"]}\n')
            f.writelines(extra or [])
            if self.mapping != 'published' or self.screening is not None:
                f.write(f'# mapping {self.mapping}, screening {self.screening}\n')
                f.writelines(
                    f'{key} : {info[key]}\n' for key in self._UJ_DIAGNOSTICS if key in info
                )

    def _screening_sigma(self) -> float:
        """Gaussian width (eV) for the density of states at E_F: ``screening_smearing``, else the
        template's ``degauss``, else 0.1 eV."""
        if self.screening_smearing is not None:
            return self.screening_smearing
        deg = self.blocks.get('system', {}).get('degauss')
        if deg is None:
            return 0.1
        text = str(deg).strip().rstrip(',').strip().lower().replace('d', 'e')
        return float(text) * RYDBERG_TO_EV

    @staticmethod
    def _fermi_level_dos(
        eig_sets: list,
        Sks: np.ndarray,
        kwght: np.ndarray,
        hub_idx: np.ndarray,
        sigma: float,
        spin_factor: float,
    ) -> tuple[float, float]:
        """Total and Hubbard-manifold densities of states at E_F = 0 (states/eV/cell).

        Parameters
        ----------
        eig_sets : list
            One :meth:`_eigh_all_k` result (per-k ``(eig, vec)``, eV, E_F = 0) per spin channel.
        Sks : ndarray, shape (n, n, nk)
            Overlap matrices.
        kwght : ndarray
            k weights (normalized here).
        hub_idx : ndarray
            PAO indices of the Hubbard manifolds (all shells with a U, every atom).
        sigma : float
            Width (eV) of the Gaussian :math:`\\exp(-(\\epsilon/\\sigma)^2)/(\\sigma\\sqrt\\pi)`.
        spin_factor : float
            2 for ``nspin = 1``, else 1 (one electron per spinor band or per spin channel).

        Returns
        -------
        (float, float)
            :math:`N(E_F)` and its Mulliken weight on the Hubbard manifolds.
        """
        kw = np.asarray(kwght, dtype=float)
        kw = kw / kw.sum()
        n_tot = n_hub = 0.0
        for cache in eig_sets:
            for ik, (eig, vec) in enumerate(cache):
                sel = np.abs(eig) < 8.0 * sigma
                if not np.any(sel):
                    continue
                delta = np.exp(-((eig[sel] / sigma) ** 2)) / (sigma * np.sqrt(np.pi))
                c = vec[:, sel]
                sc = Sks[:, :, ik] @ c
                w = np.real(np.sum(np.conj(c[hub_idx]) * sc[hub_idx], axis=0))
                n_tot += kw[ik] * float(delta.sum())
                n_hub += kw[ik] * float(np.sum(delta * w))
        return spin_factor * n_tot, spin_factor * n_hub

    def _screening_length(
        self,
        eig_sets: list,
        Sks: np.ndarray,
        kwght: np.ndarray,
        hub_idx: np.ndarray,
        spin_factor: float,
        volume_bohr3: float,
    ) -> dict:
        """Thomas-Fermi wave vector of the carriers outside the Hubbard manifolds.

        :math:`\\lambda^2 = 4\\pi N_r(E_F)/\\Omega` with :math:`N_r = N - N_{\\rm Hub}`
        (:meth:`_fermi_level_dos`) and :math:`k_F = \\pi\\lambda^2/4` (free-electron gas with the
        same density of states). In an insulator E_F is the middle of the gap
        (:func:`PAOFLOW.acbn0_rpa.gap_reference`; with fixed occupations PAOFLOW puts the
        valence-band maximum at 0), so :math:`\\lambda = 0`. Stored in :attr:`screening_info`
        and returned.
        """
        from .acbn0_rpa import gap_reference, shift_window

        sigma = self._screening_sigma()
        energies = [np.array([eig for eig, _ in cache]) for cache in eig_sets]
        valid, _ = shift_window(energies, tol=1.0e-4 * HARTREE_TO_EV)
        e_ref = gap_reference(energies, valid, sigma)
        if e_ref != 0.0:
            eig_sets = [[(eig - e_ref, vec) for eig, vec in cache] for cache in eig_sets]
        n_tot, n_hub = self._fermi_level_dos(eig_sets, Sks, kwght, hub_idx, sigma, spin_factor)
        n_r = max(n_tot - n_hub, 0.0)
        lam = thomas_fermi_lambda(n_r, volume_bohr3)
        self.screening_info = {
            'lambda': lam,
            'k_F': np.pi * lam**2 / 4.0,
            'dos_total': n_tot,
            'dos_hubbard': n_hub,
            'dos_screening': n_r,
            'sigma': sigma,
            'volume': volume_bohr3,
            'gap_reference_eV': e_ref,
        }
        print(
            f'ACBN0 screening ({self.screening}): N(E_F) {n_tot:.4f}, Hubbard {n_hub:.4f}, '
            f'screening {n_r:.4f} states/eV/cell; lambda {lam:.4f} bohr^-1',
            flush=True,
        )
        return self.screening_info

    #: radial grid (bohr) of the shell densities for the screened monopole
    _RADIAL_GRID = np.linspace(0.0, 20.0, 4001)

    def _is_screened(self, orb: str | None) -> bool:
        """Whether the monopole of Hubbard shell ``orb`` is screened (``screening`` and ``screened_shells``)."""
        if self.screening is None:
            return False
        shells = getattr(self, 'screened_shells', None)
        return shells is None or orb in shells

    def _constraint_shells(self, hubbard) -> list:
        """Hubbard shells of the constraint: all, or with ``screening_constraint='screened'`` the screened
        ones. Checks that ``screened_shells`` names Hubbard shells and leaves at least one."""
        hubbard = list(hubbard)
        shells = getattr(self, 'screened_shells', None)
        if shells is not None:
            unknown = sorted(set(shells) - set(hubbard))
            if unknown:
                raise ValueError(f'screened_shells {unknown} are not Hubbard shells ({hubbard})')
        if getattr(self, 'screening_constraint', 'hubbard') == 'screened':
            return [o for o in hubbard if self._is_screened(o)]
        return hubbard

    def _monopole_shift(self, gauss, orb: str | None = None) -> tuple[float, float | None]:
        """``F0 - F0_scr`` (Hartree) of a shell, and its bare F0 from the radial density.

        Returns ``(0.0, None)`` without ``screening``, and a zero shift for a shell outside
        ``screened_shells``. Needs :meth:`_screening_length` first, and for ``'rpa'``
        :meth:`_rpa_screening`, whose shift of ``orb`` is returned.
        """
        if self.screening is None:
            return 0.0, None
        r = self._RADIAL_GRID
        rho = shell_radial_density(gauss, r)
        if not self._is_screened(orb):
            return 0.0, monopole_coulomb(r, rho)
        if self.screening == 'rpa':
            return float(self._rpa_delta[orb]), monopole_coulomb(r, rho)
        shift = screened_monopole_shift(r, rho, self.screening_info['lambda'], self.screening)
        return shift, monopole_coulomb(r, rho)

    #: Hartree to eV, the factor of the ACBN0 U and J.
    HARTREE_TO_EV = 27.211396132

    def _hartree_numerators(self, data: dict) -> dict:
        """Pickle ``data`` and run ``compute_hartree.py`` (``mpi_hartree``) on it.

        Returns the numerators that :meth:`ACBN0_Hartree.hartree_energy` writes to
        ``<outputdir>/tmp_uj.pkl``.
        """
        with open(join(self.outputdir, 'data.pkl'), 'wb') as f:
            pickle.dump(data, f)
        python_exec = self._python_exec()
        command = f'{self.mpi_hartree} {python_exec} compute_hartree.py'
        subprocess.run([tok for tok in command.split(' ') if tok], check=True)
        with open(join(self.outputdir, 'tmp_uj.pkl'), 'rb') as f:
            return pickle.load(f)

    @staticmethod
    def jm_to_real_spin(l: int) -> np.ndarray:
        """Matrix of the spinor PAOs of one shell in real harmonics times spin.

        Parameters
        ----------
        l : int
            Angular momentum of the shell (``l <= 3``).

        Returns
        -------
        W : ndarray, shape (2(2l+1), 2(2l+1)), complex, unitary
            :math:`\\chi_{j m_j} = \\sum_r W_{j m_j, r} |T_k \\sigma\\rangle`, rows in the
            record order of :func:`PAOFLOW.projection.do_atwfc_proj.assign_jm`
            (:math:`j = l - 1/2` then :math:`j = l + 1/2`, increasing :math:`m_j`), columns
            :math:`r = k + (2l+1)\\sigma` with the real harmonics :math:`T_k` in PAOFLOW's
            (QE's) order and :math:`\\sigma` = up, down along z. Built from the
            Clebsch-Gordan and tesseral tables of the projection code, so it carries their
            phase conventions.
        """
        from .projection.do_atwfc_proj import clebsch_jm_matrix, tesseral_to_ylm_matrix

        return clebsch_jm_matrix(l) @ np.kron(np.eye(2), tesseral_to_ylm_matrix(l))

    def _spinor_shell_blocks(self, horb: int, shell_label: str, species: str) -> dict:
        """PAO indices of the Hubbard shell on every atom of ``species`` (spinor basis).

        Returns ``{atom index: sorted index array}``; each array holds the
        ``2(2l+1)`` spinor records of the shell. Checks their ``jm`` labels when
        ``pao_basis.dat`` carries them.
        """
        from .projection.do_atwfc_proj import _L_BLOCK_START_JM

        blocks = {}
        jms = {}
        for e in self._load_pao_basis_meta():
            if e['l'] != horb or e['label'].upper() != shell_label or e['elem'] != species:
                continue
            blocks.setdefault(e['atom'], []).append(e['index'])
            jms.setdefault(e['atom'], []).append(e.get('jm'))
        out = {}
        size = 2 * (2 * horb + 1)
        for atom, idx in blocks.items():
            order = np.argsort(idx)
            idx = np.asarray(idx)[order]
            if idx.size != size or np.any(np.diff(idx) != 1):
                raise RuntimeError(
                    f'ACBN0 (noncollinear): shell {species}-{shell_label} on atom {atom} has PAO '
                    f'indices {idx.tolist()}, expected {size} consecutive spinor records.'
                )
            jm = [jms[atom][i] for i in order]
            if all(j is not None and j >= 0 for j in jm):
                expected = list(range(_L_BLOCK_START_JM[horb], _L_BLOCK_START_JM[horb] + size))
                if jm != expected:
                    raise RuntimeError(
                        f'ACBN0 (noncollinear): jm labels {jm} of {species}-{shell_label} on atom '
                        f'{atom} are not in the record order {expected} of assign_jm.'
                    )
            out[atom] = idx
        return out

    def _run_acbn0_noncollinear(
        self, coords: np.ndarray, volume_bohr3: float | None = None
    ) -> dict:
        """ACBN0 U and J from a spinor (noncollinear, fully relativistic) PAO Hamiltonian.

        Parameters
        ----------
        coords : ndarray, shape (nat, 3)
            Cartesian positions (Angstrom) from ``scf.out``.
        volume_bohr3 : float, optional
            Cell volume (bohr³); needed with ``screening``.

        Returns
        -------
        dict
            Hubbard orbital -> the value QE receives (``U_eff = U - J``, or ``U`` with
            ``hubbard_J``). U, J and the diagnostics are in :attr:`last_UJ` and in
            ``<orb>_UJ.txt``.

        Notes
        -----
        The PAOFLOW dump (``kham.npy``, ``kovp.npy``) of a fully relativistic run is in
        spinor PAOs :math:`|l j m_j\\rangle`. The Hubbard shell on every atom of the
        species is rotated to real harmonics times spin,
        :math:`H \\to T^\\dagger H T`, :math:`S \\to T^\\dagger S T` with
        :math:`T = W^*` (:meth:`jm_to_real_spin`); the rotation is exact when the two j
        components share the radial function and otherwise defines the real-harmonic
        orbitals as the same combination of the two (the Mulliken weights and the U
        numerator do not depend on it). Then, as in the collinear formulas (Agapito et al.,
        PRX 5, 011006 (2015)), with every spinor band holding one electron:

        * renormalized density matrix :math:`D_{ab} = \\sum_{kv} w_k N_{kv} c^*_{a,kv} c_{b,kv}`
          (:meth:`Dk`, :math:`N_{kv}` the Mulliken weight of the state on the shell, both
          spin components), kept complex;
        * numerators (:meth:`ACBN0_Hartree._noncollinear_numerators`): Hartree with the
          charge matrix, exchange with every spin block,
          :math:`\\mathrm{Re} \\sum_{st} (ab|cd) D^{st}_{ad} D^{ts}_{cb}`;
        * denominators (:meth:`_acbn0_denominator`) from the Mulliken occupations
          :math:`n_{m\\sigma}` of the real-harmonic spin orbitals, spin along z (the
          magnetization axis of the template).

        For a collinear state without spin-orbit coupling the three steps give the collinear
        U and J. The two-electron integrals use one j-averaged Gaussian fit per shell
        (``gaussian_fit(j_average=True)``).
        """
        _, kwght, Sks, Hks, _ = self.read_ham_data(1)
        nawf = Hks.shape[0]
        if len(self._load_pao_basis_meta()) != nawf:
            raise RuntimeError(
                f'ACBN0 (noncollinear): pao_basis.dat lists {len(self._load_pao_basis_meta())} '
                f'orbitals, the Hamiltonian has {nawf}.'
            )

        # rotate every Hubbard shell to real harmonics x spin
        T = np.eye(nawf, dtype=complex)
        shells = {}
        for orb in self.uVals:
            species = orb.split('-')[0]
            horb = self.hubbard_orbital(orb)
            blocks = self._spinor_shell_blocks(horb, self._shell_label(orb), species)
            if not blocks:
                raise RuntimeError(f'ACBN0 (noncollinear): no PAO orbitals for {orb!r}.')
            Wc = self.jm_to_real_spin(horb).conj()
            for idx in blocks.values():
                T[np.ix_(idx, idx)] = Wc
            shells[orb] = (species, horb, blocks)
        Hks = np.einsum('ia,ijk,jb->abk', T.conj(), Hks, T, optimize=True)
        Sks = np.einsum('ia,ijk,jb->abk', T.conj(), Sks, T, optimize=True)
        eigvec = self._eigh_all_k(Hks, Sks)
        kwght = np.asarray(kwght, dtype=float)

        if self.screening is not None:
            if volume_bohr3 is None:
                raise ValueError('ACBN0 screening needs the cell volume.')
            hub_idx = np.unique(
                np.concatenate(
                    [idx for o in self._constraint_shells(shells) for idx in shells[o][2].values()]
                )
            )
            self._screening_length([eigvec], Sks, kwght, hub_idx, 1.0, volume_bohr3)

        uVals = {}
        for orb, (species, horb, blocks) in shells.items():
            n_orb = 2 * horb + 1
            first = min(blocks)
            basis_2e = blocks[first]
            basis_dm = np.concatenate([blocks[a] for a in sorted(blocks)])

            dk, nlm = self.Dk(basis_dm, basis_2e, Hks, Sks, eigvec_cache=eigvec)
            nlm = np.real(self.Nmm(nlm, Hks, kwght))
            n_up, n_dn = nlm[:n_orb], nlm[n_orb:]
            den_U, den_J = self._acbn0_denominator(n_up, n_dn)

            D = np.tensordot(dk, kwght, axes=([2], [0])) / kwght.sum()
            D_spin = D[np.ix_(basis_2e, basis_2e)].reshape(2, n_orb, 2, n_orb).transpose(0, 2, 1, 3)

            gauss = self._atom_shell_gaussians(
                species, coords[first - 1], horb, self._shell_label(orb)
            )
            if len(gauss) != n_orb:
                raise RuntimeError(
                    f'ACBN0 (noncollinear): {len(gauss)} Gaussians for {orb!r}, expected {n_orb}.'
                )
            delta_F0, F0_radial = self._monopole_shift(gauss, orb)
            uj = self._hartree_numerators(
                {
                    'D_spin': D_spin,
                    'basis': gauss,
                    'basis_2e': np.arange(n_orb),
                    'delta_F0': delta_F0,
                }
            )

            info = self._map_UJ(uj, den_U, den_J, delta_F0, F0_radial)
            info.update(
                {
                    'J_like_spin': self.HARTREE_TO_EV * uj['J_like'] / den_J
                    if den_J != 0
                    else float('inf'),
                    'num_U': uj['U'],
                    'num_J': uj['J'],
                    'num_J_flip': uj['J_flip'],
                    'den_U': den_U,
                    'den_J': den_J,
                    'n_up': n_up.tolist(),
                    'n_dn': n_dn.tolist(),
                    'N': float(nlm.sum()),
                    'm_spin': float(n_up.sum() - n_dn.sum()),
                }
            )
            self.last_UJ[orb] = info
            keys = ('J_like_spin', 'num_U', 'num_J', 'num_J_flip', 'den_U', 'den_J', 'N', 'm_spin')
            extra = ['# noncollinear ACBN0 (real harmonics x spin along z)\n']
            extra += [f'{key} : {info[key]}\n' for key in keys]
            extra.append(f'n_up : {" ".join(f"{v:.6f}" for v in n_up)}\n')
            extra.append(f'n_dn : {" ".join(f"{v:.6f}" for v in n_dn)}\n')
            self._write_UJ(orb, info, extra)
            uVals[orb] = self._card_value(info)
        return uVals

    def getbasis(self, basis, species, lattice, coords):
        from .utils.pyints import CGBF

        basis_functions = []
        for a, pos in zip(species, coords):
            for shell in basis[a]:
                for subshell in shell:
                    bf = CGBF(pos * 1.88973, a)
                    for lx, ly, lz, coeff, zeta in subshell:
                        bf.pnorms.append(1.0)
                        bf.pexps.append(zeta)
                        bf.pcoefs.append(coeff)
                        bf.powers.append((lx, ly, lz))

                    basis_functions.append(bf)

        return basis_functions

    def _eigh_all_k(self, Hks, Sks):
        """Solve the generalized eigenproblem ``H(k) c = ε S(k) c`` at every
        k-point and return per-k ``(eig, vec)`` tuples.

        The result depends only on ``(Hks, Sks)`` and is therefore safe to
        cache across the orbital loop in :meth:`run_acbn0` (and across the
        intersite-V loop in :class:`eACBN0`), avoiding redundant per-k
        diagonalizations when several Hubbard species are present.

        Parameters
        ----------
        Hks, Sks : (nbasis, nbasis, nkpnts) complex ndarray

        Returns
        -------
        list of (eig, vec)
            ``eig`` is ``(nbasis,)`` real, ``vec`` is ``(nbasis, nbasis)``
            complex; length ``nkpnts``.
        """
        from scipy.linalg import eigh

        nkpnts = Hks.shape[2]
        return [eigh(Hks[:, :, ik], Sks[:, :, ik]) for ik in range(nkpnts)]

    def Dk(
        self,
        basis_dm: np.ndarray,
        basis_2e: np.ndarray,
        Hks: np.ndarray,
        Sks: np.ndarray,
        eigvec_cache: list | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build the per-k density matrix ``D(k)`` and the per-k Mulliken
        projection ``n_{lm}(k)`` on ``basis_2e`` for the occupied manifold.

        Parameters
        ----------
        basis_dm, basis_2e : 1D int ndarray
            PAO indices defining the density-matrix block and the
            two-electron-integral block, respectively.
        Hks, Sks : (nbasis, nbasis, nkpnts) complex ndarray
        eigvec_cache : list of (eig, vec) or None, optional
            If provided, the per-k generalized eigenproblem is *not*
            re-solved; values from the cache are used instead.  Produced by
            :meth:`_eigh_all_k`.

        Returns
        -------
        D_k : (nbasis, nbasis, nkpnts) complex ndarray
            Renormalized density matrix per k-point (numerators of U and J).
        nlm_k : (len(basis_2e), nbasis, nkpnts) complex ndarray
            Mulliken projection of each occupied state on ``basis_2e``
            (bare occupations, denominators of U and J).

        Notes
        -----
        Every k-point enters both arrays. Until November 2026 the first
        k-point was set to zero in ``nlm_k`` only, which lowered the bare
        occupations by its weight and raised U by about twice that fraction.
        """
        from scipy.linalg import eigh

        nbasis, _, nkpnts = Hks.shape
        size_dm, size_2e = basis_dm.shape[0], basis_2e.shape[0]
        D_k = np.zeros((nbasis, nbasis, nkpnts), dtype=complex)
        nlm_k = np.zeros((size_2e, nbasis, nkpnts), dtype=complex)

        # Find the density matrix for each k
        for ik in range(nkpnts):
            if eigvec_cache is not None:
                eig, vec = eigvec_cache[ik]
            else:
                eig, vec = eigh(Hks[:, :, ik], Sks[:, :, ik])

            occ_ind = np.where(eig <= 0.0)[0]
            nocc = len(occ_ind)

            lm_dm = np.zeros((size_dm, nocc), dtype=complex)
            lm_2e = np.zeros((size_2e, nocc), dtype=complex)

            sk_dm = Sks[basis_dm, :, ik]
            sk_2e = Sks[basis_2e, :, ik]
            for im in range(nocc):
                vim = vec[:, im]
                lm_dm[:, im] = np.conj(vim[basis_dm]) * sk_dm.dot(vim)
                lm_2e[:, im] = np.conj(vim[basis_2e]) * sk_2e.dot(vim)

            evec2 = vec[:, occ_ind]
            nlm_k[:, :nocc, ik] = lm_2e
            lm_dm = np.sum(lm_dm, axis=0)

            D_k[:, :, ik] = np.tensordot(np.conj(evec2 * lm_dm), evec2, axes=([1], [1]))

        return D_k, nlm_k

    def Nmm(self, nlm, Hks, kwght):
        # Vectorised: nlm_aux[lm, b] = sum_k kwght[k] * nlm[lm, b, k].
        kwght = np.asarray(kwght)
        total_w = float(np.sum(kwght))
        nlm_aux = np.tensordot(nlm, kwght, axes=([2], [0]))  # (lm_size, nbasis)
        return np.sum(nlm_aux, axis=1) / total_w

    def DR(self, Dk, kwght):
        # Vectorised: D[a, b] = sum_k kwght[k] * Dk[a, b, k] / sum(kwght).
        kwght = np.asarray(kwght)
        total_w = float(np.sum(kwght))
        D = np.tensordot(Dk, kwght, axes=([2], [0]))  # (nawf, nawf)
        return (D / total_w).real

    def read_ham_data(self, nspin):
        kpnts = np.loadtxt(open(join(self.outputdir, 'k.txt'), 'r'))
        kwght = np.loadtxt(open(join(self.outputdir, 'wk.txt'), 'r'))

        if len(kpnts.shape) == 1:
            kpnts = np.array([kpnts])
            kwght = np.array([kwght])
        nkpnts = kpnts.shape[0]

        kovp = np.load(join(self.outputdir, 'kovp.npy'))
        nbasis = int(np.sqrt(kovp.shape[0] / nkpnts))
        kovp = kovp.reshape((nbasis, nbasis, nkpnts))

        kham_up = kham_dn = None
        for ispin in range(nspin):
            fname = 'kham'
            if nspin == 2:
                fname += '_up' if ispin == 0 else '_dn'
            fname += '.npy'

            kham = np.load(join(self.outputdir, fname))
            kham = kham.reshape((nbasis, nbasis, nkpnts))

            if ispin == 0:
                kham_up = kham
            elif ispin == 1:
                kham_dn = kham

        return kpnts, kwght, kovp, kham_up, kham_dn


class eACBN0(ACBN0):
    """Extended ACBN0 (DFT+U+V) driver.

    This class implements the *extended* ACBN0 self-consistent scheme that
    augments the standard on-site Hubbard U calculation with the intersite
    Hubbard V correction, following the formulation of

        S.-H. Lee and Y.-W. Son, *First-principles approach with a
        pseudo-hybrid density functional for extended Hubbard interactions*,
        Phys. Rev. Research **2**, 043410 (2020).

    Subclass of :class:`ACBN0`.  ``eACBN0`` reuses the entire on-site U
    machinery (template parsing, ``pw.x`` / ``projwfc.x`` / PAOFLOW launches,
    ACBN0 Hartree integrals, HUBBARD card emission) and adds the bookkeeping
    and numerics required to evaluate V for an arbitrary set of atomic pairs
    — including their periodic images.

    Theoretical background
    ----------------------
    Given a pair of Hubbard-active sites ``(I, J)`` separated by a Bravais
    lattice translation ``R``, the intersite Hubbard parameter is defined as
    (Eq. 8 of the reference)

    .. math::

        V^{IJ}(R) = \\frac{
            \\frac{1}{2}\\sum_{ijkl, \\sigma\\sigma'}
                P^{IJ\\sigma}_{ij}(R)\\, P^{JI\\sigma'}_{kl}(-R)\\,
                (ij|kl)
        }{
            \\sum_{ij, \\sigma\\sigma'} n^{II\\sigma}_{ii} n^{JJ\\sigma'}_{jj}
            - \\sum_{ij, \\sigma} n^{IJ\\sigma}_{ij}(R) n^{JI\\sigma}_{ji}(-R)
        }

    with the *bare* on-site / intersite occupation matrices ``n`` defined by
    Eq. (2) and their *renormalized* counterparts ``P`` defined by Eqs. (4)
    and (5).  The four-centre electron-repulsion integrals ``(ij|kl)`` are
    evaluated in the auxiliary Gaussian basis fitted to the PAO numerical
    wavefunctions (the same basis used by :class:`ACBN0_Hartree`).

    Workflow
    --------
    The typical usage mirrors :class:`ACBN0` but adds a pair-selection
    step and uses :meth:`optimize_hubbard_UV` instead of
    ``optimize_hubbard_U``::

        from PAOFLOW.ACBN0 import eACBN0

        e = eACBN0('MnO', workdir='./',
                   mpi_qe='mpirun -np 8',
                   mpi_python='mpirun -np 1',
                   mpi_hartree='mpirun -np 8',
                   qe_path='/path/to/qe/bin',
                   python_path='/path/to/python/bin',
                   outputdir='./tmp/')

        e.set_hubbard_parameters({'Mn-3d': 5.0, 'O-2p': 1.0})
        e.set_intersite_pairs(cutoff=2.5, V_init=0.5)
        e.optimize_hubbard_UV(convergence_threshold=0.05, max_iter=25,
                              mixing=0.7)

    Each outer iteration of :meth:`eACBN0.optimize_hubbard_UV`:

    1. Writes the current ``HUBBARD`` card (U on every declared orbital, V
       on every registered pair) into the SCF/NSCF templates and runs
       ``pw.x`` (scf), ``pw.x`` (nscf) and ``projwfc.x``.
    2. Runs PAOFLOW to produce the PAO Hamiltonian/overlap and the
       reduced-zone k-grid dumps.
    3. Calls :meth:`eACBN0.run_acbn0` for the on-site U values.
    4. Calls :meth:`eACBN0.run_eacbn0_V` which, for every registered pair,
       builds the pair density matrices and dispatches the four-centre
       integral evaluation to ``compute_hartree_v.py`` under
       ``mpi_hartree``.
    5. Applies linear mixing to both U and V and checks for convergence
       (``max |Δ| < convergence_threshold`` across all parameters).

    Public API
    ----------
    Class :class:`eACBN0` adds the following methods on top of
    :class:`ACBN0`:

    - :meth:`eACBN0.set_intersite_pairs` — register V pairs either from an
      explicit list (with optional ``(n_a, n_b, n_c)`` image labels) or via
      a real-space cutoff search restricted to user-selected species pairs.
    - :meth:`eACBN0.print_intersite_pairs` — print a human-readable summary
      of every registered pair (atom indices, image, distance, seed V).
    - :meth:`eACBN0.run_eacbn0_V` — evaluate Eq. (8) for every registered
      pair using the current PAOFLOW dump and ``projwfc.out``.  Collapses
      multiple images of the same ``(label1, label2, i1, i2)`` key to the
      minimum-image representative.
    - :meth:`eACBN0.optimize_hubbard_UV` — joint U+V self-consistent loop
      with linear mixing.

    Internal helpers (prefixed with an underscore) implement geometry
    parsing from the QE input cards (:meth:`eACBN0._geometry_from_cards`),
    periodic neighbour enumeration with cell-shape-aware image windows
    (:meth:`eACBN0._image_window`, :meth:`eACBN0._enumerate_pairs`),
    construction of per-site contracted-Gaussian basis functions
    (:meth:`eACBN0._atom_shell_gaussians`), pair density-matrix assembly
    (:meth:`eACBN0._pair_density_matrices`) and the MPI launcher for the
    four-centre integrals (:meth:`eACBN0._launch_compute_hartree_v`).

    Conventions
    -----------
    - Energies are in eV; lengths are in Ångström in the public API and in
      Bohr internally where the Gaussian integrals require it.
    - Atom indices follow the QE convention: 1-based, ordered as listed in
      the ``ATOMIC_POSITIONS`` card.
    - Periodic images are labelled by integer triples ``(n_a, n_b, n_c)``
      applied to atom ``i2`` of a pair: ``R = n_a a_1 + n_b a_2 + n_c a_3``.
    - k-points returned by PAOFLOW are in crystal coordinates by default;
      pass ``kpnts_are_cartesian=True`` to :meth:`eACBN0.run_eacbn0_V` (and
      hence to :meth:`eACBN0.optimize_hubbard_UV`) if your PAOFLOW dump
      uses Cartesian Bohr\\ :sup:`-1` instead.
    - ``mpi_hartree`` (kwarg of the underlying :class:`ACBN0`) controls the
      MPI launcher for the pure-Python Coulomb integrals; it can — and
      usually should — differ from ``mpi_python``, which controls the
      PAOFLOW step.

    Parameters
    ----------
    *args, **kwargs
        Forwarded verbatim to :class:`ACBN0`.

    Notes
    -----
    - Spin-restricted runs (``nspin = 1``) reuse a single density matrix
      for both spin channels by halving the doubly-occupied DM, so that the
      on-site limit (I = J, R = 0) reproduces the standard
      :class:`ACBN0` result exactly.
    - The underlying PAOFLOW call uses
      ``pao_hamiltonian(write_binary=True, expand_wedge=True)``.  The resulting ``Hks``
      is on the full BZ produced by QE The reshape to ``(nawf, nawf, nk1, nk2, nk3, nspin)`` in
      :func:`PAOFLOW.hamiltonian.do_build_pao_hamiltonian.do_build_pao_hamiltonian`
      is now guarded by an array-size check, so the same code path also
      handles the IBZ k-grid that arises from the bare ACBN0 (U-only)
      stage when run without ``nosym/noinv``.
    - :func:`PAOFLOW.hamiltonian.do_build_pao_hamiltonian.build_Hks` now applies a
      *per-k* projectability filter (``pthr_local``, defaulting to
      ``0.5 * pthr``) in addition to the global ``pthr``.  Bands whose
      local PAO projection at a given k vanishes (typically one of a
      degenerate set at high-symmetry points such as Γ, where QE's gauge
      choice can leave it with near-zero atomic-orbital content) are
      dropped from the construction at that k-point only.  Without this
      guard the previous code renormalised the vanishing projection vector
      to unit norm, corrupting ``H(k)`` at high-symmetry points and, in
      turn, the occupations entering the ACBN0 / eACBN0 numerators and
      denominators.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # Per-image neighbour metadata, keyed by
        # ``(label1, label2, atom_idx1, atom_idx2, n_a, n_b, n_c)``.
        # ``self.vVals`` (inherited from ACBN0) remains the source of truth
        # for what gets written into the QE ``HUBBARD`` card.
        self.vPairs = {}

    # ------------------------------------------------------------------ #
    # Geometry parsing                                                   #
    # ------------------------------------------------------------------ #
    def _alat_bohr(self):
        """Return ``alat`` in Bohr from the QE ``&system`` block.

        Supports either ``celldm(1)`` (Bohr) or ``A`` (Ångström).  Returns
        ``None`` if neither is present (e.g. ``CELL_PARAMETERS`` is in
        explicit units).
        """
        sys = self.blocks.get('system', {})
        for k, v in sys.items():
            kl = k.lower().replace(' ', '')
            if kl == 'celldm(1)':
                return float(v.replace('d', 'e').replace('D', 'e'))
            if kl == 'a':
                return float(v.replace('d', 'e').replace('D', 'e')) / BOHR_RADIUS_ANGS
        return None

    def _lattice_from_ibrav(self):
        """Reconstruct lattice vectors (Å) from the QE ``ibrav`` + ``celldm``
        (or ``A``/``B``/``C``/``cos*``) parameters in the ``&system`` block.

        Used when the template specifies the cell through ``ibrav`` instead
        of an explicit ``CELL_PARAMETERS`` card.
        """
        from .inputs.lattice_format import celldm_from_namelist, lattice_format_QE

        sys = self.blocks.get('system', {})
        ibrav_raw = None
        for k, v in sys.items():
            if k.lower().replace(' ', '') == 'ibrav':
                ibrav_raw = v
                break
        if ibrav_raw is None:
            raise ValueError(
                'Neither a CELL_PARAMETERS card nor ibrav was found in the '
                'template; cannot determine the cell geometry for eACBN0.'
            )
        ibrav = int(float(str(ibrav_raw).replace('d', 'e').replace('D', 'e')))
        if ibrav == 0:
            raise ValueError(
                'ibrav=0 requires an explicit CELL_PARAMETERS card, which was '
                'not found in the template.'
            )
        celldm = celldm_from_namelist(sys, ibrav)
        lattice_bohr = lattice_format_QE(ibrav, celldm)
        return lattice_bohr * BOHR_RADIUS_ANGS

    def _geometry_from_cards(self):
        """Parse lattice (Å) and Cartesian atomic positions (Å) from the
        input cards captured in :attr:`self.cards`.

        Returns
        -------
        lattice : (3, 3) ndarray
            Lattice vectors as rows, in Ångström.
        positions : (nat, 3) ndarray
            Atomic positions in Cartesian Ångström.
        species : list[str]
            Per-atom species labels (length ``nat``).
        """
        if 'CELL_PARAMETERS' not in self.cards:
            # No explicit cell card: reconstruct the lattice from the QE
            # ``ibrav`` + ``celldm`` (or A/B/C/cos*) parameters instead.
            lattice = self._lattice_from_ibrav()
        else:
            header = self.cards['CELL_PARAMETERS'][0].lower()
            if 'angstrom' in header:
                cell_unit = 'angstrom'
            elif 'bohr' in header:
                cell_unit = 'bohr'
            else:
                cell_unit = 'alat'

            vecs = []
            for ln in self.cards['CELL_PARAMETERS'][1:4]:
                vecs.append([float(x) for x in ln.split()[:3]])
            lattice = np.asarray(vecs, dtype=float)

            if cell_unit == 'bohr':
                lattice *= BOHR_RADIUS_ANGS
            elif cell_unit == 'alat':
                alat_bohr = self._alat_bohr()
                if alat_bohr is None:
                    raise ValueError(
                        "CELL_PARAMETERS in 'alat' but no celldm(1)/A found in &system block."
                    )
                lattice *= alat_bohr * BOHR_RADIUS_ANGS

        if 'ATOMIC_POSITIONS' not in self.cards:
            raise ValueError('ATOMIC_POSITIONS card not found in template.')

        pos_header = self.cards['ATOMIC_POSITIONS'][0].lower()
        if 'crystal' in pos_header:
            pos_unit = 'crystal'
        elif 'angstrom' in pos_header:
            pos_unit = 'angstrom'
        elif 'bohr' in pos_header:
            pos_unit = 'bohr'
        else:
            pos_unit = 'alat'

        species = []
        raw = []
        for ln in self.cards['ATOMIC_POSITIONS'][1:]:
            tokens = ln.split()
            if len(tokens) < 4:
                continue
            species.append(tokens[0])
            raw.append([float(x) for x in tokens[1:4]])
        raw = np.asarray(raw, dtype=float)

        if pos_unit == 'crystal':
            positions = raw @ lattice
        elif pos_unit == 'bohr':
            positions = raw * BOHR_RADIUS_ANGS
        elif pos_unit == 'alat':
            alat_bohr = self._alat_bohr()
            if alat_bohr is None:
                raise ValueError(
                    "ATOMIC_POSITIONS in 'alat' but no celldm(1)/A found in &system block."
                )
            positions = raw * alat_bohr * BOHR_RADIUS_ANGS
        else:
            positions = raw

        return lattice, positions, species

    # ------------------------------------------------------------------ #
    # Neighbour search                                                   #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _image_window(lattice, cutoff):
        """Return per-axis half-windows ``(n_a, n_b, n_c)`` large enough
        that every image within ``cutoff`` is enclosed.

        Uses the inter-planar spacing along each reciprocal direction so
        the search is correct even for highly skewed cells.
        """
        # Inter-planar spacing along a_i is |a_i · n_i| where n_i is the
        # unit normal to the plane spanned by the other two vectors.
        a1, a2, a3 = lattice
        n12 = np.cross(a1, a2)
        n23 = np.cross(a2, a3)
        n31 = np.cross(a3, a1)
        d_a = abs(np.dot(a1, n23)) / np.linalg.norm(n23)
        d_b = abs(np.dot(a2, n31)) / np.linalg.norm(n31)
        d_c = abs(np.dot(a3, n12)) / np.linalg.norm(n12)
        return (
            int(np.ceil(cutoff / d_a)),
            int(np.ceil(cutoff / d_b)),
            int(np.ceil(cutoff / d_c)),
        )

    def _enumerate_pairs(
        self,
        cutoff,
        species_pairs,
        include_onsite,
    ):
        """Return a list of ``(label1, label2, i1, i2, image, R_cart, dist)``
        tuples for every pair of declared Hubbard-active atoms whose
        separation lies within ``cutoff`` (Å).

        ``i1`` and ``i2`` are 1-based atom indices (QE convention),
        ``image = (n_a, n_b, n_c)`` is the lattice translation applied to
        atom ``i2``.
        """
        lattice, positions, species = self._geometry_from_cards()
        nat = len(species)

        # Hubbard-active orbitals per species, derived from the canonical
        # source of truth ``self.uVals`` (keyed by ``'species-orbital'``).
        species_orbs = {}
        for label in self.uVals:
            ele, orb = label.split('-')
            species_orbs.setdefault(ele, []).append(orb)

        # Build the set of (label1, label2) pairs to search for.
        if species_pairs is None:
            labels = sorted({f'{ele}-{orb}' for ele, orbs in species_orbs.items() for orb in orbs})
            wanted_pairs = set()
            for i, a in enumerate(labels):
                for b in labels[i:]:
                    wanted_pairs.add((a, b))
                    wanted_pairs.add((b, a))
        else:
            wanted_pairs = {tuple(p) for p in species_pairs}

        # Precompute label per atom (only for atoms whose species has any
        # declared Hubbard orbital).
        atom_labels = []
        for ele in species:
            if ele in species_orbs:
                atom_labels.append([f'{ele}-{orb}' for orb in species_orbs[ele]])
            else:
                atom_labels.append([])

        n_a, n_b, n_c = self._image_window(lattice, cutoff)

        pairs = []
        cutoff2 = cutoff * cutoff
        for i in range(nat):
            if not atom_labels[i]:
                continue
            for j in range(nat):
                if not atom_labels[j]:
                    continue
                for na in range(-n_a, n_a + 1):
                    for nb in range(-n_b, n_b + 1):
                        for nc in range(-n_c, n_c + 1):
                            if not include_onsite and i == j and na == 0 and nb == 0 and nc == 0:
                                continue
                            R = na * lattice[0] + nb * lattice[1] + nc * lattice[2]
                            d_vec = positions[j] + R - positions[i]
                            d2 = float(d_vec @ d_vec)
                            if d2 > cutoff2:
                                continue
                            dist = float(np.sqrt(d2))
                            for l1 in atom_labels[i]:
                                for l2 in atom_labels[j]:
                                    if (l1, l2) not in wanted_pairs:
                                        continue
                                    pairs.append(
                                        (
                                            l1,
                                            l2,
                                            i + 1,
                                            j + 1,
                                            (na, nb, nc),
                                            R,
                                            dist,
                                        )
                                    )
        return pairs

    # ------------------------------------------------------------------ #
    # Public API                                                          #
    # ------------------------------------------------------------------ #
    def set_intersite_pairs(
        self,
        pairs=None,
        cutoff=None,
        include_onsite=False,
        species_pairs=None,
        V_init=0.01,
    ):
        """Register intersite Hubbard V pairs.

        Exactly one of ``pairs`` or ``cutoff`` must be given (or both —
        in which case the explicit list is registered first, then the
        cutoff search augments it).

        Parameters
        ----------
        pairs : list of tuple, optional
            Explicit pair list.  Each entry is either ``(label1, label2,
            atom_idx1, atom_idx2, V_init)`` (home cell, image = (0,0,0))
            or ``(label1, label2, atom_idx1, atom_idx2, n_a, n_b, n_c,
            V_init)``.  Atom indices are 1-based.  ``V_init`` may be
            ``None`` to use the ``V_init`` keyword default.
        cutoff : float, optional
            Real-space cutoff in Ångström.  All ordered ``(i, j, R)``
            atom pairs whose separation lies within ``cutoff`` are
            enumerated for every label pair selected by
            ``species_pairs``.
        include_onsite : bool, default False
            When ``True`` the cutoff search also includes the trivial
            ``(i, i, R = 0)`` pairs.
        species_pairs : list of (str, str), optional
            Restrict the cutoff search to these ``(label1, label2)``
            pairs.  Defaults to every unordered pair of currently
            declared Hubbard orbitals (both directions stored).
        V_init : float, default 0.01
            Seed V value (eV) used when an entry's ``V_init`` is ``None``
            and for cutoff-enumerated pairs.
        """
        if pairs is None and cutoff is None:
            raise ValueError('Provide either `pairs` or `cutoff`.')

        if pairs is not None:
            self._register_explicit_pairs(pairs, V_init)

        if cutoff is not None:
            self._register_cutoff_pairs(
                cutoff,
                species_pairs,
                include_onsite,
                V_init,
            )

    def _register_explicit_pairs(self, pairs, V_init_default):
        lattice, positions, _ = self._geometry_from_cards()
        for entry in pairs:
            if len(entry) == 5:
                l1, l2, i1, i2, v = entry
                image = (0, 0, 0)
            elif len(entry) == 8:
                l1, l2, i1, i2, na, nb, nc, v = entry
                image = (int(na), int(nb), int(nc))
            else:
                raise ValueError(
                    'Each explicit V entry must be a 5-tuple '
                    '(label1, label2, atom_idx1, atom_idx2, V_init) '
                    'or an 8-tuple including the (n_a, n_b, n_c) image.'
                )
            i1, i2 = int(i1), int(i2)
            R = image[0] * lattice[0] + image[1] * lattice[1] + image[2] * lattice[2]
            d_vec = positions[i2 - 1] + R - positions[i1 - 1]
            dist = float(np.linalg.norm(d_vec))

            key = (l1, l2, i1, i2)
            full_key = key + image
            self.vPairs[full_key] = {
                'image': image,
                'R_cart': R,
                'distance': dist,
            }
            self.vVals[key] = float(V_init_default) if v is None else float(v)

    def _register_cutoff_pairs(
        self,
        cutoff,
        species_pairs,
        include_onsite,
        V_init,
    ):
        found = self._enumerate_pairs(cutoff, species_pairs, include_onsite)
        for l1, l2, i1, i2, image, R, dist in found:
            key = (l1, l2, i1, i2)
            full_key = key + image
            self.vPairs[full_key] = {
                'image': image,
                'R_cart': R,
                'distance': dist,
            }
            # Seed only if the user hasn't already set this V via an
            # explicit call or template entry.
            if key not in self.vVals:
                self.vVals[key] = float(V_init)

    # ------------------------------------------------------------------ #
    # Reporting                                                           #
    # ------------------------------------------------------------------ #
    def print_intersite_pairs(self):
        """Print a human-readable summary of the registered V pairs."""
        if not self.vPairs:
            print('No intersite V pairs registered.')
            return

        print(f'\n{len(self.vPairs)} intersite V pair(s) registered:')
        print(
            f'  {"label1":>10s} {"label2":>10s} {"i1":>4s} {"i2":>4s} '
            f'{"image":>12s} {"d (A)":>9s} {"V_init (eV)":>12s}'
        )
        for key, meta in sorted(self.vPairs.items(), key=lambda kv: kv[1]['distance']):
            l1, l2, i1, i2, na, nb, nc = key
            v = self.vVals[(l1, l2, i1, i2)]
            print(
                f'  {l1:>10s} {l2:>10s} {i1:>4d} {i2:>4d} '
                f'({na:>2d},{nb:>2d},{nc:>2d}) {meta["distance"]:>9.4f} '
                f'{v:>12.4f}'
            )

    # ------------------------------------------------------------------ #
    # Phase 3: pair density matrices and intersite V evaluation          #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _orbital_L(orb_label):
        """Map a Hubbard orbital label (e.g. ``'3d'``, ``'2p'``, ``'5f'``)
        to its angular-momentum quantum number L."""
        sym = orb_label[-1].lower()
        table = {'s': 0, 'p': 1, 'd': 2, 'f': 3}
        if sym not in table:
            raise ValueError(f'Unsupported orbital symbol in {orb_label!r}.')
        return table[sym]

    def _parse_state_lines(self, projwfc_out='projwfc.out'):
        """Slice the ``state #`` table out of a ``projwfc.x`` output."""
        with open(projwfc_out, 'r') as f:
            lines = f.readlines()
        sind = 0
        while sind < len(lines) and 'state #' not in lines[sind]:
            sind += 1
        send = sind
        while send < len(lines) and 'state #' in lines[send]:
            send += 1
        return lines[sind:send]

    @staticmethod
    def _site_basis_indices(state_lines, atom_idx, L):
        """Return PAO Hamiltonian indices belonging to atom ``atom_idx``
        (1-based, as written by ``projwfc.x``) with angular momentum L.

        The lines look like::

          state #   1: atom   1 (MnA  ), wfc  1 (l=2 m= 1)
        """
        out = []
        for n, sl in enumerate(state_lines):
            mat = re.search(
                r'atom\s+(\d+)\s*\(\s*\S+\s*\)\s*,\s*wfc\s+\d+\s*\(\s*l\s*=\s*(\d+)', sl
            )
            if mat is None:
                continue
            if int(mat.group(1)) == atom_idx and int(mat.group(2)) == L:
                out.append(n)
        return np.asarray(out, dtype=int)

    def _site_basis_indices_local(self, atom_idx, L, shell_label):
        """Local-basis analogue of :meth:`_site_basis_indices`.

        Returns the PAO Hamiltonian indices on atom ``atom_idx`` (1-based)
        belonging to the valence shell ``shell_label`` (e.g. ``'3D'``).
        Selecting by label (rather than by L alone) excludes polarization
        shells that share the angular momentum L, so the returned size is
        ``2L+1`` and matches the ``_atom_shell_gaussians`` count.
        """
        meta = self._load_pao_basis_meta()
        target = shell_label.upper()
        out = [
            e['index']
            for e in meta
            if e['atom'] == atom_idx and e['l'] == L and e['label'].upper() == target
        ]
        return np.asarray(sorted(out), dtype=int)

    def _pair_density_matrices(
        self,
        basis_I: np.ndarray,
        basis_J: np.ndarray,
        Hks: np.ndarray,
        Sks: np.ndarray,
        kpnts: np.ndarray,
        kwght: np.ndarray,
        R_bohr: np.ndarray,
        eigvec_cache: list | None = None,
        degeneracy_tol: float = 1e-6,
    ) -> dict[str, np.ndarray]:
        """Compute spin-channel pair density matrices following Eqs. (2),
        (4) and (5) of Phys. Rev. Research 2, 043410 (2020).

        Parameters
        ----------
        basis_I, basis_J : (n_I,) / (n_J,) int ndarray
            PAO basis indices on atom I (home cell) and atom J.
        Hks, Sks : (nbasis, nbasis, nkpts) complex ndarray
            k-resolved Hamiltonian (in eV; Fermi level at 0) and overlap.
        kpnts : (nkpts, 3) ndarray
            k-points in 2π/a_lattice units **OR** Cartesian
            (Bohr$^{-1}$): only the phase ``k·R`` is used, so as long as
            ``kpnts`` and ``R_bohr`` share the same convention with the
            saved Bloch eigenvectors the phase is correct.  See the
            ``kpnts_are_cartesian`` argument of :meth:`run_eacbn0_V`.
        kwght : (nkpts,) ndarray
            Brillouin-zone integration weights.
        R_bohr : (3,) ndarray
            Lattice translation applied to atom J, in Bohr.
        eigvec_cache : list of (eig, vec) or None, optional
            Per-k eigendecompositions from :meth:`_eigh_all_k`.
        degeneracy_tol : float, optional
            Occupied states closer than this (eV) form one degenerate
            multiplet for the band weight (see Notes).

        Returns
        -------
        result : dict
            Keys ``'P_II'``, ``'P_JJ'``, ``'P_IJ'``, ``'P_JI'`` (the
            renormalized real-space density matrices, in PAO basis;
            ``P_II`` and ``P_JJ`` at R=0, ``P_IJ`` at +R, ``P_JI`` at
            -R) and the bare counterparts ``'n_II'``, ``'n_JJ'``,
            ``'n_IJ'``, ``'n_JI'`` with the same R conventions.  All
            shapes are ``(n_I, n_I)``, ``(n_J, n_J)``, ``(n_I, n_J)``,
            ``(n_J, n_I)`` respectively.

        Notes
        -----
        The band weight of Eq. (4) is the Mulliken projection of a state on
        the two shells of the pair,

        .. math::

            W_{mn} = \\tfrac12\\sum_{\\alpha\\in I\\cup J}
                \\big[c^*_{\\alpha m}(Sc)_{\\alpha n} + (Sc)^*_{\\alpha m}c_{\\alpha n}\\big],

        and the renormalized matrices are
        :math:`P = \\sum_{mn} |\\psi_m\\rangle W_{mn}\\langle\\psi_n|` with
        :math:`W` kept inside each degenerate multiplet of occupied states and
        zero between multiplets. For non-degenerate states this is the
        per-band weight :math:`N_m = W_{mm}`. Inside a multiplet the pair
        weight need not commute with the rotations that relate equally valid
        Bloch states (for a pair of different shells, e.g. s on I and p on J),
        and only the operator form is independent of the eigensolver's choice
        of basis. Until November 2026 the per-band diagonal was used inside
        multiplets as well, which made such V values depend on that choice.
        """
        from scipy.linalg import eigh

        nkpts = Hks.shape[2]
        n_I = basis_I.size
        n_J = basis_J.size

        total_w = float(np.sum(kwght))

        # Block layout: each entry is (key, left coefficients, right coefficients,
        # phase factor). The same four blocks are filled for the bare ``n_*``
        # and the renormalised ``P_*`` matrices, the only difference being
        # whether the right-hand-side carries the band weight matrix.
        block_shapes = {
            'II': (n_I, n_I),
            'JJ': (n_J, n_J),
            'IJ': (n_I, n_J),
            'JI': (n_J, n_I),
        }
        n_blocks = {k: np.zeros(s, dtype=complex) for k, s in block_shapes.items()}
        P_blocks = {k: np.zeros(s, dtype=complex) for k, s in block_shapes.items()}

        for ik in range(nkpts):
            w = kwght[ik]
            phase_pos = np.exp(1j * float(np.dot(kpnts[ik], R_bohr)))
            phase_neg = np.conj(phase_pos)

            if eigvec_cache is not None:
                eig, vec = eigvec_cache[ik]
            else:
                eig, vec = eigh(Hks[:, :, ik], Sks[:, :, ik])
            occ_ind = np.where(eig <= 0.0)[0]
            if occ_ind.size == 0:
                continue
            evec = vec[:, occ_ind]  # (nbasis, nocc)

            # In the non-orthonormal PAO basis the eigenvectors satisfy
            #   H c = ε S c  ⇒  c^† S c = 1
            # so the proper Mulliken-type projection amplitudes that
            # add up to the band normalisation are the pair
            #   c[α, m]     (bra coefficient)
            #   (S c)[α, m] (overlap-corrected ket coefficient).
            # We must keep BOTH:  using only (S c) (as the previous
            # implementation did) yields the S·D·S block, which is
            # orbital-character dependent and produces unphysical
            # manifold weights N_w > 1 in a non-orthonormal basis.
            Sv = Sks[:, :, ik] @ evec  # (nbasis, nocc) = S c
            cI = evec[basis_I, :]  # c[basis_I]
            sI = Sv[basis_I, :]  # (S c)[basis_I]
            cJ = evec[basis_J, :]
            sJ = Sv[basis_J, :]

            # Mulliken weight matrix on the (I+J) manifold (Eq. 4), kept inside
            # degenerate multiplets of the occupied states:
            #   W_mn = ½ Σ_{α∈I+J} [ c*_αm (S c)_αn + (S c)*_αm c_αn ],
            # whose diagonal is the band weight Σ_{α∈I+J} Re( c*_α (S c)_α ).
            weight_matrix = 0.5 * (
                np.conj(cI).T @ sI + np.conj(sI).T @ cI + np.conj(cJ).T @ sJ + np.conj(sJ).T @ cJ
            )
            occupied_energies = eig[occ_ind]
            multiplet = np.concatenate(
                ([0], np.cumsum(np.diff(occupied_energies) > degeneracy_tol))
            )
            weight_matrix = weight_matrix * (multiplet[:, None] == multiplet[None, :])

            # (key, left c, left Sc, right c, right Sc, phase) — used to
            # accumulate both bare ``n_*`` (Eq. 2) and renormalised
            # ``P_*`` (Eq. 5) blocks, Hermitianised by construction.
            blocks = (
                ('II', cI, sI, cI, sI, 1.0 + 0.0j),
                ('JJ', cJ, sJ, cJ, sJ, 1.0 + 0.0j),
                ('IJ', cI, sI, cJ, sJ, phase_pos),
                ('JI', cJ, sJ, cI, sI, phase_neg),
            )
            for key, ca, sa, cb, sb, phase in blocks:
                prefac = 0.5 * w * phase
                n_blocks[key] += prefac * (np.conj(ca) @ sb.T + np.conj(sa) @ cb.T)
                # ``P_*`` matrices weight the right-hand-side coefficients
                # with the band weight matrix: P = sum_mn |m> W_mn <n|.
                sb_w = sb @ weight_matrix
                cb_w = cb @ weight_matrix
                P_blocks[key] += prefac * (np.conj(ca) @ sb_w.T + np.conj(sa) @ cb_w.T)

        scale = 1.0 / total_w
        result = {f'P_{k}': v * scale for k, v in P_blocks.items()}
        result.update({f'n_{k}': v * scale for k, v in n_blocks.items()})
        return result

    @staticmethod
    def _overlap_is_identity(Sks, atol=1e-6):
        """Return ``True`` if every per-k overlap block equals the identity.

        With the current PAOFLOW code the internal projection path
        (``use_local_basis=True``) already computes and stores the true
        non-orthogonal atomic-orbital overlap S(k) in ``kovp.npy``, so this
        check should normally return ``False``.

        The check is retained as a safety net for stale ``kovp.npy`` files
        that were written by an older PAOFLOW version (which incorrectly
        dumped the identity).  :meth:`run_eacbn0_V` raises
        :exc:`RuntimeError` when it returns ``True`` because intersite V
        requires the genuine off-site S_{IJ}(k) blocks.
        """
        nbasis = Sks.shape[0]
        eye = np.eye(nbasis, dtype=Sks.dtype)
        return bool(np.allclose(Sks, eye[:, :, None], atol=atol))

    def run_eacbn0_V(self, kpnts_are_cartesian=False):
        """Compute intersite Hubbard V for every pair registered in
        :attr:`self.vPairs` and return the updated mapping.

        Assumes that ``run_dft`` + ``run_paoflow`` have already produced
        ``projwfc.out`` and the PAOFLOW Hamiltonian/overlap dumps in
        :attr:`self.outputdir`.

        Parameters
        ----------
        kpnts_are_cartesian : bool, default False
            By default PAOFLOW writes ``k.txt`` in crystal coordinates
            (units of the reciprocal lattice vectors).  Set this to
            ``True`` if the k-points are already in Cartesian
            Bohr$^{-1}$ (in which case ``R_bohr`` is used directly).

        Returns
        -------
        new_V : dict
            ``{(label1, label2, atom_idx1, atom_idx2): V_eV}`` —
            one entry per *image-collapsed* pair.  When several images
            of the same pair are registered the values reported here are
            those of the closest (minimum-image) image.
        """
        # Geometry from QE output of the current SCF iteration (in Bohr).

        # ``read_cell_atoms`` returns lattice + positions in Bohr.
        lattice_B, coords_B = self.read_cell_atoms('scf.out')
        lattice_A = lattice_B * BOHR_RADIUS_ANGS
        coords_A = coords_B * BOHR_RADIUS_ANGS
        recip = 2 * np.pi * np.linalg.inv(lattice_B).T  # Bohr^-1

        # Refresh image vectors of the registered pairs from this geometry
        # (they were originally computed from the input-template lattice
        # in :meth:`set_intersite_pairs`; small rounding differences are
        # possible).
        for full_key, meta in self.vPairs.items():
            na, nb, nc = full_key[4], full_key[5], full_key[6]
            R_A = na * lattice_A[0] + nb * lattice_A[1] + nc * lattice_A[2]
            i1, i2 = full_key[2], full_key[3]
            d_vec = coords_A[i2 - 1] + R_A - coords_A[i1 - 1]
            meta['R_cart'] = R_A
            meta['distance'] = float(np.linalg.norm(d_vec))

        kpnts, kwght, Sks, Hks_up, Hks_dn = self.read_ham_data(self.nspin)
        if self.nspin == 1:
            Hks_dn = Hks_up

        # Intersite V requires the genuine non-orthogonal atomic overlap S(k):
        # the off-site S_IJ(k) blocks carry the bond charge that defines
        # n^{IJ}(R) and the denominator of Eq. (8).  With the current PAOFLOW
        # code both the internal-basis path (use_local_basis=True, any
        # configuration) and the projwfc.x path store the true S(k) in
        # kovp.npy, so the check below is a safety net for stale output
        # written by older PAOFLOW versions that erroneously dumped S(k) = I.
        if self._overlap_is_identity(Sks):
            raise RuntimeError(
                'Intersite Hubbard V requires the true non-orthogonal atomic '
                'overlap S(k), but kovp.npy contains the identity matrix. '
                'This indicates a stale kovp.npy written by an older PAOFLOW '
                'version that incorrectly set S(k) = I for the internal '
                'projection path. Delete the output directory and re-run the '
                'ACBN0 driver so that projections() recomputes the genuine '
                'S(k) and writes it to kovp.npy.'
            )

        # Convert k-points to Cartesian Bohr^-1 if needed.
        if kpnts_are_cartesian:
            k_cart = kpnts
        else:
            k_cart = kpnts @ recip  # (nk, 3)

        state_lines = None if self.use_local_basis else self._parse_state_lines('projwfc.out')

        # Cache the per-k generalized eigendecomposition once per spin
        # channel; reused across every (I, J) pair below so we don't
        # re-diagonalize H(k), S(k) for each Hubbard pair.
        eigvec_up = self._eigh_all_k(Hks_up, Sks)
        eigvec_dn = self._eigh_all_k(Hks_dn, Sks) if self.nspin == 2 else eigvec_up

        # Collapse images to their minimum-image representative per
        # (l1, l2, i1, i2) (these are the keys that QE actually carries).
        best_image = {}
        for full_key, meta in self.vPairs.items():
            l1, l2, i1, i2, na, nb, nc = full_key
            key = (l1, l2, i1, i2)
            prev = best_image.get(key)
            if prev is None or meta['distance'] < prev[1]['distance']:
                best_image[key] = (full_key, meta)

        new_V = {}
        for key, (full_key, meta) in best_image.items():
            l1, l2, i1, i2 = key
            ele1, orb1 = l1.split('-')
            ele2, orb2 = l2.split('-')
            L1 = self._orbital_L(orb1)
            L2 = self._orbital_L(orb2)

            if self.use_local_basis:
                basis_I = self._site_basis_indices_local(i1, L1, orb1.upper())
                basis_J = self._site_basis_indices_local(i2, L2, orb2.upper())
            else:
                basis_I = self._site_basis_indices(state_lines, i1, L1)
                basis_J = self._site_basis_indices(state_lines, i2, L2)
            if basis_I.size == 0 or basis_J.size == 0:
                raise RuntimeError(
                    f'No PAO states found for {key!r}: '
                    f'basis_I.size={basis_I.size}, basis_J.size={basis_J.size}'
                )

            R_bohr = meta['R_cart'] * ANGS_TO_BOHR

            # --- σ = up (and σ = dn when spin-polarized) -----------------
            up = self._pair_density_matrices(
                basis_I,
                basis_J,
                Hks_up,
                Sks,
                k_cart,
                kwght,
                R_bohr,
                eigvec_cache=eigvec_up,
            )
            if self.nspin == 2:
                dn = self._pair_density_matrices(
                    basis_I,
                    basis_J,
                    Hks_dn,
                    Sks,
                    k_cart,
                    kwght,
                    R_bohr,
                    eigvec_cache=eigvec_dn,
                )
            else:
                # Spin-restricted: split the doubly-occupied DM in half
                # so that the on-site I=J case reproduces the existing
                # ACBN0 result (which folds in the factor of 2 through
                # the (a_b + ab_ba) spin combination).
                dn = {k: v.copy() for k, v in up.items()}

            # --- Denominator (Eq. 8 denom of Lee-Son PRR 2020) ----------
            # The denominator uses the *bare* occupation matrices n
            # (Eq. 2), NOT the renormalized P (Eq. 5).  This asymmetry
            # is the whole point of the ACBN0-like construction: the
            # numerator carries the manifold-weight factor N_w (through
            # P), while the denominator does not.  The N_w-induced
            # difference between num and den is what yields the proper
            # orbital-character-dependent screening of V_IJ.
            den = 0.0
            for nII in (up['n_II'], dn['n_II']):
                for nJJ in (up['n_JJ'], dn['n_JJ']):
                    den += float((np.diag(nII).real[:, None] * np.diag(nJJ).real[None, :]).sum())
            for nIJ, nJI in [(up['n_IJ'], up['n_JI']), (dn['n_IJ'], dn['n_JI'])]:
                # Σ_{ij} n^{IJ}_{ij} n^{JI}_{ji}  (note the transpose)
                den -= float((nIJ * nJI.T).real.sum())

            # --- Numerator (Eq. 8 num): launch the MPI kernel -----------
            lbl1 = orb1.upper() if self.use_local_basis else None
            lbl2 = orb2.upper() if self.use_local_basis else None
            gauss_I = self._atom_shell_gaussians(ele1, coords_A[i1 - 1], L1, lbl1)
            gauss_J = self._atom_shell_gaussians(
                ele2,
                coords_A[i2 - 1] + meta['R_cart'],
                L2,
                lbl2,
            )
            if len(gauss_I) != basis_I.size or len(gauss_J) != basis_J.size:
                raise RuntimeError(
                    'Mismatch between PAO basis size and Gaussian shell '
                    f'size for pair {key!r}: '
                    f'PAO {basis_I.size}/{basis_J.size} vs Gauss '
                    f'{len(gauss_I)}/{len(gauss_J)}'
                )

            data = {
                'gauss_I': gauss_I,
                'gauss_J': gauss_J,
                'P_II_up': up['P_II'],
                'P_II_dn': dn['P_II'],
                'P_JJ_up': up['P_JJ'],
                'P_JJ_dn': dn['P_JJ'],
                'P_IJ_up': up['P_IJ'],
                'P_IJ_dn': dn['P_IJ'],
                'P_JI_up': up['P_JI'],
                'P_JI_dn': dn['P_JI'],
            }
            datapath = join(self.outputdir, 'data_v.pkl')
            with open(datapath, 'wb') as f:
                pickle.dump(data, f)

            self._write_compute_hartree_v(datapath)
            self._launch_compute_hartree_v()

            with open(join(self.outputdir, 'tmp_v.pkl'), 'rb') as f:
                num = pickle.load(f)['num']

            # The 1/2 prefactor in Eq. (8) accounts for double-counting
            # of the (I,J) and (J,I) entries when summing over ordered
            # pairs in the energy expression.
            V_IJ = 0.5 * HARTREE_TO_EV * float(num.real) / den if den != 0 else 0.0
            new_V[key] = V_IJ

            with open(f'{l1}_{l2}_{i1}_{i2}_V.txt', 'w') as f:
                f.write(f'pair          : {key}\n')
                f.write(f'image         : ({full_key[4]},{full_key[5]},{full_key[6]})\n')
                f.write(f'distance (A)  : {meta["distance"]:.6f}\n')
                f.write(f'V (eV)        : {V_IJ:.6f}\n')

        return new_V

    def _write_compute_hartree_v(self, datapath):
        with open('compute_hartree_v.py', 'w') as f:
            f.write('from PAOFLOW.ACBN0 import eACBN0_Hartree\n')
            f.write(f"H = eACBN0_Hartree('{datapath}')\n")
            f.write(f"H.intersite_energy('{self.outputdir}')\n")

    def _launch_compute_hartree_v(self):
        python_exec = self._python_exec()
        mpi = getattr(self, 'mpi_hartree', None) or self.mpi_python
        command = f'{mpi} {python_exec} compute_hartree_v.py'
        subprocess.run([tok for tok in command.split(' ') if tok], check=True)

    # ------------------------------------------------------------------ #
    # Phase 4: joint U+V self-consistent loop                             #
    # ------------------------------------------------------------------ #
    def optimize_hubbard_UV(
        self,
        convergence_threshold=0.01,
        max_iter=50,
        mixing=1.0,
        kpnts_are_cartesian=False,
    ):
        """Joint ACBN0 + eACBN0 self-consistent loop.

        Each outer iteration runs ``pw.x`` (scf+nscf), ``projwfc.x``,
        PAOFLOW and then *both* :meth:`run_acbn0` and
        :meth:`run_eacbn0_V`.  Convergence is declared when **all** U
        and V parameters change by less than ``convergence_threshold``
        between consecutive iterations.

        Parameters
        ----------
        convergence_threshold : float, default 0.01
            Maximum allowed absolute change (in eV) of any U or V value
            between iterations.
        max_iter : int, default 50
            Hard cap on the number of outer iterations.
        mixing : float, default 1.0
            Linear-mixing factor applied to **both** U and V: 1.0 fully
            replaces the previous parameters with the freshly-computed
            ones; smaller values dampen oscillations (e.g.
            ``mixing=0.5`` uses ``new = 0.5*old + 0.5*computed``).
        kpnts_are_cartesian : bool, default False
            Forwarded to :meth:`run_eacbn0_V`.

        Raises
        ------
        RuntimeError
            If convergence is not achieved within ``max_iter`` iterations.
        """
        if not self.vPairs:
            raise RuntimeError(
                'No intersite V pairs registered. Call '
                'set_intersite_pairs(...) before optimize_hubbard_UV.'
            )

        print('\nBeginning joint U+V self-consistent loop.\n')
        for itr in range(1, max_iter + 1):
            print(f'Iteration #{itr}\n')

            self.run_dft(self.prefix, self.uspecies, self.uVals)

            save_prefix = self.blocks['control']['prefix'].strip('"').strip("'")
            self.run_paoflow(self.prefix, save_prefix)

            new_U = self.run_acbn0(self.prefix)
            new_V = self.run_eacbn0_V(kpnts_are_cartesian=kpnts_are_cartesian)

            # ---- Convergence check + mixing -------------------------
            converged = True
            print('\nNew U values:')
            for k, v in new_U.items():
                old = self.uVals[k]
                mixed = mixing * v + (1.0 - mixing) * old
                print(f'  {k} : old={old:.4f}  new={v:.4f}  mixed={mixed:.4f}')
                if abs(mixed - old) > convergence_threshold:
                    converged = False
                new_U[k] = mixed

            print('\nNew V values:')
            for k, v in new_V.items():
                old = self.vVals.get(k, 0.0)
                mixed = mixing * v + (1.0 - mixing) * old
                l1, l2, i1, i2 = k
                print(f'  {l1} {l2} {i1} {i2} : old={old:.4f}  new={v:.4f}  mixed={mixed:.4f}')
                if abs(mixed - old) > convergence_threshold:
                    converged = False
                new_V[k] = mixed
            print(flush=True)

            self.uVals = new_U
            for k, v in new_V.items():
                self.vVals[k] = v

            if converged:
                print(f'Converged after {itr} iteration(s).')
                return

        raise RuntimeError(f'Joint U+V loop did not converge in {max_iter} iterations.')
