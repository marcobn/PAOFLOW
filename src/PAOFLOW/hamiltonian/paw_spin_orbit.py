r"""PAW spin-orbit operator in the PAO basis of a collinear (or non-magnetic) scalar-relativistic run.

The one-centre spin-orbit term that VASP adds inside the PAW spheres (second variation on the
scalar-relativistic partial waves),

.. math::

    V_{SO} = \sum_a \sum_{ij} |\tilde p^a_i\rangle\,\xi^a_{ij}\,
             \tfrac{1}{2}\mathbf L\cdot\boldsymbol\sigma\,\langle\tilde p^a_j|,
    \qquad
    \xi_{ij} = \int_0^{r_{PAW}} u^{AE}_i(r)\,\xi(r)\,u^{AE}_j(r)\,dr,
    \qquad
    \xi(r) = \frac{K(r)}{2c^2}\frac{1}{r}\frac{dV_{AE}}{dr},\;
    K(r) = \Bigl(1 - \frac{V_{AE}(r)}{2c^2}\Bigr)^{-2}

(Hartree atomic units; :math:`u = r\phi` the all-electron partial waves, same :math:`l > 0`,
:math:`V_{AE}` the spherical all-electron potential of the dataset, nucleus included), is
projected on the PAO basis of PAOFLOW:

* ``mode='bloch'`` (k dependent), at every k-point of the DFT grid, with the PAO orbitals
  Löwdin-orthonormalised in the augmented metric (as :func:`~PAOFLOW.projection.do_atwfc_proj.
  augmented_proj_k`), :math:`B = \langle\beta|\tilde\phi\rangle`:

  - ``raw``: :math:`A(\mathbf k) = B^\dagger\,\Xi\,B`, the operator on the PAO subspace;
  - ``band``: :math:`a\,V\,a^\dagger`, the operator between the bands that build ``H``
    (:func:`~PAOFLOW.hamiltonian.do_build_pao_hamiltonian.select_bands`), mapped by their
    normalised projections :math:`a`;
  - ``pert``: ``band`` plus :math:`T + T^\dagger`, the first-order rotation of the kept
    subspace by :math:`V` (excluded band m, kept band n, weight
    :math:`(E_n-\eta)/(E_n-E_m)`): the first-order change of PAOFLOW's
    :math:`aEa^\dagger + \eta(1 - aa^\dagger)` (``shift_type=1``).

  :math:`A(\mathbf R)` is the inverse FFT on the k grid, with the R index of ``HRs``.
* ``mode='onsite'`` (k independent), R = 0 and same atom only, no wavefunctions:

  - ``partial_wave``: :math:`\xi_{ii}\,\mathbf L\cdot\mathbf S` of each bound partial wave on the
    PAO shell with the same label (unbound PAO shells get none);
  - ``projected``: the one-centre limit of the PAW operator,
    :math:`\xi_{\mu\nu} = \sum_{ij}\langle\phi_\mu|\tilde p_i\rangle\xi_{ij}\langle\tilde p_j|
    \phi_\nu\rangle` (radial overlaps from the reciprocal-space tables, up to the wavefunction
    cutoff), Löwdin-normalised with the one-centre augmented overlap of each (atom, l).

Block order of every operator: ``[all orbitals spin up][all orbitals spin down]`` (the order of
:meth:`~PAOFLOW.PAOFLOW.PAOFLOW.adhoc_spin_orbit` and ``spinor_basis``); L.S in the QE real-harmonic
basis with Condon-Shortley signs (:func:`~PAOFLOW.hamiltonian.do_spin_orbit._shell_soc_block`).

Only :func:`ae_soc_radial` depends on the DFT code (POTCAR implemented; UPF for the QE port).
Plan and validation: ``docs/internals/paw-soc-plan.md``.
"""

from __future__ import annotations

import numpy as np

AUTOA = 0.529177210903  # angstrom per bohr
HARTREE_EV = 27.211386245988
C_AU = 137.035999084  # speed of light (Hartree a.u.)
OPERATORS = ('raw', 'band', 'pert')


# --------------------------------------------------------------------------- radial data
def ae_soc_radial(dataset) -> dict:
    """All-electron radial data of one PAW dataset for the spin-orbit strengths.

    Parameters
    ----------
    dataset : PotcarDataset or UPF
        Dataset of the species (:func:`PAOFLOW.inputs.pseudopotentials.load_pseudopotentials`).

    Returns
    -------
    dict
        ``r`` (bohr, up to the PAW radius), ``v`` (spherical AE potential, Hartree, nucleus
        included), ``u`` (AE partial waves :math:`r\\phi`, one per projector, on ``r``),
        ``l`` (per projector), ``bound`` (list of ``(label, projector)`` of the bound partial
        waves, e.g. ``('3D', 2)``), ``Z``, ``source``.

    Raises
    ------
    NotImplementedError
        For UPF datasets (QE): ``PP_PAW/PP_AE_VLOC`` is not parsed yet.
    """
    from ..inputs.read_potcar import PotcarDataset

    if isinstance(dataset, PotcarDataset):
        from ..arpes.atomic_radial import atomic_number

        # the stored grid of the POTCAR ends at the PAW sphere
        r = np.asarray(dataset._grid_angstrom, dtype=float) / AUTOA
        n = r.size
        Z = atomic_number(dataset.element)
        # The POTCAR 'aepotential' is the AE potential WITHOUT the nuclear Coulomb term (r V -> 0 at
        # the nucleus, -Z_val/r at the sphere edge). Checked on Cr_pv / S / Br (CrSBr, 22 Nov 2026):
        # xi of Br 4p 0.337, Cr 3d 0.050, S 3p 0.061 eV vs the lambda fitted to the SCF SOC bands
        # 0.338 / 0.049 / 0.055.
        v = np.asarray(dataset._potae_ev, dtype=float) / HARTREE_EV - Z / r
        return {
            'r': r,
            'v': v,
            'u': [np.asarray(w, dtype=float)[:n] for w in dataset.aewfc],
            'l': [int(b['l']) for b in dataset.beta],
            'bound': [(o['label'].upper(), int(o['projector'])) for o in dataset.pswfc],
            'Z': Z,
            'source': 'POTCAR %s' % getattr(dataset, 'title', dataset.element),
        }
    raise NotImplementedError(
        'PAW spin-orbit strengths from a UPF dataset (QE): the all-electron potential '
        '(PP_PAW/PP_AE_VLOC) and the PAW radius are not parsed yet (see '
        'docs/internals/paw-soc-plan.md, QE port)'
    )


def soc_radial_kernel(r: np.ndarray, v: np.ndarray) -> np.ndarray:
    """:math:`\\xi(r) = K(r)/(2c^2)\\,(1/r)\\,dV/dr` (Hartree / bohr^2 a.u.), :math:`K = (1 - V/2c^2)^{-2}`."""
    dvdr = np.gradient(v, r)
    K = 1.0 / (1.0 - v / (2.0 * C_AU**2)) ** 2
    return K / (2.0 * C_AU**2) * dvdr / r


def xi_matrix(radial: dict) -> np.ndarray:
    """Spin-orbit radial integrals :math:`\\xi_{ij}` (eV) between the AE partial waves, same l > 0.

    Parameters
    ----------
    radial : dict
        Output of :func:`ae_soc_radial`.

    Returns
    -------
    np.ndarray, shape ``(nbeta, nbeta)``
    """
    r, u, ls = radial['r'], radial['u'], radial['l']
    xir = soc_radial_kernel(r, radial['v'])
    nb = len(ls)
    X = np.zeros((nb, nb))
    for i in range(nb):
        for j in range(nb):
            if ls[i] == ls[j] and ls[i] > 0:
                X[i, j] = np.trapezoid(u[i] * u[j] * xir, r) * HARTREE_EV
    return X


def ls_block(l: int) -> np.ndarray:
    """``(2(2l+1), 2(2l+1))`` block of :math:`\\mathbf L\\cdot\\mathbf S` (spin along z), [up m][down m]."""
    from .do_spin_orbit import _shell_soc_block

    return _shell_soc_block(0.0, 0.0, l)


def projector_soc_matrix(kb, xi: dict) -> np.ndarray:
    """:math:`\\Xi` in the spinor projector basis, spin-block order [all projectors up][all down].

    Parameters
    ----------
    kb : KleinmanBylanderProjectors
        Projectors of the run (``AugmentedOverlap.kb``).
    xi : dict
        ``{species: xi_ij (eV)}`` (:func:`xi_matrix`).

    Returns
    -------
    np.ndarray, shape ``(2 nproj, 2 nproj)``, complex, Hermitian (eV)
    """
    P = kb.nproj
    atom_p, l_p, nb_p = kb.atom_of_projector, kb.l_of_projector, kb._nb
    spec = kb.species_of_atom
    Xi = np.zeros((2 * P, 2 * P), dtype=complex)
    p = 0
    while p < P:  # one (atom, nb) channel = 2l+1 consecutive projectors
        l = int(l_p[p])
        n = 2 * l + 1
        q = 0
        while q < P:
            lq = int(l_p[q])
            nq = 2 * lq + 1
            if atom_p[q] == atom_p[p] and lq == l and l > 0:
                x = xi[spec[atom_p[p]]][nb_p[p], nb_p[q]]
                if x != 0.0:
                    blk = x * ls_block(l)
                    ip, iq = np.arange(p, p + n), np.arange(q, q + n)
                    for s1 in range(2):
                        for s2 in range(2):
                            Xi[np.ix_(s1 * P + ip, s2 * P + iq)] += blk[
                                s1 * n : (s1 + 1) * n, s2 * n : (s2 + 1) * n
                            ]
            q += nq
        p += n
    if not np.allclose(Xi, Xi.conj().T):
        raise RuntimeError('the projector spin-orbit matrix is not Hermitian')
    return Xi


def soc_like(A: np.ndarray, N: int) -> np.ndarray:
    """SOC-like class of a spinor operator: :math:`i\\,\\mathrm{Im}` of the spin components
    :math:`A_x, A_y, A_z` (element-wise, any trailing axes), the spin-independent part dropped.

    With ``A = A_0 + sum_a A_a sigma_a``, returns ``sum_a (i Im A_a) sigma_a``.
    """
    uu, ud, du, dd = A[:N, :N], A[:N, N:], A[N:, :N], A[N:, N:]
    Ax, Ay, Az = (ud + du) / 2, 1j * (ud - du) / 2, (uu - dd) / 2
    Ax, Ay, Az = 1j * Ax.imag, 1j * Ay.imag, 1j * Az.imag
    top = np.concatenate([Az, Ax - 1j * Ay], axis=1)
    bot = np.concatenate([Ax + 1j * Ay, -Az], axis=1)
    return np.concatenate([top, bot], axis=0)


# --------------------------------------------------------------------------- Bloch operator
def _first_order_weight(e_sel, e_out, eta, where):
    """``(E_n - eta) / (E_n - E_m)`` (n selected, m excluded); 0/0 at the shift set to 0."""
    num = np.broadcast_to(e_sel[None, :] - eta, (len(e_out), len(e_sel)))
    den = e_sel[None, :] - e_out[:, None]
    tiny = np.abs(den) < 1e-9
    if np.any(tiny & (np.abs(num) >= 1e-9)):
        raise RuntimeError(
            '%s: a selected band is degenerate with an excluded one away from the shift: '
            'the first-order weight is undefined' % where
        )
    # Both bands at the shift: PAOFLOW's a E a^+ + eta (1 - a a^+) is eta whether they mix or not,
    # the first-order term is exactly 0 (CrSBr ripple_y7_A1.50, 30 Nov 2026).
    return np.where(tiny, 0.0, num / np.where(tiny, 1.0, den)), int(tiny.sum())


def bloch_k(data_controller, augmentation, basis, Xi, ik, operators=OPERATORS, image=None):
    """The PAW spin-orbit operator in the PAO basis at one k-point (both spins).

    Parameters
    ----------
    data_controller : DataController
        ``my_eigsmat``, ``bnd``, ``shift``, ``pthr_local`` / ``pthr``, ``nspin``, ``dftSO``.
    augmentation : AugmentedOverlap
        Projectors and augmentation charges of the run.
    basis : list of dict
        PAO basis (``arry['basis']``).
    Xi : np.ndarray ``(2P, 2P)``
        :func:`projector_soc_matrix`.
    ik : int
        k-point index (DFT order).
    operators : tuple of str
        Subset of ``('raw', 'band', 'pert')``.
    image : tuple or None
        ``(S, t, tr)``: evaluate at the image ``(+/-) S k`` of the k-point, with the wavefunctions
        of :func:`image_wfc`; ``None``: at ``k``.

    Returns
    -------
    out : dict
        ``{operator: (2N, 2N) complex}`` (eV).
    info : dict
        ``orthonormality`` (largest deviation of the Löwdin orbitals), ``nsel`` (selected bands
        per spin), ``ndeg`` (0/0 pairs at the shift).
    """
    from ..projection.augmentation import k_plus_g_vectors
    from ..projection.do_atwfc_proj import calc_atwfc_k, loewdin_factor
    from .do_build_pao_hamiltonian import select_bands

    arry, attr = data_controller.data_dicts()
    bnd, eta = int(attr['bnd']), float(attr['shift'])
    pthr_local = attr.get('pthr_local', 0.5 * attr.get('pthr', 0.95))
    eigs = arry['my_eigsmat']
    nspin = int(attr['nspin'])
    N = len(basis)
    P = augmentation.nproj
    need_bands = 'band' in operators or 'pert' in operators

    out = {}
    info = {'orthonormality': 0.0, 'nsel': [], 'ndeg': 0}
    ac, bpsi_sel, rest = [], [], []
    for ispin in range(nspin if need_bands else 1):
        gks, wfc = image_wfc(data_controller, ik, ispin, image)
        if ispin == 0:
            phi = calc_atwfc_k(basis, gks, attr['dftSO'])
            beta = augmentation.beta(k_plus_g_vectors(gks))
            becp = augmentation.becp(beta, phi)  # <beta_p|phi_mu>      (P, N)
            Sk = augmentation.overlap(phi, phi, beta, becp, becp)  # <phi|S|phi>
            X = loewdin_factor(Sk)  # phi~ = X phi (rows)
            info['orthonormality'] = float(np.abs(X.conj() @ Sk @ X.T - np.eye(N)).max())
            if 'raw' in operators:
                B = becp @ X.T  # <beta_p|phi~_i>     (P, N)
                Bsp = np.zeros((2 * P, 2 * N), dtype=complex)
                Bsp[:P, :N], Bsp[P:, N:] = B, B
                out['raw'] = Bsp.conj().T @ Xi @ Bsp
        if not need_bands:
            break
        bpsi = augmentation.becp(beta, wfc['wfc'])  # <beta_p|psi_n>      (P, nbnd)
        UU = X.conj() @ augmentation.overlap(phi, wfc['wfc'], beta, becp, bpsi)  # <phi~|S|psi>
        pk = np.real(np.sum(np.conj(UU) * UU, axis=0))
        e = eigs[:, ik, ispin]
        sel = select_bands(e, pk, bnd, eta, pthr_local)
        ac.append(UU[:, sel] / np.sqrt(pk[sel]))
        bpsi_sel.append(bpsi[:, sel])
        info['nsel'].append(len(sel))
        excl = np.setdiff1d(np.arange(len(e)), sel)
        rest.append((UU[:, excl], bpsi[:, excl], e[excl], e[sel]))
    if not need_bands:
        return out, info
    if nspin == 1:  # non-magnetic: the same bands for both spins
        ac, bpsi_sel, rest = ac * 2, bpsi_sel * 2, rest * 2

    Ab = np.zeros((2 * N, 2 * N), dtype=complex)
    T = np.zeros((2 * N, 2 * N), dtype=complex)
    for s1 in range(2):
        for s2 in range(2):
            Xs = Xi[s1 * P : (s1 + 1) * P, s2 * P : (s2 + 1) * P]
            Vb = bpsi_sel[s1].conj().T @ Xs @ bpsi_sel[s2]
            Ab[s1 * N : (s1 + 1) * N, s2 * N : (s2 + 1) * N] = ac[s1] @ Vb @ ac[s2].conj().T
            if 'pert' in operators:
                # coupling of the selected bands n (spin s2) to the excluded bands m (spin s1): the
                # projector a a^+ rotates; first order u_m V_mn a_n^+ (E_n - eta)/(E_n - E_m) + h.c.
                u_out, b_out, e_out, _ = rest[s1]
                e_sel = rest[s2][3]  # E_n of the selected bands of spin s2
                Vmn = b_out.conj().T @ Xs @ bpsi_sel[s2]
                w, nd = _first_order_weight(e_sel, e_out, eta, 'k %d, spins %d%d' % (ik, s1, s2))
                info['ndeg'] += nd
                T[s1 * N : (s1 + 1) * N, s2 * N : (s2 + 1) * N] = (
                    u_out @ (w * Vmn) @ ac[s2].conj().T
                )
    if 'band' in operators:
        out['band'] = Ab
    if 'pert' in operators:
        out['pert'] = Ab + T + T.conj().T
    return out, info


def image_wfc(data_controller, ik, ispin, image=None):
    """Wavefunctions of a DFT k-point, or of its image under a space-group operation.

    For :math:`\\{S|\\mathbf t\\}` (:math:`\\mathbf r \\to S\\mathbf r + \\mathbf t`),
    :math:`\\psi_{S\\mathbf k}(\\mathbf r) = \\psi_{\\mathbf k}(S^{-1}(\\mathbf r - \\mathbf t))`:
    the plane wave :math:`\\mathbf k + \\mathbf G` becomes :math:`S(\\mathbf k + \\mathbf G)`
    with the coefficient times :math:`e^{-iS(\\mathbf k+\\mathbf G)\\cdot\\mathbf t}`. Time
    reversal of a collinear run (``tr``) is complex conjugation within each spin channel,
    :math:`\\mathbf k + \\mathbf G \\to -(\\mathbf k + \\mathbf G)`, no spin flip. Every
    quantity of the PAW spin-orbit operator is a function of the total wavevector
    :math:`\\mathbf k + \\mathbf G`, so the image need not be reduced to the grid representative.

    Parameters
    ----------
    data_controller : DataController
    ik, ispin : int
        DFT k-point and spin.
    image : tuple ``(S, t, tr)`` or None
        Cartesian rotation ``S`` (3, 3), translation ``t`` (bohr) and time reversal (bool).

    Returns
    -------
    gkspace, wfc : dict
        As :func:`PAOFLOW.projection.do_atwfc_proj.read_dft_wfc` (``orthonormalize=False``).
    """
    from ..projection.do_atwfc_proj import read_dft_wfc

    gks, wfc = read_dft_wfc(data_controller, ik, ispin, orthonormalize=False)
    if image is None:
        return gks, wfc
    S, t, tr = image
    bg = np.asarray(gks['bg'], dtype=float)  # columns: reciprocal vectors (bohr^-1)
    xk = np.asarray(gks['xk'], dtype=float)
    G = bg @ np.asarray(gks['mill'], dtype=float)  # (3, npw)
    xk2, G2 = S @ xk, S @ G
    m2 = np.linalg.solve(bg, G2)
    mill2 = np.round(m2).astype(int)
    if np.abs(m2 - mill2).max() > 1e-6:
        raise ValueError('the symmetry operation does not map the reciprocal lattice onto itself')
    c = (
        np.asarray(wfc['wfc'])
        * np.exp(-1j * ((xk2[:, None] + G2) * t[:, None]).sum(axis=0))[None, :]
    )
    if tr:
        xk2, mill2, c = -xk2, -mill2, np.conj(c)
    gks2 = dict(gks)
    gks2['xk'], gks2['mill'] = xk2, mill2
    wfc2 = dict(wfc)
    wfc2['wfc'] = c
    return gks2, wfc2


def k_images(data_controller) -> list:
    """Source of every point of the ``nk1 x nk2 x nk3`` grid (C order, the order of ``Hks``).

    Returns
    -------
    list of tuple ``(ik, image)``
        ``ik`` the DFT k-point (index in ``kpnts_dft``), ``image`` ``None`` (the point itself) or
        ``(S, t, tr)`` (:func:`image_wfc`). Full grids map one to one; symmetry-reduced grids are
        unfolded with the space-group operations of the run that keep each spin channel
        (``sym_rot``, ``sym_shift``, ``sym_TR`` False) and with time reversal.

    Raises
    ------
    ValueError
        If a grid point cannot be reached.
    """
    arry, attr = data_controller.data_dicts()
    grid = np.array([int(attr['nk1']), int(attr['nk2']), int(attr['nk3'])])
    ngrid = int(np.prod(grid))
    kd = np.asarray(arry.get('kpnts_dft', arry['kpnts']), dtype=float)  # cartesian, 2 pi / alat
    b = np.asarray(arry['b_vectors'], dtype=float)  # rows, 2 pi / alat
    binv = np.linalg.inv(b)

    def flat(kcart):
        x = (kcart @ binv) * grid
        if np.abs(x - np.round(x)).max() > 1e-6:
            return None
        return int(np.ravel_multi_index(tuple(np.round(x).astype(int) % grid), tuple(grid)))

    src = [None] * ngrid
    for ik, k in enumerate(kd):
        f = flat(k)
        if f is None:
            raise ValueError('DFT k-point %d is not on the nk1 x nk2 x nk3 grid' % ik)
        if src[f] is not None:
            raise ValueError('DFT k-points %d and %d are the same grid point' % (src[f][0], ik))
        src[f] = (ik, None)
    if all(x is not None for x in src):
        return src

    a = np.asarray(arry['a_vectors'], dtype=float)  # rows, alat
    alat = float(attr['alat'])
    rots = np.asarray(arry['sym_rot'])  # transposed spglib rotations (fractional coordinates)
    shifts = np.asarray(arry['sym_shift'], dtype=float)
    mag_tr = np.asarray(arry.get('sym_TR', np.zeros(len(rots), dtype=bool)), dtype=bool)
    ops = []
    for R, t, flip in zip(rots, shifts, mag_tr):
        if flip:  # maps spin up on spin down: not a symmetry of each collinear channel
            continue
        W = np.asarray(R, dtype=float).T
        S = a.T @ W @ np.linalg.inv(a.T)
        ops.append((S, (a.T @ t) * alat))
    for ik, k in enumerate(kd):
        for S, t in ops:
            for tr in (False, True):
                kk = -(S @ k) if tr else S @ k
                f = flat(kk)
                if f is not None and src[f] is None:
                    src[f] = (ik, (S, t, tr))
    missing = [f for f, x in enumerate(src) if x is None]
    if missing:
        raise ValueError(
            '%d of %d grid points are not images of the DFT k-points under the symmetry '
            'operations of the run' % (len(missing), ngrid)
        )
    return src


class _dft_kpoints:
    """Context: ``kpnts`` and ``nkpnts`` of the DFT files while the wavefunctions are read
    (``pao_hamiltonian(expand_wedge=True)`` replaces them by the full grid on rank 0)."""

    def __init__(self, data_controller):
        self.arry, self.attr = data_controller.data_dicts()

    def __enter__(self):
        self.saved = (self.arry['kpnts'], self.attr['nkpnts'])
        if 'kpnts_dft' in self.arry:
            self.arry['kpnts'] = self.arry['kpnts_dft']
            self.attr['nkpnts'] = int(self.attr['nkpnts_dft'])
        return self

    def __exit__(self, *exc):
        self.arry['kpnts'], self.attr['nkpnts'] = self.saved
        return False


def bloch_operator(data_controller, Xi, operators=OPERATORS):
    """:math:`A(\\mathbf R)` of the PAW spin-orbit operator (``mode='bloch'``) on every rank.

    The operator is evaluated at every point of the k grid: from the DFT wavefunctions of the
    point, or of a DFT k-point it is the image of (symmetry-reduced runs, :func:`k_images`).
    Grid points are distributed over the ranks with ``scatter_full``.

    Returns
    -------
    A_R : dict
        ``{operator: (2N, 2N, nk1, nk2, nk3) complex}`` (eV), the R index of ``HRs``.
    info : dict
        Worst orthonormality, selected bands per k and spin (min, max), 0/0 pairs, number of
        grid points obtained by symmetry.
    """
    from mpi4py import MPI

    from ..utils.communication import gather_full, scatter_full

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    arry, attr = data_controller.data_dicts()
    aug = arry['augmentation']
    basis = arry['basis']
    N = len(basis)
    grid = (int(attr['nk1']), int(attr['nk2']), int(attr['nk3']))
    ngrid = int(np.prod(grid))
    with _dft_kpoints(data_controller):
        src = k_images(data_controller)
        f_local = scatter_full(np.arange(ngrid, dtype=int), attr['npool'])
        loc = {op: np.zeros((f_local.size, 2 * N, 2 * N), dtype=complex) for op in operators}
        worst, nsel, ndeg = 0.0, [], 0
        for i, f in enumerate(f_local):
            ik, image = src[int(f)]
            res, inf = bloch_k(data_controller, aug, basis, Xi, ik, operators, image)
            for op in operators:
                loc[op][i] = res[op]
            worst = max(worst, inf['orthonormality'])
            nsel += inf['nsel']
            ndeg += inf['ndeg']
    worst = comm.allreduce(worst, op=MPI.MAX)
    ndeg = comm.allreduce(ndeg, op=MPI.SUM)
    nsel_all = [x for part in comm.allgather(nsel) for x in part]
    A_R = {}
    for op in operators:
        full = gather_full(loc[op], attr['npool'])
        if rank == 0:
            Ak = np.ascontiguousarray(np.moveaxis(full, 0, 2)).reshape((2 * N, 2 * N) + grid)
            A = np.fft.ifftn(Ak, axes=(2, 3, 4))
        else:
            A = np.empty((2 * N, 2 * N) + grid, dtype=complex)
        comm.Bcast(A, root=0)
        A_R[op] = A
        del loc[op]
    info = {
        'orthonormality': worst,
        'nsel': (min(nsel_all), max(nsel_all)) if nsel_all else None,
        'ndeg': ndeg,
        'from_symmetry': sum(1 for x in src if x[1] is not None),
    }
    return A_R, info


# --------------------------------------------------------------------------- on-site operator
def _shells(basis):
    """``[(atom index, species, label, l, [orbital indices])]`` of the PAO basis (consecutive m)."""
    out = []
    i = 0
    N = len(basis)
    while i < N:
        b = basis[i]
        l = int(b['l'])
        n = 2 * l + 1
        idx = list(range(i, i + n))
        if any(basis[k]['label'] != b['label'] or int(basis[k]['l']) != l for k in idx):
            raise ValueError(
                'PAO basis: shell %s at orbital %d is not contiguous' % (b['label'], i)
            )
        out.append((b['tau'], b['atom'], b['label'].upper(), l, idx))
        i += n
    # atom index from the position
    taus = []
    res = []
    for tau, sp, lab, l, idx in out:
        key = tuple(np.round(np.asarray(tau, dtype=float), 8))
        if key not in taus:
            taus.append(key)
        res.append((taus.index(key), sp, lab, l, idx))
    return res


def onsite_partial_wave(basis, radial: dict, xi: dict) -> tuple[np.ndarray, dict]:
    """On-site :math:`\\xi_{ii}\\mathbf L\\cdot\\mathbf S` of the bound partial waves (R = 0 block).

    Returns
    -------
    A0 : np.ndarray ``(2N, 2N)`` (eV)
    lam : dict ``{(species, label): xi (eV)}`` used
    """
    N = len(basis)
    A0 = np.zeros((2 * N, 2 * N), dtype=complex)
    lam = {}
    for _, sp, lab, l, idx in _shells(basis):
        if l == 0:
            continue
        match = [p for (blab, p) in radial[sp]['bound'] if blab == lab]
        if not match:
            continue
        p = match[0]
        if radial[sp]['l'][p] != l:
            raise ValueError(
                '%s %s: bound partial wave %d has l %d' % (sp, lab, p, radial[sp]['l'][p])
            )
        x = float(xi[sp][p, p])
        lam[(sp, lab)] = x
        ii = idx + [N + k for k in idx]
        A0[np.ix_(ii, ii)] += x * ls_block(l)
    return A0, lam


def onsite_projected(data_controller, xi: dict) -> tuple[np.ndarray, dict]:
    """One-centre limit of the PAW spin-orbit operator on each atom's own PAO shells (R = 0).

    Radial overlaps :math:`\\langle\\tilde p_i|\\phi_\\mu\\rangle` from the reciprocal-space tables
    of the projectors and of the PAO orbitals, :math:`(2/\\pi)\\int_0^{q_c} q^2 p_l(q)\\phi_l(q)dq`
    with :math:`q_c = \\sqrt{E_{cut}}` (the plane waves of the Bloch operator); per (atom, l) the
    shells are Löwdin-orthonormalised with the one-centre augmented overlap
    :math:`O + B^T Q B`, then :math:`\\xi_{\\mu\\nu} = (S^{-1/2} B^T\\xi B S^{-1/2})_{\\mu\\nu}`.

    Returns
    -------
    A0 : np.ndarray ``(2N, 2N)`` (eV)
    lam : dict ``{(species, label, label'): xi (eV)}`` (radial matrix per atom species)
    """
    from ..elphon.pseudopotential_terms import lagrange4

    arry, attr = data_controller.data_dicts()
    kb = arry['augmentation'].kb
    basis = arry['basis']
    N = len(basis)
    omega = float(attr['omega'])
    qc = np.sqrt(float(attr['ecutwfc']))
    q = np.linspace(0.0, qc, 4001)
    # both tables carry 4 pi / sqrt(Omega); int r^2 p R dr = (2/pi) int q^2 p_l(q) R_l(q) dq
    norm = omega / (8.0 * np.pi**3)
    A0 = np.zeros((2 * N, 2 * N), dtype=complex)
    lam = {}
    shells = _shells(basis)
    atoms = sorted({a for a, *_ in shells})
    for a in atoms:
        mine = [s for s in shells if s[0] == a]
        sp = mine[0][1]
        lll = kb.lll[sp]
        Q = kb.qqq[sp] if kb.qqq[sp] is not None else np.zeros((len(lll), len(lll)))
        for l in sorted({s[3] for s in mine if s[3] > 0}):
            sh = [s for s in mine if s[3] == l]
            proj = [i for i, li in enumerate(lll) if li == l]
            if not proj:
                continue
            pq = np.array([lagrange4(kb.tables[sp][i], q, kb.dq) for i in proj])  # (np, nq)
            fq = np.array(
                [np.interp(q, basis[s[4][0]]['qmesh'], basis[s[4][0]]['wfc_g']) for s in sh]
            )
            w = q**2
            B = np.trapezoid(pq[:, None, :] * fq[None, :, :] * w, q, axis=2) * norm  # (np, nsh)
            O = np.trapezoid(fq[:, None, :] * fq[None, :, :] * w, q, axis=2) * norm
            Qs = Q[np.ix_(proj, proj)]
            S = O + B.T @ Qs @ B
            e, V = np.linalg.eigh(S)
            Sm = V @ np.diag(e**-0.5) @ V.T
            Xr = Sm @ (B.T @ xi[sp][np.ix_(proj, proj)] @ B) @ Sm
            blk = ls_block(l)
            for i1, s1 in enumerate(sh):
                for i2, s2 in enumerate(sh):
                    lam[(sp, s1[2], s2[2])] = float(Xr[i1, i2])
                    r1 = s1[4] + [N + k for k in s1[4]]
                    r2 = s2[4] + [N + k for k in s2[4]]
                    A0[np.ix_(r1, r2)] += Xr[i1, i2] * blk
    return A0, lam
