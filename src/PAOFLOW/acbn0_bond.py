r"""Bond Hubbard correction of tetrahedral sp semiconductors (sACBN0 bond U), from the PAO Hamiltonian alone.

The Hubbard manifold is the four occupied bond functions of the cell of a diamond or zinc-blende crystal. Their
projector is the occupied sp projector :math:`P_B(\mathbf k)`, the bands ``nsemi .. nocc-1`` of the PAO spectrum
(without the semicore d below them), and the Dudarev term with :math:`n_b = 1` is the scissor

.. math::

    \delta V(\mathbf k) = -\frac{U}{2}\,P_B(\mathbf k),

brought back to :math:`H(\mathbf R)` on the :math:`n^3` grid of the DFT run and Fourier interpolated elsewhere. The
eigenvectors do not change and the occupied sp bands go down by :math:`U/2`. Where the sp gap at a grid k is below
``gap_threshold`` (a band order closed or inverted at :math:`\Gamma` in PBE, as in Ge), :math:`P_B(\mathbf k)` is
instead spanned by the four states of largest bond character among the sp bands up to ``window`` eV above band
``nocc-1`` (the window is never cut inside a degenerate cluster).

The bond guesses are the sp3 hybrids :math:`h = (s \pm \sqrt3\,\hat{\mathbf d}\cdot\mathbf p)/2` of the valence s
and p shells of the two atoms along each nearest-neighbour bond. The sign of the lattice vectors of the blocks
:math:`H(\mathbf R)`, the order of the p orbitals and their signs are fixed by the largest
:math:`{\rm Tr}\,\rho P_B^{\rm guess}`: the guesses are bonding, so the right convention gives the largest weight
on the occupied states.

:math:`U` is the self-interaction of the bond function screened by the electronic dielectric constant,
:math:`U = (ww|ww)/\varepsilon_1(0)`, iterated to self-consistency, since :math:`\varepsilon_1(0)` depends on
:math:`U` through the gap. The bond functions are built from the PAO orbitals alone:

1. Bloch functions in the projected Löwdin gauge, :math:`C(\mathbf k) = P_B G (G^\dagger P_B G)^{-1/2}`, with
   :math:`G(\mathbf k)` the four bond guesses of atom 0 as Bloch sums with explicit phases (smooth in k);
2. the PAO Bloch functions rebuilt on plane waves (:class:`PAOFLOW.acbn0_rpa.PlaneWaveStates`, the states of the
   exact matrix elements of sACBN0);
3. :math:`w(\mathbf r + \mathbf T) = N^{-1}\sum_{\mathbf k} e^{i\mathbf k\cdot(\mathbf r+\mathbf T)}
   u_{\mathbf k}(\mathbf r)/\sqrt\Omega` by one FFT over the k grid, on the :math:`n^3` supercell;
4. :math:`(ww|ww) = V^{-1}\sum_{\mathbf G}|n(\mathbf G)|^2 v(\mathbf G)`, :math:`n = |w|^2`, with the Coulomb
   potential cut at :math:`R_c` (Spencer and Alavi), :math:`v(G) = 4\pi(1-\cos GR_c)/G^2`: the isolated
   self-interaction when the density lies inside a sphere of diameter :math:`R_c` and :math:`R_c` plus that
   diameter is shorter than :math:`L_{\min}`, the shortest supercell vector. It is reported at
   :math:`R_c = 0.35`, 0.45 and 0.5 :math:`L_{\min}` (a dependence on :math:`R_c` means tails or images); the value
   used is the one at 0.45.

Conventions: :math:`H(\mathbf k) = \sum_{\mathbf R} e^{2\pi i\mathbf k\cdot\mathbf R} H(\mathbf R)` with
``k = rgrid(n)/n`` and ``R = rgrid(n)`` (the indices of ``HRs``). The flat order of :func:`rgrid` is the C order of
the FFT index grid (value = index mod n), so the sums over k and R are FFTs (:func:`r_to_k`, :func:`k_to_r`).

The methods :meth:`PAOFLOW.PAOFLOW.PAOFLOW.bond_function`, :meth:`~PAOFLOW.PAOFLOW.PAOFLOW.bond_hubbard` and
:meth:`~PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0` drive this module.
"""

import itertools
import json
import os
import time

import numpy as np

HA = 27.211386245988  # eV
BOHR_A = 0.529177210903

_PERIODS = (
    'H He',
    'Li Be B C N O F Ne',
    'Na Mg Al Si P S Cl Ar',
    'K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr',
    'Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe',
    'Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn',
)


def valence_sp(elem: str) -> tuple:
    """Labels of the valence s and p shells of ``elem``: ns and np with n the period (C 2S 2P, Ga 4S 4P)."""
    for n, row in enumerate(_PERIODS, start=1):
        if elem in row.split():
            if n == 1:
                raise ValueError(f'{elem} has no valence p shell')
            return f'{n}S', f'{n}P'
    raise ValueError(f"unknown element {elem!r}; pass sp_shells={{'{elem}': ('nS', 'nP')}}")


def element_of(label: str) -> str:
    """Chemical symbol of an atom label ('Ga1' -> 'Ga')."""
    return ''.join(c for c in label if c.isalpha())


# ---------------------------------------------------------------------------------------------------------------
# k <-> R on the n^3 grid
# ---------------------------------------------------------------------------------------------------------------


def rgrid(n: int) -> np.ndarray:
    """Integer vectors of the n^3 grid, (n^3, 3), value = index mod n folded into [-n/2, n/2), in C order."""
    r = np.arange(n)
    r[r >= (n + 1) // 2] -= n
    return np.array(np.meshgrid(r, r, r, indexing='ij')).reshape(3, -1).T


def r_to_k(XR: np.ndarray, n: int) -> np.ndarray:
    """sum_R exp(2 pi i k.R) X(R) on the n^3 grid, X of shape (n^3, ...) in the rgrid order (= N ifftn)."""
    return (np.fft.ifftn(XR.reshape((n, n, n) + XR.shape[1:]), axes=(0, 1, 2)) * n**3).reshape(
        XR.shape
    )


def k_to_r(Xk: np.ndarray, n: int) -> np.ndarray:
    """N^-1 sum_k exp(-2 pi i k.R) X(k), the inverse of r_to_k (= fftn / N)."""
    return (np.fft.fftn(Xk.reshape((n, n, n) + Xk.shape[1:]), axes=(0, 1, 2)) / n**3).reshape(
        Xk.shape
    )


def hr_stack(HRs: np.ndarray) -> np.ndarray:
    """H(R) blocks of HRs[:, :, i, j, k, 0] as an (n^3, nawf, nawf) stack in the rgrid order."""
    nawf, n = HRs.shape[0], HRs.shape[2]
    return np.ascontiguousarray(np.transpose(HRs[:, :, :, :, :, 0], (2, 3, 4, 0, 1))).reshape(
        n**3, nawf, nawf
    )


def add_to_hrs(HRs: np.ndarray, dV: np.ndarray) -> None:
    """HRs[:, :, i, j, k, 0] += dV[r] for the rgrid stack dV (index r <-> (i, j, k) = R mod n), in place."""
    nawf, n = HRs.shape[0], HRs.shape[2]
    HRs[:, :, :, :, :, 0] += np.transpose(dV.reshape(n, n, n, nawf, nawf), (3, 4, 0, 1, 2))


def inv_sqrt(m: np.ndarray) -> tuple:
    """m^(-1/2) of a stack of Hermitian positive matrices, and their eigenvalues."""
    w, v = np.linalg.eigh(0.5 * (m + np.conj(np.swapaxes(m, -1, -2))))
    return np.einsum('...ij,...j,...kj->...ik', v, 1 / np.sqrt(w), v.conj()), w


# ---------------------------------------------------------------------------------------------------------------
# Occupations and options
# ---------------------------------------------------------------------------------------------------------------


def default_occupations(attributes: dict, nocc=None, nsemi=None) -> tuple:
    """nocc = nelec / 2 (spin-degenerate, no spin-orbit) and nsemi = nocc - 4 (four occupied sp bands per cell)."""
    if attributes.get('nspin', 1) != 1 or attributes.get('dftSO', False):
        raise ValueError('the bond U needs a spin-degenerate run without spin-orbit coupling')
    if nocc is None:
        nelec = attributes['nelec']
        if int(round(nelec)) % 2:
            raise ValueError(f'odd number of electrons ({nelec}): pass nocc')
        nocc = int(round(nelec)) // 2
    if nsemi is None:
        nsemi = nocc - 4
    if not 0 <= nsemi < nocc:
        raise ValueError(f'nsemi = {nsemi} and nocc = {nocc}: need 0 <= nsemi < nocc')
    return int(nocc), int(nsemi)


def resolve_midgap(attributes: dict, midgap) -> bool:
    """'auto': energy zero at mid-gap when pw.x ran with smearing (its Fermi level then sits at the CB edge)."""
    if midgap == 'auto':
        return attributes.get('qe_smearing') is not None
    return bool(midgap)


# ---------------------------------------------------------------------------------------------------------------
# The PAO Hamiltonian on its grid, the occupied sp projector and the bond guesses
# ---------------------------------------------------------------------------------------------------------------


class BondGrid:
    """PAO Hamiltonian on the n^3 grid of the DFT run, the occupied sp projector and the sp3 bond guesses.

    Parameters
    ----------
    arrays, attributes : dict
        ``data_arrays`` and ``data_attributes`` of a run after ``pao_hamiltonian`` (``HRs``, ``a_vectors``,
        ``tau``, ``atomic_basis``; ``nawf``, ``alat``).
    nocc, nsemi : int
        The occupied sp bands are ``nsemi .. nocc-1`` (0-based) of the PAO spectrum.
    sp_shells : dict, optional
        ``{element: (s label, p label)}``; default :func:`valence_sp`.
    """

    def __init__(self, arrays: dict, attributes: dict, nocc: int, nsemi: int, sp_shells=None):
        HRs = arrays['HRs']
        if HRs.ndim != 6 or HRs.shape[-1] != 1:
            raise ValueError('the bond U needs a spin-degenerate HRs (nawf, nawf, n, n, n, 1)')
        n = HRs.shape[2]
        if HRs.shape[2:5] != (n, n, n) or n < 3:
            raise ValueError(
                f'the bond U needs an n x n x n grid with n >= 3, not {HRs.shape[2:5]}'
            )
        self.HRs = HRs
        self.nawf, self.n = int(attributes['nawf']), n
        self.alat = float(attributes['alat'])
        self.A = np.asarray(arrays['a_vectors'], dtype=float)  # alat units
        self.tau = np.asarray(arrays['tau'], dtype=float) / self.alat
        if len(self.tau) != 2:
            raise ValueError(
                f'the bond U needs two atoms per cell (diamond, zinc blende), not {len(self.tau)}'
            )
        self.basis = arrays['atomic_basis']
        self.atom_of = [
            int(np.argmin(np.linalg.norm(self.tau - np.asarray(b['tau']) / self.alat, axis=1)))
            for b in self.basis
        ]
        self.elem = [element_of(next(b['atom'] for i, b in enumerate(self.basis) if self.atom_of[i] == at))
                     for at in range(2)]  # fmt: skip
        shells = dict(sp_shells or {})
        self.sp = [tuple(shells[e]) if e in shells else valence_sp(e) for e in self.elem]
        self.s_idx, self.p_idx = [], []
        for at in range(2):
            s = [
                i
                for i, b in enumerate(self.basis)
                if self.atom_of[i] == at and b['label'] == self.sp[at][0]
            ]
            p = [
                i
                for i, b in enumerate(self.basis)
                if self.atom_of[i] == at and b['label'] == self.sp[at][1]
            ]
            if len(s) != 1 or len(p) != 3:
                have = sorted(
                    {b['label'] for i, b in enumerate(self.basis) if self.atom_of[i] == at}
                )
                raise ValueError(f'atom {at} ({self.elem[at]}): need one {self.sp[at][0]} and three '
                                 f'{self.sp[at][1]} orbitals in the basis, found {have}; set sp_shells')  # fmt: skip
            self.s_idx.append(s[0])
            self.p_idx.append(p)
        self.R0 = rgrid(n)
        self.r0 = int(np.where((self.R0 == 0).all(1))[0][0])
        self.kc = rgrid(n) / n
        self.Hk = r_to_k(hr_stack(HRs), n)
        self.ek, self.v = np.linalg.eigh(self.Hk)
        self.nocc, self.nsemi = int(nocc), int(nsemi)
        if self.nocc >= self.nawf:
            raise ValueError(f'nocc = {nocc} needs more than {self.nawf} PAO bands')
        occ = slice(self.nsemi, self.nocc)
        self.rho = np.einsum('kiv,kjv->kij', self.v[:, :, occ], self.v[:, :, occ].conj())
        self._geo = {rsign: self._geometry(rsign) for rsign in (1, -1)}
        self._search()

    def phase(self, r: int) -> np.ndarray:
        """exp(2 pi i k.R_r) on the k grid."""
        return np.exp(2j * np.pi * self.kc @ self.R0[r])

    def _geometry(self, rsign: int) -> list:
        """Nearest-neighbour blocks (r, pair, unit d), pair 0 = atom 0 -> 1 and 1 = 1 -> 0, in the order r, pair;
        the displacement of block R is rsign R.A + tau_J - tau_I (alat units)."""
        D = rsign * self.R0 @ self.A
        dist, dirs = [], []
        for I, J in ((0, 1), (1, 0)):
            d = D + self.tau[J] - self.tau[I]
            dist.append(np.linalg.norm(d, axis=1))
            dirs.append(d)
        dmin = min(float(x.min()) for x in dist)
        out = []
        for pair in (0, 1):
            for r in np.where(np.abs(dist[pair] - dmin) <= 1.0e-3 * dmin)[0]:
                out.append((int(r), pair, dirs[pair][r] / dist[pair][r]))
        out.sort(key=lambda x: (x[0], x[1]))
        for pair in (0, 1):
            nb = sum(1 for x in out if x[1] == pair)
            if nb != 4:
                raise ValueError(
                    f'atom {pair} has {nb} nearest neighbours: the bond U needs a tetrahedral crystal'
                )
        return out

    def _bonds(self, perm, sg, rsign) -> list:
        """(r, I, J, h_I, h_J) of every bond block; h = (s +- sqrt3 p.d)/2 along d (I -> J)."""
        out = []
        for r, pair, d in self._geo[rsign]:
            I, J = ((0, 1), (1, 0))[pair]
            hp = np.zeros(3)
            hp[list(perm)] = np.array(sg) * d
            out.append((r, I, J, np.concatenate([[0.5], np.sqrt(3) / 2 * hp]),
                        np.concatenate([[0.5], -np.sqrt(3) / 2 * hp])))  # fmt: skip
        return out

    def _blocks(self, bonds) -> dict:
        nawf = self.nawf
        bl = {self.r0: np.zeros((nawf, nawf))}
        for at in range(2):
            idx = [self.s_idx[at]] + self.p_idx[at]
            bl[self.r0][np.ix_(idx, idx)] += 0.5 * np.eye(4)
        for r, I, J, hI, hJ in bonds:
            bl.setdefault(r, np.zeros((nawf, nawf)))
            bl[r][np.ix_([self.s_idx[I]] + self.p_idx[I], [self.s_idx[J]] + self.p_idx[J])] += (
                0.5 * np.outer(hI, hJ)
            )
        return bl

    def _search(self) -> None:
        # rhoR[r] = N^-1 sum_k ph[k, r] rho(k); the trace below is Parseval's sum_k Tr(rho(k) P(k)) / N
        rhoR = r_to_k(self.rho, self.n) / self.n**3
        best = None
        for rsign in (1, -1):
            for perm in itertools.permutations(range(3)):
                for sg in itertools.product((1, -1), repeat=3):
                    bonds = self._bonds(perm, sg, rsign)
                    bl = self._blocks(bonds)
                    tr = sum(float(np.real(np.sum(P * rhoR[r].T))) for r, P in bl.items())
                    if best is None or tr > best[0]:
                        best = (tr, perm, sg, rsign, bonds, bl)
        self.trB, self.perm, self.sg, self.rsign, self.bonds, self.blocks = best
        self.PBg = np.zeros((len(self.kc), self.nawf, self.nawf), dtype=complex)
        for r, P in self.blocks.items():
            self.PBg += self.phase(r)[:, None, None] * P[None]

    def bond_projector(self, thr: float = 0.1, win: float = 1.0) -> tuple:
        """Occupied bond projector P_B(k), the k points where it differs from rho(k), the smallest sp gap.

        P_B(k) = rho(k), except where the sp gap is below thr eV, where it is spanned by the four states of largest
        bond character among the bands from nsemi up to win eV above band nocc-1, the window cut in energy and
        never inside a degenerate cluster (a fixed count of bands can split a cluster, and which of its states fall
        inside then depends on an arbitrary rotation)."""
        PB = self.rho.copy()
        fixed = []
        gap_k = self.ek[:, self.nocc] - self.ek[:, self.nocc - 1]
        for ik in np.where(gap_k < thr)[0]:
            e = self.ek[ik]
            top = self.nocc
            while top < self.nawf and e[top] < e[self.nocc - 1] + win:
                top += 1
            while (
                self.nocc < top < self.nawf and e[top] - e[top - 1] < 1e-3
            ):  # do not split a degenerate cluster
                top -= 1
            V = self.v[ik, :, self.nsemi : top]
            M = V.conj().T @ self.PBg[ik] @ V
            w, c = np.linalg.eigh(0.5 * (M + M.conj().T))
            X = V @ c[:, -4:]
            PB[ik] = X @ X.conj().T
            fixed.append({'k': self.kc[ik].tolist(), 'sp gap': float(gap_k[ik]), 'bands': [self.nsemi, top - 1],
                          'bond weights': w.round(3).tolist(),
                          '|P_B - rho|': float(np.abs(PB[ik] - self.rho[ik]).max())})  # fmt: skip
        return PB, fixed, float(gap_k.min())

    def bond_vectors(self) -> tuple:
        """G(k), (nk, nawf, 4): the four bond guesses of atom 0 as Bloch sums with explicit phases,
        g_i(k) = [h_A on atom 0, conj(ph[k, r_i]) h_B on atom 1] / sqrt2, so that sum_i g_i g_i^+ = P_B^guess(k);
        and the largest deviation from that identity."""
        G = np.zeros((len(self.kc), self.nawf, 4), dtype=complex)
        i = 0
        for r, I, J, hI, hJ in self.bonds:
            if I != 0:
                continue
            G[:, [self.s_idx[0]] + self.p_idx[0], i] = hI[None] / np.sqrt(2)
            G[:, [self.s_idx[1]] + self.p_idx[1], i] = (
                np.conj(self.phase(r))[:, None] * hJ[None] / np.sqrt(2)
            )
            i += 1
        if i != 4:
            raise ValueError(f'{i} bonds on atom 0, not 4')
        dev = float(np.abs(np.einsum('kia,kja->kij', G, G.conj()) - self.PBg).max())
        return G, dev

    def scissor(self, U: float, PB: np.ndarray, midgap: bool = False) -> tuple:
        """dV(R) of the bond U (rgrid stack), the zero shift, and the gap of the corrected grid bands.

        dV(k) = -U P_B(k) / 2. With midgap the energy zero is put at mid-gap of the corrected grid bands (a run with
        smearing has its Fermi level at the conduction edge)."""
        dVk = -0.5 * U * PB
        dV = k_to_r(dVk, self.n)
        e = np.linalg.eigvalsh(self.Hk + dVk)
        vbm, cbm = float(e[:, self.nocc - 1].max()), float(e[:, self.nocc].min())
        shift = 0.0
        if midgap:
            shift = 0.5 * (vbm + cbm)
            dV[self.r0] -= shift * np.eye(self.nawf)
        return dV, shift, cbm - vbm

    def info(self) -> dict:
        return {'elements': self.elem, 'sp shells': [list(s) for s in self.sp], 'nocc': self.nocc,
                'nsemi': self.nsemi, 'nawf': self.nawf, 'n_grid': int(self.n), 'n_b(atomic guess)': self.trB / 4,
                'perm': list(self.perm), 'sign': list(self.sg), 'R_sign': int(self.rsign)}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# The bond function and its self-interaction
# ---------------------------------------------------------------------------------------------------------------


def cut_coulomb(G2: np.ndarray, Rc: float) -> np.ndarray:
    """Spencer-Alavi Coulomb potential cut at Rc, 4 pi (1 - cos G Rc) / G^2, with its G = 0 limit 2 pi Rc^2."""
    with np.errstate(divide='ignore', invalid='ignore'):
        v = 4 * np.pi * (1 - np.cos(np.sqrt(G2) * Rc)) / G2
    v[G2 == 0] = 2 * np.pi * Rc**2
    return v


def bond_function(g: BondGrid, PB: np.ndarray, ecutwfc: float, ecutrho: float, basispath: str, nbonds: int = 2,
                  qfac: float = 2.0, rc_factors=(0.35, 0.45, 0.5), rc_use: float = 0.45, Sks=None, kpnts=None,
                  log=print) -> dict:  # fmt: skip
    """Bond functions of atom 0 and their self-interaction (ww|ww) in eV (see the module docstring).

    Parameters
    ----------
    g : BondGrid
    PB : ndarray
        The occupied bond projector of :meth:`BondGrid.bond_projector`.
    ecutwfc, ecutrho : float
        Cutoffs of the DFT run (Ry).
    basispath : str
        The radial tables of the PAO basis (``projections(basispath=...)``).
    nbonds : int
        Bond functions built (1-4; by symmetry they have the same self-interaction).
    qfac : float
        q_max / sqrt(ecutwfc); 2 holds |w|^2 without aliasing.
    rc_factors, rc_use : float
        Cut radii R_c / L_min reported, and the one whose mean over the bonds is ``wwww_bare_eV``.
    Sks, kpnts : ndarray, optional
        PAOFLOW's overlaps at its k points (2 pi / alat units), for a check of the rebuilt orbitals.
    """
    from .acbn0_rpa import PlaneWaveStates

    t0 = time.time()
    if not 1 <= nbonds <= 4:
        raise ValueError(f'nbonds = {nbonds}: 1 to 4')
    if rc_use not in rc_factors:
        rc_factors = tuple(rc_factors) + (rc_use,)
    n, nk = g.n, len(g.kc)
    G, dev = g.bond_vectors()
    M = np.einsum('kia,kij,kjb->kab', G.conj(), PB, G)
    X, gram = inv_sqrt(M)
    C = np.einsum('kij,kjb,kbc->kic', PB, G, X)  # (nk, nawf, 4), orthonormal, spans P_B
    orth = float(np.abs(np.einsum('kia,kib->kab', C.conj(), C) - np.eye(4)).max())
    lattice = g.A * g.alat
    data = {
        'lattice': lattice,
        'positions': g.tau * g.alat,
        'volume': abs(np.linalg.det(lattice)),
        'orbitals': [
            (i, g.atom_of[i] + 1, b['atom'], int(b['l']), int(b['m']), b['label'])
            for i, b in enumerate(g.basis)
        ],
        'basispath': basispath,
        'ecutwfc': float(ecutwfc),
        'ecutrho': float(ecutrho),
    }
    dims = np.array([n, n, n])
    # the PAO index R of block H(R) is the lattice vector rsign R: the coefficients at grid k belong to rsign k
    idx = np.mod(np.rint(g.rsign * g.kc * n).astype(int), n)
    q_max = qfac * np.sqrt(ecutwfc)
    st = PlaneWaveStates(data, [C], dims, idx, nstore=4, q_max=q_max, cache_gb=0.0)
    gshape = st.grid
    Omega = data['volume']
    sdev = None
    if Sks is not None and kpnts is not None:
        from .response.coupled_crystal import miller_sphere

        kp = np.asarray(kpnts) * 2 * np.pi / g.alat  # cartesian bohr^-1
        Sks = np.asarray(Sks)
        sdev = 0.0
        for ik in range(0, len(kp), max(1, len(kp) // 8)):
            mill = miller_sphere(kp[ik], st.recip, ecutwfc)
            phi = st.orbitals(kp[ik], mill)
            sdev = max(sdev, float(np.abs(phi.conj() @ phi.T - Sks[:, :, ik]).max()))
    if log:
        log(f'bond function: grid n={n} nk={nk}, FFT grid {gshape}, plane-wave setup {time.time() - t0:.0f} s, '
            f'overlap dev {sdev}')  # fmt: skip
    jj = np.stack(np.meshgrid(*[np.arange(m) for m in gshape], indexing='ij'), -1).reshape(-1, 3)
    rcell = (jj / np.array(gshape)) @ lattice  # r grid of the cell (cartesian bohr)
    Lsup = n * lattice
    V = n**3 * Omega
    Lmin = float(n * min(np.linalg.norm(v) for v in [lattice[0], lattice[1], lattice[2], lattice[0] - lattice[1],
                                                       lattice[1] - lattice[2], lattice[0] - lattice[2]]))  # fmt: skip
    Nsup = tuple(n * m for m in gshape)
    Bsup = 2 * np.pi * np.linalg.inv(Lsup).T
    fr = [np.fft.fftfreq(N, 1.0 / N) for N in Nsup]
    bonds_0 = [b for b in g.bonds if b[1] == 0]
    results = []
    for ib in range(nbonds):
        t1 = time.time()
        f = np.empty((n, n, n) + tuple(gshape), dtype=complex)
        for ik in range(nk):
            u = st._to_grid(st.coef[0][ik][ib : ib + 1], st.mill[ik])[0]
            f[tuple(idx[ik])] = (
                np.exp(1j * (rcell @ st.kcart[ik])).reshape(gshape) * u / np.sqrt(Omega)
            )
        w = np.fft.ifftn(f, axes=(0, 1, 2))  # w[T, j] = w(r_j + T)
        del f
        w = w.transpose(0, 3, 1, 4, 2, 5).reshape(Nsup)
        dens = np.abs(w) ** 2
        norm = float(dens.sum() * V / dens.size)
        r, I, J, hI, hJ = bonds_0[ib]
        d = g.rsign * g.R0[r] @ g.A + g.tau[J] - g.tau[I]
        cexp = (g.tau[0] + d / 2) * g.alat  # bond centre expected from the guess
        # positions relative to the centre, wrapped into the supercell (crystal coordinates in [-1/2, 1/2))
        Js = np.stack(np.meshgrid(*[np.arange(N) / N for N in Nsup], indexing='ij'), -1)
        sfrac = Js - np.linalg.solve(Lsup.T, cexp)
        sfrac -= np.round(sfrac)
        x = sfrac @ Lsup
        del Js, sfrac
        wgt = dens * V / dens.size
        cen = np.einsum('abc,abci->i', wgt, x)
        r2 = float(np.einsum('abc,abci->', wgt, x**2))
        spread = r2 - float(cen @ cen)
        rr = np.linalg.norm(x, axis=-1)
        inside = {R: float(wgt[rr < R].sum()) for R in (4.0, 6.0, 8.0, 10.0)}
        del x, rr
        jmax = np.unravel_index(np.argmax(dens), dens.shape)
        ph = w[jmax] / abs(w[jmax])
        imag = float(np.sum((w / ph).imag ** 2) / np.sum(dens))
        del w
        nG = np.fft.fftn(dens) * (V / dens.size)
        Gc = (fr[0][:, None, None, None] * Bsup[0] + fr[1][None, :, None, None] * Bsup[1]
              + fr[2][None, None, :, None] * Bsup[2])  # fmt: skip
        G2 = np.einsum('abci,abci->abc', Gc, Gc)
        del Gc
        n2 = np.abs(nG) ** 2
        del nG
        Ub = {
            f'{fac}': float(np.sum(n2 * cut_coulomb(G2, fac * Lmin)) / V * HA) for fac in rc_factors
        }
        del G2, n2
        rec = {'bond': ib, 'centre expected (bohr)': cexp.tolist(), 'centre offset (bohr)': cen.tolist(),
               'norm': norm, 'spread (bohr^2)': spread, 'charge within R of centre': inside,
               'imag fraction': imag, 'wwww_bare_eV(R_c/L_min)': Ub, 'seconds': round(time.time() - t1)}  # fmt: skip
        if log:
            log('bond function: ' + json.dumps(rec))
        results.append(rec)
    return {**g.info(), 'ecutwfc': float(ecutwfc), 'q_max': float(q_max), 'fft_grid': list(gshape),
            'L_min (bohr)': Lmin, 'guess check |sum g g+ - P_B^guess|': dev,
            'gram G+P_B G min/mean': [float(gram.min()), float(gram.mean())], 'orthonormality dev': orth,
            'overlap dev vs PAOFLOW': sdev, 'bonds': results, 'R_c/L_min used': rc_use,
            'wwww_bare_eV': float(np.mean([b['wwww_bare_eV(R_c/L_min)'][f'{rc_use}'] for b in results])),
            'spread_A2': float(np.mean([b['spread (bohr^2)'] for b in results])) * BOHR_A**2,
            'seconds': round(time.time() - t0)}  # fmt: skip


# ---------------------------------------------------------------------------------------------------------------
# The self-consistent loop
# ---------------------------------------------------------------------------------------------------------------


def propose(pts: list) -> float:
    """Next U for the fixed point of U -> U_out = (ww|ww) / eps1(0)[U], from the (U_in, U_out) pairs so far.

    0 < dU_out/dU < 1, so g = U_out - U decreases and plain iteration converges monotonically. Inside a bracket
    (g > 0 at a lower U, g < 0 at a higher U) the root is interpolated between the closest pair; otherwise the secant
    of the last two points is used if its slope is physical (-3 < dg/dU < -0.1), else plain iteration (a plain
    secant through two close points with a noisy eps1(0) can jump far from the root)."""
    gs = [(u, f - u) for u, f in pts]
    lo = max((x for x in gs if x[1] > 0), default=None)  # largest U with g > 0
    hi = min((x for x in gs if x[1] < 0), default=None)  # smallest U with g < 0
    if lo and hi and lo[0] < hi[0]:
        (a, ga), (b, gb) = lo, hi
        return a - ga * (b - a) / (gb - ga)
    if len(gs) < 2:
        return pts[-1][1]
    (u0, g0), (u1, g1) = gs[-2], gs[-1]
    s = (g1 - g0) / (u1 - u0) if abs(u1 - u0) > 1e-9 else 0.0
    if -3.0 < s < -0.1:
        return u1 - g1 / s
    return pts[-1][1]


def read_dielectric(opath: str) -> dict:
    """eps1(0), the energy of the eps2 maximum and the maximum, averaged over the diagonal components written."""
    e1, e2, emax = [], [], []
    for c in ('xx', 'yy', 'zz'):
        fr, fi = os.path.join(opath, f'epsr_{c}.dat'), os.path.join(opath, f'epsi_{c}.dat')
        if not os.path.exists(fr):
            continue
        e1.append(float(np.loadtxt(fr, usecols=(0, 1), max_rows=1)[1]))
        e, eps2 = np.loadtxt(fi, usecols=(0, 1), unpack=True)
        e2.append(eps2)
        emax.append(e)
    if not e1:
        raise FileNotFoundError(f'no epsr_<ii>.dat in {opath}')
    eps2 = np.mean(e2, axis=0)
    return {'eps1(0)': float(np.mean(e1)), 'E2 (eps2 max)': float(emax[0][np.argmax(eps2)]),
            'eps2 max': float(eps2.max())}  # fmt: skip


def path_gap(opath: str, nocc: int) -> dict:
    """Gap and band edges of the path bands (bands_0.dat), relative to the valence maximum."""
    b = np.loadtxt(os.path.join(opath, 'bands_0.dat'))[:, 1:]
    vbm = b[:, nocc - 1].max()
    cb = b[:, nocc] - vbm
    return {'Eg (path)': float(cb.min()), 'k_CBM (path index)': int(np.argmin(cb))}


# ---------------------------------------------------------------------------------------------------------------
# Coupling to the on-site U of ACBN0 (ACBN0.optimize_bond_hubbard_U)
# ---------------------------------------------------------------------------------------------------------------


def rpa_scissor(eig_sets: list, U: float, nocc: int) -> tuple[list, dict]:
    """The band energies of the RPA of ACBN0 with the bond U: occupied sp bands lowered by U/2, zero at mid-gap.

    The bond U is the scissor -U P_B / 2 (:meth:`BondGrid.scissor`): the eigenvectors do not change and the four
    occupied sp bands ``nocc-4 .. nocc-1`` go down by U/2. The zero is then moved to the mid-gap of the shifted
    bands (left in place if they overlap): the RPA worker re-centres only gaps above 8 smearing widths, and a
    smeared DFT Fermi level a few meV below the conduction minimum (Ge) would make it treat the crystal as a metal.

    Parameters
    ----------
    eig_sets : list
        One list of (eig, vec) per spin channel (:meth:`PAOFLOW.ACBN0.ACBN0._eigh_all_k`, eV).
    U : float
        Bond U (eV).
    nocc : int
        Occupied bands per spin channel.

    Returns
    -------
    list
        The same structure with new energy arrays (the eigenvectors are the same objects).
    dict
        'shift' (U/2), 'zero' (the mid-gap moved to zero, eV) and 'gap' (of the shifted bands, eV).
    """
    if nocc < 4:
        raise ValueError(f'rpa_scissor needs the four occupied sp bands below band nocc = {nocc}')
    shift = 0.5 * float(U)
    new = []
    for cache in eig_sets:
        out = []
        for eig, vec in cache:
            e = np.array(eig, dtype=float, copy=True)
            e[nocc - 4 : nocc] -= shift
            out.append((e, vec))
        new.append(out)
    vbm = max(float(np.max([e[nocc - 1] for e, _ in c])) for c in new)
    cbm = min(float(np.min([e[nocc] for e, _ in c])) for c in new)
    mid = 0.5 * (vbm + cbm) if cbm > vbm else 0.0
    new = [[(e - mid, v) for e, v in c] for c in new]
    return new, {'shift': shift, 'zero': mid, 'gap': cbm - vbm}


def run_bond_worker(fname: str) -> None:
    """Entry point of ``compute_bond.py`` (ACBN0.optimize_bond_hubbard_U): the bond loop of one cycle.

    Reads the JSON ``fname`` ('workpath', 'savedir', 'outputdir', 'basispath', 'configuration', 'pthr',
    'k_weights' of :meth:`PAOFLOW.PAOFLOW.PAOFLOW.projectability`, default True, and the keyword arguments of
    :meth:`PAOFLOW.PAOFLOW.PAOFLOW.bond_acbn0` in 'loop'), builds the PAO Hamiltonian of the save with the internal
    projections and runs the loop; loop.json goes to ``<workpath>/<outputdir>``. Runs under MPI as any PAOFLOW
    script.
    """
    import json

    from .PAOFLOW import PAOFLOW

    with open(fname) as f:
        cfg = json.load(f)
    p = PAOFLOW(workpath=cfg['workpath'], outputdir=cfg['outputdir'], savedir=cfg['savedir'], smearing='gauss',
                npool=1, verbose=False)  # fmt: skip
    p.projections(basispath=cfg['basispath'], configuration=cfg['configuration'])
    p.projectability(pthr=cfg['pthr'], k_weights=bool(cfg.get('k_weights', True)))
    p.pao_hamiltonian()
    p.bond_acbn0(**cfg['loop'])
    p.finish_execution()
