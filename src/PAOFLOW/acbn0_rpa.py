r"""Constrained static RPA screening of the ACBN0 monopole from the PAO bands.

``ACBN0(screening='rpa')`` replaces the Thomas-Fermi/Lindhard dielectric function of the
monopole shift (:func:`PAOFLOW.ACBN0.screened_monopole_shift`) by the static
independent-particle (RPA) dielectric function of the PAO bands, interband transitions
included. By default without local fields (diagonal in G, below); with ``local_fields`` the full
matrix :math:`\varepsilon_{\mathbf G\mathbf G'}(\mathbf q)` is inverted (end of this docstring).
Hartree atomic units, :math:`E_F = 0`.

.. math::

    \chi^0_{\mathbf G\mathbf G}(\mathbf q) = \frac{g_s}{N_k\Omega}\sum_{\mathbf k}\sum_{nm}
        W_{nm}\,\frac{f_{n\mathbf k} - f_{m\mathbf k+\mathbf q}}
        {\varepsilon_{n\mathbf k} - \varepsilon_{m\mathbf k+\mathbf q}}\,
        |M_{nm}(\mathbf k,\mathbf q,\mathbf G)|^2,
    \qquad W_{nm} = 1 - p_{n\mathbf k}\,p_{m\mathbf k+\mathbf q},

    M_{nm} = \sum_s e^{-i(\mathbf q+\mathbf G)\cdot\boldsymbol\tau_s}
        \sum_{\mu\nu\in s}\tilde c^*_{\mu n}(\mathbf k)\,\tilde c_{\nu m}(\mathbf k+\mathbf q)\,
        F_{\mu\nu}(\mathbf q+\mathbf G),
    \qquad \varepsilon_{\mathbf G\mathbf G}(\mathbf q) = 1 - \frac{4\pi}{|\mathbf q+\mathbf G|^2}
        \chi^0_{\mathbf G\mathbf G}(\mathbf q),

    \Delta F^0 = \frac{1}{N_q\Omega}\sum_{(\mathbf q,\mathbf G)\ne 0}
        \frac{4\pi\,\tilde\rho(|\mathbf q+\mathbf G|)^2}{|\mathbf q+\mathbf G|^2}
        \Bigl[1 - \frac{1}{\varepsilon_{\mathbf G\mathbf G}(\mathbf q)}\Bigr] + C_0 .

- :math:`\tilde c = S^{1/2}c` are the Löwdin coefficients and
  :math:`p_{n\mathbf k} = \sum_{\mu\in\rm Hub}|\tilde c_{\mu n}|^2` the weight on the Hubbard
  manifolds. :math:`W` is the weighted constrained RPA of Şaşıoğlu, Friedrich and Blügel,
  PRB 83, 121101 (2011): transitions inside the Hubbard manifolds, which DFT+U treats
  explicitly, are removed.
- :math:`F_{\mu\nu}(\mathbf Q) = \int\phi_\mu e^{-i\mathbf Q\cdot\mathbf r}\phi_\nu\,d^3r` are the
  one-centre form factors of the PAO orbitals (:math:`(-1)^l R\,Y`, PAOFLOW's convention:
  :class:`SiteFormFactors`), from the radial tables orthonormalised on each site. Products of
  orbitals on different sites are dropped. :math:`F(0) = 1`, so :math:`M_{nn}(\mathbf k, 0, 0) = 1`.
  With ``matrix_elements='exact'`` :math:`M` is instead the matrix element of the PAO Bloch
  functions themselves, rebuilt on plane waves (:class:`PlaneWaveStates`): nothing is dropped.
- Occupations are Gaussian, :math:`f = \tfrac12\operatorname{erfc}(\varepsilon/\sigma)`; the
  quotient becomes :math:`\partial f/\partial\varepsilon` for degenerate energies. In an
  insulator the energies are measured from the middle of the gap (:func:`gap_reference`): with
  fixed occupations PAOFLOW puts the valence-band maximum at 0.
- :math:`C_0` is the q = 0 cell, a sphere of radius :math:`q_c = (6\pi^2/N_q\Omega)^{1/3}` with
  :math:`\varepsilon = \varepsilon_\infty + \lambda_c^2/q^2` and :math:`\tilde\rho = 1`.

  - :math:`\lambda_c^2 = (4\pi g_s/N_k\Omega)\sum_{\mathbf k n}(1 - p^2_{n\mathbf k})
    \delta_\sigma(\varepsilon_{n\mathbf k})`.
  - :math:`\varepsilon_\infty` from the velocity matrix elements (:func:`velocity_head`), the
    q -> 0 limit of the same :math:`M`; ``head='finite_difference'`` takes the interband part on
    the shortest q of the mesh instead.
- Only the states below the PAO shift take part (:func:`shift_window`): the null space of the
  projected bands, put at the shift energy by the PAO construction, has no DFT counterpart.

The equations follow Adler, PR 126, 413 (1962) and Wiser, PR 129, 62 (1963) for
:math:`\chi^0`. The sum over :math:`|M|^2` is evaluated through the k-summed tensor
:math:`\Gamma` (:func:`gamma_tensor`), so the cost per q does not depend on the number of G
vectors.

Local fields (``local_fields=True``; README of the mACBN0 campaign, section 6, "v2"). The same
tensor gives the whole matrix, :math:`\chi^0_{\mathbf G\mathbf G'} = (f\,\Gamma f^\dagger)_{\mathbf
G\mathbf G'}`. With :math:`v^{1/2}_{\mathbf G} = \sqrt{4\pi}/|\mathbf q+\mathbf G|` and the
symmetrised matrix

.. math::

    \tilde\varepsilon_{\mathbf G\mathbf G'} = \delta_{\mathbf G\mathbf G'}\bigl(1 + \lambda_c^2
        F_L(|\mathbf q+\mathbf G|/2k_F)/|\mathbf q+\mathbf G|^2\bigr)
        - v^{1/2}_{\mathbf G}\chi^0_{\mathbf G\mathbf G'}v^{1/2}_{\mathbf G'},

the screened monopole sums :math:`x^\dagger\tilde\varepsilon^{-1}x`, with
:math:`x_{\mathbf G} = v^{1/2}_{\mathbf G}\,e^{-i(\mathbf q+\mathbf G)\cdot\boldsymbol\tau}\,
\tilde\rho(|\mathbf q+\mathbf G|)` and :math:`\boldsymbol\tau` the site of the shell
(:func:`shell_site`). The Lindhard intraband term is homogeneous, hence diagonal. Without the
off-diagonal elements of :math:`\chi^0` this is the diagonal formula above. At q = 0 the G = 0 row
and column stay out of the sum, as without local fields: the head is the q = 0 cell, with
:math:`\varepsilon_\infty` of :func:`velocity_head` (no local fields), and the wings are neglected.
"""

from __future__ import annotations

import os
import pickle

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import erfc, spherical_jn

HARTREE_TO_EV = 27.211396132


# --------------------------------------------------------------------------------------------
# One-centre form factors
# --------------------------------------------------------------------------------------------


def onsite_radial_set(basispath: str, elem: str, labels: list[str]) -> tuple[np.ndarray, dict]:
    """Radial functions :math:`u = rR` of one element, orthonormal within each ``l``.

    Parameters
    ----------
    basispath : str
        Directory with ``<elem>/<label>.dat`` tables (columns r in bohr, ``u = r R``).
    elem : str
        Element.
    labels : list of str
        Shell labels such as ``'3D'``.

    Returns
    -------
    r : ndarray
        Common radial mesh (the mesh of the first table).
    u : dict
        ``label -> u(r)`` on ``r``: normalised, then Löwdin-orthonormalised among the shells
        with the same ``l``.
    """
    from scipy.interpolate import CubicSpline

    tables = {}
    for label in labels:
        data = np.loadtxt(os.path.join(basispath, elem, f'{label}.dat'))
        tables[label] = (data[:, 0], data[:, 1])
    r = tables[labels[0]][0]
    u = {}
    for label, (rr, uu) in tables.items():
        if rr.shape == r.shape and np.allclose(rr, r):
            u[label] = uu.copy()
        else:
            spline = CubicSpline(rr, uu, extrapolate=False)
            u[label] = np.nan_to_num(spline(r), nan=0.0)
    for l in sorted({'SPDF'.index(lab[1].upper()) for lab in labels}):
        group = [lab for lab in labels if 'SPDF'.index(lab[1].upper()) == l]
        mat = np.array([u[lab] for lab in group])
        ov = trapezoid(mat[:, None, :] * mat[None, :, :], r, axis=2)
        w, v = np.linalg.eigh(ov)
        inv_sqrt = (v / np.sqrt(w)) @ v.T
        for lab, row in zip(group, inv_sqrt @ mat):
            u[lab] = row
    return r, u


class SiteFormFactors:
    r"""One-centre form factors :math:`F_{\mu\nu}(\mathbf Q)` of the orbitals of one site.

    .. math::

        F_{\mu\nu}(\mathbf Q) = 4\pi\,s_\mu s_\nu\sum_{LM}(-i)^L\,Y_{LM}(\hat{\mathbf Q})\,
            \mathcal G^{LM}_{\mu\nu}\int_0^\infty u_\mu u_\nu\, j_L(Qr)\,dr,

    with :math:`\mathcal G^{LM}_{\mu\nu} = \int Y_\mu Y_\nu Y_{LM}\,d\Omega` for the QE-ordered
    real harmonics of the PAO basis (:func:`PAOFLOW.arpes.harmonics.qe_harmonic`).

    :math:`s_\mu = (-1)^{l_\mu}` with ``pao_phase`` (default): PAOFLOW's orbitals carry the factor
    :math:`i^l` in G space (:func:`PAOFLOW.projection.do_atwfc_proj.calc_atwfc_k`), so in real space
    they are :math:`(-1)^l R\,Y`, and the Löwdin coefficients of the bands refer to those. As
    :math:`l_\mu + l_\nu + L` is even, the factor is :math:`(-1)^L` and
    :math:`F(\mathbf Q) \to F(-\mathbf Q) = F(\mathbf Q)^*`: the cross-parity elements (s-p, p-d)
    and the on-site dipoles change sign. ``pao_phase=False`` gives the form factors of
    :math:`R\,Y`, the convention of the mACBN0 runs before 18 December 2026.

    Parameters
    ----------
    orbitals : list of (label, l, m_qe)
        The orbitals of the site in PAO order.
    r : ndarray
        Radial mesh.
    u : dict
        ``label -> u(r)`` (:func:`onsite_radial_set`).
    q_max : float
        Largest :math:`|\mathbf Q|` (bohr⁻¹) of the radial tables.
    n_tab : int
        Points of the radial tables on ``[0, q_max]`` (linear interpolation in between).
    pao_phase : bool
        Orbitals :math:`(-1)^l R\,Y` (PAOFLOW's, default) or :math:`R\,Y`.
    """

    def __init__(self, orbitals, r, u, q_max: float, n_tab: int = 1501, pao_phase: bool = True):
        from .arpes.harmonics import qe_harmonic
        from .hamiltonian._two_center import real_gaunt_coefficient

        self.orbitals = list(orbitals)
        self.n = len(self.orbitals)
        labels = []
        for lab, _, _ in self.orbitals:
            if lab not in labels:
                labels.append(lab)
        self.label_index = np.array([labels.index(lab) for lab, _, _ in self.orbitals])
        ls = [l for _, l, _ in self.orbitals]
        self.l_max = 2 * max(ls)
        # angular tensors T[L][M, mu, nu]
        std = [qe_harmonic(l, m) for _, l, m in self.orbitals]
        self.T = []
        gaunt = {}
        for L in range(self.l_max + 1):
            t = np.zeros((2 * L + 1, self.n, self.n))
            for a, (_, la, _) in enumerate(self.orbitals):
                for b, (_, lb, _) in enumerate(self.orbitals):
                    if L < abs(la - lb) or L > la + lb or (la + lb + L) % 2:
                        continue
                    sign = std[a][1] * std[b][1]
                    if pao_phase:
                        sign *= (-1) ** (la + lb)
                    for iM, M in enumerate(range(-L, L + 1)):
                        key = (la, std[a][0], lb, std[b][0], L, M)
                        if key not in gaunt:
                            gaunt[key] = real_gaunt_coefficient(*key)
                        t[iM, a, b] = sign * gaunt[key]
            self.T.append(t)
        # radial tables I[L][label_a, label_b, q]
        self.q_tab = np.linspace(0.0, q_max, n_tab)
        self.dq = self.q_tab[1] - self.q_tab[0]
        umat = np.array([u[lab] for lab in labels])
        prod = umat[:, None, :] * umat[None, :, :]
        self.I = []
        for L in range(self.l_max + 1):
            jl = spherical_jn(L, np.outer(self.q_tab, r))  # (nq, nr)
            self.I.append(trapezoid(prod[:, :, None, :] * jl[None, None, :, :], r, axis=3))

    def __call__(self, Q: np.ndarray) -> np.ndarray:
        """``F[iQ, mu, nu]`` (complex) for wave vectors ``Q (nQ, 3)`` (bohr⁻¹), no site phase."""
        from .hamiltonian._two_center import real_spherical_harmonic

        Q = np.atleast_2d(np.asarray(Q, dtype=float))
        qn = np.linalg.norm(Q, axis=1)
        if np.any(qn > self.q_tab[-1] + 1e-9):
            raise ValueError('|Q| beyond the radial tables of SiteFormFactors')
        qhat = np.where(qn[:, None] > 1e-12, Q / np.maximum(qn, 1e-300)[:, None], [0.0, 0.0, 1.0])
        t = qn / self.dq
        i0 = np.minimum(np.floor(t).astype(int), self.q_tab.size - 2)
        w = t - i0
        li = self.label_index
        F = np.zeros((Q.shape[0], self.n, self.n), dtype=complex)
        for L in range(self.l_max + 1):
            if not np.any(self.T[L]):
                continue
            Y = np.stack([real_spherical_harmonic(L, M, qhat) for M in range(-L, L + 1)], axis=-1)
            ang = np.einsum('qM,Mab->qab', Y, self.T[L])
            tab = self.I[L][np.ix_(li, li)]  # (n, n, nq_tab)
            rad = (1.0 - w)[:, None, None] * np.moveaxis(tab[:, :, i0], 2, 0)
            rad += w[:, None, None] * np.moveaxis(tab[:, :, i0 + 1], 2, 0)
            F += 4.0 * np.pi * (-1j) ** L * ang * rad
        return F


def site_dipoles(ff: SiteFormFactors, h: float = 1.0e-4) -> np.ndarray:
    r"""On-site dipoles :math:`d^\alpha_{\mu\nu} = \langle\mu|r_\alpha|\nu\rangle` of one site, ``(3, n, n)``.

    From the form factors themselves, :math:`F(\mathbf Q) = 1 - i\mathbf Q\cdot\mathbf d + O(Q^2)`,
    by a central difference (the even-L terms cancel), so the velocity head is the q -> 0 limit
    of the same matrix elements.
    """
    eye = np.eye(3)
    d = np.zeros((3, ff.n, ff.n))
    for a in range(3):
        diff = ff(h * eye[a][None])[0] - ff(-h * eye[a][None])[0]
        d[a] = np.real(1j * diff / (2.0 * h))
    return 0.5 * (d + np.transpose(d, (0, 2, 1)))


def wigner_seitz_centres(lattice: np.ndarray, dims: np.ndarray) -> np.ndarray:
    """Cartesian lattice vector of every index of the ``dims`` grid, folded into the Wigner-Seitz cell
    of the supercell; images at the same (shortest) distance are averaged (boundary vectors cancel).

    Returns ``(n1, n2, n3, 3)`` (bohr).
    """
    lattice = np.asarray(lattice, dtype=float)
    grid = np.array(np.meshgrid(*[np.arange(n) for n in dims], indexing='ij')).reshape(3, -1).T
    base = grid - dims * (grid >= (dims + 1) // 2)
    shifts = np.array(np.meshgrid(*[np.arange(-1, 2)] * 3, indexing='ij')).reshape(3, -1).T
    cand = base[:, None, :] + shifts[None, :, :] * dims  # (ng, 27, 3)
    cart = cand @ lattice  # rows a_i
    norm = np.linalg.norm(cart, axis=2)
    shortest = norm.min(axis=1, keepdims=True)
    sel = norm <= shortest + 1.0e-6 * max(1.0, float(shortest.max()))
    centre = np.sum(cart * sel[:, :, None], axis=1) / sel.sum(axis=1)[:, None]
    return centre.reshape(*dims, 3)


def velocity_head(
    eigs: list,
    cts: list,
    ps: list,
    dims: np.ndarray,
    idx: np.ndarray,
    lattice: np.ndarray,
    dipoles: np.ndarray,
    sigma: float,
    prefactor: float,
    gap_min: float,
    valid: list | None = None,
) -> tuple[float, np.ndarray]:
    r"""Interband head :math:`\varepsilon_\infty` from the velocity matrix elements.

    .. math::

        \varepsilon^{\alpha\beta}_\infty = \delta_{\alpha\beta} + 4\pi\,\frac{g_s}{N_k\Omega}
            \sum_{\mathbf k}\sum_{n\ne m} W_{nm}\,(f_{n\mathbf k} - f_{m\mathbf k})\,
            \frac{v^\alpha_{nm} v^\beta_{mn}}{(\varepsilon_{m\mathbf k} - \varepsilon_{n\mathbf k})^3},
        \qquad v^\alpha = \partial_{k_\alpha}\tilde H + i[\tilde H, d^\alpha],

    the q -> 0 limit of the interband :math:`\chi^0` with the matrix elements of :func:`evaluate`
    (:math:`M_{nm} \to q\,\hat{\mathbf q}\cdot\mathbf v_{nm}/(\varepsilon_m - \varepsilon_n)`).
    :math:`\tilde H(\mathbf k) = \tilde c\,\varepsilon\,\tilde c^\dagger` is the Löwdin Hamiltonian;
    its gradient comes from its Fourier transform on the grid (Wigner-Seitz vectors,
    :func:`wigner_seitz_centres`). :math:`d` is the position matrix of the Löwdin orbitals,
    :math:`d_{\mu\nu}(\mathbf k) = \sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}
    \langle\tilde\phi_{\mu\mathbf 0}|\mathbf r|\tilde\phi_{\nu\mathbf R}\rangle`: the site positions
    plus the on-site dipoles (:func:`site_dipoles`) for the one-centre matrix elements, a constant
    matrix; the full, k-dependent one (:meth:`PlaneWaveStates.position_matrix`) for the exact ones.

    Parameters
    ----------
    eigs, cts, ps : lists (spin)
        Band energies (hartree), Löwdin coefficients ``(nk, N, N)`` and Hubbard weights.
    dims, idx : ndarray
        Grid dimensions and integer coordinates of each k (:func:`grid_indices`).
    lattice : ndarray
        Rows :math:`\mathbf a_i` (bohr).
    dipoles : ndarray, shape (3, N, N) or (nk, 3, N, N)
        Position matrix :math:`d` of the cell, Cartesian: constant (site positions and on-site
        dipoles, block diagonal) or per k.
    sigma, prefactor : float
        Gaussian width (hartree) and ``g_s / (N_k Omega)``.
    gap_min : float
        Pairs closer in energy than this (hartree) are left to the intraband part.
    valid : list (spin) of bool ndarray ``(nk, N)``, optional
        States that take part (the bands below the PAO shift); default all.

    Returns
    -------
    (float, ndarray)
        The isotropic head (trace / 3) and the 3x3 tensor.
    """
    centres = wigner_seitz_centres(lattice, dims)
    nk = idx.shape[0]
    tensor = np.zeros((3, 3))
    if valid is None:
        valid = [np.ones(e.shape, dtype=bool) for e in eigs]
    for e, ct, p, ok in zip(eigs, cts, ps, valid):
        N = ct.shape[1]
        hk = np.einsum('kab,kb,kcb->kac', ct, e, np.conj(ct))
        grid = np.zeros((*dims, N, N), dtype=complex)
        grid[idx[:, 0], idx[:, 1], idx[:, 2]] = hk
        h_r = np.fft.fftn(grid, axes=(0, 1, 2)) / nk  # H(R) with H(k) = sum_R e^{ikR} H(R)
        f = occupations(e, sigma)
        de = e[:, None, :] - e[:, :, None]  # e_m - e_n, [k, n, m]
        df = f[:, :, None] - f[:, None, :]
        keep = (np.abs(de) > gap_min) & ok[:, :, None] & ok[:, None, :]
        weight = np.where(
            keep,
            (1.0 - p[:, :, None] * p[:, None, :]) * df / np.where(keep, de, 1.0) ** 3,
            0.0,
        )
        v = []
        for a in range(3):
            dh = np.fft.ifftn(1j * centres[..., a, None, None] * h_r, axes=(0, 1, 2)) * nk
            dh_k = dh[idx[:, 0], idx[:, 1], idx[:, 2]]
            if dipoles.ndim == 4:
                dt = np.einsum('kan,kab,kbm->knm', np.conj(ct), dipoles[:, a], ct)
            else:
                dt = np.einsum('kan,ab,kbm->knm', np.conj(ct), dipoles[a], ct)
            vb = np.einsum('kan,kab,kbm->knm', np.conj(ct), dh_k, ct)
            vb = vb + 1j * (e[:, :, None] - e[:, None, :]) * dt
            v.append(vb)
        for a in range(3):
            for b in range(3):
                tensor[a, b] += float(
                    np.real(np.sum(weight * v[a] * np.transpose(v[b], (0, 2, 1))))
                )
    eps = np.eye(3) + 4.0 * np.pi * prefactor * tensor
    return float(np.trace(eps) / 3.0), eps


class CellFormFactors:
    """Block-diagonal :math:`F(\\mathbf Q)` of the cell, with the site phases :math:`e^{-i\\mathbf Q\\cdot\\tau_s}`.

    Parameters
    ----------
    sites : list of (indices, position, SiteFormFactors)
        PAO indices of the site (in the order of the site's orbitals), position (bohr), and its
        form factors.
    n_basis : int
        Size of the PAO basis.
    """

    def __init__(self, sites, n_basis: int):
        self.sites = sites
        self.n_basis = n_basis

    def __call__(self, Q: np.ndarray) -> np.ndarray:
        Q = np.atleast_2d(Q)
        F = np.zeros((Q.shape[0], self.n_basis, self.n_basis), dtype=complex)
        for idx, tau, ff in self.sites:
            phase = np.exp(-1j * (Q @ tau))
            F[:, idx[:, None], idx[None, :]] = ff(Q) * phase[:, None, None]
        return F


# --------------------------------------------------------------------------------------------
# Exact matrix elements
# --------------------------------------------------------------------------------------------


def pao_plane_wave_basis(data: dict) -> list:
    """PAOFLOW's atomic orbitals as :func:`PAOFLOW.projection.do_atwfc_proj.build_aewfc_basis` builds them.

    One record per orbital, in PAO order, with the keys :func:`~PAOFLOW.projection.do_atwfc_proj.calc_atwfc_k`
    reads: ``'tau'`` (bohr), ``'l'``, ``'m'`` (QE order), ``'qmesh'`` and ``'wfc_g'``, the Bessel
    transform (:func:`~PAOFLOW.projection.do_atwfc_proj.radialfft_simpson`) of the table
    ``<basispath>/<element>/<label>.dat`` on PAOFLOW's mesh :math:`0, 0.01, \\dots, \\sqrt{E_\\rho} + 4`
    bohr⁻¹ (``data['ecutrho']`` in Ry).
    """
    from .projection.do_atwfc_proj import radialfft_simpson

    volume = float(data['volume'])
    qmesh = np.arange(0, np.sqrt(float(data['ecutrho'])) + 4, 0.01)
    orbitals = sorted(data['orbitals'], key=lambda o: o[0])
    if [o[0] for o in orbitals] != list(range(len(orbitals))):
        raise ValueError('the PAO indices of the orbitals must be 0, 1, ..., N - 1')
    tables = {}
    basis = []
    for _, atom, elem, l, m, label in orbitals:
        if (elem, label) not in tables:
            elem_dir = element_directory(data['basispath'], elem)
            tab = np.loadtxt(os.path.join(data['basispath'], elem_dir, f'{label}.dat'))
            tables[(elem, label)] = radialfft_simpson(tab[:, 0], tab[:, 1], int(l), qmesh, volume)
        basis.append(
            {
                'tau': np.asarray(data['positions'][atom - 1], dtype=float),
                'l': int(l),
                'm': int(m),
                'qmesh': qmesh,
                'wfc_g': tables[(elem, label)],
            }
        )
    return basis


class PlaneWaveStates:
    r"""The PAO Bloch functions on plane waves: exact matrix elements and position matrix.

    The bands are rebuilt from PAOFLOW's own orbitals, on the sphere :math:`|\mathbf k+\mathbf G|^2
    \le E_{\rm wfc}` of every k (:func:`pao_plane_wave_basis`,
    :func:`~PAOFLOW.projection.do_atwfc_proj.calc_atwfc_k`), Löwdin-orthonormalised with their
    plane-wave overlap :math:`S(\mathbf k)` (PAOFLOW's, checked against ``data['overlap']``) and
    expanded with the Löwdin coefficients,
    :math:`\psi_{n\mathbf k} = \sum_\mu\tilde c_{\mu n}(\mathbf k)\,\tilde\phi_{\mu\mathbf k}`,
    :math:`\tilde\phi_{\mathbf k} = \phi_{\mathbf k}S(\mathbf k)^{-1/2}`. Then

    .. math::

        M_{nm}(\mathbf k,\mathbf q,\mathbf G) = \langle\psi_{n\mathbf k}|e^{-i(\mathbf q+\mathbf G)
            \cdot\mathbf r}|\psi_{m\mathbf k+\mathbf q}\rangle
            = \frac{1}{\Omega}\int_\Omega u^*_{n\mathbf k}\,u_{m\mathbf k'}\,
            e^{-i(\mathbf G+\mathbf G_0)\cdot\mathbf r}\,d^3r,

    with the periodic parts :math:`u` and :math:`\mathbf k + \mathbf q = \mathbf k' + \mathbf G_0`
    (:math:`\mathbf k'` on the grid): the FFT of the products on a grid free of aliasing for
    :math:`|\mathbf q+\mathbf G| \le` ``q_max``. Nothing is dropped: the products of orbitals on
    different sites and the Löwdin tails, which the one-centre form factors leave out, are in.

    Parameters
    ----------
    data : dict
        The input of :func:`evaluate`, with ``'ecutwfc'`` and ``'ecutrho'`` (Ry) and optionally
        ``'overlap'``, PAOFLOW's :math:`S(\mathbf k)`, ``(nk, N, N)``.
    cts : list (spin) of ndarray ``(nk, N, nb)``
        Löwdin coefficients.
    dims, idx : ndarray
        Grid dimensions and integer coordinates of each k (:func:`grid_indices`); the states are
        built at :math:`\mathbf k` = ``idx / dims`` (crystal coordinates).
    nstore : int
        Bands kept (the lowest ``nstore``).
    q_max : float
        Cutoff of :math:`|\mathbf q+\mathbf G|` (bohr⁻¹).
    cache_gb : float
        The periodic parts of all k are kept on the FFT grid when they fit in this many GB, else
        they are rebuilt for every q.
    """

    def __init__(
        self,
        data: dict,
        cts: list,
        dims: np.ndarray,
        idx: np.ndarray,
        nstore: int,
        q_max: float,
        cache_gb: float = 4.0,
        chunk: int = 16,
    ):
        from .projection.do_atwfc_proj import calc_atwfc_k
        from .response.coupled_crystal import miller_sphere, smooth_size
        from .utils.parallel_resources import core_budget

        self._atwfc = calc_atwfc_k
        self.lattice = np.asarray(data['lattice'], dtype=float)
        self.recip = 2.0 * np.pi * np.linalg.inv(self.lattice).T
        self.ecut = float(data['ecutwfc'])
        self.basis = pao_plane_wave_basis(data)
        self.kcart = (idx / dims) @ self.recip
        self.nk = idx.shape[0]
        self.nstore = int(nstore)
        self.workers = core_budget()
        self.chunk = int(chunk)  # pairs per block of the pruned transform
        overlap = data.get('overlap')
        self.mill = []
        self.coef = [[] for _ in cts]
        dev = 0.0
        for ik in range(self.nk):
            mill = miller_sphere(self.kcart[ik], self.recip, self.ecut)
            phi = self.orbitals(self.kcart[ik], mill)
            s = np.conj(phi) @ phi.T
            if overlap is not None:
                dev = max(dev, float(np.abs(s - overlap[ik]).max()))
            x = self._inverse_sqrt(s)
            self.mill.append(mill)
            for c, ct in zip(self.coef, cts):
                c.append(np.ascontiguousarray((x @ ct[ik][:, : self.nstore]).T @ phi))
        self.overlap_deviation = dev if overlap is not None else None
        # a wrong basis or a site moved by a lattice vector gives 1e-2 or more; positions rounded to 1e-7 bohr
        # (the input file against PAOFLOW's XML, wurtzite ZnO) give 6e-6
        if overlap is not None and dev > 1.0e-4:
            raise ValueError(
                f'the plane-wave overlap of the rebuilt orbitals differs from PAOFLOW S(k) by {dev:.2e}: '
                "exact matrix elements need the basis of basispath (configuration 'standard' or "
                "'extended', no pseudo-atomic shells) and the positions of the PAOFLOW run"
            )
        # FFT grid: products u*_k u_k' span 2 m, the wanted components |G + G0| <= w
        m = np.max([np.abs(mi).max(axis=1) for mi in self.mill], axis=0)
        w = (
            np.floor(q_max * np.linalg.norm(self.lattice, axis=1) / (2.0 * np.pi) + 0.5).astype(int)
            + 1
        )
        self.grid = tuple(smooth_size(int(2 * m[i] + w[i] + 1)) for i in range(3))
        self.n_r = int(np.prod(self.grid))
        size = len(cts) * self.nk * self.nstore * self.n_r * 16
        self.cache = None
        if size <= cache_gb * 1.0e9:
            self.cache = [
                [self._to_grid(c[ik], self.mill[ik]) for ik in range(self.nk)] for c in self.coef
            ]

    def orbitals(self, kcart: np.ndarray, mill: np.ndarray) -> np.ndarray:
        """PAOFLOW's orbitals :math:`\\phi_\\mu(\\mathbf k+\\mathbf G)` on the plane waves ``mill``, ``(N, npw)``."""
        gk = {
            'xk': np.asarray(kcart, dtype=float),
            'igwx': int(mill.shape[1]),
            'mill': mill,
            'bg': self.recip.T,
            'gamma_only': False,
        }
        return self._atwfc(self.basis, gk)

    @staticmethod
    def _inverse_sqrt(s: np.ndarray) -> np.ndarray:
        w, v = np.linalg.eigh(0.5 * (s + np.conj(s).T))
        return (v / np.sqrt(w)) @ np.conj(v).T

    def _to_grid(self, coef: np.ndarray, mill: np.ndarray) -> np.ndarray:
        from scipy import fft as sfft

        g = self.grid
        box = np.zeros((coef.shape[0],) + g, dtype=complex)
        box[:, mill[0] % g[0], mill[1] % g[1], mill[2] % g[2]] = coef
        return sfft.ifftn(box, axes=(1, 2, 3), workers=self.workers) * self.n_r

    def periodic(self, spin: int, ik: int) -> np.ndarray:
        """Periodic parts :math:`u_{n\\mathbf k}(\\mathbf r)` of the stored bands on the FFT grid."""
        if self.cache is not None:
            return self.cache[spin][ik]
        return self._to_grid(self.coef[spin][ik], self.mill[ik])

    def matrix_elements(
        self, u_k, u_kq, nsel, msel, gsel, g0_shift, chunk: int = 16, pool=None
    ) -> np.ndarray:
        """``M[pair, G]`` for the band pairs ``(nsel, msel)`` and the G vectors ``gsel`` (integer).

        A pruned discrete Fourier transform of the products: along each axis only onto the
        components that ``gsel + g0_shift`` takes there (matrix products on blocks of ``chunk``
        pairs, the blocks spread over the threads of ``pool``, or of a pool of ``workers``).
        Equal to the full FFT of the products; on the grids of the insulators it is 4-6 times
        faster, because the wanted components are few.
        """
        from concurrent.futures import ThreadPoolExecutor

        n0, n1, n2 = self.grid
        g = np.mod(np.asarray(gsel) + np.asarray(g0_shift), self.grid)
        sets, pos = zip(*(np.unique(g[:, i], return_inverse=True) for i in range(3)))
        dft = [np.exp(-2j * np.pi * np.outer(s, np.arange(n)) / n) for s, n in zip(sets, self.grid)]
        dzt = np.ascontiguousarray(dft[2].T)
        shape = tuple(len(s) for s in sets)
        out = np.empty((len(nsel), g.shape[0]), dtype=complex)

        def block(a):
            b = min(a + chunk, len(nsel))
            t = np.conj(u_k[nsel[a:b]]) * u_kq[msel[a:b]]
            t = (t.reshape(-1, n2) @ dzt).reshape((b - a) * n0, n1, shape[2])
            t = np.matmul(dft[1], t).reshape(b - a, n0, shape[1] * shape[2])
            t = np.matmul(dft[0], t).reshape((b - a,) + shape)
            out[a:b] = t[:, pos[0], pos[1], pos[2]]

        starts = range(0, len(nsel), chunk)
        if len(starts) > 1 and (pool is not None or self.workers > 1):
            if pool is None:
                with ThreadPoolExecutor(self.workers) as own:
                    list(own.map(block, starts))
            else:
                list(pool.map(block, starts))
        else:
            for a in starts:
                block(a)
        return out / self.n_r

    def chi0(
        self,
        spin: int,
        ikq: np.ndarray,
        g0_shift: np.ndarray,
        gsel: np.ndarray,
        K: np.ndarray,
        full: bool,
        head_index: int | None = None,
        threshold: float = 1.0e-10,
        batch: int = 4096,
    ) -> tuple[np.ndarray, float]:
        r""":math:`\chi^0_{\mathbf G\mathbf G'}(\mathbf q) = \sum_{\mathbf k nm}K_{nm}M_{nm}(\mathbf G)
        M^*_{nm}(\mathbf G')` of one spin.

        Parameters
        ----------
        ikq : ndarray
            Index of :math:`\mathbf k + \mathbf q` on the grid, for every k.
        g0_shift : ndarray, shape (nk, 3)
            :math:`\mathbf G_0` (integer) of every k.
        gsel : ndarray, shape (nG, 3)
            Integer :math:`\mathbf G` of the sum.
        K : ndarray, shape (nk, nb, nb)
            Kernel (:func:`response_kernel`, as used); pairs below ``threshold`` times its largest
            element are skipped. Where it is <= 0 (always, unless ``interband_scale`` < 0) the full
            matrix is accumulated as a Hermitian rank-k update (``zherk``, half the work).
        full : bool
            The whole matrix, else its diagonal.
        head_index : int, optional
            Row of :math:`\mathbf G = 0`: also return the interband (n != m) :math:`\chi^0` there.

        Returns
        -------
        (ndarray, float)
            :math:`\chi^0` (``(nG, nG)`` or ``(nG,)``) and the interband head (0 without
            ``head_index``).
        """
        from concurrent.futures import ThreadPoolExecutor

        from scipy.linalg import blas

        nG = gsel.shape[0]
        chi = np.zeros((nG, nG), dtype=complex) if full else np.zeros(nG)
        head = 0.0
        kmax = float(np.abs(K).max()) if K.size else 0.0
        if kmax == 0.0:
            return chi, head
        cut = threshold * kmax
        # sum over K <= 0 as -A A^H (upper triangle, zherk); a K > 0 batch goes to chi directly
        upper = np.zeros((nG, nG), dtype=complex, order='F') if full else None

        def flush(rows, weights):
            Mb, w = np.concatenate(rows), np.concatenate(weights)
            if np.all(w <= 0.0):
                a = np.sqrt(-w)[:, None] * Mb  # (pairs, nG): A = a^T, Fortran order
                upper[...] = blas.zherk(1.0, a.T, beta=1.0, c=upper, overwrite_c=1)
            else:
                chi[...] += (Mb.T * w) @ np.conj(Mb)

        rows, weights = [], []
        count = 0
        with ThreadPoolExecutor(max(self.workers, 1)) as pool:
            for ik in range(self.nk):
                nsel, msel = np.nonzero(np.abs(K[ik, : self.nstore, : self.nstore]) > cut)
                if nsel.size == 0:
                    continue
                kv = K[ik, nsel, msel]
                M = self.matrix_elements(
                    self.periodic(spin, ik),
                    self.periodic(spin, ikq[ik]),
                    nsel,
                    msel,
                    gsel,
                    g0_shift[ik],
                    chunk=self.chunk,
                    pool=pool,
                )
                if head_index is not None:
                    inter = nsel != msel
                    head += float(np.sum(kv[inter] * np.abs(M[inter, head_index]) ** 2))
                if full:
                    rows.append(M)
                    weights.append(kv)
                    count += kv.size
                    if count >= batch:
                        flush(rows, weights)
                        rows, weights, count = [], [], 0
                else:
                    chi += kv @ (np.abs(M) ** 2)
        if full:
            if rows:
                flush(rows, weights)
            diag = np.real(np.diag(upper)).copy()
            upper = np.triu(upper, 1)
            chi -= upper + np.conj(upper).T + np.diag(diag)
        return chi, head

    def position_matrix(self, comm=None, h: float = 1.0e-4) -> np.ndarray:
        r"""Position matrix of the Löwdin orbitals,
        :math:`d^\alpha_{\mu\nu}(\mathbf k) = \sum_{\mathbf R}e^{i\mathbf k\cdot\mathbf R}
        \langle\tilde\phi_{\mu\mathbf 0}|r_\alpha|\tilde\phi_{\nu\mathbf R}\rangle
        = i\langle\tilde u_{\mu\mathbf k}|\partial_{k_\alpha}\tilde u_{\nu\mathbf k}\rangle`,
        ``(nk, 3, N, N)``, for :func:`velocity_head`.

        The periodic parts of the Löwdin orbitals are differentiated by central differences (step
        ``h`` bohr⁻¹) on the plane waves of each k. The result holds the site positions (from the
        structure factor), the on-site dipoles, the intersite ones and those of the Löwdin tails:
        with it the velocity head is the q -> 0 limit of the exact matrix elements. k-points are
        shared out over the ranks of ``comm``.
        """
        rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
        N = len(self.basis)
        X = np.zeros((self.nk, 3, N, N), dtype=complex)
        eye = np.eye(3)
        for ik in range(rank, self.nk, size):
            mill = self.mill[ik]
            u0 = self._lowdin(self.orbitals(self.kcart[ik], mill))
            for a in range(3):
                up = self._lowdin(self.orbitals(self.kcart[ik] + h * eye[a], mill))
                um = self._lowdin(self.orbitals(self.kcart[ik] - h * eye[a], mill))
                xa = 1j * (np.conj(u0) @ ((up - um) / (2.0 * h)).T)
                X[ik, a] = 0.5 * (xa + np.conj(xa).T)
        if comm is not None:
            from mpi4py import MPI

            comm.Allreduce(MPI.IN_PLACE, X, op=MPI.SUM)
        return X

    def _lowdin(self, phi: np.ndarray) -> np.ndarray:
        """Löwdin orbitals :math:`\\tilde\\phi_\\mu = \\sum_\\lambda\\phi_\\lambda(S^{-1/2})_{\\lambda\\mu}` (rows)."""
        return self._inverse_sqrt(np.conj(phi) @ phi.T).T @ phi


# --------------------------------------------------------------------------------------------
# Polarisability
# --------------------------------------------------------------------------------------------


def occupations(e: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian occupations :math:`\\tfrac12\\operatorname{erfc}(\\varepsilon/\\sigma)` (one spin)."""
    return 0.5 * erfc(e / sigma)


def gaussian_delta(e: np.ndarray, sigma: float) -> np.ndarray:
    """:math:`-\\partial f/\\partial\\varepsilon = e^{-(\\varepsilon/\\sigma)^2}/(\\sigma\\sqrt\\pi)`."""
    return np.exp(-((e / sigma) ** 2)) / (sigma * np.sqrt(np.pi))


def response_kernel(
    e_k: np.ndarray,
    e_kq: np.ndarray,
    p_k: np.ndarray,
    p_kq: np.ndarray,
    sigma: float,
    prefactor: float,
    degenerate: float = 1e-9,
) -> np.ndarray:
    """``K[k, n, m] = prefactor * W_nm * (f_nk - f_mk+q) / (e_nk - e_mk+q)`` (real, <= 0).

    ``e`` in hartree, ``(nk, nb)``; ``p`` the Hubbard weights; ``prefactor = g_s / (N_k Omega)``.
    For ``|e_nk - e_mk+q| < degenerate`` the quotient is :math:`-\\delta_\\sigma` at the mean energy.
    """
    de = e_k[:, :, None] - e_kq[:, None, :]
    df = occupations(e_k, sigma)[:, :, None] - occupations(e_kq, sigma)[:, None, :]
    small = np.abs(de) < degenerate
    mean = 0.5 * (e_k[:, :, None] + e_kq[:, None, :])
    quotient = np.where(small, -gaussian_delta(mean, sigma), df / np.where(small, 1.0, de))
    weight = 1.0 - p_k[:, :, None] * p_kq[:, None, :]
    return prefactor * weight * quotient


def gamma_tensor(
    ct_k: np.ndarray, ct_kq: np.ndarray, K: np.ndarray, chunk: int = 256
) -> np.ndarray:
    r"""k-summed tensor of :math:`\sum_{k nm} K |M|^2`, as the matrix ``G[(mu nu), (mu' nu')]``.

    .. math::

        \Gamma_{\mu\mu'\nu\nu'} = \sum_{\mathbf k}\sum_{nm} K_{nm}(\mathbf k)\,
            \tilde c^*_{\mu n}(\mathbf k)\tilde c_{\mu' n}(\mathbf k)\,
            \tilde c_{\nu m}(\mathbf k+\mathbf q)\tilde c^*_{\nu' m}(\mathbf k+\mathbf q),

    so that :math:`\chi^0(\mathbf G) = \sum F_{\mu\nu}F^*_{\mu'\nu'}\Gamma_{\mu\mu'\nu\nu'}
    = f\,G\,f^\dagger` with :math:`f_{(\mu\nu)} = F_{\mu\nu}(\mathbf q+\mathbf G)`.

    Parameters
    ----------
    ct_k, ct_kq : ndarray, shape (nk, N, nb)
        Löwdin coefficients at k and k + q.
    K : ndarray, shape (nk, nb, nb)
        :func:`response_kernel`.
    chunk : int
        k-points per block (memory ~ ``3 * chunk * N^2 * nb`` complex numbers).

    Returns
    -------
    ndarray, shape (N*N, N*N), complex
    """
    nk, N, nb = ct_k.shape
    out = np.zeros((N * N, N * N), dtype=complex)
    for s in range(0, nk, chunk):
        ck, ckq, kk = ct_k[s : s + chunk], ct_kq[s : s + chunk], K[s : s + chunk]
        nc = ck.shape[0]
        a = (np.conj(ck)[:, :, None, :] * ck[:, None, :, :]).reshape(nc, N * N, nb)
        x = np.matmul(a, kk)  # (nc, N^2, nb): sum_n a K
        b = (ckq[:, :, None, :] * np.conj(ckq)[:, None, :, :]).reshape(nc, N * N, nb)
        xr = x.transpose(1, 0, 2).reshape(N * N, nc * nb)
        br = b.transpose(1, 0, 2).reshape(N * N, nc * nb)
        g4 = (xr @ br.T).reshape(N, N, N, N)  # [mu, mu', nu, nu']
        out += g4.transpose(0, 2, 1, 3).reshape(N * N, N * N)
    return out


def gamma_tensor_sites(
    ct_k: np.ndarray, ct_kq: np.ndarray, K: np.ndarray, blocks: list, chunk: int = 256
) -> np.ndarray:
    r""":func:`gamma_tensor` restricted to same-site pairs, the only ones the one-centre :math:`F` couples.

    Rows and columns run over the pairs :math:`(\mu\nu)` with :math:`\mu, \nu` on the same site,
    site by site (``blocks`` in order) and row-major within a site, as :func:`pair_factors`. The size
    is :math:`P = \sum_s n_s^2` instead of :math:`N^2`, and the cost falls by :math:`(N^2/P)^2`.

    Parameters
    ----------
    ct_k, ct_kq, K : ndarray
        As :func:`gamma_tensor`.
    blocks : list of int ndarray
        PAO indices of each site.

    Returns
    -------
    ndarray, shape (P, P), complex
    """
    nk, _, nb = ct_k.shape
    sizes = [b.size * b.size for b in blocks]
    offs = np.concatenate([[0], np.cumsum(sizes)])
    out = np.zeros((offs[-1], offs[-1]), dtype=complex)
    for s0 in range(0, nk, chunk):
        ck, ckq, kk = ct_k[s0 : s0 + chunk], ct_kq[s0 : s0 + chunk], K[s0 : s0 + chunk]
        nc = ck.shape[0]
        for i, bs in enumerate(blocks):
            for j, bt in enumerate(blocks):
                ns, nt = bs.size, bt.size
                a = (np.conj(ck[:, bs, None, :]) * ck[:, None, bt, :]).reshape(nc, ns * nt, nb)
                x = np.matmul(a, kk)
                b = (ckq[:, bs, None, :] * np.conj(ckq[:, None, bt, :])).reshape(nc, ns * nt, nb)
                xr = x.transpose(1, 0, 2).reshape(ns * nt, nc * nb)
                br = b.transpose(1, 0, 2).reshape(ns * nt, nc * nb)
                g4 = (xr @ br.T).reshape(ns, nt, ns, nt)  # [mu, mu', nu, nu']
                out[offs[i] : offs[i + 1], offs[j] : offs[j + 1]] += g4.transpose(
                    0, 2, 1, 3
                ).reshape(ns * ns, nt * nt)
    return out


def pair_factors(F: np.ndarray, blocks: list) -> np.ndarray:
    """``F[iQ, mu, nu]`` on the same-site pairs of :func:`gamma_tensor_sites`, ``(nQ, P)``."""
    return np.concatenate(
        [F[:, b[:, None], b[None, :]].reshape(F.shape[0], -1) for b in blocks], axis=1
    )


def chi0_from_gamma(G: np.ndarray, F: np.ndarray) -> np.ndarray:
    """:math:`\\chi^0` for each ``F[iQ]`` from :func:`gamma_tensor` (real part; the imaginary part is noise).

    ``F`` is ``(nQ, N, N)`` for :func:`gamma_tensor`, or ``(nQ, P)`` from :func:`pair_factors` for
    :func:`gamma_tensor_sites`.
    """
    f = F.reshape(F.shape[0], -1)
    return np.real(np.einsum('ga,ab,gb->g', f, G, np.conj(f), optimize=True))


def element_directory(basispath: str, species: str) -> str:
    """Directory of the radial tables of a species: ``<species>`` if present, else its element
    symbol (``'MnA'``, ``'Ni2'`` -> ``'Mn'``, ``'Ni'``)."""
    import re

    if os.path.isdir(os.path.join(basispath, species)):
        return species
    match = re.match(r'[A-Z][a-z]?', species)
    if match and os.path.isdir(os.path.join(basispath, match.group(0))):
        return match.group(0)
    raise FileNotFoundError(f'no radial tables for species {species!r} in {basispath}')


def chi0_direct(ct_k, ct_kq, K, F_q: np.ndarray, mask: np.ndarray | None = None) -> float:
    """:math:`\\chi^0` at one ``Q`` from the matrix elements themselves (optionally masked ``K``)."""
    M = np.matmul(np.conj(ct_k).transpose(0, 2, 1), np.matmul(F_q[None], ct_kq))
    kk = K if mask is None else K * mask
    return float(np.sum(kk * np.abs(M) ** 2))


def cell_screened(q_c: float, eps_inf: float, lam_c: float) -> float:
    r"""q = 0 cell of the screened monopole: :math:`\int d^3q/(2\pi)^3\,4\pi/(q^2\varepsilon)`.

    With :math:`\varepsilon = \varepsilon_\infty + \lambda_c^2/q^2` in a sphere of radius
    :math:`q_c` and :math:`\tilde\rho = 1`:
    :math:`(2/\pi\varepsilon_\infty)[q_c - (\lambda_c/\sqrt{\varepsilon_\infty})
    \arctan(\sqrt{\varepsilon_\infty}q_c/\lambda_c)]`.
    """
    if lam_c <= 1e-12:
        return 2.0 / np.pi * q_c / eps_inf
    s = np.sqrt(eps_inf)
    return 2.0 / (np.pi * eps_inf) * (q_c - lam_c / s * np.arctan(s * q_c / lam_c))


def cell_correction(q_c: float, eps_inf: float, lam_c: float) -> float:
    r"""q = 0 cell of :math:`\Delta F^0`: the bare cell :math:`(2/\pi)q_c` minus :func:`cell_screened`."""
    return 2.0 / np.pi * q_c - cell_screened(q_c, eps_inf, lam_c)


def radial_monopole(r: np.ndarray, rho: np.ndarray) -> float:
    r"""Bare :math:`F^0 = \iint\rho(r)\rho(r')/r_>` (Hartree) of a radial density."""
    from scipy.integrate import cumulative_trapezoid

    inner = cumulative_trapezoid(rho, r, initial=0.0)
    safe = np.where(r > 0, r, 1.0)
    return float(2.0 * trapezoid(np.where(r > 0, rho * inner / safe, 0.0), r))


def form_factor_table(r: np.ndarray, rho: np.ndarray, q: np.ndarray) -> np.ndarray:
    """:math:`\\tilde\\rho(q) = \\int\\rho(r) j_0(qr)\\,dr` on ``q``."""
    out = np.empty_like(q)
    for s in range(0, q.size, 256):
        qs = q[s : s + 256]
        out[s : s + 256] = trapezoid(rho[None, :] * np.sinc(np.outer(qs, r) / np.pi), r, axis=1)
    return out


# --------------------------------------------------------------------------------------------
# Driver of one screening evaluation
# --------------------------------------------------------------------------------------------


def shift_window(
    eigs: list, tol: float = 1.0e-4, fraction: float = 0.5, resolution: float = 1.0e-7
) -> tuple[list, float | None]:
    """States away from the PAO shift.

    The PAO Hamiltonian puts the complement of the projected bands (its null space) at the shift
    energy :math:`\\eta`, a degenerate level with no DFT counterpart; PAOFLOW's optics also leave it
    out (``bnd``). The level is the same at every k, while a real band varies with k and can rise
    above :math:`\\eta` at some k (the 'auto' shift is the minimum over k of band ``bnd``; MnO,
    nspin = 2: 33 null states at 15.71 eV, a band up to 16.19 eV). :math:`\\eta` is therefore the most
    frequent level of all spins (energies rounded to ``resolution`` hartree), taken as the shift
    when it occurs at least at ``fraction`` of the k-points (all spins).

    Returns
    -------
    (list, float or None)
        Per spin, ``(nk, nb)`` booleans (False within ``tol`` hartree of :math:`\\eta`), and
        :math:`\\eta` (None when there is no such level: every state is kept).
    """
    levels = np.rint(np.concatenate([np.ravel(e) for e in eigs]) / resolution)
    vals, counts = np.unique(levels, return_counts=True)
    eta = float(vals[np.argmax(counts)] * resolution)
    hits = np.mean(np.concatenate([np.any(np.abs(e - eta) < tol, axis=1) for e in eigs]))
    if hits < fraction:
        return [np.ones(e.shape, dtype=bool) for e in eigs], None
    return [np.abs(e - eta) >= tol for e in eigs], eta


def gap_reference(eigs: list, valid: list, sigma: float, n_sigma: float = 4.0) -> float:
    """Middle of the gap at E_F = 0, or 0 when there is none (same units as ``eigs``).

    With fixed occupations PAOFLOW measures the energies from the highest occupied level, so the
    valence-band maximum sits at 0 and Gaussian occupations of width ``sigma`` would half-fill
    it. Among the separations between consecutive levels of the valid states that reach within
    ``sigma`` of 0, the largest is taken; when it exceeds ``2 n_sigma sigma`` its middle is
    returned (the zero-temperature chemical potential of an insulator lies in the gap, and at
    ``n_sigma`` = 4 the band edges carry occupations within 1e-8 of 0 and 1). A metal has no
    such separation (its levels near E_F are much closer than ``sigma``) and gets 0.

    Parameters
    ----------
    eigs, valid : lists (spin)
        ``(nk, nb)`` energies and the states that take part (:func:`shift_window`).
    sigma : float
        Width of the Gaussian occupations.
    """
    e = np.sort(np.concatenate([np.ravel(x[ok]) for x, ok in zip(eigs, valid)]))
    if e.size < 2:
        return 0.0
    lo, hi = e[:-1], e[1:]
    gaps = np.where((lo <= sigma) & (hi >= -sigma), hi - lo, -1.0)
    j = int(np.argmax(gaps))
    if gaps[j] > 2.0 * n_sigma * sigma:
        return float(0.5 * (lo[j] + hi[j]))
    return 0.0


def grid_indices(kcrys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dimensions and integer coordinates of a full, unshifted k grid (crystal coordinates)."""
    frac = np.mod(np.asarray(kcrys, dtype=float), 1.0)
    dims = np.array([len(np.unique(np.round(frac[:, i], 6) % 1.0)) for i in range(3)])
    idx = np.mod(np.rint(frac * dims).astype(int), dims)
    off = np.mod(idx / dims - frac + 0.5, 1.0) - 0.5
    complete = len({tuple(x) for x in idx}) == kcrys.shape[0] == int(np.prod(dims))
    if not complete or np.abs(off).max() > 1e-5:
        raise ValueError("screening='rpa' needs the full, unshifted k grid of the nscf run")
    return dims, idx


def shell_site(name: str, orbitals: list, positions) -> np.ndarray:
    """Site (bohr) of the Hubbard shell ``name`` = ``'<species>-<nl>'``: the first atom of the species,
    on which :meth:`PAOFLOW.ACBN0.ACBN0._rpa_screening` takes the shell density.

    ``orbitals`` as in :func:`evaluate`, ``(index, atom, species, l, m, label)``, atoms from 1.
    """
    species = name.rsplit('-', 1)[0]
    atoms = sorted({atom for _, atom, elem, _, _, _ in orbitals if elem == species})
    if not atoms:
        raise KeyError(f'no atom of species {species!r} for the shell {name!r}')
    return np.asarray(positions[atoms[0] - 1], dtype=float)


def evaluate(data: dict, comm=None) -> dict:
    r"""Screened monopole shifts of the Hubbard shells (``ACBN0(screening='rpa')``).

    Parameters
    ----------
    data : dict
        Built by :meth:`PAOFLOW.ACBN0.ACBN0._rpa_screening`:

        - ``'eig'``: list (spin) of ``(nk, nb)`` band energies (eV, E_F = 0);
        - ``'ct'``: list (spin) of ``(nk, N, nb)`` Löwdin coefficients;
        - ``'kcrys'``: ``(nk, 3)`` crystal coordinates of the full grid;
        - ``'lattice'``: rows ``a_i`` (bohr); ``'positions'``: ``(nat, 3)`` (bohr);
        - ``'orbitals'``: list of ``(index, atom, elem, l, m_qe, label)`` in PAO order;
        - ``'basispath'``; ``'hub_idx'``; ``'sigma_eV'``; ``'g_s'``; ``'volume'``;
        - ``'shells'``: ``{name: (r, rho)}`` radial densities of the Hubbard shells;
        - ``'qstep'`` (int), ``'qmax'`` (bohr⁻¹);
        - ``'intraband'``: ``'lindhard'`` (default) or ``'rpa'``. The one-centre densities
          describe the transitions of a compact orbital but not those of the itinerant
          electrons: an intraband element becomes the form factor of a diffuse orbital, well
          below 1 already at q ~ 0.3 bohr⁻¹, where the two-centre densities would restore it.
          ``'lindhard'`` therefore takes the n = m terms from the Lindhard function with the
          constrained :math:`\lambda_c` (exact at q -> 0) and the n != m terms from the PAO
          bands; ``'rpa'`` takes everything from the PAO bands.
        - ``'interband_scale'`` (optional, default 1): factor on the n != m polarisability, for
          sensitivity checks only (0 with ``'lindhard'`` is the constrained Lindhard model).
        - ``'head'`` (optional): ``'velocity'`` (default, :func:`velocity_head`) or
          ``'finite_difference'``.
        - ``'local_fields'`` (optional): ``False`` (default, diagonal in G), ``True`` (the full
          matrix, see the module docstring) or ``'diagonal'`` (the matrix route with
          :math:`\chi^0` cut to its diagonal: equal to ``False`` to rounding; a check).
        - ``'matrix_elements'`` (optional): ``'one_centre'`` (default, the form factors of
          :class:`SiteFormFactors`) or ``'exact'`` (:class:`PlaneWaveStates`; needs
          ``'ecutwfc'`` and ``'ecutrho'`` in Ry, and checks the rebuilt orbitals against PAOFLOW's
          ``'overlap'`` :math:`S(\mathbf k)`, ``(nk, N, N)``, when given). With ``'exact'`` the
          velocity head takes the full position matrix of the Löwdin orbitals
          (:meth:`PlaneWaveStates.position_matrix`) and the finite-difference head the exact
          elements. ``'exact_cache_gb'`` (default 4): memory per process for the periodic parts.
          ``'exact_chunk'`` (default ``$PAOFLOW_RPA_CHUNK``, else 16): band pairs per block of the
          pruned transform; 4 where many processes share little memory bandwidth (16 ranks on a
          Threadripper: 1.5 times the throughput of 16).
        - ``'pao_phase'`` (optional, default True): the :math:`(-1)^l` of PAOFLOW's orbitals in the
          one-centre form factors (:class:`SiteFormFactors`); False reproduces the runs before
          18 December 2026.
        - ``'time_reversal'`` (optional, default True with ``'exact'``, else False): compute one
          q of each pair (q, -q) and count it twice. Exact for collinear spin channels (real
          :math:`H(\mathbf R)`), the only ones this module receives; changes the sums by rounding.
    comm : mpi4py communicator, optional
        The q-points are distributed over its ranks; every rank returns the result.

    Returns
    -------
    dict
        Per shell (Hartree): ``'delta_F0'`` = ``'F0_exact'`` - ``'F0_screened'``, and the bare
        ``'F0_discrete'`` of the q + G sum (its error against ``'F0_exact'`` corrects the screened
        sum, scaled by ``'singular_weight'``). Also ``'eps_inf'`` (the head used), its tensor
        ``'eps_inf_tensor'`` and the two routes ``'eps_inf_velocity'``, ``'eps_inf_fd'``,
        ``'lambda_c'``, ``'q_c'``, ``'q_min'``, ``'n_q'``, ``'n_G'``, ``'shift_eV'`` (None without a
        null space) and ``'eps_bins'`` (``|Q|`` bins, mean diagonal eps). ``'local_fields'``, and
        with local fields ``'eps_q_min'``: the diagonal element :math:`\varepsilon_{00}` and the
        macroscopic :math:`1/[\varepsilon^{-1}]_{00}` at the shortest q of the mesh (means over its
        star), else None. ``'matrix_elements'``, ``'pao_phase'``, ``'eps_inf_velocity_one_centre'``
        (the velocity head with the one-centre position matrix; equal to ``'eps_inf_velocity'``
        unless ``'exact'``), and with ``'exact'`` ``'overlap_deviation'`` (largest
        :math:`|S - S_{\rm PAOFLOW}|`, None without ``'overlap'``) and ``'fft_grid'``.
        ``'time_reversal'`` and ``'n_q_computed'`` (the q actually computed, of ``'n_q'``).
    """
    from .ACBN0 import lindhard_static

    rank, size = (0, 1) if comm is None else (comm.Get_rank(), comm.Get_size())
    lattice = np.asarray(data['lattice'], dtype=float)
    recip = 2.0 * np.pi * np.linalg.inv(lattice).T  # rows b_i (bohr^-1)
    volume = float(data['volume'])
    sigma = float(data['sigma_eV']) / HARTREE_TO_EV
    g_s = float(data['g_s'])
    q_max = float(data['qmax'])
    qstep = int(data['qstep'])
    eigs = [np.asarray(e, dtype=float) / HARTREE_TO_EV for e in data['eig']]
    cts = [np.asarray(c) for c in data['ct']]
    nk, N, nb = cts[0].shape
    hub = np.asarray(data['hub_idx'], dtype=int)
    ps = [np.sum(np.abs(c[:, hub, :]) ** 2, axis=1) for c in cts]
    valid, eta = shift_window(eigs)
    e_ref = gap_reference(eigs, valid, sigma)
    eigs = [e - e_ref for e in eigs]

    dims, idx = grid_indices(np.asarray(data['kcrys'], dtype=float))
    if np.any(dims % qstep):
        raise ValueError(f'rpa_qstep={qstep} does not divide the k grid {tuple(dims)}')
    lookup = -np.ones(tuple(dims), dtype=int)
    lookup[idx[:, 0], idx[:, 1], idx[:, 2]] = np.arange(nk)
    qdims = dims // qstep
    qlist = np.array(np.meshgrid(*[np.arange(n) for n in qdims], indexing='ij')).reshape(3, -1).T
    n_q = qlist.shape[0]
    prefactor = g_s / (nk * volume)
    intraband = data.get('intraband', 'lindhard')
    if intraband not in ('lindhard', 'rpa'):
        raise ValueError(f"intraband must be 'lindhard' or 'rpa', got {intraband!r}")
    lam2 = 0.0
    for e, p, ok in zip(eigs, ps, valid):
        lam2 += (
            4.0 * np.pi * prefactor * float(np.sum(ok * (1.0 - p**2) * gaussian_delta(e, sigma)))
        )
    lam_c = float(np.sqrt(max(lam2, 0.0)))
    k_f = np.pi * lam_c**2 / 4.0
    scale = float(data.get('interband_scale', 1.0))
    interband = scale * (1.0 - np.eye(nb)[None])
    local_fields = data.get('local_fields', False)
    if local_fields not in (False, True, 'diagonal'):
        raise ValueError(f"local_fields must be False, True or 'diagonal', got {local_fields!r}")
    full = bool(local_fields)
    matrix_elements = data.get('matrix_elements', 'one_centre')
    if matrix_elements not in ('one_centre', 'exact'):
        raise ValueError(
            f"matrix_elements must be 'one_centre' or 'exact', got {matrix_elements!r}"
        )
    exact = matrix_elements == 'exact'
    pao_phase = bool(data.get('pao_phase', True))
    # q and -q: chi0(-q)_{-G,-G'} = chi0(q)*_{GG'} in each collinear spin channel (H(R) real), and
    # Q -> -Q leaves every term of the sums; one of each pair is computed and counted twice
    time_reversal = bool(data.get('time_reversal', exact))
    partner = np.ravel_multi_index(((-qlist) % qdims).T, tuple(qdims))
    if time_reversal:
        q_run = np.flatnonzero(np.arange(n_q) <= partner)
        q_weight = np.where(np.arange(n_q) == partner, 1, 2)
    else:
        q_run, q_weight = np.arange(n_q), np.ones(n_q, dtype=int)

    # form factors of the cell
    orbitals = data['orbitals']
    by_elem = {}
    for _, _, elem, _, _, label in orbitals:
        by_elem.setdefault(elem, [])
        if label not in by_elem[elem]:
            by_elem[elem].append(label)
    radials = {
        elem: onsite_radial_set(data['basispath'], element_directory(data['basispath'], elem), labs)
        for elem, labs in by_elem.items()
    }
    by_atom = {}
    for ind, atom, elem, l, m, label in orbitals:
        by_atom.setdefault(atom, []).append((ind, elem, l, m, label))
    q_tab_max = q_max + np.linalg.norm(recip, axis=1).max()
    site_cache = {}
    sites = []
    for atom, orbs in sorted(by_atom.items()):
        elem = orbs[0][1]
        key = (elem, tuple((label, l, m) for _, _, l, m, label in orbs))
        if key not in site_cache:
            r, u = radials[elem]
            site_cache[key] = SiteFormFactors(
                [(label, l, m) for _, _, l, m, label in orbs], r, u, q_tab_max, pao_phase=pao_phase
            )
        sites.append(
            (
                np.array([o[0] for o in orbs]),
                np.asarray(data['positions'][atom - 1], float),
                site_cache[key],
            )
        )
    cell_ff = CellFormFactors(sites, N)
    blocks = [ind for ind, _, _ in sites]

    # interband head from the velocity matrix elements (the q -> 0 limit of the same M)
    head_mode = data.get('head', 'velocity')
    if head_mode not in ('velocity', 'finite_difference'):
        raise ValueError(f"head must be 'velocity' or 'finite_difference', got {head_mode!r}")
    eps_tensor = np.eye(3)
    eps_vel = eps_vel_oc = 1.0
    states = None
    if exact:
        nstore = max(int(np.max(np.where(ok.any(axis=0))[0])) + 1 for ok in valid)
        states = PlaneWaveStates(
            data,
            cts,
            dims,
            idx,
            nstore,
            q_max,
            float(data.get('exact_cache_gb', 4.0)),
            int(data.get('exact_chunk', os.environ.get('PAOFLOW_RPA_CHUNK', '16'))),
        )
        positions_x = states.position_matrix(comm)  # exact X(k), every rank
    if rank == 0:
        dip = np.zeros((3, N, N))
        for ind, tau, ff in sites:
            block = site_dipoles(ff) + tau[:, None, None] * np.eye(ind.size)[None]
            dip[:, ind[:, None], ind[None, :]] = block
        eps_vel_oc, eps_tensor = velocity_head(
            eigs, cts, ps, dims, idx, lattice, dip, sigma, prefactor, 2.0 * sigma, valid
        )
        eps_vel = eps_vel_oc
        if exact:
            eps_vel, eps_tensor = velocity_head(
                eigs, cts, ps, dims, idx, lattice, positions_x, sigma, prefactor, 2.0 * sigma, valid
            )
    if comm is not None:
        eps_vel, eps_vel_oc, eps_tensor = comm.bcast((eps_vel, eps_vel_oc, eps_tensor), root=0)

    # shell form factors on a fine table
    q_fine = np.linspace(0.0, q_tab_max, 4001)
    rho_tab = {
        name: form_factor_table(np.asarray(r), np.asarray(rho), q_fine)
        for name, (r, rho) in data['shells'].items()
    }

    # G box large enough for |q + G| <= q_max
    nmax = np.ceil(q_max * np.linalg.norm(lattice, axis=1) / (2.0 * np.pi)).astype(int) + 1
    gint = (
        np.array(np.meshgrid(*[np.arange(-n, n + 1) for n in nmax], indexing='ij')).reshape(3, -1).T
    )

    names = list(rho_tab)
    taus = {name: shell_site(name, orbitals, data['positions']) for name in names} if full else {}
    lfe_head = []  # (eps_00, 1/[eps^-1]_00) on the shortest q, with local fields
    scr = {name: 0.0 for name in names}
    bare = {name: 0.0 for name in names}
    n_G = 0
    bins = np.linspace(0.0, q_max, 61)
    bin_sum = np.zeros(bins.size - 1)
    bin_cnt = np.zeros(bins.size - 1)
    head = []  # (|q|, eps_inter) on the shortest q
    qnorms = np.linalg.norm(((qlist * qstep / dims[None, :] + 0.5) % 1.0 - 0.5) @ recip, axis=1)
    q_min = np.min(qnorms[qnorms > 1e-12])

    for iq in q_run[rank::size]:
        jq = qlist[iq]
        wq = int(q_weight[iq])
        head_q = []
        qfrac = (jq * qstep / dims + 0.5) % 1.0 - 0.5
        qvec = qfrac @ recip
        shift = jq * qstep
        ikq = lookup[
            (idx[:, 0] + shift[0]) % dims[0],
            (idx[:, 1] + shift[1]) % dims[1],
            (idx[:, 2] + shift[2]) % dims[2],
        ]
        Qs = gint @ recip + qvec
        qn = np.linalg.norm(Qs, axis=1)
        keep = (qn <= q_max) & (qn > 1e-10)
        Qs, qn = Qs[keep], qn[keep]
        at_head = abs(np.linalg.norm(qvec) - q_min) < 1e-8
        if exact:
            gsel = gint[keep]
            g0_shift = np.rint(idx / dims + qfrac - idx[ikq] / dims).astype(int)
            head_index = int(np.flatnonzero(np.all(gsel == 0, axis=1))[0]) if at_head else None
        else:
            F = cell_ff(Qs)
            f_pairs = pair_factors(F, blocks)
        chi = np.zeros((qn.size, qn.size), dtype=complex) if full else np.zeros(qn.size)
        for spin, (e, ct, p, ok) in enumerate(zip(eigs, cts, ps, valid)):
            K = response_kernel(e, e[ikq], p, p[ikq], sigma, prefactor)
            K *= ok[:, :, None] & ok[ikq][:, None, :]
            if intraband == 'lindhard':
                K_used = K * interband
            else:
                K_used = K * (interband + np.eye(nb)[None])
            if exact:
                chi_s, h = states.chi0(spin, ikq, g0_shift, gsel, K_used, full, head_index)
                chi += chi_s
                if at_head:
                    head_q.append((np.linalg.norm(qvec), h))
                continue
            gamma = gamma_tensor_sites(ct, ct[ikq], K_used, blocks)
            if full:
                chi += f_pairs @ gamma @ np.conj(f_pairs).T
            else:
                chi += chi0_from_gamma(gamma, f_pairs)
            if at_head:
                mask = 1.0 - np.eye(nb)[None]
                Fq = cell_ff(qvec[None])[0]
                head_q.append((np.linalg.norm(qvec), scale * chi0_direct(ct, ct[ikq], K, Fq, mask)))
        head.extend(head_q * wq)
        intra = np.zeros(qn.size)
        if intraband == 'lindhard' and k_f > 0.0:
            with np.errstate(over='ignore'):  # k_f -> 0 in an insulator: x -> inf, F -> 0
                x = qn / (2.0 * k_f)
            intra = lam_c**2 * lindhard_static(x) / qn**2
        eps = 1.0 - 4.0 * np.pi * (np.real(np.diag(chi)) if full else chi) / qn**2 + intra
        if full:
            if local_fields == 'diagonal':
                chi = np.diag(np.diag(chi))
            vh = np.sqrt(4.0 * np.pi) / qn
            eps_t = np.diag(1.0 + intra) - vh[:, None] * chi * vh[None, :]
            eps_t = 0.5 * (eps_t + np.conj(eps_t).T)
            if abs(np.linalg.norm(qvec) - q_min) < 1e-8:
                g0 = int(np.argmin(qn))
                inv00 = np.real(np.linalg.inv(eps_t)[g0, g0])
                lfe_head.extend([(float(eps[g0]), float(1.0 / inv00))] * wq)
        n_G += wq * qn.size
        for name in names:
            rt = np.interp(qn, q_fine, rho_tab[name])
            if full:
                xg = vh * np.exp(-1j * (Qs @ taus[name])) * rt
                scr[name] += wq * float(np.real(np.vdot(xg, np.linalg.solve(eps_t, xg))))
            else:
                scr[name] += wq * float(np.sum(4.0 * np.pi * rt**2 / (qn**2 * eps)))
            bare[name] += wq * float(np.sum(4.0 * np.pi * rt**2 / qn**2))
        which = np.clip(np.digitize(qn, bins) - 1, 0, bins.size - 2)
        np.add.at(bin_sum, which, wq * eps)
        np.add.at(bin_cnt, which, float(wq))

    if comm is not None:
        from mpi4py import MPI

        scr = {k: comm.allreduce(v, op=MPI.SUM) for k, v in scr.items()}
        bare = {k: comm.allreduce(v, op=MPI.SUM) for k, v in bare.items()}
        n_G = comm.allreduce(n_G, op=MPI.SUM)
        bin_sum = comm.allreduce(bin_sum, op=MPI.SUM)
        bin_cnt = comm.allreduce(bin_cnt, op=MPI.SUM)
        head = [h for part in comm.allgather(head) for h in part]
        lfe_head = [h for part in comm.allgather(lfe_head) for h in part]

    # heads of the q = 0 cell. head holds one chi0_inter per spin per shortest q.
    n_spin = len(eigs)
    chis = np.array([h[1] for h in head]).reshape(-1, n_spin).sum(axis=1)
    eps_fd = float(np.mean(1.0 - 4.0 * np.pi * chis / q_min**2)) if chis.size else 1.0
    eps_inf = eps_vel if head_mode == 'velocity' else eps_fd
    q_c = float((6.0 * np.pi**2 / (n_q * volume)) ** (1.0 / 3.0))
    norm = 1.0 / (n_q * volume)
    sel = q_fine >= q_max
    # The q + G sum samples the 1/q^2 singularity of the bare integrand slowly. Its error is known from
    # the exact bare F0; the screened integrand keeps a fraction s of the singularity: 1/eps_inf in an
    # insulator, ~ (q_c/lambda_c)^2 in a metal, so that fraction of the error is carried over.
    weight = q_c**2 / (eps_inf * q_c**2 + lam_c**2)
    f0_exact, f0_disc, f0_scr, delta = {}, {}, {}, {}
    for name in names:
        r, rho = data['shells'][name]
        tail = 2.0 / np.pi * float(trapezoid(rho_tab[name][sel] ** 2, q_fine[sel]))
        f0_exact[name] = radial_monopole(np.asarray(r), np.asarray(rho))
        f0_disc[name] = norm * bare[name] + 2.0 / np.pi * q_c + tail
        f0_scr[name] = norm * scr[name] + cell_screened(q_c, eps_inf, lam_c) + tail
        f0_scr[name] += weight * (f0_exact[name] - f0_disc[name])
        delta[name] = f0_exact[name] - f0_scr[name]
    with np.errstate(invalid='ignore'):
        eps_bins = np.where(bin_cnt > 0, bin_sum / np.maximum(bin_cnt, 1.0), np.nan)
    return {
        'delta_F0': delta,
        'F0_exact': f0_exact,
        'F0_discrete': f0_disc,
        'F0_screened': f0_scr,
        'singular_weight': weight,
        'intraband': intraband,
        'eps_inf': eps_inf,
        'eps_inf_tensor': eps_tensor,
        'eps_inf_velocity': eps_vel,
        'eps_inf_fd': eps_fd,
        'head': head_mode,
        'shift_eV': None if eta is None else eta * HARTREE_TO_EV,
        'gap_reference_eV': e_ref * HARTREE_TO_EV,
        'lambda_c': lam_c,
        'q_c': q_c,
        'q_min': float(q_min),
        'n_q': int(n_q),
        'n_G': int(n_G),
        'eps_bins': (0.5 * (bins[1:] + bins[:-1]), eps_bins),
        'local_fields': local_fields,
        'eps_q_min': tuple(float(v) for v in np.mean(lfe_head, axis=0)) if lfe_head else None,
        'matrix_elements': matrix_elements,
        'pao_phase': pao_phase,
        'eps_inf_velocity_one_centre': eps_vel_oc,
        'overlap_deviation': None if states is None else states.overlap_deviation,
        'fft_grid': None if states is None else states.grid,
        'time_reversal': time_reversal,
        'n_q_computed': int(q_run.size),
    }


def run_worker(datafile: str, outfile: str) -> None:
    """MPI entry point (``compute_rpa.py``): read ``datafile``, write the result to ``outfile``."""
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    data = None
    if comm.Get_rank() == 0:
        with open(datafile, 'rb') as f:
            data = pickle.load(f)
    data = comm.bcast(data, root=0)
    result = evaluate(data, comm)
    if comm.Get_rank() == 0:
        with open(outfile, 'wb') as f:
            pickle.dump(result, f)
