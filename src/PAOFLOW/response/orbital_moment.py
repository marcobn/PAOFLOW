r"""Orbital magnetic moment of Bloch states and the orbital magnetization (modern theory).

For a non-degenerate band :math:`n` (Xiao, Chang and Niu, Rev. Mod. Phys. 82, 1959 (2010)),

.. math::

    \mathbf m_n(\mathbf k) = -\frac{ie}{2\hbar}\langle\nabla_{\mathbf k}u_n|\times[H(\mathbf k) - \varepsilon_n]
    |\nabla_{\mathbf k}u_n\rangle,\qquad
    m^z_n = \frac{e}{\hbar}\sum_{m\notin D(n)}\frac{\mathrm{Im}\,(V^x_{nm}V^y_{mn})}{\varepsilon_m - \varepsilon_n},

with :math:`V = \partial H/\partial\mathbf k` the velocity matrix (PAOFLOW's ``pksp``, with the
:math:`D_{nm}` term of the cell-centred gauge) and :math:`D(n)` the states degenerate with :math:`n`
(left out; inside a degenerate group the per-band values depend on the basis, their sum does not). The
moment is that of an electron (charge :math:`-e`): a state that circulates counter-clockwise about
:math:`\hat{\mathbf z}` has :math:`m^z < 0`, and its energy in a field is :math:`\varepsilon_n - \mathbf m_n
\cdot\mathbf B` to first order. With the Berry curvature :math:`\boldsymbol\Omega_n` (same velocities), the
orbital magnetization per cell is

.. math::

    \mathbf M(\mu) = \frac{g}{N_k}\sum_{n\mathbf k} f(\varepsilon_{n\mathbf k} - \mu)
    \Bigl[\mathbf m_{n\mathbf k} + \frac{e}{\hbar}(\mu - \varepsilon_{n\mathbf k})\,\boldsymbol\Omega_{n\mathbf k}\Bigr]

(Thonhauser, Ceresoli, Vanderbilt and Resta, Phys. Rev. Lett. 95, 137205 (2005); Xiao, Shi and Niu, Phys.
Rev. Lett. 95, 137204 (2005)), :math:`g` the spin degeneracy of the bands. At a finite temperature the
weight of :math:`\boldsymbol\Omega` is the grand potential of the state,
:math:`k_BT\ln[1 + e^{(\mu - \varepsilon)/k_BT}]`, which goes to :math:`(\mu - \varepsilon)\theta(\mu -
\varepsilon)` at :math:`T = 0` and whose derivative in :math:`\mu` is :math:`f`. Units: :math:`\mu_B` per
cell; :math:`(e/\hbar)\,\mathrm{eV\,bohr^2} = \mu_B\cdot\mathrm{eV\,bohr^2}/(\hbar^2/2m_e) = \mu_B/13.6057`.

With point orbitals (tight-binding models) this is the whole orbital magnetization. In a basis of atomic
orbitals the velocity :math:`\partial H/\partial\mathbf k` of the orbital centres misses the circulation
inside each atom, which is the atom-centred moment :math:`-\mu_B\langle\mathbf L\rangle` of the on-site
blocks (:func:`atomic_moments`). The orbital magnetization is then the sum of the two parts (Nikolaev and
Solovyev, Phys. Rev. B 89, 064428 (2014)), with the itinerant part computed without the intra-atomic
position dipoles, so that the circulation inside the atom is not counted twice; the terms that couple the
angular momentum about one atom to orbitals of another are left out. The atom-centred part alone is the
atom-centred approximation (ACA) of all-electron codes, there restricted to a muffin-tin sphere
(:func:`sphere_weights`).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

RYDBERG_EV = (
    13.605693122994  # hbar^2 / (2 m_e bohr^2) in eV: (e/hbar) eV bohr^2 = mu_B / RYDBERG_EV
)
CYCLIC = ((1, 2), (2, 0), (0, 1))


def moment_and_curvature(
    energies: NDArray[np.float64],
    velocities: NDArray[np.complex128],
    degeneracy_tol: float = 1.0e-6,
    inside_window: NDArray[np.bool_] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Orbital moment and Berry curvature of every band at one k-point.

    Parameters
    ----------
    energies : ndarray, shape ``(nb,)``
        Band energies (eV).
    velocities : ndarray, shape ``(3, nb, nb)``, complex
        :math:`\\pm\\hbar v^a_{nm}` in the band basis (eV bohr); the overall sign cancels.
    degeneracy_tol : float, optional
        Bands closer than this (eV) count as degenerate and are left out of each other's sums.
    inside_window : ndarray of bool, shape ``(nb,)``, optional
        States below the window top of the filtered states
        (:func:`PAOFLOW.response.kubo_operators.states_in_window`): the intermediate states
        :math:`m` of the moment stop there. ``None`` sums over every state.

    Returns
    -------
    moment : ndarray, shape ``(nb, 3)``
        :math:`\\mathbf m_n` (:math:`\\mu_B`).
    curvature : ndarray, shape ``(nb, 3)``
        :math:`\\boldsymbol\\Omega_n = -2\\sum_{m\\notin D(n)}\\mathrm{Im}(\\mathbf V_{nm}\\times\\mathbf
        V_{mn})/(\\varepsilon_n - \\varepsilon_m)^2` component by component (bohr^2), the
        convention of :func:`PAOFLOW.response.kubo_kernels.berry_curvature`, over every state.

    Notes
    -----
    A filtered state :math:`q` of the PAO Hamiltonian, at the shift :math:`\\kappa`, adds to the
    moment of a projectable state :math:`n` a term :math:`\\propto |\\langle n|\\partial
    q\\rangle|^2(\\kappa - E_n)`, which grows with the shift, and to the curvature a term
    :math:`\\propto |\\langle n|\\partial q\\rangle|^2`, which does not depend on it
    (``validation/projection_window_2026-12-15/REPORT.md``). With ``inside_window`` the moment
    keeps the intermediate states below the window only; the curvature keeps them all.
    """
    gap = energies[None, :] - energies[:, None]  # [n, m] = e_m - e_n
    outside = np.abs(gap) > degeneracy_tol
    inverse = np.where(outside, 1.0 / np.where(outside, gap, 1.0), 0.0)
    inverse_moment = inverse if inside_window is None else inverse * inside_window[None, :]
    moment = np.zeros((energies.size, 3))
    curvature = np.zeros((energies.size, 3))
    for c, (a, b) in enumerate(CYCLIC):
        product = np.imag(velocities[a] * velocities[b].T)  # Im V^a_nm V^b_mn
        moment[:, c] = np.sum(product * inverse_moment, axis=1) / RYDBERG_EV
        curvature[:, c] = -2.0 * np.sum(product * inverse**2, axis=1)
    return moment, curvature


def occupations_and_grand_weights(
    energies: NDArray[np.float64],
    chemical_potentials: NDArray[np.float64],
    temperature_ev: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Fermi occupations and the grand-potential weights of the Berry-curvature term.

    Parameters
    ----------
    energies : ndarray, shape ``(nb,)``
        Band energies (eV).
    chemical_potentials : ndarray, shape ``(nmu,)``
        :math:`\\mu` (eV).
    temperature_ev : float, optional
        :math:`k_BT` (eV); 0 gives step occupations.

    Returns
    -------
    occupation : ndarray, shape ``(nmu, nb)``
        :math:`f(\\varepsilon_n - \\mu)`.
    weight : ndarray, shape ``(nmu, nb)``
        :math:`k_BT\\ln[1 + e^{(\\mu - \\varepsilon_n)/k_BT}]` (eV), :math:`(\\mu -
        \\varepsilon_n)\\theta(\\mu - \\varepsilon_n)` at :math:`T = 0`.
    """
    mu = np.asarray(chemical_potentials, dtype=float)[:, None]
    excess = mu - energies[None, :]
    if temperature_ev > 0.0:
        x = np.clip(-excess / temperature_ev, -200.0, 200.0)
        occupation = 1.0 / (np.exp(x) + 1.0)
        weight = temperature_ev * np.logaddexp(0.0, excess / temperature_ev)
    else:
        occupation = (excess >= 0.0).astype(float)
        weight = np.where(excess >= 0.0, excess, 0.0)
    return occupation, weight


def magnetization_terms(
    energies: NDArray[np.float64],
    moment: NDArray[np.float64],
    curvature: NDArray[np.float64],
    chemical_potentials: NDArray[np.float64],
    temperature_ev: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """The two terms of the itinerant orbital magnetization, summed over the bands of one k-point.

    Parameters
    ----------
    energies : ndarray, shape ``(nb,)``
        Band energies (eV).
    moment, curvature : ndarray, shape ``(nb, 3)``
        From :func:`moment_and_curvature` (:math:`\\mu_B`, bohr^2).
    chemical_potentials : ndarray, shape ``(nmu,)``
        :math:`\\mu` (eV).
    temperature_ev : float, optional
        :math:`k_BT` (eV); 0 gives step occupations.

    Returns
    -------
    moment_term : ndarray, shape ``(nmu, 3)``
        :math:`\\sum_n f_n\\mathbf m_n` (:math:`\\mu_B`).
    berry_term : ndarray, shape ``(nmu, 3)``
        :math:`\\sum_n w_n\\boldsymbol\\Omega_n/13.6057` (:math:`\\mu_B`), :math:`w_n` the
        grand-potential weight of :func:`occupations_and_grand_weights`.
    """
    occupation, weight = occupations_and_grand_weights(
        energies, chemical_potentials, temperature_ev
    )
    return occupation @ moment, weight @ curvature / RYDBERG_EV


def magnetization_density(
    energies: NDArray[np.float64],
    moment: NDArray[np.float64],
    curvature: NDArray[np.float64],
    chemical_potentials: NDArray[np.float64],
    temperature_ev: float = 0.0,
) -> NDArray[np.float64]:
    """Sum over the bands of one k-point of the modern-theory integrand.

    Parameters
    ----------
    energies : ndarray, shape ``(nb,)``
        Band energies (eV).
    moment, curvature : ndarray, shape ``(nb, 3)``
        From :func:`moment_and_curvature` (:math:`\\mu_B`, bohr^2).
    chemical_potentials : ndarray, shape ``(nmu,)``
        :math:`\\mu` (eV).
    temperature_ev : float, optional
        :math:`k_BT` (eV); 0 gives step occupations.

    Returns
    -------
    ndarray, shape ``(nmu, 3)``
        :math:`\\sum_n [f_n\\mathbf m_n + w_n\\boldsymbol\\Omega_n/13.6057]` (:math:`\\mu_B`), with
        :math:`w_n = (\\mu - \\varepsilon_n)\\theta(\\mu - \\varepsilon_n)` at :math:`T = 0`.
    """
    moment_term, berry_term = magnetization_terms(
        energies, moment, curvature, chemical_potentials, temperature_ev
    )
    return moment_term + berry_term


def atomic_moments(
    vectors: NDArray[np.complex128],
    angular_momentum: NDArray[np.complex128],
    blocks: list[NDArray[np.int_]],
) -> NDArray[np.float64]:
    """Atom-centred orbital moments :math:`-\\mu_B\\langle\\psi_n|\\mathbf L_b|\\psi_n\\rangle` of the bands.

    Parameters
    ----------
    vectors : ndarray, shape ``(nawf, nb)``
        Eigenvectors (columns) in the orbital basis.
    angular_momentum : ndarray, shape ``(3, nawf, nawf)``
        :math:`L_x, L_y, L_z` in the orbital basis (units of :math:`\\hbar`).
    blocks : list of int arrays
        Orbital indices of each block (an atom or a shell); :math:`\\mathbf L_b` keeps the rows
        and columns of the block only.

    Returns
    -------
    ndarray, shape ``(nblocks, nb, 3)``
        :math:`\\mu_B` (the moment of an electron, charge :math:`-e`).
    """
    out = np.zeros((len(blocks), vectors.shape[1], 3))
    for b, block in enumerate(blocks):
        part = vectors[block]
        for c in range(3):
            lblock = angular_momentum[c][np.ix_(block, block)]
            out[b, :, c] = -np.real(np.einsum('in,ij,jn->n', part.conj(), lblock, part))
    return out


def sphere_weights(shells: list[dict], radius: float) -> NDArray[np.float64]:
    """Fraction of each shell's radial density inside a sphere (the muffin-tin restriction).

    Parameters
    ----------
    shells : list of dict
        From :func:`PAOFLOW.hamiltonian.stoner.shell_groups` (``'r'``, ``'radial'`` =
        :math:`R^2` normalized to :math:`\\int R^2 r^2 dr = 1`).
    radius : float
        Sphere radius (bohr).

    Returns
    -------
    ndarray, shape ``(nshells,)``
        :math:`\\int_0^{R} R^2(r) r^2 dr` of each shell, the factor that restricts its on-site
        angular momentum to the sphere.
    """
    weights = np.zeros(len(shells))
    for s, shell in enumerate(shells):
        r, radial = np.asarray(shell['r'], dtype=float), np.asarray(shell['radial'], dtype=float)
        inside = r <= radius
        rr = np.append(r[inside], radius)
        dens = np.append(radial[inside], np.interp(radius, r, radial))
        weights[s] = np.trapezoid(dens * rr**2, rr) / np.trapezoid(radial * r**2, r)
    return weights
