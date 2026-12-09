"""Measured quantities of orbital magnetism and the computed ratio :math:`\\mu_L/\\mu_S`.

Each measurement goes with a different computed quantity (``agentic/orbital_magnetization/
AGENT_WORKFLOW.md``):

* the **gyromagnetic (magnetomechanical) ratio** :math:`g'` of Einstein--de Haas and Barnett
  experiments measures the total angular momentum of the sample: the full orbital magnetization
  (modern theory), as the ratio :math:`r = \\mu_L/\\mu_S` (:func:`ratio_from_gyromagnetic`);
* the **spectroscopic factor** :math:`g` of ferromagnetic resonance gives the same ratio through
  :func:`ratio_from_spectroscopic_g`; both together obey the Kittel--Van Vleck relation
  (:func:`kittel_van_vleck_sum`);
* the **XMCD sum rules** give :math:`\\mu_L/\\mu_S` of the absorbing element's shell directly, an
  atom-projected quantity (closest to the atom-centred part of that element);
* the **saturation magnetization** :math:`M_t = \\mu_S + \\mu_L` splits into its parts with a ratio
  (:func:`split_total_moment`).

With :math:`m_S = g_s S` and :math:`m_L = L` (moments in :math:`\\mu_B`, angular momenta in
:math:`\\hbar`),

.. math::

    g' = \\frac{m_S + m_L}{m_S/g_s + m_L},\\qquad g = g_s\\Bigl(1 + \\frac{m_L}{m_S}\\Bigr),

so that :math:`r = (1 - g'/g_s)/(g' - 1)` and :math:`r = g/g_s - 1`. The gyromagnetic literature
(Kittel; Reck and Fry, Phys. Rev. 184, 492 (1969)) takes :math:`g_s = 2`, the default here; then
:math:`r = (2 - g')/(2(g' - 1))`, :math:`\\mu_L/M_t = (2 - g')/g'` and :math:`1/g + 1/g' = 1`.
"""

from __future__ import annotations

#: Spin g-factor of the gyromagnetic literature (pass 2.00231930436 for the free electron).
GYROMAGNETIC_SPIN_G = 2.0
#: Bohr magneton (J/T = A m²), CODATA 2018.
BOHR_MAGNETON_SI = 9.2740100783e-24
#: Bohr radius (m), CODATA 2018.
BOHR_RADIUS_M = 0.529177210903e-10


def ratio_from_gyromagnetic(
    g_prime: float, uncertainty: float = 0.0, g_s: float = GYROMAGNETIC_SPIN_G
) -> tuple[float, float]:
    """:math:`\\mu_L/\\mu_S` from the magnetomechanical ratio :math:`g'`.

    Parameters
    ----------
    g_prime : float
        Measured :math:`g'` (Einstein--de Haas, Barnett).
    uncertainty : float, optional
        Standard uncertainty of :math:`g'`.
    g_s : float, optional
        Spin g-factor of the analysis (2 in the gyromagnetic literature).

    Returns
    -------
    tuple of float
        :math:`r = (1 - g'/g_s)/(g' - 1)` and its uncertainty propagated from :math:`g'` only
        (a lower bound when the source quotes its own).

    Notes
    -----
    .. math::

        \\frac{dr}{dg'} = \\frac{1/g_s - 1}{(g' - 1)^2}.
    """
    ratio = (1.0 - g_prime / g_s) / (g_prime - 1.0)
    slope = (1.0 / g_s - 1.0) / (g_prime - 1.0) ** 2
    return float(ratio), float(abs(slope) * uncertainty)


def ratio_from_spectroscopic_g(
    g: float, uncertainty: float = 0.0, g_s: float = GYROMAGNETIC_SPIN_G
) -> tuple[float, float]:
    """:math:`\\mu_L/\\mu_S` from the spectroscopic splitting factor :math:`g` (FMR).

    Parameters
    ----------
    g : float
        Measured :math:`g`.
    uncertainty : float, optional
        Standard uncertainty of :math:`g`.
    g_s : float, optional
        Spin g-factor of the analysis.

    Returns
    -------
    tuple of float
        :math:`r = g/g_s - 1` and its uncertainty :math:`\\delta g/g_s`.
    """
    return float(g / g_s - 1.0), float(uncertainty / g_s)


def gyromagnetic_from_ratio(ratio: float, g_s: float = GYROMAGNETIC_SPIN_G) -> float:
    """The :math:`g'` a computed :math:`\\mu_L/\\mu_S` predicts (to compare in the measured quantity).

    Parameters
    ----------
    ratio : float
        :math:`r = \\mu_L/\\mu_S`.
    g_s : float, optional

    Returns
    -------
    float
        :math:`g' = (1 + r)/(1/g_s + r)`.
    """
    return float((1.0 + ratio) / (1.0 / g_s + ratio))


def spectroscopic_g_from_ratio(ratio: float, g_s: float = GYROMAGNETIC_SPIN_G) -> float:
    """The :math:`g` a computed :math:`\\mu_L/\\mu_S` predicts.

    Parameters
    ----------
    ratio : float
    g_s : float, optional

    Returns
    -------
    float
        :math:`g = g_s(1 + r)`.
    """
    return float(g_s * (1.0 + ratio))


def kittel_van_vleck_sum(g: float, g_prime: float) -> float:
    """:math:`1/g + 1/g'`: 1 when both factors measure the same ratio (with :math:`g_s = 2`).

    Parameters
    ----------
    g : float
        Spectroscopic factor.
    g_prime : float
        Magnetomechanical ratio.

    Returns
    -------
    float
        The deviation from 1 measures the inconsistency between two data sets.
    """
    return float(1.0 / g + 1.0 / g_prime)


def orbital_fraction(ratio: float) -> float:
    """:math:`\\mu_L/M_t = r/(1 + r)`, the orbital share of the total moment.

    Parameters
    ----------
    ratio : float
        :math:`r = \\mu_L/\\mu_S`.

    Returns
    -------
    float
    """
    return float(ratio / (1.0 + ratio))


def split_total_moment(
    total_moment: float,
    ratio: float,
    total_uncertainty: float = 0.0,
    ratio_uncertainty: float = 0.0,
) -> dict[str, float]:
    """Spin and orbital moments from the saturation moment and the ratio.

    Parameters
    ----------
    total_moment : float
        Saturation moment :math:`M_t = \\mu_S + \\mu_L` (:math:`\\mu_B` per atom or formula unit),
        at the temperature of the ratio.
    ratio : float
        :math:`r = \\mu_L/\\mu_S`.
    total_uncertainty, ratio_uncertainty : float, optional
        Standard uncertainties, combined in quadrature.

    Returns
    -------
    dict
        ``spin``, ``orbital`` and their ``spin_uncertainty``, ``orbital_uncertainty``.

    Notes
    -----
    .. math::

        \\mu_L = M_t\\,\\frac{r}{1 + r},\\qquad \\mu_S = \\frac{M_t}{1 + r}.
    """
    spin = total_moment / (1.0 + ratio)
    orbital = total_moment * ratio / (1.0 + ratio)
    d_ratio = total_moment / (1.0 + ratio) ** 2
    return {
        'spin': float(spin),
        'orbital': float(orbital),
        'spin_uncertainty': float(
            ((total_uncertainty / (1.0 + ratio)) ** 2 + (d_ratio * ratio_uncertainty) ** 2) ** 0.5
        ),
        'orbital_uncertainty': float(
            ((total_uncertainty * ratio / (1.0 + ratio)) ** 2 + (d_ratio * ratio_uncertainty) ** 2)
            ** 0.5
        ),
    }


def magnetization_density(moment_mu_b: float, cell_volume_bohr3: float) -> float:
    """Magnetization (A/m) of a moment per cell; 1 emu/cm³ = 10³ A/m.

    Parameters
    ----------
    moment_mu_b : float
        Moment per cell (:math:`\\mu_B`).
    cell_volume_bohr3 : float
        Cell volume (bohr³).

    Returns
    -------
    float
    """
    return float(moment_mu_b * BOHR_MAGNETON_SI / (cell_volume_bohr3 * BOHR_RADIUS_M**3))
