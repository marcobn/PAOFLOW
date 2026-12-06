import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

from ..utils.smearing import gaussian, intgaussian, intmetpax, metpax

#: Boltzmann constant in eV/K (occupations at an electronic temperature).
K_BOLTZMANN_EV = 8.617333262e-5


def fermi_dirac_occupations(Ek, kT, n_electrons, weights=None, spin_factor=2.0, comm=None):
    r"""Fermi-Dirac occupations at an electronic temperature with the electron count conserved.

    The chemical potential :math:`\mu` is found by bisection so that

    .. math::

        \sum_{n\mathbf k} w_{\mathbf k}\, g_s\, f\!\left(\frac{E_{n\mathbf k}-\mu}{k_B T}\right)
        = N_e ,

    with the sum over every k-point of all MPI ranks (``comm``).

    Parameters
    ----------
    Ek : ndarray, shape (nk_local, nbnd)
        Band energies (eV, any reference) of the local k-points.
    kT : float
        :math:`k_B T` in eV (``> 0``).
    n_electrons : float
        Electron count to conserve (summed with the same weights over all ranks).
    weights : ndarray, shape (nk_local,), optional
        k-point weights (``None``: unit weights).
    spin_factor : float
        Occupation of a band (2 without spin-orbit coupling, 1 with it).
    comm : mpi4py communicator, optional
        For the global electron count (``MPI.COMM_WORLD`` by default).

    Returns
    -------
    fn : ndarray, shape (nk_local, nbnd)
        Occupations ``spin_factor * f``.
    fnF : ndarray, shape (nk_local, nbnd)
        ``spin_factor * (-df/dE)`` (the Drude weight of metals).
    mu : float
        The chemical potential (eV, same reference as ``Ek``).
    """
    if comm is None:
        comm = MPI.COMM_WORLD
    Ek = np.asarray(Ek, dtype=float)
    w = np.ones(Ek.shape[0]) if weights is None else np.asarray(weights, dtype=float)
    kT = float(kT)

    def occupations(mu):
        x = np.clip((Ek - mu) / kT, -300.0, 300.0)
        return 1.0 / (np.exp(x) + 1.0)

    def count(mu):
        local = float(np.sum(w[:, None] * occupations(mu))) * spin_factor
        return comm.allreduce(local, op=MPI.SUM)

    lo = comm.allreduce(float(Ek.min()), op=MPI.MIN) - 20.0 * kT
    hi = comm.allreduce(float(Ek.max()), op=MPI.MAX) + 20.0 * kT
    for _ in range(200):
        mu = 0.5 * (lo + hi)
        if count(mu) > n_electrons:
            hi = mu
        else:
            lo = mu
        if hi - lo < 1.0e-12:
            break
    mu = 0.5 * (lo + hi)
    f = occupations(mu)
    return spin_factor * f, spin_factor * f * (1.0 - f) / kT, mu


def dielectric_settings(
    data_controller,
    delta,
    intrasmear,
    d_tensor,
    degauss,
    emissivity,
    emis_angles,
    emis_ntheta,
    emis_temperature,
    intraband=True,
    temperature=None,
):
    """Store the arguments of ``PAOFLOW.dielectric_tensor`` in the run data (dense and sparse).

    ``d_tensor`` ``None`` means the diagonal components; ``'all'`` keeps the run's
    component list (all nine by default).
    """
    arrays, attr = data_controller.data_dicts()
    if 'degauss' not in attr:
        attr['degauss'] = degauss
    if 'delta' not in attr:
        attr['delta'] = delta
    attr['intrasmear'] = intrasmear
    attr['intraband'] = bool(intraband)
    attr['eps_temperature_k'] = None if temperature is None else float(temperature)
    attr['emissivity'] = emissivity
    attr['emis_angles'] = np.atleast_1d(np.array(emis_angles, dtype=float))
    attr['emis_ntheta'] = int(emis_ntheta)
    attr['emis_temperature'] = np.atleast_1d(np.array(emis_temperature, dtype=float))
    if d_tensor is None:
        d_tensor = 'diag'  # the diagonal components (None used to crash)
    if isinstance(d_tensor, str) and d_tensor == 'all':
        pass
    elif isinstance(d_tensor, str) and d_tensor == 'diag':
        arrays['d_tensor'] = np.array([[0, 0], [1, 1], [2, 2]])
    elif isinstance(d_tensor, str) and d_tensor == 'offdiag':
        arrays['d_tensor'] = np.array([[0, 1], [1, 0], [0, 2], [2, 0], [1, 2], [2, 1]])
    else:
        arrays['d_tensor'] = np.array(d_tensor)


def do_dielectric_tensor(data_controller, ene):
    r"""Compute and write the frequency-dependent dielectric tensor.

    Iterates over every tensor component pair ``(i, j)`` listed in
    ``arrays['d_tensor']`` and for each one calls :func:`do_epsilon` to
    obtain the imaginary part ``\u03b5\u2082`` (``epsi``), real part ``\u03b5\u2081`` (``epsr``),
    electron energy-loss spectrum ``\u03b5\u2082/(\u03b5\u2081\u00b2+\u03b5\u2082\u00b2)`` (``eels``), and the
    Kramers\u2013Kronig-derived real part (``ieps``).  Each quantity is written
    to a two-column ``.dat`` file.

    For diagonal components the plasmon frequency is estimated from the
    f-sum rule:

    .. math::

        \\omega_p = \\sqrt{\\frac{2}{\\pi} \\int_0^\\infty \\omega\\,\\varepsilon_2(\\omega)\,d\\omega}

    and printed to stdout.

    Spin-polarised runs (``nspin = 2``) loop over both spin channels and
    append ``_0`` / ``_1`` suffixes to each output file.

    Parameters
    ----------
    data_controller : DataController
        Provides ``d_tensor``, ``nspin``, ``smearing``, ``degauss``, ``opath``.
    ene : ndarray, shape (ne,)
        Photon-energy grid in eV.  Must not start exactly at zero (shifted
        internally to ``1e-5 eV`` by :func:`do_epsilon`).

    Output files (written to ``opath``)
    ------------------------------------
    ``epsi_XY.dat``, ``epsr_XY.dat``, ``eels_XY.dat``, ``ieps_XY.dat``, ``sigmar_XY.dat``, ``sigmai_XY.dat``
        Two-column (energy, value) files for each tensor component ``XY``;
        spin-polarised runs also produce ``_0`` and ``_1`` variants.
        ``sigmar``/``sigmai`` are the real (absorptive) and imaginary
        (dispersive) parts of the optical conductivity in SI units (S/m).
    """
    arrays, attributes = data_controller.data_dicts()
    d_tensor = arrays['d_tensor']
    nspin = attributes['nspin']

    # if from_wfc:
    #     nbnds = attributes['nbnds']
    #     nkpnts = attributes['nkpnts']
    #     nspin = attributes['nspin']
    #     arrays['pksp'] = np.empty((nkpnts, 3, nbnds, nbnds, nspin), dtype=np.complex128)
    #     for ispin in range(nspin):
    #         for ik in range(nkpnts):
    #             arrays['pksp'][ik, :, :, :, ispin] = calc_dipole(
    #                 arrays, attributes, ik, ispin, arrays['b_vectors']
    #             )

    report_dielectric_smearing(attributes)

    for n in range(d_tensor.shape[0]):
        ipol = d_tensor[n][0]
        jpol = d_tensor[n][1]
        per_spin = [do_epsilon(data_controller, ene, ispin, ipol, jpol) for ispin in range(nspin)]
        write_dielectric(data_controller, ene, ipol, jpol, per_spin)


def report_dielectric_smearing(attributes: dict) -> None:
    """Print the occupation scheme of the dielectric tensor (rank 0)."""
    smearing = attributes['smearing']
    if smearing == None:
        if rank == 0:
            print('No smearing, fixed occupation')
    else:
        if rank == 0:
            print('Using fixed smearing = %.3f eV' % attributes['degauss'])
    # if 'deltakp2' in arrays and rank == 0:
    #     print('Adaptive (Yates) interband broadening enabled for the dielectric tensor')


def write_dielectric(data_controller, ene, ipol, jpol, per_spin) -> None:
    """Write every spectrum of one tensor component and report its plasmon frequency.

    Parameters
    ----------
    data_controller : DataController
        Performs the (collective) writes.
    ene : np.ndarray, shape ``(ne,)``
    ipol, jpol : int
        Tensor component.
    per_spin : list of tuple
        ``(epsi, epsr, eels, ieps)`` of :func:`do_epsilon` per spin channel;
        with two channels the files gain ``_0`` / ``_1`` suffixes and the
        plasmon frequency uses their sum.
    """
    from ..utils.constants import LL

    attributes = data_controller.data_attributes
    spin_polarized = len(per_spin) > 1
    for ispin, (epsi, epsr, eels, ieps) in enumerate(per_spin):
        sigmar, sigmai = optical_conductivity(ene, epsi, epsr, ipol, jpol)

        # Write files. EELS = -Im(1/eps) is only physically meaningful for
        # diagonal tensor components, so we skip it for off-diagonal pairs.
        # The same applies to the refractive index n + iκ and the derived
        # absorption coefficient and reflectivity (Option A: per principal
        # axis; off-diagonal complex permittivity requires tensor
        # diagonalisation, out of scope here).
        spectra = [
            (epsi, 'epsi'),
            (epsr, 'epsr'),
            (ieps, 'ieps'),
            (sigmar, 'sigmar'),
            (sigmai, 'sigmai'),
        ]
        if ipol == jpol:
            nref, kref, alpha, refl = refractive_index(ene, epsi, epsr)
            spectra.extend(
                [
                    (eels, 'eels'),
                    (nref, 'nref'),
                    (kref, 'kref'),
                    (alpha, 'alpha'),
                    (refl, 'refl'),
                ]
            )
        for ep, es in spectra:
            if spin_polarized:
                fn = '%s_%s%s_%d.dat' % (es, LL[ipol], LL[jpol], ispin)
            else:
                fn = '%s_%s%s.dat' % (es, LL[ipol], LL[jpol])
            data_controller.write_file_row_col(fn, ene, ep)

        if ipol == jpol and attributes.get('emissivity', False):
            spin_tag = '_%d' % ispin if spin_polarized else ''
            write_emissivity(data_controller, ene, epsr, epsi, LL[ipol] + LL[jpol], spin_tag)

    if rank == 0 and ipol == jpol:
        epsi = per_spin[0][0] if not spin_polarized else per_spin[0][0] + per_spin[1][0]
        renorm = np.sqrt((2.0 / np.pi) * np.trapezoid(epsi * ene, x=ene))
        component = LL[ipol] + LL[jpol]
        print('Component', component, ', plasmon frequency = ', renorm, 'eV')


def do_jdos(data_controller, ene, jdos_smeartype):
    r"""Compute and write the joint density of states (JDOS).

    The JDOS counts the number of interband transitions at each photon
    energy

    .. math::

        J(\\omega) = \\sum_{nm\\mathbf{k}} f_{n\\mathbf{k}}
                     (1 - f_{m\\mathbf{k}})
                     \\delta(E_{m\\mathbf{k}} - E_{n\\mathbf{k}} - \\omega)

    broadened with either a Gaussian or Lorentzian of width ``delta``.
    Results from all MPI ranks are summed with ``MPI.Allreduce`` and written
    to ``jdos.dat`` (spin-unpolarised) or ``jdos_0.dat`` / ``jdos_1.dat``
    (spin-polarised).

    Parameters
    ----------
    data_controller : DataController
        Provides ``my_eigsmat``, ``kpnts_wght``, ``nbnds``, ``nspin``,
        ``dftSO``, ``smearing``, ``degauss``, ``delta``, ``insulator``,
        ``opath``.
    ene : ndarray, shape (ne,)
        Photon-energy grid in eV.
    jdos_smeartype : str
        Broadening kernel: ``'gauss'`` (Gaussian) or ``'lorentz'``
        (Lorentzian).

    Output files (written to ``opath``)
    ------------------------------------
    ``jdos.dat`` or ``jdos_0.dat`` / ``jdos_1.dat``
        Two-column (energy, JDOS) file(s).
    """
    _, attributes = data_controller.data_dicts()
    esize = ene.size

    nspin = attributes['nspin']
    if nspin == 1:
        jdos_aux = jdos_loop(data_controller, ene, 0, jdos_smeartype)
        jdos = np.zeros(esize, dtype=float)
        comm.Allreduce(jdos_aux, jdos, op=MPI.SUM)
        jdos_aux = None

        fn = 'jdos.dat'
        data_controller.write_file_row_col(fn, ene, jdos)

        if rank == 0:
            print('Integration over JDOS = ', (np.trapezoid(jdos, x=ene)))
    else:
        jdos_aux0 = jdos_loop(data_controller, ene, 0, jdos_smeartype)
        jdos_aux1 = jdos_loop(data_controller, ene, 1, jdos_smeartype)
        jdos0 = np.zeros(esize, dtype=float)
        jdos1 = np.zeros(esize, dtype=float)
        comm.Allreduce(jdos_aux0, jdos0, op=MPI.SUM)
        comm.Allreduce(jdos_aux1, jdos1, op=MPI.SUM)
        jdos_aux0 = None
        jdos_aux1 = None

        fn0 = 'jdos_0.dat'
        data_controller.write_file_row_col(fn0, ene, jdos0)
        fn1 = 'jdos_1.dat'
        data_controller.write_file_row_col(fn1, ene, jdos1)

        if rank == 0:
            print('Integration over JDOS = ', (np.trapezoid(jdos0 + jdos1, x=ene)))


def do_epsilon(data_controller, ene, ispin, ipol, jpol):
    r"""Compute the dielectric-function components for one spin channel and polarization pair.

    Calls :func:`eps_loop` to accumulate the imaginary and real parts of the
    interband dielectric function across all k-points (reducing partial sums
    via ``MPI.Allreduce``), then applies the physical prefactor and constructs
    the remaining spectra:

    * ``epsi`` \u2014 imaginary part ``\u03b5\u2082(\u03c9)`` (interband absorption)
    * ``epsr`` \u2014 real part ``\u03b5\u2081(\u03c9)`` (Sellmeier dispersion)
    * ``eels`` \u2014 electron energy-loss spectrum
      ``\u03b5\u2082 / (\u03b5\u2081\u00b2 + \u03b5\u2082\u00b2)``
    * ``ieps`` \u2014 Kramers\u2013Kronig real part reconstructed by a discrete
      numerical integration

    The SI prefactor is

    .. math::

        A = \\frac{2\\,e\\,(10^{10})
                   a_0^{\\,2}}{\\varepsilon_0\,N_k\,\\Omega}

    with ``a_0`` the Bohr radius, ``\u03b50`` the vacuum permittivity, ``N_k`` the
    number of k-points, and ``\u03a9`` the unit-cell volume in Bohr\u00b3.

    Parameters
    ----------
    data_controller : DataController
        Provides ``E_k``, ``pksp``, ``nkpnts``, ``omega``, ``bnd``, ``nspin``,
        ``dftSO``, ``insulator``, ``smearing``, ``degauss``, ``delta``,
        ``intrasmear``.
    ene : ndarray, shape (ne,)
        Photon-energy grid in eV.  A value of exactly zero is shifted to
        ``1e-5 eV`` to avoid division by zero.
    ispin : int
        Spin channel index (0 or 1).
    ipol : int
        Polarization index of the electric field (0\u20132 = x, y, z).
    jpol : int
        Second polarization index (0\u20132 = x, y, z).

    Returns
    -------
    epsi : ndarray, shape (ne,)
        Imaginary part of the dielectric function.
    epsr : ndarray, shape (ne,)
        Real part of the dielectric function.
    eels : ndarray, shape (ne,)
        Electron energy-loss spectrum.
    ieps : ndarray, shape (ne,)
        Kramers\u2013Kronig-derived real part.
    """
    # Compute the dielectric tensor

    if ene[0] == 0.0:
        ene[0] = 0.00001

    # =======================
    # EPS
    # =======================

    epsi_aux, epsr_aux = eps_loop(data_controller, ene, ispin, ipol, jpol)
    return epsilon_from_partials(data_controller, ene, epsi_aux, epsr_aux, ipol, jpol)


def epsilon_factor(attributes: dict) -> float:
    """Normalization of the Kubo--Greenwood partial sums (SI, per k-point and cell volume)."""
    from ..utils.constants import BOHR_RADIUS_ANGS, ELECTRONVOLT_SI

    # if from_wfc:
    #     factor = (
    #         (2 * np.pi / attributes['alat']) ** 2
    #         * RYTOEV**3
    #         * 64.0
    #         * np.pi
    #         / (attributes['omega'] * attributes['nkpnts'])
    #     )
    # else:
    # 8.8541878188e-12 = \epsilon_0
    return (
        2
        * ELECTRONVOLT_SI
        * (1e10)
        / (8.8541878188e-12)
        * BOHR_RADIUS_ANGS**2
        / attributes['nkpnts']
        / (attributes['omega'] * BOHR_RADIUS_ANGS**3)
    )


def epsilon_from_partials(data_controller, ene, epsi_aux, epsr_aux, ipol, jpol):
    """Reduce the per-rank partial sums of :func:`eps_loop` into the spectra.

    Returns
    -------
    (epsi, epsr, eels, ieps) : tuple of np.ndarray
        As :func:`do_epsilon`, on every rank.
    """
    _, attributes = data_controller.data_dicts()
    esize = ene.size
    factor = epsilon_factor(attributes)

    epsi = np.zeros(esize, dtype=float)
    comm.Allreduce(epsi_aux, epsi, op=MPI.SUM)
    epsi_aux = None

    epsr = np.zeros(esize, dtype=float)
    comm.Allreduce(epsr_aux, epsr, op=MPI.SUM)
    epsr_aux = None

    ### TNeeds revision. Each processor is allocating zeros here, when only rank 0 needs it.
    ### Can be condensed

    epsi *= factor
    epsr = 1.0 * (ipol == jpol) + epsr * factor

    # EELS = -Im(1/eps) = eps2/(eps1^2+eps2^2) is only physically meaningful
    # for diagonal tensor components. Emit zeros for off-diagonals and let the
    # caller decide whether to write the file (see ``do_dielectric_tensor``).
    if ipol == jpol:
        eels = epsi / (epsi**2 + epsr**2)
    else:
        eels = np.zeros(esize, dtype=float)

    # London transform: dielectric on the imaginary frequency axis
    #   eps(iω) = 1 + (2/π) ∫₀^∞ ω' eps₂(ω') / (ω'² + ω²) dω'
    # Integrand evaluated on the existing energy grid (any spacing).
    # The j=0 sample is skipped because ene[0] is shifted to ~1e-5 eV to avoid
    # a 1/0 divergence elsewhere; its contribution is negligible.
    ieps = np.empty(esize, dtype=float)
    integrand_num = ene[1:] * epsi[1:]
    for i in range(esize):
        ieps[i] = np.trapezoid(integrand_num / (ene[i] ** 2 + ene[1:] ** 2), x=ene[1:])
    ieps = 1.0 + (2.0 / np.pi) * ieps

    return (epsi, epsr, eels, ieps)


def optical_conductivity(ene, epsi, epsr, ipol, jpol):
    r"""Optical (AC) conductivity from the complex dielectric function.

    The optical conductivity is related to the complex relative permittivity
    :math:`\varepsilon(\omega) = \varepsilon_1 + i\varepsilon_2` by

    .. math::

        \sigma(\omega) = -i\,\varepsilon_0\,\omega\,
                          \bigl(\varepsilon(\omega) - 1\bigr)

    so that its real (absorptive) and imaginary (dispersive) parts are

    .. math::

        \sigma_1(\omega) = \varepsilon_0\,\omega\,\varepsilon_2(\omega), \qquad
        \sigma_2(\omega) = -\varepsilon_0\,\omega\,
                            \bigl(\varepsilon_1(\omega) - \delta_{ij}\bigr).

    The ``-1`` (``\delta_{ij}``) vacuum subtraction is applied only to
    diagonal tensor components, consistent with the ``+1`` added to
    ``epsr`` in :func:`do_epsilon`.

    Parameters
    ----------
    ene : ndarray, shape (ne,)
        Photon-energy grid in eV.  The angular frequency is
        :math:`\omega = E / \hbar` with ``\hbar`` in eV s.
    epsi : ndarray, shape (ne,)
        Imaginary part of the dielectric function :math:`\varepsilon_2`.
    epsr : ndarray, shape (ne,)
        Real part of the dielectric function :math:`\varepsilon_1`
        (already including the ``+1`` for diagonal components).
    ipol, jpol : int
        Tensor component indices (0-2 = x, y, z).

    Returns
    -------
    sigma_r : ndarray, shape (ne,)
        Real (absorptive) part of the optical conductivity in S/m.
    sigma_i : ndarray, shape (ne,)
        Imaginary (dispersive) part of the optical conductivity in S/m.
    """
    from ..utils.constants import HBAR

    # SI vacuum permittivity (F/m), matching the prefactor used in do_epsilon.
    eps0_si = 8.8541878188e-12
    # Angular frequency in rad/s (HBAR is in eV s, ene in eV).
    omega = ene / HBAR

    sigma_r = eps0_si * omega * epsi
    sigma_i = -eps0_si * omega * (epsr - 1.0 * (ipol == jpol))

    return (sigma_r, sigma_i)


def refractive_index(ene, epsi, epsr):
    r"""Complex refractive index and derived spectra from $\varepsilon(\omega)$.

    For a diagonal component of the complex relative permittivity
    $\varepsilon = \varepsilon_1 + i\varepsilon_2$ the complex refractive
    index $\tilde n = n + i\kappa$ satisfies $\tilde n^2 = \varepsilon$, so

    .. math::

        n      &= \sqrt{(|\varepsilon| + \varepsilon_1)/2}, \\
        \kappa &= \sqrt{(|\varepsilon| - \varepsilon_1)/2}.

    From these the absorption coefficient and normal-incidence
    reflectivity follow:

    .. math::

        \alpha(\omega) &= 2\,\omega\,\kappa(\omega)/c, \\
        R(\omega)      &= \frac{(n-1)^2 + \kappa^2}{(n+1)^2 + \kappa^2}.

    Parameters
    ----------
    ene : ndarray, shape (ne,)
        Photon-energy grid in eV.
    epsi, epsr : ndarray, shape (ne,)
        Imaginary and real parts of the (diagonal) dielectric function,
        with the ``+1`` already included in ``epsr``.

    Returns
    -------
    n : ndarray, shape (ne,)
        Real part of the refractive index (unitless).
    kappa : ndarray, shape (ne,)
        Extinction coefficient (unitless).
    alpha : ndarray, shape (ne,)
        Absorption coefficient in 1/m.
    refl : ndarray, shape (ne,)
        Normal-incidence reflectivity (unitless, in [0, 1]).
    """
    from ..utils.constants import HBAR, SPEED_OF_LIGHT

    mod_eps = np.sqrt(epsr * epsr + epsi * epsi)
    n = np.sqrt(0.5 * (mod_eps + epsr))
    kappa = np.sqrt(np.maximum(0.5 * (mod_eps - epsr), 0.0))

    omega = ene / HBAR
    alpha = 2.0 * omega * kappa / SPEED_OF_LIGHT

    refl = ((n - 1.0) ** 2 + kappa**2) / ((n + 1.0) ** 2 + kappa**2)

    return (n, kappa, alpha, refl)


def directional_reflectivity(epsr, epsi, theta):
    r"""Fresnel directional reflectivity for an opaque (optically thick) medium.

    Treats the diagonal complex relative permittivity
    :math:`\tilde\varepsilon = \varepsilon_1 + i\varepsilon_2` as the squared
    complex refractive index :math:`\tilde n^2 = \tilde\varepsilon`.  For an
    opaque bulk material light does not transmit, so the spectral directional
    reflectivity follows from the Fresnel equations.  The complex refraction
    term is

    .. math::

        q(\theta, \omega) = \sqrt{\tilde n^2 - \sin^2\theta},

    and the polarization-resolved reflectivities for the transverse-electric
    (s) and transverse-magnetic (p) components are

    .. math::

        R_s(\theta, \omega) &= \left\lvert
            \frac{\cos\theta - q}{\cos\theta + q}\right\rvert^2, \\
        R_p(\theta, \omega) &= \left\lvert
            \frac{\tilde n^2\cos\theta - q}{\tilde n^2\cos\theta + q}
            \right\rvert^2.

    The unpolarized directional reflectivity is the average

    .. math::

        R(\theta, \omega) = \tfrac{1}{2}\bigl(R_s + R_p\bigr).

    At normal incidence (:math:`\theta = 0`) this reduces to the standard
    expression :math:`R = [(n-1)^2 + \kappa^2]/[(n+1)^2 + \kappa^2]` returned
    by :func:`refractive_index`.

    Parameters
    ----------
    epsr, epsi : ndarray, shape (ne,)
        Real and imaginary parts of the (diagonal) dielectric function, with
        the ``+1`` already included in ``epsr``.
    theta : float
        Incidence angle relative to the surface normal, in radians
        (``0 <= theta < pi/2``).

    Returns
    -------
    refl : ndarray, shape (ne,)
        Unpolarized directional reflectivity (unitless, in [0, 1]).
    """
    r_s, r_p = fresnel_reflectivities(epsr, epsi, theta)
    return 0.5 * (r_s + r_p)


def fresnel_reflectivities(
    epsr: np.ndarray, epsi: np.ndarray, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    r"""Polarization-resolved Fresnel reflectivities ``(R_s, R_p)`` of a half-space.

    Parameters
    ----------
    epsr, epsi : ndarray, shape (ne,)
        Real and imaginary parts of the (diagonal) dielectric function.
    theta : float
        Incidence angle from the surface normal (radians).

    Returns
    -------
    r_s, r_p : ndarray, shape (ne,)
        Reflectivities of the s (TE) and p (TM) waves; see
        :func:`directional_reflectivity` for the formulas.
    """
    n2 = epsr + 1j * epsi
    cos_t = np.cos(theta)
    sin2_t = np.sin(theta) ** 2
    q = np.sqrt(n2 - sin2_t)

    r_s = np.abs((cos_t - q) / (cos_t + q)) ** 2
    r_p = np.abs((n2 * cos_t - q) / (n2 * cos_t + q)) ** 2
    return r_s, r_p


def slab_directional_absorptance(
    ene: np.ndarray,
    epsr: np.ndarray,
    epsi: np.ndarray,
    theta: float,
    thickness_m: float,
) -> np.ndarray:
    r"""Directional absorptance (= emissivity) of a free-standing slab.

    A slab of thickness :math:`d` with incoherent multiple reflections between
    its two faces absorbs, for each polarization :math:`\sigma = s, p`,

    .. math::

        A_\sigma(\theta, \omega) = \frac{(1 - R_\sigma)(1 - \tau)}{1 - R_\sigma \tau},
        \qquad
        \tau(\theta, \omega) = \exp\left(-\frac{2\omega}{c}\,
            \mathrm{Im}\sqrt{\tilde n^2 - \sin^2\theta}\; d\right),

    where :math:`R_\sigma` are the half-space Fresnel reflectivities
    (:func:`fresnel_reflectivities`) and :math:`\tau` is the single-pass
    intensity transmission (:math:`e^{-\alpha d}` at normal incidence).  By
    Kirchhoff's law the directional emissivity of the slab at uniform
    temperature equals :math:`\tfrac{1}{2}(A_s + A_p)`.

    Parameters
    ----------
    ene : ndarray, shape (ne,)
        Photon energies (eV).
    epsr, epsi : ndarray, shape (ne,)
        Real and imaginary parts of the (diagonal) dielectric function.
    theta : float
        Incidence (emission) angle from the surface normal (radians).
    thickness_m : float
        Slab thickness (m); ``inf`` gives the opaque half-space ``1 - R``.

    Returns
    -------
    ndarray, shape (ne,)
        Unpolarized directional absorptance (unitless, in [0, 1]).

    Notes
    -----
    The film is assumed thick compared with the coherence length of thermal
    light (no thin-film interference).
    """
    from ..utils.constants import HBAR, SPEED_OF_LIGHT

    r_s, r_p = fresnel_reflectivities(epsr, epsi, theta)
    q = np.sqrt(epsr + 1j * epsi - np.sin(theta) ** 2)
    if np.isinf(thickness_m):
        tau = np.zeros_like(r_s)
    else:
        omega = np.asarray(ene) / HBAR
        tau = np.exp(-2.0 * omega * np.abs(q.imag) * thickness_m / SPEED_OF_LIGHT)
    absorptance = []
    for r in (r_s, r_p):
        denominator = 1.0 - r * tau
        # R = 1 and tau = 1 together only at grazing emission (theta = pi/2), where A -> 0.
        safe = denominator > 1.0e-14
        absorptance.append(
            np.where(safe, (1.0 - r) * (1.0 - tau) / np.where(safe, denominator, 1.0), 0.0)
        )
    return 0.5 * (absorptance[0] + absorptance[1])


def spectral_hemispherical_emissivity(epsr, epsi, ntheta, ene=None, thickness_m=None):
    r"""Spectral hemispherical emissivity from the directional reflectivity.

    By Kirchhoff's law the directional spectral emissivity of an opaque
    material equals its directional spectral absorptivity,
    :math:`\varepsilon(\theta, \omega) = 1 - R(\theta, \omega)`.  The
    hemispherical emissivity removes the directional dependence by averaging
    over all solid angles in the upper hemisphere, weighted by the projected
    area :math:`\cos\theta`:

    .. math::

        \varepsilon(\omega) = 2 \int_0^{\pi/2}
            \varepsilon(\theta, \omega)\,\cos\theta\,\sin\theta\,d\theta.

    The polar-angle integral is evaluated numerically on a uniform grid of
    ``ntheta`` points in :math:`[0, \pi/2]` via the trapezoidal rule, with
    :func:`directional_reflectivity` supplying :math:`R(\theta, \omega)` at
    each angle.

    Parameters
    ----------
    epsr, epsi : ndarray, shape (ne,)
        Real and imaginary parts of the (diagonal) dielectric function.
    ntheta : int
        Number of polar-angle samples in ``[0, pi/2]``.
    ene : ndarray, shape (ne,), optional
        Photon energies (eV); required with ``thickness_m``.
    thickness_m : float, optional
        Slab thickness (m).  ``None`` (default) keeps the opaque half-space,
        :math:`\varepsilon(\theta, \omega) = 1 - R(\theta, \omega)`; otherwise
        the directional emissivity is the slab absorptance of
        :func:`slab_directional_absorptance`.

    Returns
    -------
    emis : ndarray, shape (ne,)
        Spectral hemispherical emissivity (unitless, in [0, 1]).
    """
    if thickness_m is not None and ene is None:
        raise ValueError('thickness_m requires the photon energies ene (eV).')
    thetas = np.linspace(0.0, 0.5 * np.pi, ntheta)
    # integrand[k, :] = epsilon(theta_k, omega) * cos(theta_k) * sin(theta_k)
    integrand = np.empty((ntheta, epsr.size), dtype=float)
    for k, theta in enumerate(thetas):
        if thickness_m is None:
            emis_dir = 1.0 - directional_reflectivity(epsr, epsi, theta)
        else:
            emis_dir = slab_directional_absorptance(ene, epsr, epsi, theta, thickness_m)
        integrand[k] = emis_dir * np.cos(theta) * np.sin(theta)

    return 2.0 * np.trapezoid(integrand, x=thetas, axis=0)


def total_hemispherical_emissivity(ene, emis_w, temperature):
    r"""Total (Planck-weighted) hemispherical emissivity at a temperature.

    The total hemispherical emissivity weights the spectral hemispherical
    emissivity :math:`\varepsilon(\omega)` against the Planck blackbody
    spectral intensity and integrates over frequency:

    .. math::

        \varepsilon(T) = \frac{\int_0^\infty \varepsilon(\omega)\,
                               I_{bb}(\omega, T)\,d\omega}
                              {\int_0^\infty I_{bb}(\omega, T)\,d\omega},
        \qquad
        I_{bb}(\omega, T) = \frac{\hbar\omega^3}{4\pi^3 c^2}
            \frac{1}{\exp(\hbar\omega / k_B T) - 1}.

    Because the result is a ratio, the constant prefactor
    :math:`\hbar/(4\pi^3 c^2)` cancels and the angular frequency may be
    replaced by the photon energy :math:`E = \hbar\omega` (in eV), so the
    weight reduces to :math:`w(E) = E^3 / [\exp(E / k_B T) - 1]` with
    :math:`k_B T` expressed in eV.

    .. note::

        The integral is evaluated over the supplied energy grid ``ene`` only.
        At moderate temperatures the Planck weight peaks at low photon energy
        (:math:`\sim k_B T` to :math:`\sim 10\,k_B T`), so for a meaningful
        :math:`\varepsilon(T)` the grid should start near zero and resolve the
        thermally relevant range; otherwise the truncated integral
        underestimates the contribution from unsampled frequencies.

    Parameters
    ----------
    ene : ndarray, shape (ne,)
        Photon-energy grid in eV (assumed strictly positive).
    emis_w : ndarray, shape (ne,)
        Spectral hemispherical emissivity :math:`\varepsilon(\omega)`.
    temperature : float
        Absolute temperature in kelvin.

    Returns
    -------
    emis_total : float
        Total hemispherical emissivity (unitless, in [0, 1]).
    """
    from ..utils.constants import ELECTRONVOLT_SI, K_BOLTZMAN_SI

    # Boltzmann constant in eV/K so that E/(kT) is dimensionless with E in eV.
    kb_ev = K_BOLTZMAN_SI / ELECTRONVOLT_SI
    kt = kb_ev * temperature

    # Planck weight w(E) = E^3 / (exp(E/kT) - 1); the constant prefactor
    # hbar/(4 pi^3 c^2) cancels in the ratio. Guard the exponential against
    # overflow for E >> kT (where the weight is negligibly small anyway).
    x = ene / kt
    with np.errstate(over='ignore'):
        weight = np.where(x < 700.0, ene**3 / np.expm1(x), 0.0)

    denom = np.trapezoid(weight, x=ene)
    if denom == 0.0:
        return 0.0
    return np.trapezoid(emis_w * weight, x=ene) / denom


def planck_coverage(ene: np.ndarray, temperature: float, npoints: int = 4000) -> float:
    r"""Fraction of the blackbody spectrum inside the photon-energy grid.

    .. math::

        f(T) = \frac{\int_{E_{\min}}^{E_{\max}} E^3 / (e^{E/k_BT} - 1)\,dE}
                    {\pi^4 (k_B T)^4 / 15},

    the share of the Planck weight seen by :func:`total_hemispherical_emissivity`,
    whose ratio is taken over the grid only.

    Parameters
    ----------
    ene : ndarray, shape (ne,)
        Photon-energy grid (eV); only its end points are used.
    temperature : float
        Temperature (K).
    npoints : int, optional
        Quadrature points between the end points.

    Returns
    -------
    float
        Covered fraction, in [0, 1].
    """
    from ..utils.constants import ELECTRONVOLT_SI, K_BOLTZMAN_SI

    kt = K_BOLTZMAN_SI / ELECTRONVOLT_SI * temperature
    energies = np.linspace(max(float(np.min(ene)), 1.0e-12), float(np.max(ene)), npoints)
    x = energies / kt
    with np.errstate(over='ignore'):
        weight = np.where(x < 700.0, energies**3 / np.expm1(x), 0.0)
    return float(np.trapezoid(weight, x=energies) / (np.pi**4 * kt**4 / 15.0))


def kramers_kronig_eps1(ene: np.ndarray, eps2: np.ndarray) -> np.ndarray:
    r"""Real part of the dielectric function from its imaginary part.

    .. math::

        \varepsilon_1(\omega) = 1 + \frac{2}{\pi}\,\mathcal{P}\!\int_0^\infty
            \frac{\omega'\,\varepsilon_2(\omega')}{\omega'^2 - \omega^2}\,d\omega',

    evaluated with Maclaurin's formula on a uniform grid (Ohta and Ishida,
    Appl. Spectrosc. 42, 952 (1988)): the principal value is taken by summing
    only the points whose index differs from the target by an odd number,

    .. math::

        \varepsilon_1(\omega_i) \simeq 1 + \frac{4h}{\pi}
            \sum_{j - i\ \mathrm{odd}} \frac{\omega_j\,\varepsilon_2(\omega_j)}
                                            {\omega_j^2 - \omega_i^2}.

    Parameters
    ----------
    ene : ndarray, shape (ne,)
        Uniform photon-energy grid starting at 0 (any energy unit).
    eps2 : ndarray, shape (..., ne)
        Imaginary part on ``ene``; it must have decayed at ``ene[-1]``, since the
        tail beyond the grid is neglected.

    Returns
    -------
    ndarray, shape (..., ne)
        Real part :math:`\varepsilon_1`.

    Raises
    ------
    ValueError
        If the grid is not uniform or does not start at 0.
    """
    ene = np.asarray(ene, dtype=float)
    step = ene[1] - ene[0]
    if abs(ene[0]) > 1.0e-12 * max(1.0, step) or not np.allclose(np.diff(ene), step):
        raise ValueError('kramers_kronig_eps1 needs a uniform grid starting at 0.')
    eps2 = np.asarray(eps2, dtype=float)
    eps1 = np.empty_like(eps2)
    index = np.arange(ene.size)
    block = 512  # rows of the (ne, ne) kernel built at a time
    for start in range(0, ene.size, block):
        rows = index[start : start + block]
        odd = (index[None, :] - rows[:, None]) % 2 == 1
        with np.errstate(divide='ignore', invalid='ignore'):
            kernel = np.where(odd, ene[None, :] / (ene[None, :] ** 2 - ene[rows, None] ** 2), 0.0)
        eps1[..., rows] = 1.0 + (4.0 * step / np.pi) * (eps2 @ kernel.T)
    return eps1


def write_emissivity(data_controller, ene, epsr, epsi, comp, spin_tag):
    r"""Compute and write all emissivity spectra for one diagonal component.

    Driven by the configuration stored on ``data_controller`` by
    :meth:`PAOFLOW.dielectric_tensor` when ``emissivity=True``:

    * ``emis_angles`` \u2014 incidence angles (degrees) at which the Fresnel
      directional reflectivity :math:`R(\theta, \omega)` and emissivity
      :math:`\varepsilon(\theta, \omega) = 1 - R` are tabulated.
    * ``emis_ntheta`` \u2014 number of polar-angle samples used for the
      hemispherical integral.
    * ``emis_temperature`` \u2014 temperature(s) (K) at which the Planck-weighted
      total hemispherical emissivity is evaluated.

    Parameters
    ----------
    data_controller : DataController
        Provides ``emis_angles``, ``emis_ntheta``, ``emis_temperature`` and
        the ``write_file_row_col`` output method.
    ene : ndarray, shape (ne,)
        Photon-energy grid in eV.
    epsr, epsi : ndarray, shape (ne,)
        Real and imaginary parts of the diagonal dielectric function.
    comp : str
        Two-letter tensor-component tag (e.g. ``'xx'``) for output filenames.
    spin_tag : str
        Spin suffix appended to filenames (``''``, ``'_0'`` or ``'_1'``).

    Output files (written to ``opath``)
    ------------------------------------
    ``refl_th{deg}_{comp}{spin}.dat``, ``emis_th{deg}_{comp}{spin}.dat``
        Directional reflectivity and emissivity at each selected angle.
    ``emish_{comp}{spin}.dat``
        Spectral hemispherical emissivity :math:`\varepsilon(\omega)`.
    ``emist_{comp}{spin}.dat``
        Two-column (temperature, total hemispherical emissivity) file.
    """
    from ..utils.constants import DEGTORAD

    _, attributes = data_controller.data_dicts()
    angles_deg = np.atleast_1d(attributes['emis_angles']).astype(float)
    ntheta = int(attributes['emis_ntheta'])
    temps = np.atleast_1d(attributes['emis_temperature']).astype(float)

    # Directional reflectivity and emissivity at each requested incidence angle.
    for ang in angles_deg:
        refl_dir = directional_reflectivity(epsr, epsi, ang * DEGTORAD)
        deg_tag = int(round(ang))
        data_controller.write_file_row_col(
            'refl_th%d_%s%s.dat' % (deg_tag, comp, spin_tag), ene, refl_dir
        )
        data_controller.write_file_row_col(
            'emis_th%d_%s%s.dat' % (deg_tag, comp, spin_tag), ene, 1.0 - refl_dir
        )

    # Spectral hemispherical emissivity.
    emis_hemi = spectral_hemispherical_emissivity(epsr, epsi, ntheta)
    data_controller.write_file_row_col('emish_%s%s.dat' % (comp, spin_tag), ene, emis_hemi)

    # Total hemispherical emissivity at each requested temperature.
    emis_tot = np.array([total_hemispherical_emissivity(ene, emis_hemi, T) for T in temps])
    data_controller.write_file_row_col('emist_%s%s.dat' % (comp, spin_tag), temps, emis_tot)

    if rank == 0:
        for T, e in zip(temps, emis_tot):
            print(
                'Component %s%s, total hemispherical emissivity at %.1f K = %.6f'
                % (comp, spin_tag, T, e)
            )


def eps_loop(data_controller, ene, ispin, ipol, jpol):
    r"""Inner BZ loop: accumulate the interband dielectric-function integrands.

    Evaluates the Kubo\u2013Greenwood sum

    .. math::

        \\varepsilon_2(\\omega) \\propto \\sum_{nm\\mathbf{k}}
            \\frac{f_n - f_m}{E_{mn}}
            |\\langle m | p_i | n \\rangle|^2
            \\frac{\\eta\\omega}
                 {(E_{mn}^2 - \\omega^2)^2 + \\eta^2\\omega^2}

    and its real-part companion simultaneously, using the PAO momentum
    matrix ``pksp``.  A separate Drude-like intraband term is added for
    metals when ``attributes['insulator']`` is ``False``.

    Occupations are computed from the integrated Fermi function (step,
    Gaussian, or Methfessel\u2013Paxton) according to ``attributes['smearing']``.
    Overflow errors from large exponentials in the Fermi function are
    silenced locally and restored on return.

    This function operates on the local k-point slice held by the calling
    MPI rank; the caller is responsible for reducing partial sums across
    ranks.

    Parameters
    ----------
    data_controller : DataController
        Provides ``E_k``, ``pksp``, ``bnd``, ``nspin``, ``dftSO``,
        ``insulator``, ``smearing``, ``degauss``, ``delta``, ``intrasmear``.
    ene : ndarray, shape (ne,)
        Photon-energy grid in eV.
    ispin : int
        Spin channel index.
    ipol : int
        First polarization index (row of momentum matrix).
    jpol : int
        Second polarization index (column of momentum matrix).

    Returns
    -------
    epsi : ndarray, shape (ne,)
        Local partial sum for the imaginary part (unscaled).
    epsr : ndarray, shape (ne,)
        Local partial sum for the real part (unscaled).
    """
    orig_over_err = np.geterr()['over']
    np.seterr(over='raise')

    arrays, attributes = data_controller.data_dicts()

    # if from_wfc:
    #     bndmax = attributes['nbnds']
    #     Ek = np.swapaxes(arrays['my_eigsmat'][:, :, ispin], 0, 1)
    # else:
    bndmax = attributes['bnd']
    Ek = arrays['E_k'][:, :bndmax, ispin]

    # Optional adaptive (Yates et al., PRB 75, 195121 (2007)) interband
    # broadening. When ``pf.adaptive_smearing()`` has been run it stores the
    # per-(k, n, m) widths ``deltakp2`` = alpha |grad_k(E_n - E_m)| dk; use them
    # in place of the fixed scalar ``delta`` for the Lorentzian denominator.
    # Where two bands are locally parallel (|grad_k(E_n - E_m)| -> 0) the
    # adaptive width collapses and the Lorentzian becomes a near-delta spike on
    # a single frequency-grid point. To suppress those divergences without
    # washing out the physics the width is floored at the frequency-grid
    # spacing by default: every Lorentzian is then at least one bin wide (no
    # single-point spikes) while sharp van Hove singularities are preserved.
    # Set attr['adaptive_smearing_floor'] to override (e.g. to the fixed
    # ``delta`` for a smoother, purely additive broadening).
    adaptive = 'deltakp2' in arrays
    deltakp2 = arrays['deltakp2'][:, :bndmax, :bndmax, ispin] if adaptive else None
    settings = eps_settings(attributes, ene, adaptive)

    fn, fnF = eps_occupations(Ek, settings)

    # Electronic temperature: Fermi-Dirac occupations at k_B T with the chemical potential
    # re-determined on this grid to conserve the electron count of the occupations above
    # (hot metals, thermal cells at the lattice temperature).
    temperature_k = attributes.get('eps_temperature_k')
    if temperature_k:
        # Ek lives on PAOFLOW's uniform (interpolated) grid, scattered over the ranks: unit weights.
        # (``kpnts_wght`` are the weights of the QE grid, the irreducible wedge on ranks > 0 after the
        # symmetry expansion: their length did not match and the job hung, 13 Nov 2026.)
        weights = None
        w = np.ones(Ek.shape[0])
        n_electrons = comm.allreduce(float(np.sum(w[:, None] * fn)), op=MPI.SUM)
        fn, fnF_t, mu = fermi_dirac_occupations(
            Ek,
            K_BOLTZMANN_EV * float(temperature_k),
            n_electrons,
            weights,
            settings['spin_factor'],
            comm,
        )
        if not attributes['insulator']:
            fnF = fnF_t
        if rank == 0 and ispin == 0 and ipol == 0 and jpol == 0:
            print(
                'Electronic temperature %.1f K (k_B T = %.4f eV): chemical potential %+.4f eV'
                % (temperature_k, K_BOLTZMANN_EV * float(temperature_k), mu)
            )

    epsi, epsr, drude_weight = eps_accumulate(
        Ek,
        fn,
        fnF,
        arrays['pksp'][:, ipol, :bndmax, :bndmax, ispin],
        arrays['pksp'][:, jpol, :bndmax, :bndmax, ispin],
        deltakp2,
        ene,
        settings,
    )
    epsi, epsr = eps_finish(epsi, epsr, drude_weight, ene, settings)

    np.seterr(over=orig_over_err)

    return (epsi, epsr)


def eps_settings(attributes: dict, ene: np.ndarray, adaptive: bool) -> dict:
    """Run-wide parameters of the Kubo--Greenwood sum of :func:`eps_loop`.

    Parameters
    ----------
    attributes : dict
        Supplies ``delta``, ``smearing``, ``nspin``, ``dftSO``, ``degauss``,
        ``insulator``, ``intrasmear`` and optionally ``adaptive_smearing_floor``.
    ene : np.ndarray, shape ``(ne,)``
        Photon-energy grid (eV).
    adaptive : bool
        Whether interband adaptive widths ``deltakp2`` are used.

    Returns
    -------
    dict
        The thresholds, spin factor, smearing and widths shared by every
        k-point; raises for a metal without a smearing width, as before.
    """
    smearing = attributes['smearing']
    intersmear = attributes['delta']
    spin_factor = 2 if (attributes['nspin'] == 1 and not attributes['dftSO']) else 1
    settings = {
        'adaptive': adaptive,
        'intersmear': intersmear,
        'smearing': smearing,
        'spin_factor': spin_factor,
        'Ef': 1.0e-9,
        # ``degauss`` is needed both for the integrated occupations (insulators)
        # and for the Drude term (metals); pull it unconditionally so the metal
        # fallback below cannot NameError when ``smearing is None``.
        'degauss': attributes.get('degauss', None),
        'insulator': attributes['insulator'],
        'intraband': attributes.get('intraband', True),
        'th0': 1.0e-3 * spin_factor,
        'th1': 0.5e-4 * spin_factor,
        'eta_floor': 0.0,
    }
    if adaptive:
        grid_spacing = (ene[1] - ene[0]) if ene.size > 1 else intersmear
        settings['eta_floor'] = attributes.get('adaptive_smearing_floor', grid_spacing)
    if not attributes['insulator']:
        settings['intrasmear'] = attributes['intrasmear']
        if smearing not in ('gauss', 'm-p'):
            if settings['degauss'] is None:
                raise ValueError(
                    'Metal dielectric requires a smearing width: pass'
                    " `smearing='gauss'` (or 'm-p') and a `degauss` value."
                )
            if rank == 0:
                print(
                    'Smearing is None for a metal, switching to gaussian'
                    ' smearing with degauss = %.4f eV' % settings['degauss']
                )
    return settings


def eps_occupations(Ek: np.ndarray, settings: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Occupations ``fn`` and Fermi-surface weights ``fnF`` (metals only) of a block of k-points."""
    spin_factor, Ef, degauss = settings['spin_factor'], settings['Ef'], settings['degauss']
    smearing = settings['smearing']
    if smearing == None or settings['insulator']:
        fn = spin_factor * (Ek <= Ef)  # fixed occupation for insulator, no smearing
    elif smearing == 'gauss':
        fn = spin_factor * intgaussian(Ek, Ef, degauss)
    else:  # smearing == 'm-p':
        fn = spin_factor * intmetpax(Ek, Ef, degauss)

    fnF = None
    if not settings['insulator']:
        if smearing == 'gauss':
            fnF = spin_factor * gaussian(Ek, Ef, degauss)
        elif smearing == 'm-p':
            fnF = spin_factor * metpax(Ek, Ef, degauss)
        else:
            fnF = spin_factor * gaussian(Ek, Ef, degauss)
    return fn, fnF


def eps_accumulate(
    Ek: np.ndarray,
    fn: np.ndarray,
    fnF: np.ndarray | None,
    P_all: np.ndarray,
    Q_all: np.ndarray,
    deltakp2: np.ndarray | None,
    ene: np.ndarray,
    settings: dict,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Interband partial sums and Drude weight over a block of k-points.

    Parameters
    ----------
    Ek, fn : np.ndarray, shape ``(nk, bnd)``
        Window eigenvalues and occupations.
    fnF : np.ndarray or None, shape ``(nk, bnd)``
        Fermi-surface weights (metals), else ``None``.
    P_all, Q_all : np.ndarray, shape ``(nk, bnd, bnd)``, complex
        Momentum matrices along ``ipol`` and ``jpol`` (window block of ``pksp``).
    deltakp2 : np.ndarray or None, shape ``(nk, bnd, bnd)``
        Interband adaptive widths, when ``settings['adaptive']``.
    ene : np.ndarray, shape ``(ne,)``
    settings : dict
        From :func:`eps_settings`.

    Returns
    -------
    (epsi, epsr, drude_weight)
        Additive over k-points: the dense kernel passes its whole slice, the
        sparse backend one k-point at a time.  Uses the compiled backend when
        it is available, the vectorised NumPy loop otherwise.
    """
    esize = ene.size
    bndmax = Ek.shape[1]
    adaptive = settings['adaptive']
    intersmear = settings['intersmear']
    spin_factor = settings['spin_factor']
    th0, th1 = settings['th0'], settings['th1']
    insulator = settings['insulator']
    eta_floor = settings['eta_floor']

    epsi = np.zeros(esize, dtype=float)
    epsr = np.zeros(esize, dtype=float)

    # Vectorised Kubo--Greenwood accumulation. The interband term is built per
    # k-point by broadcasting over (band-pair, energy); the metal (Drude) term
    # is fully separable -- it sums ``pksp2_diag * fnF`` over every (k, band)
    # with no occupation mask and shares a single energy profile -- so it is
    # reduced to one scalar weight and applied once after the loop. Results
    # match the former triple loop up to floating-point summation order.
    ene2 = ene**2
    offdiag = ~np.eye(bndmax, dtype=bool)
    drude_weight = 0.0

    fnF_arg = fnF if not insulator else None
    eta_floor_arg = eta_floor if adaptive else 0.0
    deltakp2_arg = deltakp2 if adaptive else None

    from ..epsilon_native import available as _eps_native_available
    from ..epsilon_native import eps_loop as _eps_native

    if _eps_native_available():
        # pksp2[ik, b2, b1] = Re(P.T * Q) = Re(pksp[ik, ipol].T * pksp[ik, jpol]).
        pksp2_all = np.real(np.transpose(P_all, (0, 2, 1)) * Q_all)
        epsi, epsr, drude_weight = _eps_native(
            Ek,
            fn,
            pksp2_all,
            ene,
            intersmear,
            th0,
            th1,
            spin_factor,
            deltakp2_arg,
            eta_floor_arg,
            fnF_arg,
        )
    else:
        for ik in range(fn.shape[0]):
            Ek_k = Ek[ik]
            fn_k = fn[ik]
            P = P_all[ik]
            Q = Q_all[ik]
            # Matrices indexed [iband2, iband1] to match the original loop order.
            E_diff = Ek_k[:, None] - Ek_k[None, :]
            f_nm = fn_k[:, None] - fn_k[None, :]
            # pksp2[b2, b1] = Re(pksp[ipol, b1, b2] * pksp[jpol, b2, b1]) = Re(P.T * Q)
            pksp2 = np.real(P.T * Q)
            mask = (
                offdiag
                & (np.abs(f_nm) > th0)
                & (fn_k[None, :] > th1)
                & (fn_k[:, None] < spin_factor)
            )
            b2_idx, b1_idx = np.nonzero(mask)
            if b2_idx.size:
                D = E_diff[b2_idx, b1_idx]
                pk = pksp2[b2_idx, b1_idx]
                fb1 = fn_k[b1_idx]
                if adaptive:
                    eta = np.maximum(deltakp2[ik, b1_idx, b2_idx], eta_floor)[:, None]
                else:
                    eta = intersmear
                Dm = D[:, None] ** 2 - ene2[None, :]
                denom = (Dm**2 + eta**2 * ene2[None, :]) * D[:, None]
                common = (pk * fb1)[:, None] / denom
                epsi += np.sum(common * eta * ene[None, :], axis=0)
                epsr += np.sum(common * Dm, axis=0)
            if not insulator:
                d = np.arange(bndmax)
                pksp2_diag = np.real(P[d, d] * Q[d, d])
                drude_weight += np.dot(pksp2_diag, fnF[ik])

    return epsi, epsr, drude_weight


def eps_finish(
    epsi: np.ndarray, epsr: np.ndarray, drude_weight: float, ene: np.ndarray, settings: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Add the separable Drude term (metals) to the accumulated interband sums."""
    if not settings['insulator'] and settings['intraband']:
        intrasmear = settings['intrasmear']
        ene2 = ene**2
        # Separable Drude profile: epsi_metal = S * intrasmear * ene / denom,
        # epsr_metal = -S * ene^2 / denom, with S the accumulated weight and
        # denom = ene^4 + intrasmear^2 ene^2.
        drude_denom = ene2**2 + intrasmear**2 * ene2
        epsi_metal = drude_weight * intrasmear * ene / drude_denom
        epsr_metal = -drude_weight * ene2 / drude_denom
        # The intraband (Drude) contribution carries a 4\u03c0 prefactor in QE
        # eq. (8) line 1, while the interband contribution carries 8\u03c0
        # (eq. 8 line 2). Both branches are multiplied by the common
        # ``factor`` in ``do_epsilon`` (built for the 8\u03c0 case), so the
        # Drude part has to be rescaled by 1/2 to recover the correct
        # absolute normalisation.
        epsi += 0.5 * epsi_metal
        epsr += 0.5 * epsr_metal
    return epsi, epsr


def jdos_loop(data_controller, ene, ispin, jdos_smeartype):
    r"""Inner BZ loop: accumulate the joint-density-of-states integrand.

    Iterates over all k-points and interband pairs ``(n, m)`` with
    ``E_{mn} > 0`` and computes

    .. math::

        J(\\omega) = \\sum_{nm\\mathbf{k}} w_k\,f_{n\\mathbf{k}}
                     (1 - f_{m\\mathbf{k}})
                     g(E_{mn}, \\omega, \\eta)

    where ``g`` is either a Gaussian (``'gauss'``) or Lorentzian
    (``'lorentz'``) of width ``delta``, and ``w_k`` are the k-point
    weights.  The result is normalized by the total oscillator-strength
    sum and the spin degeneracy factor.

    Occupations are computed from the integrated Fermi function (step,
    Gaussian, or Methfessel\u2013Paxton) selected by ``attributes['smearing']``.

    This function operates on the local k-point slice; the caller reduces
    partial sums with ``MPI.Allreduce``.

    Parameters
    ----------
    data_controller : DataController
        Provides ``my_eigsmat``, ``kpnts_wght``, ``nbnds``, ``nspin``,
        ``dftSO``, ``smearing``, ``degauss``, ``delta``, ``insulator``.
    ene : ndarray, shape (ne,)
        Photon-energy grid in eV.
    ispin : int
        Spin channel index.
    jdos_smeartype : str
        Broadening kernel: ``'gauss'`` or ``'lorentz'``.

    Returns
    -------
    jdos : ndarray, shape (ne,)
        Local partial JDOS contribution from this MPI rank's k-points
        (normalized but not yet globally reduced).

    Raises
    ------
    ValueError
        If ``jdos_smeartype`` is not ``'gauss'`` or ``'lorentz'``.
    """
    from ..utils.communication import load_balancing

    arrays, attributes = data_controller.data_dicts()
    intersmear = attributes['delta']
    smearing = attributes['smearing']
    esize = ene.size
    # bndmax = attributes['bnd']
    # Ek = arrays['E_k'][:, :bndmax, ispin]
    Ek = np.swapaxes(arrays['my_eigsmat'][:, :, ispin], 0, 1)
    kweights = arrays['kpnts_wght']
    nkpnts = Ek.shape[0]
    jdos = np.zeros(esize, dtype=float)
    Ef = 1.0e-9

    # ``my_eigsmat`` holds the full BZ on every rank, so partition the k-loop
    # here: each rank accumulates only its slice and the caller reduces the
    # partial sums with MPI.Allreduce.  Without this every rank would compute
    # the complete JDOS and the Allreduce would scale the result by the number
    # of ranks (spurious dependence on the core count).
    ini_ik, end_ik = load_balancing(comm.Get_size(), rank, nkpnts)

    if smearing == None or attributes['insulator']:
        fn = 1.0 * (Ek <= Ef)  # fixed occupation for insulator, no smearing
    elif smearing == 'gauss':
        degauss = attributes['degauss']
        fn = intgaussian(Ek, Ef, degauss)
    else:  # smearing == 'm-p':
        degauss = attributes['degauss']
        fn = intmetpax(Ek, Ef, degauss)

    if jdos_smeartype not in ('gauss', 'lorentz'):
        raise ValueError("jdos_smeartype must be 'gauss' or 'lorentz' ")

    # Vectorised over (band-pair, energy) per k-point. The kept pairs satisfy
    # fn[b1] > 1e-4, fn[b2] < 2 and E_{b2} - E_{b1} > 1e-10 (the last excludes
    # b1 == b2); ``count`` accumulates the unweighted oscillator strength.
    count = 0.0
    from ..epsilon_native import available as _eps_native_available
    from ..epsilon_native import jdos_loop as _jdos_native

    if _eps_native_available():
        jdos, count = _jdos_native(
            Ek[ini_ik:end_ik],
            fn[ini_ik:end_ik],
            kweights[ini_ik:end_ik],
            ene,
            intersmear,
            jdos_smeartype,
        )
    else:
        for ik in range(ini_ik, end_ik):
            Ek_k = Ek[ik]
            fn_k = fn[ik]
            E_diff = Ek_k[:, None] - Ek_k[None, :]  # [b2, b1]
            mask = (fn_k[None, :] > 1.0e-4) & (fn_k[:, None] < 2.0) & (E_diff > 1e-10)
            b2_idx, b1_idx = np.nonzero(mask)
            if not b2_idx.size:
                continue
            D = E_diff[b2_idx, b1_idx]
            f_nm = fn_k[b1_idx] - fn_k[b2_idx]
            if jdos_smeartype == 'gauss':
                kernel = gaussian(D[:, None], ene[None, :], intersmear)
            else:  # lorentz
                kernel = intersmear / (np.pi * ((D[:, None] - ene[None, :]) ** 2 + intersmear**2))
            jdos += kweights[ik] * np.sum(f_nm[:, None] * kernel, axis=0)
            count += np.sum(f_nm)

    # The normalization must use the global oscillator-strength sum so it does
    # not depend on how the k-points were split across ranks.
    count = comm.allreduce(count, op=MPI.SUM)

    spin_factor = 2 if (attributes['nspin'] == 1 and not attributes['dftSO']) else 1
    jdos *= nkpnts / count / spin_factor

    return jdos


"""
# Function to calculate dipole matrix element from coefficients of wavefunction,
# following the routine of epsilon.x
def calc_dipole(arry, attr, ik, ispin, b_vector):
    from ..projection.do_atwfc_proj import calc_atwfc_k, ortho_atwfc_k, calc_gkspace
    from scipy.io import FortranFile
    import os

    if attr['nspin'] == 1 or attr['nspin'] == 4:
        wfcfile = 'wfc{0}.dat'.format(ik + 1)
    elif attr['nspin'] == 2 and ispin == 0:  # spin 0 = up, as the XML eigenvalues (fixed 6 Dec 2026)
        wfcfile = 'wfcup{0}.dat'.format(ik + 1)
    elif attr['nspin'] == 2 and ispin == 1:
        wfcfile = 'wfcdw{0}.dat'.format(ik + 1)
    else:
        print('no wfc file found')

    with FortranFile(os.path.join(attr['fpath'], wfcfile), 'r') as f:
        record = f.read_ints(np.int32)
        assert len(record) == 11, 'something wrong reading fortran binary file'

        ik_ = record[0]
        assert ik + 1 == ik_, 'wrong k-point in wfc file???'

        # xk = np.frombuffer(record[1:7], np.float64)
        # ispin = record[7]
        # gamma_only = (record[8] != 0)
        _, igwx, _, nbnds = f.read_ints(np.int32)
        f.read_reals(np.float64).reshape(3, 3, order='F')
        mill = f.read_ints(np.int32).reshape(3, igwx, order='F')
        mill = b_vector.T @ mill + np.full((igwx, 3), arry['kpnts'][ik]).T

        wfc = []
        for i in range(nbnds):
            wfc.append(f.read_reals(np.complex128))

    dipole_aux = np.zeros((3, nbnds, nbnds), dtype=np.complex128)
    for iband2 in range(nbnds):
        for iband1 in range(nbnds):
            if attr['dftSO']:
                dipole_aux[:, iband1, iband2] = (wfc[iband2][:igwx] * mill) @ np.conjugate(
                    wfc[iband1][:igwx]
                )
                +(wfc[iband2][igwx:] * mill) @ np.conjugate(wfc[iband1][igwx:])
            else:
                dipole_aux[:, iband1, iband2] = (wfc[iband2] * mill) @ np.conjugate(wfc[iband1])
    return dipole_aux


# Function to calculate dipole matrix element from the eigenvector of the PAO Hamiltonian
# expanded in the real space of the atomic basis functions
def calc_dipole_internal(data_controller, ik, ispin):
    arry, attr = data_controller.data_dicts()
    basis = arry['basis']
    gkspace = calc_gkspace(data_controller, ik, gamma_only=False)
    _, igwx, mill, _, _ = [gkspace[s] for s in ('xk', 'igwx', 'mill', 'bg', 'gamma_only')]
    atwfcgk = calc_atwfc_k(basis, gkspace, attr['dftSO'])
    oatwfcgk = ortho_atwfc_k(atwfcgk)  # these are the atomic orbitals on the G vector grid

    # build the full wavefunction with the coefficients v_k
    bnd = attr['bnd']
    wfc = []
    # for nb in range(attr['bnd']):
    for nb in range(bnd):
        wfc.append(np.tensordot(arry['v_k'][ik, :, nb, ispin], oatwfcgk, axes=(0, 0)))

    # build k+G
    mill = arry['b_vectors'].T @ mill + np.full((igwx, 3), arry['kgrid'][:, ik]).T

    nbnds = attr['nawf']
    dipole_aux = np.zeros((3, nbnds, nbnds), dtype=np.complex128)
    for iband2 in range(bnd):
        for iband1 in range(bnd):
            if attr['dftSO']:
                # check indexing with nbnds and bnd!!!!!
                dipole_aux[:, iband1, iband2] = (wfc[iband2][:igwx] * mill) @ np.conjugate(
                    wfc[iband1][:igwx]
                )
                +(wfc[iband2][igwx:] * mill) @ np.conjugate(wfc[iband1][igwx:])
            else:
                dipole_aux[:, iband1, iband2] = (wfc[iband2] * mill) @ np.conjugate(wfc[iband1])
    return dipole_aux

def epsr_kramerskronig ( data_controller, ene, epsi ):
  from ..utils.smearing import intmetpax
  from scipy.integrate import simpson
  from ..utils.communication import load_balancing

  arrays,attributes = data_controller.data_dicts()

  esize = ene.size
  de = ene[1] - ene[0]

  epsr = np.zeros(esize, dtype=float)

  ini_ie,end_ie = load_balancing(comm.Get_size(), rank, esize)

  # Range checks for Simpson Integrals
  if end_ie == ini_ie:
    return
  if ini_ie < 3:
    ini_ie = 3
  if end_ie == esize:
    end_ie = esize-1

  f_ene = intmetpax(ene, attributes['shift'], 1.)
  for ie in range(ini_ie, end_ie):
    I1 = simpson(ene[1:(ie-1)]*de*epsi[1:(ie-1)]*f_ene[1:(ie-1)]/(ene[1:(ie-1)]**2-ene[ie]**2))
    I2 = simpson(ene[(ie+1):esize]*de*epsi[(ie+1):esize]*f_ene[(ie+1):esize]/(ene[(ie+1):esize]**2-ene[ie]**2))
    epsr[ie] = 2.*(I1+I2)/np.pi

  return epsr
"""
