import numpy as np

# ---------------------------------------------------------------------------
# Generic on-site SOC builder
# ---------------------------------------------------------------------------
#
# The hardcoded ``soc_<l>_<token>`` matrices below were written one per
# pseudopotential layout (``sp``, ``spd``, ``sspd``, ``spds`` ...).  Adding a
# new layout (e.g. extended AE bases produced by ``configuration='extended'``)
# previously required a new hand-derived matrix.  The functions in this
# section build the same L·S blocks from the canonical ``L`` operators in
# the QE tesseral basis, and place them at the correct offset for any
# ``shells`` list.  ``do_spin_orbit_H`` dispatches to them when
# ``orb_pseudo[n] == 'generic'`` (set by :meth:`DataController.build_arrays_adhoc_soc`
# for any layout not covered by the hardcoded set).
#
# The convention follows the existing kernels:
#   * Tesseral order per shell: m=0, then (m=+kc, m=+ks) for k=1..l
#     (i.e. for l=1: pz, px, py; for l=2: dz2, dxz, dyz, dx2-y2, dxy;
#     for l=3: fz3, fxz2,fyz2, fzx2-y2, fxyz, fxx2-3y2, fy3x2-y2)
#   * Quantisation axis n̂ = (sinθ cosφ, sinθ sinφ, cosθ);
#     θ̂ = (cosθ cosφ, cosθ sinφ, -sinθ); φ̂ = (-sinφ, cosφ, 0).
#   * H_UU = +(L·n̂)/2,  H_DD = -(L·n̂)/2,
#     H_UD = (L·θ̂ - i L·φ̂)/2,  H_DU = H_UD†.
#   * The orbitals are PAOFLOW's: Quantum ESPRESSO's real harmonics, with the
#     extra -1 of odd |m| (p_x ∝ -x, p_y ∝ -y; ``pao_orbital_signs``).

#: Signs that turn the tabulated matrices of :func:`_tabulated_angular_momentum_matrices` into
#: those of PAOFLOW's orbitals, per orbital of a shell in QE's order. The p and d tables are written
#: for the harmonics without the odd-|m| sign (p_x ∝ +x), so the orbitals of odd |m| change sign;
#: the f table (Wikipedia's real harmonics) differs from PAOFLOW's f orbitals by the sign of m = 0
#: alone. Until 16 Dec 2026 the tables were used as they are: L_x and L_y had the opposite sign
#: (L_z was right), so the ad-hoc L.S was the correct one rotated by pi about z in spin space.
_PAOFLOW_ORBITAL_SIGNS = {
    1: (1.0, -1.0, -1.0),
    2: (1.0, -1.0, -1.0, 1.0, 1.0),
    3: (-1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0),
}


def _angular_momentum_matrices(l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""On-site :math:`L_x, L_y, L_z` of one shell of PAOFLOW's orbitals.

    Parameters
    ----------
    l : int
        Angular momentum of the shell, 0 to 3.

    Returns
    -------
    tuple of ndarray, each of shape ``(2l+1, 2l+1)``, complex
        Hermitian matrices (units of :math:`\hbar`) in QE's order of the shell (m = 0, then the
        cos/sin pairs of m = 1..l), for PAOFLOW's orbitals: Quantum ESPRESSO's real harmonics,
        whose odd-|m| members carry an extra :math:`-1` (``pao_orbital_signs``). They equal the
        matrices of the two-centre tables,
        :func:`~PAOFLOW.hamiltonian.orbital_angular_momentum.angular_momentum_matrices`, with
        those signs on both indices.

    Notes
    -----
    The commutator :math:`[L_x, y] = i z` between the on-site :math:`s` and :math:`p_z`, with
    :math:`p_y \propto -y` and the position dipoles of the same orbitals, requires
    :math:`\langle p_y|L_x|p_z\rangle = +i`. The ad-hoc spin-orbit Hamiltonian and the scalar
    ``Lj`` (:func:`~PAOFLOW.topology.j_matrix.build_L_from_orb`) take these matrices.
    """
    matrices = _tabulated_angular_momentum_matrices(l)
    if l == 0:
        return matrices
    signs = np.asarray(_PAOFLOW_ORBITAL_SIGNS[l])
    return tuple(m * signs[:, None] * signs[None, :] for m in matrices)


def _tabulated_angular_momentum_matrices(l):
    """Return ``(Lx, Ly, Lz)`` as Hermitian ``(2l+1, 2l+1)`` complex matrices
    in the QE real-tesseral order, as tabulated (no orbital signs).

    Hardcoded for ``l = 0, 1, 2, 3`` (the only channels exposed by the rest
    of PAOFLOW's adhoc SOC). The p and d values were read off the former
    ``soc_p_*`` / ``soc_d_*`` kernels; :func:`_angular_momentum_matrices` applies
    the signs of PAOFLOW's orbitals (``_PAOFLOW_ORBITAL_SIGNS``).
    """
    if l == 0:
        z = np.zeros((1, 1), dtype=complex)
        return z, z, z
    if l == 1:
        Lx = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]], dtype=complex)
        Ly = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]], dtype=complex)
        Lz = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]], dtype=complex)
        return Lx, Ly, Lz
    if l == 2:
        s3 = np.sqrt(3.0)
        Lx = np.zeros((5, 5), dtype=complex)
        Lx[0, 2] = 1j * s3
        Lx[2, 0] = -1j * s3
        Lx[1, 4] = 1j
        Lx[4, 1] = -1j
        Lx[2, 3] = -1j
        Lx[3, 2] = 1j
        Ly = np.zeros((5, 5), dtype=complex)
        Ly[0, 1] = -1j * s3
        Ly[1, 0] = 1j * s3
        Ly[1, 3] = -1j
        Ly[3, 1] = 1j
        Ly[2, 4] = -1j
        Ly[4, 2] = 1j
        Lz = np.zeros((5, 5), dtype=complex)
        Lz[1, 2] = -1j
        Lz[2, 1] = 1j
        Lz[3, 4] = -2j
        Lz[4, 3] = 2j
        return Lx, Ly, Lz
    ########################## FROM wikipedia
    # https://en.wikipedia.org/wiki/Table_of_spherical_harmonics#Real_spherical_harmonics
    # l=3
    # in the order Y_3,m m= [0,1,-1,2,-2,3,-3]
    if l == 3:
        s6, s10 = np.sqrt(6.0), np.sqrt(10.0)

        Lz = np.zeros((7, 7), dtype=complex)
        Lz[1, 2], Lz[2, 1], Lz[3, 4], Lz[4, 3], Lz[5, 6], Lz[6, 5] = -1j, 1j, -2j, 2j, -3j, 3j

        Lx = np.array(
            [
                [
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + s6 * 1j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                ],
                [
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + s10 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                ],
                [
                    0.0 - s6 * 1j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 - s10 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                ],
                [
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + s10 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + s6 / 2j,
                ],
                [
                    0.0 + 0.0j,
                    0.0 - s10 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 - s6 / 2j,
                    0.0 + 0.0j,
                ],
                [
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + s6 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                ],
                [
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 - s6 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                ],
            ],
            dtype=complex,
        )

        Ly = np.array(
            [
                [
                    0.0 + 0.0j,
                    0.0 - s6 * 1j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                ],
                [
                    0.0 + s6 * 1j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 - s10 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                ],
                [
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 - s10 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                ],
                [
                    0.0 + 0.0j,
                    0.0 + s10 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 - s6 / 2j,
                    0.0 + 0.0j,
                ],
                [
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + s10 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 - s6 / 2j,
                ],
                [
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + s6 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                ],
                [
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                    0.0 + s6 / 2j,
                    0.0 + 0.0j,
                    0.0 + 0.0j,
                ],
            ],
            dtype=complex,
        )

        return Lx, Ly, Lz


def _shell_soc_block(theta, phi, l):
    """Build the ``(2(2l+1)) x (2(2l+1))`` L·S block for a single shell.

    Layout: rows/cols ``0..2l`` are spin-up, ``2l+1..4l+1`` are spin-down,
    matching the convention of the hardcoded ``soc_<l>_<token>`` kernels.
    """
    Lx, Ly, Lz = _angular_momentum_matrices(l)
    n = 2 * l + 1
    sT, cT = np.sin(theta), np.cos(theta)
    sP, cP = np.sin(phi), np.cos(phi)
    L3 = (sT * cP) * Lx + (sT * sP) * Ly + cT * Lz  # L · n̂
    L1 = (cT * cP) * Lx + (cT * sP) * Ly + (-sT) * Lz  # L · θ̂
    L2 = (-sP) * Lx + cP * Ly  # L · φ̂
    H = np.zeros((2 * n, 2 * n), dtype=complex)
    H[:n, :n] = 0.5 * L3
    H[n:, n:] = -0.5 * L3
    H[:n, n:] = 0.5 * (L1 - 1j * L2)
    H[n:, :n] = H[:n, n:].conj().T
    return H


def _placed_shell_block(theta: float, phi: float, l: int, start: int, norb: int) -> np.ndarray:
    """L.S kernel of one shell (``_shell_soc_block``) placed in a ``(2*norb, 2*norb)`` atom matrix.

    Parameters
    ----------
    theta, phi : float
        Quantisation-axis angles (radians).
    l : int
        Angular momentum of the shell.
    start : int
        Index of the first orbital of the shell in the atom's spin-up block.
    norb : int
        Orbitals per atom (spin-up block size).

    Returns
    -------
    np.ndarray, shape ``(2*norb, 2*norb)``, complex
        The kernel, block-ordered spinors (spin up ``0..norb-1``, spin down ``norb..2*norb-1``).
    """
    n = 2 * l + 1
    block = _shell_soc_block(theta, phi, l)
    HR_soc = np.zeros((2 * norb, 2 * norb), dtype=complex)
    up, dn = slice(start, start + n), slice(norb + start, norb + start + n)
    HR_soc[up, up], HR_soc[dn, dn] = block[:n, :n], block[n:, n:]
    HR_soc[up, dn], HR_soc[dn, up] = block[:n, n:], block[n:, :n]
    return HR_soc


def build_generic_soc(theta, phi, shells_list, norb, active_shells=None):
    """Build per-l SOC contributions for an arbitrary shells layout.

    Parameters
    ----------
    theta, phi : float
        Quantisation-axis angles (radians).
    shells_list : sequence of int
        Per-shell angular momenta in the order they appear in the atom's
        orbital basis (e.g. ``[0, 1, 2]`` for ``spd``, ``[0, 1, 2, 0]``
        for ``spds``, ``[0, 1, 2, 0, 0, 0, 1, 1, 1, 2, 2]`` for an
        extended Pt basis).
    norb : int
        Total number of orbitals per atom (must equal ``sum(2l+1)``).
    active_shells : sequence of bool or float, optional
        Per-shell weight applied to the SOC kernel of each shell.
        Booleans are interpreted as 0/1.  ``None`` (default) uses a
        hydrogenic-style ``1/k**2`` falloff over the occurrence index of
        each l > 0 channel: the valence shell (k=1) gets weight 1, the
        first augmentation (k=2) gets 0.25, the second (k=3) gets
        ~0.111, etc.  l=0 shells always get 0.

    Returns
    -------
    (HR_soc_p, HR_soc_d) : tuple of two ``(2*norb, 2*norb)`` complex arrays
        SOC blocks restricted to l=1 and l=2 shells respectively.  Caller
        weights them by ``lambda_p`` and ``lambda_d``.

    Notes
    -----
    The per-element ``lambda_p`` / ``lambda_d`` are fit (or read from
    tables) for the valence p/d shell.  Applying the same ``lambda`` to
    every shell of the same l in an extended/augmented basis triple-counts
    SOC on unoccupied polarisation channels and corrupts response
    functions (e.g. spin Hall conductivity).  Conversely, zeroing the
    augmentation shells entirely under-broadens the conduction-side
    response.  The default ``1/k**2`` heuristic is a compromise that
    preserves the valence kernel exactly (matching the hardcoded
    minimal-basis kernels ``soc_p_spd``, ``soc_p_spds``, ...) while
    leaving a small residual weight on the augmentation channels.  Pass
    an explicit ``active_shells`` (bool or float per shell) to override.
    """
    HR_p = np.zeros((2 * norb, 2 * norb), dtype=complex)
    HR_d = np.zeros((2 * norb, 2 * norb), dtype=complex)
    HR_f = np.zeros((2 * norb, 2 * norb), dtype=complex)
    if active_shells is None:
        counts = {}
        weights = []
        for l in shells_list:
            if l == 0:
                weights.append(0.0)
                continue
            counts[l] = counts.get(l, 0) + 1
            weights.append(1.0 / counts[l] ** 2)
    else:
        if len(active_shells) != len(shells_list):
            raise ValueError(
                'active_shells length (%d) does not match shells_list length (%d).'
                % (len(active_shells), len(shells_list))
            )
        weights = [float(w) for w in active_shells]
    offset = 0
    for l, w in zip(shells_list, weights):
        n = 2 * l + 1
        if l == 0 or w == 0.0:
            offset += n
            continue
        H = _shell_soc_block(theta, phi, l)
        if l == 1:
            target = HR_p
        elif l == 2:
            target = HR_d
        elif l == 3:
            target = HR_f
        else:
            offset += n
            continue
        sl_up = slice(offset, offset + n)
        sl_dn = slice(offset + norb, offset + norb + n)
        target[sl_up, sl_up] += w * H[:n, :n]
        target[sl_dn, sl_dn] += w * H[n:, n:]
        target[sl_up, sl_dn] += w * H[:n, n:]
        target[sl_dn, sl_up] += w * H[n:, :n]
        offset += n
    if offset != norb:
        raise ValueError(
            'shells_list orbital count (%d) does not match norb (%d).' % (offset, norb)
        )
    return HR_p, HR_d, HR_f


# ---------------------------------------------------------------------------


def do_spin_orbit_H(data_controller):
    """Construct the tight-binding spin-orbit Hamiltonian in real space.

    Follows the formalism of Abate and Asdente, *Phys. Rev.* **140**, A1303
    (1965).

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required arrays: ``HRs`` (shape ``(nawf, nawf, nk1, nk2, nk3, nspin)``),
        ``naw``, ``orb_pseudo``, ``lambda_p``, ``lambda_d``.,``lambda_f``
        Required attributes: ``natoms``, ``theta``, ``phi``.

    Returns
    -------
    None
        Modifies ``data_arrays`` in place:

        - ``HRs`` : replaced by the spin-orbit-coupled Hamiltonian of shape
          ``(2*nawf, 2*nawf, nk1, nk2, nk3, 1)``.
        - ``naw`` : extended by appending a copy of itself.

        Updates ``data_attributes``:

        - ``nawf`` : set to ``2 * nawf``.

    Notes
    -----
    For a non-magnetic system the spin-degenerate block is
    :math:`H_{\\uparrow\\uparrow} = H_{\\downarrow\\downarrow} = H_0`.  For
    a magnetic system the two spin channels are taken from the two spin
    components of ``HRs``.  The SOC term is added only at the
    :math:`\\mathbf{R}=(0,0,0)` site; p-/d-/f-channel couplings are weighted
    by ``lambda_p`` and ``lambda_d``,``lambda_f``, respectively.
    """
    # construct TB spin orbit Hamiltonian (following Abate and Asdente, Phys. Rev. 140, A1303 (1965))

    arry, attr = data_controller.data_dicts()

    natoms = attr['natoms']
    theta, phi = attr['theta'], attr['phi']
    norb_array, orb_pseudo = arry['naw'], arry['orb_pseudo']

    nawf, _, nk1, nk2, nk3, nspin = arry['HRs'].shape

    socStrengh = np.zeros((natoms, 3), dtype=float)
    socStrengh[:, 0] = arry['lambda_p'][0:natoms]
    socStrengh[:, 1] = arry['lambda_d'][0:natoms]
    socStrengh[:, 2] = arry['lambda_f'][0:natoms]

    HR_double = np.zeros((2 * nawf, 2 * nawf, nk1, nk2, nk3, 1), dtype=complex)

    # nonmagnetic :  copy H at the upper (lower) left (right) of the double matrix HR_double
    if nspin == 1:
        HR_double[:nawf, :nawf, :, :, :, 0] = HR_double[
            nawf : 2 * nawf, nawf : 2 * nawf, :, :, :, 0
        ] = arry['HRs'][:nawf, :nawf, :, :, :, 0]
    # magnetic :  copy H_up (H_down) at the upper (lower) left (right) of the double matrix
    else:
        HR_double[:nawf, :nawf, :, :, :, 0] = arry['HRs'][:nawf, :nawf, :, :, :, 0]
        HR_double[nawf : 2 * nawf, nawf : 2 * nawf, :, :, :, 0] = arry['HRs'][
            :nawf, :nawf, :, :, :, 1
        ]

    ##### Need clarification
    offset = np.zeros(natoms, dtype=int)
    for i in range(1, natoms):
        offset[i] = offset[i - 1] + norb_array[i - 1]

    for n, norb in enumerate(norb_array):
        HR_soc_p = np.zeros((2 * norb, 2 * norb), dtype=complex)
        HR_soc_d = np.zeros((2 * norb, 2 * norb), dtype=complex)
        HR_soc_f = np.zeros((2 * norb, 2 * norb), dtype=complex)
        if orb_pseudo[n] == 's':
            pass
        if orb_pseudo[n] == 'sp':
            HR_soc_p[:, :] = soc_p_sp(theta, phi, norb)
        if orb_pseudo[n] == 'spd':
            HR_soc_p[:, :] = soc_p_spd(theta, phi, norb)
            HR_soc_d[:, :] = soc_d_spd(theta, phi, norb)
        if orb_pseudo[n] == 'ps':
            HR_soc_p[:, :] = soc_p_ps(theta, phi, norb)
        if orb_pseudo[n] == 'sspd':
            HR_soc_p[:, :] = soc_p_sspd(theta, phi, norb)
            HR_soc_d[:, :] = soc_d_sspd(theta, phi, norb)
        if orb_pseudo[n] == 'spds':
            HR_soc_p[:, :] = soc_p_spds(theta, phi, norb)
            HR_soc_d[:, :] = soc_d_spds(theta, phi, norb)
        if orb_pseudo[n] == 'ssp':
            pass
        if orb_pseudo[n] == 'ssppd':
            HR_soc_p[:, :] = soc_p_ssppd(theta, phi, norb)
            HR_soc_d[:, :] = soc_d_ssppd(theta, phi, norb)
        if orb_pseudo[n] == 'generic':
            shells_for_atom = arry['shells'][arry['atoms'][n]]
            sw_map = arry.get('soc_shell_weights')
            weights = sw_map.get(arry['atoms'][n]) if sw_map else None
            HR_soc_p[:, :], HR_soc_d[:, :], HR_soc_f[:, :] = build_generic_soc(
                theta, phi, shells_for_atom, norb, active_shells=weights
            )

        uui = offset[n]
        uuj = uui + norb
        udi = ddi = uui + nawf
        udj = ddj = uuj + nawf

        # Up-Up
        HR_double[uui:uuj, uui:uuj, 0, 0, 0, 0] += (
            socStrengh[n, 0] * HR_soc_p[0:norb, 0:norb]
            + socStrengh[n, 1] * HR_soc_d[0:norb, 0:norb]
            + socStrengh[n, 2] * HR_soc_f[0:norb, 0:norb]
        )
        # Down-Down
        HR_double[ddi:ddj, ddi:ddj, 0, 0, 0, 0] += (
            socStrengh[n, 0] * HR_soc_p[norb : 2 * norb, norb : 2 * norb]
            + socStrengh[n, 1] * HR_soc_d[norb : 2 * norb, norb : 2 * norb]
            + socStrengh[n, 2] * HR_soc_f[norb : 2 * norb, norb : 2 * norb]
        )
        # Up-Down
        HR_double[uui:uuj, udi:udj, 0, 0, 0, 0] += (
            socStrengh[n, 0] * HR_soc_p[0:norb, norb : 2 * norb]
            + socStrengh[n, 1] * HR_soc_d[0:norb, norb : 2 * norb]
            + socStrengh[n, 2] * HR_soc_f[0:norb, norb : 2 * norb]
        )
        # Down-Up
        HR_double[ddi:ddj, uui:uuj, 0, 0, 0, 0] += (
            socStrengh[n, 0] * HR_soc_p[norb : 2 * norb, 0:norb]
            + socStrengh[n, 1] * HR_soc_d[norb : 2 * norb, 0:norb]
            + socStrengh[n, 2] * HR_soc_f[norb : 2 * norb, 0:norb]
        )

        del arry['HRs']
        arry['HRs'] = HR_double
        attr['nawf'] = arry['HRs'].shape[0]

    arry['naw'] = np.append(arry['naw'], arry['naw'])


################### PSEUDOPOTENTIAL PS ##############################33
def soc_p_ps(theta, phi, norb):
    """Build the p-orbital spin-orbit coupling matrix for the **PS** pseudopotential type.

    Parameters
    ----------
    theta : float
        Polar angle (radians) of the quantisation axis.
    phi : float
        Azimuthal angle (radians) of the quantisation axis.
    norb : int
        Total number of orbitals per atom (spin-up block size).

    Returns
    -------
    np.ndarray, shape ``(2*norb, 2*norb)``, complex
        Spin-orbit coupling matrix in the
        :math:`|\\uparrow\\rangle \\oplus |\\downarrow\\rangle` basis.  The
        p-state block occupies indices 0–2 (up) and ``norb``–``norb+2``
        (down).
    """
    # 16 Nov 2026: the hand-written matrix was L.S only for theta = 0 (wrong off the z axis);
    # the p shell sits at orbitals 0..2 of the layout (p, s).
    return _placed_shell_block(theta, phi, 1, 0, norb)


################## END PSEUDOPOTENTIAL PS ##############################


################## PSEUDOPOTENTIAL SP ##############################
def soc_p_sp(theta, phi, norb):
    """Build the p-orbital spin-orbit coupling matrix for the **SP** pseudopotential type.

    Parameters
    ----------
    theta : float
        Polar angle (radians) of the quantisation axis.
    phi : float
        Azimuthal angle (radians) of the quantisation axis.
    norb : int
        Total number of orbitals per atom (spin-up block size).

    Returns
    -------
    np.ndarray, shape ``(2*norb, 2*norb)``, complex
        Spin-orbit coupling matrix; the p-state block occupies indices 1–3
        (s precedes p in the SP basis).
    """
    return _placed_shell_block(theta, phi, 1, 1, norb)


################## END PSEUDOPOTENTIAL SP ##############################


################## PSEUDOPOTENTIAL SPD ##############################
def soc_p_spd(theta, phi, norb):
    """Build the p-orbital spin-orbit coupling matrix for the **SPD** pseudopotential type.

    Parameters
    ----------
    theta : float
        Polar angle (radians) of the quantisation axis.
    phi : float
        Azimuthal angle (radians) of the quantisation axis.
    norb : int
        Total number of orbitals per atom (spin-up block size).

    Returns
    -------
    np.ndarray, shape ``(2*norb, 2*norb)``, complex
        p-channel spin-orbit coupling matrix in the SPD orbital ordering.
    """
    return _placed_shell_block(theta, phi, 1, 1, norb)


def soc_d_spd(theta, phi, norb):
    """Build the d-orbital spin-orbit coupling matrix for the **SPD** pseudopotential type.

    Parameters
    ----------
    theta : float
        Polar angle (radians) of the quantisation axis.
    phi : float
        Azimuthal angle (radians) of the quantisation axis.
    norb : int
        Total number of orbitals per atom (spin-up block size).

    Returns
    -------
    np.ndarray, shape ``(2*norb, 2*norb)``, complex
        d-channel spin-orbit coupling matrix in the SPD orbital ordering
        (d-states occupy indices 4–8).
    """
    # 16 Nov 2026: the hand-written matrix missed Hermitian partners (non-Hermitian SOC);
    # the d shell sits at orbitals 4..8 of the layout.
    return _placed_shell_block(theta, phi, 2, 4, norb)


################## END PSEUDOPOTENTIAL SPD ##############################


################## PSEUDOPOTENTIAL SSPD ##############################
def soc_p_sspd(theta, phi, norb):
    """Build the p-orbital spin-orbit coupling matrix for the **SSPD** pseudopotential type.

    Parameters
    ----------
    theta : float
        Polar angle (radians) of the quantisation axis.
    phi : float
        Azimuthal angle (radians) of the quantisation axis.
    norb : int
        Total number of orbitals per atom (spin-up block size).

    Returns
    -------
    np.ndarray, shape ``(2*norb, 2*norb)``, complex
        p-channel spin-orbit coupling matrix in the SSPD orbital ordering
        (p-states occupy indices 2–4).

    Notes
    -----
    Orbital layout is hardcoded to the s, s*, p, d basis.
    """
    return _placed_shell_block(theta, phi, 1, 2, norb)


def soc_d_sspd(theta, phi, norb):
    """Build the d-orbital spin-orbit coupling matrix for the **SSPD** pseudopotential type.

    Parameters
    ----------
    theta : float
        Polar angle (radians) of the quantisation axis.
    phi : float
        Azimuthal angle (radians) of the quantisation axis.
    norb : int
        Total number of orbitals per atom (spin-up block size).

    Returns
    -------
    np.ndarray, shape ``(2*norb, 2*norb)``, complex
        d-channel spin-orbit coupling matrix in the SSPD orbital ordering
        (d-states occupy indices 5–9).

    Notes
    -----
    Orbital layout is hardcoded to the s, s*, p, d basis.
    """
    # 16 Nov 2026: the hand-written matrix missed Hermitian partners (non-Hermitian SOC);
    # the d shell sits at orbitals 5..9 of the layout.
    return _placed_shell_block(theta, phi, 2, 5, norb)


################## END PSEUDOPOTENTIAL SSPD ##############################


################## PSEUDOPOTENTIAL SPDS ##############################
def soc_p_spds(theta, phi, norb):
    """p-orbital SOC matrix for the **SPDS** layout (s, p, d, s_semicore).

    Identical to :func:`soc_p_spd` except the down-spin block offset is
    parametrised on ``norb`` (=10 here) instead of the hard-coded ``9``.
    The trailing semicore-s orbital at index 9 is left untouched (the
    SOC operator vanishes on l=0).
    """
    return _placed_shell_block(theta, phi, 1, 1, norb)


def soc_d_spds(theta, phi, norb):
    """d-orbital SOC matrix for the **SPDS** layout (d at indices 4..8)."""
    return _placed_shell_block(theta, phi, 2, 4, norb)


################## END PSEUDOPOTENTIAL SPDS ##############################


################## PSEUDOPOTENTIAL SSPPD ##############################
def soc_p_ssppd(theta, phi, norb):
    """Build the p-orbital spin-orbit coupling matrix for the **SSPPD** pseudopotential type.

    Parameters
    ----------
    theta : float
        Polar angle (radians) of the quantisation axis.
    phi : float
        Azimuthal angle (radians) of the quantisation axis.
    norb : int
        Total number of orbitals per atom (spin-up block size).

    Returns
    -------
    np.ndarray, shape ``(2*norb, 2*norb)``, complex
        p-channel spin-orbit coupling matrix in the SSPPD orbital ordering
        (p-states occupy indices 5–7).
    """
    return _placed_shell_block(theta, phi, 1, 5, norb)


def soc_d_ssppd(theta, phi, norb):
    """Build the d-orbital spin-orbit coupling matrix for the **SSPPD** pseudopotential type.

    Parameters
    ----------
    theta : float
        Polar angle (radians) of the quantisation axis.
    phi : float
        Azimuthal angle (radians) of the quantisation axis.
    norb : int
        Total number of orbitals per atom (spin-up block size).

    Returns
    -------
    np.ndarray, shape ``(2*norb, 2*norb)``, complex
        d-channel spin-orbit coupling matrix in the SSPPD orbital ordering.
    """
    # 16 Nov 2026: the hand-written matrix missed Hermitian partners (non-Hermitian SOC);
    # the d shell sits at orbitals 8..12 of the layout.
    return _placed_shell_block(theta, phi, 2, 8, norb)


################## END PSEUDOPOTENTIAL SSPPD ##############################
