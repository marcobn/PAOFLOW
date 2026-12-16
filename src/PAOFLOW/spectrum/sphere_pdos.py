r"""Density of states projected on the angular momenta inside the atomic spheres.

The PDOS of :func:`~PAOFLOW.spectrum.do_pdos.do_pdos` (``dos(pdos_method='atomic')``) splits the
norm of every state among PAOFLOW's Löwdin orbitals, :math:`|v_{in}|^2`. With diffuse shells the
split follows the basis: the 3D orbitals of Si in an spd basis take 27% of the valence norm,
the overlap charge of the bonds (``validation/orbital_sphere_operator_2026-12-15``). This module
gives the partition of all-electron codes, which does not depend on the basis: the angular
character of the state inside a sphere about every atom,

.. math::

    w_{a l, n\mathbf k} = \sum_{M=-l}^{l} \int_0^{R_a} r^2 dr\,
        |\psi_{n\mathbf k; a, lM}(r)|^2 ,
    \qquad
    \psi_{n\mathbf k; a, lM}(r) = \int d\Omega\, Y_{lM}(\hat\Omega)\,
        \psi_{n\mathbf k}(\boldsymbol\tau_a + r\hat\Omega) ,

with the one-centre expansions of the orbitals of
:mod:`~PAOFLOW.hamiltonian.sphere_angular_momentum` (the tables of the sphere orbital operator):
:math:`\psi_{n\mathbf k} = \sum_j \chi_j(\mathbf k)\,c_{jn}` and
:math:`c = S(\mathbf k)^{-1/2} v` on the Bloch orbitals :math:`\chi_j` of the tables. PAW adds
the one-centre charge of the partial waves inside the sphere
(:func:`~PAOFLOW.hamiltonian.sphere_angular_momentum.partial_wave_charge_blocks`). The rest of
the norm, :math:`1 - \sum_{al} w_{al}`, is the interstitial charge, together with the channels
:math:`l > l_{\max}` inside the spheres.
"""

from __future__ import annotations

import numpy as np
from mpi4py import MPI
from numpy.typing import NDArray

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

#: The projections of ``dos(pdos_method=...)``.
PDOS_METHODS = ('atomic', 'sphere')
#: Default largest angular momentum of the sphere PDOS.
SPHERE_PDOS_L_MAX = 4
#: Spectroscopic letters of :math:`l = 0, \dots, 7`.
ANGULAR_LETTERS = 'spdfghik'
#: Bytes of scratch of one block of k-points in :func:`sphere_weights_on_grid`.
_BLOCK_BYTES = 5.0e8


def sphere_channel_labels(pao_catalog, l_max: int) -> list[str]:
    """File labels of the sphere PDOS channels, atom by atom and ``l`` within each atom.

    Parameters
    ----------
    pao_catalog : PAOCatalog
        The sites, in the order of the Hamiltonian.
    l_max : int
        Largest angular momentum.

    Returns
    -------
    list of str
        ``'Si1_s', 'Si1_p', ..., 'Si2_s', ...``: the species and its count in site order, as the
        atom tags of the atomic PDOS files, then the letter of ``l``.
    """
    from .do_pdos import _sanitize_token

    counts: dict = {}
    labels = []
    for site in pao_catalog.sites:
        species = _sanitize_token(site.label)
        counts[species] = counts.get(species, 0) + 1
        labels += [
            '%s%d_%s' % (species, counts[species], ANGULAR_LETTERS[l]) for l in range(l_max + 1)
        ]
    return labels


def table_basis_vectors(
    eigenvectors: NDArray[np.complex128], pao_catalog, attributes: dict
) -> NDArray[np.complex128]:
    r"""Eigenvectors of PAOFLOW's basis on the orbitals of the tables, one block per spin component.

    Parameters
    ----------
    eigenvectors : ndarray, shape ``(nk, n_basis, nev)``, complex
        Columns of ``v_k`` (one spin channel).
    pao_catalog : PAOCatalog
    attributes : dict
        ``dftSO`` and ``adhoc_SO`` of the run.

    Returns
    -------
    ndarray, shape ``(nk, n_components, nawf, nev)``, complex
        :math:`X_\sigma` with
        :math:`v^\dagger O' v = \sum_\sigma X_\sigma^\dagger O X_\sigma` for every spin-independent
        operator :math:`O` of the tables and its form :math:`O'` in PAOFLOW's basis
        (:func:`~PAOFLOW.hamiltonian.position_dipoles.to_paoflow_orbital_basis`): the orbital signs
        (one component); the signs on the ``[up; down]`` blocks of ad-hoc spin-orbit runs; and
        :math:`X = W^\dagger \Pi v` split into up and down in fully relativistic runs, with
        :math:`W` of :func:`~PAOFLOW.hamiltonian.nonlocal_velocity.scalar_to_jm_unitary` and
        :math:`\Pi` of :func:`~PAOFLOW.hamiltonian.position_dipoles.relativistic_parity`.

    Raises
    ------
    RuntimeError
        When the eigenvectors do not have the size of the tables' basis (a doubled cell, a model).
    """
    from ..hamiltonian.nonlocal_velocity import pao_orbital_signs, scalar_to_jm_unitary
    from ..hamiltonian.position_dipoles import relativistic_parity

    vectors = np.asarray(eigenvectors)
    n = pao_catalog.total_nlm
    spin_orbit = bool(attributes.get('dftSO', False))
    expected = 2 * n if spin_orbit else n
    if vectors.shape[1] != expected:
        raise RuntimeError(
            'sphere PDOS: the eigenvectors have %d components, the orbitals of the tables %d (a '
            'doubled cell or a model: the spheres are built from the basis of the DFT cell)'
            % (vectors.shape[1], expected)
        )
    if spin_orbit and not bool(attributes.get('adhoc_SO', False)):
        unitary = scalar_to_jm_unitary(pao_catalog)
        rotated = np.conj(unitary.T) @ (relativistic_parity(pao_catalog)[:, None] * vectors)
        return np.stack([rotated[:, :n], rotated[:, n:]], axis=1)
    signs = pao_orbital_signs(pao_catalog)[:, None]
    if spin_orbit:
        return np.stack([signs * vectors[:, :n], signs * vectors[:, n:]], axis=1)
    return (signs * vectors)[:, None]


def sphere_weights_kspace(
    setup, k_points_cart: NDArray[np.float64], table_vectors: NDArray[np.complex128]
) -> NDArray[np.float64]:
    r"""Charge of the states inside every atomic sphere, by angular momentum.

    Parameters
    ----------
    setup : SphereOperatorSetup
        :func:`~PAOFLOW.hamiltonian.sphere_angular_momentum.build_sphere_operator_setup`.
    k_points_cart : ndarray, shape ``(nk, 3)``
        Cartesian inverse bohr (no :math:`2\pi`).
    table_vectors : ndarray, shape ``(nk, n_components, nawf, nev)``, complex
        :func:`table_basis_vectors`: orthonormal states on the Löwdin orbitals of the tables.

    Returns
    -------
    ndarray, shape ``(nk, natoms * (l_max + 1), nev)``
        :math:`w_{al,n}`, atom by atom and :math:`l` within each atom (the order of
        :func:`sphere_channel_labels`), summed over the spin components.

    Raises
    ------
    ValueError
        If :math:`S(\mathbf k)` is not positive definite.

    Notes
    -----
    With :math:`C_\sigma = S^{-1/2} X_\sigma` the coefficients on the Bloch orbitals and
    :math:`G^a` of :func:`~PAOFLOW.hamiltonian.sphere_angular_momentum.sphere_bloch_sums`,

    .. math::

        w_{al,n} = \sum_\sigma \sum_{M} \sum_r w_r\,
            \Big|\sum_j G^a_{j,lM}(r)\,C_{\sigma,jn}\Big|^2
            + \sum_\sigma (B^a C_\sigma)^\dagger_n\,\Delta Q^a_l\,(B^a C_\sigma)_n ,

    the second term for PAW atoms (:math:`B^a` of
    :func:`~PAOFLOW.hamiltonian.sphere_angular_momentum.projector_bloch_sums`), whose overlap
    :math:`B^\dagger q B` is also in :math:`S`. It is
    :math:`\langle\psi|\theta_a P_l|\psi\rangle` without the :math:`(\mathrm{nawf}, \mathrm{nawf})`
    projector matrices.
    """
    from ..hamiltonian.position_dipoles import assemble_overlap_kspace
    from ..hamiltonian.sphere_angular_momentum import (
        overlap_inverse_sqrt,
        projector_bloch_sums,
        sphere_bloch_sums,
    )

    k = np.asarray(k_points_cart, dtype=float).reshape(-1, 3)
    vectors = np.asarray(table_vectors)
    expansions, augmentation = setup.expansions, setup.augmentation
    nk, n_components, n, nev = vectors.shape
    n_l = expansions.l_max + 1
    overlap = assemble_overlap_kspace(setup.overlap_tables, k)
    projector_sums = []
    if augmentation is not None:
        projectors = augmentation.projectors
        for ia in range(len(projectors.atoms)):
            bloch = projector_bloch_sums(projectors, ia, k)
            projector_sums.append(bloch)
            overlap = overlap + np.conj(np.transpose(bloch, (0, 2, 1))) @ (
                projectors.q_blocks[ia] @ bloch
            )
    coefficients = overlap_inverse_sqrt(overlap)[:, None] @ vectors  # (nk, nc, n, nev)
    out = np.zeros((nk, len(expansions.blocks), n_l, nev))
    for s in range(len(expansions.blocks)):
        bloch = sphere_bloch_sums(expansions, s, k)  # (nk, n, n_lm, n_r)
        n_lm, n_r = bloch.shape[2], bloch.shape[3]
        flat = np.transpose(bloch.reshape(nk, n, n_lm * n_r), (0, 2, 1))
        amplitudes = (flat[:, None] @ coefficients).reshape(nk, n_components, n_lm, n_r, nev)
        density = np.einsum(
            'kclrn,r->kln', amplitudes.real**2 + amplitudes.imag**2, expansions.weights[s]
        )
        for l in range(n_l):
            out[:, s, l] = density[:, l * l : (l + 1) * (l + 1)].sum(axis=1)
    for ia, bloch in enumerate(projector_sums):
        atom = augmentation.projectors.atoms[ia]
        projected = bloch[:, None] @ coefficients  # (nk, nc, np_a, nev)
        for l, block in enumerate(augmentation.charge_blocks[ia][:n_l]):
            out[:, atom, l] += np.einsum(
                'kcin,ij,kcjn->kn', np.conj(projected), block, projected
            ).real
    return out.reshape(nk, len(expansions.blocks) * n_l, nev)


def sphere_weights_on_grid(
    data_controller,
    kgrid_2pi_alat: NDArray[np.float64],
    eigenvectors: NDArray[np.complex128],
    setup,
) -> NDArray[np.float64]:
    r"""Sphere weights of eigenvectors of PAOFLOW's Hamiltonian at k-points of its grid.

    Parameters
    ----------
    data_controller : DataController
        ``alat``, ``dftSO``, ``adhoc_SO``.
    kgrid_2pi_alat : ndarray, shape ``(3, nk)``
        Cartesian k-points in units of :math:`2\pi/a` (PAOFLOW's layout).
    eigenvectors : ndarray, shape ``(nk, n_basis, nev)``, complex
        Columns of ``v_k`` at those k-points (one spin channel).
    setup : SphereOperatorSetup

    Returns
    -------
    ndarray, shape ``(nk, natoms * (l_max + 1), nev)``
        :func:`sphere_weights_kspace`.
    """
    from ..hamiltonian.nonlocal_velocity import _kgrid_to_cart

    attributes = data_controller.data_attributes
    k_cart = _kgrid_to_cart(np.asarray(kgrid_2pi_alat, dtype=float), float(attributes['alat']))
    vectors = np.asarray(eigenvectors)
    expansions = setup.expansions
    n, nev = expansions.nawf, vectors.shape[2]
    n_components = 2 if bool(attributes.get('dftSO', False)) else 1
    width = (expansions.l_max + 1) ** 2 * expansions.nodes.shape[1]
    per_k = 16.0 * (n * width + n_components * width * nev + 3 * n * n + 2 * n_components * n * nev)
    kblock = max(1, int(_BLOCK_BYTES // per_k))
    n_channels = len(expansions.blocks) * (expansions.l_max + 1)
    out = np.zeros((k_cart.shape[0], n_channels, nev))
    for start in range(0, k_cart.shape[0], kblock):
        block = slice(start, start + kblock)
        table = table_basis_vectors(vectors[block], setup.pao_catalog, attributes)
        out[block] = sphere_weights_kspace(setup, k_cart[block], table)
    return out


def broadening(
    energy_grid: NDArray[np.float64],
    band_energies: NDArray[np.float64],
    widths: NDArray[np.float64] | float,
    smearing: str = 'gauss',
) -> NDArray[np.float64]:
    r"""Smeared delta functions of the bands on an energy grid.

    Parameters
    ----------
    energy_grid : ndarray, shape ``(ne,)``
        eV.
    band_energies : ndarray, shape ``(nk, nb)``
        eV.
    widths : ndarray, shape ``(nk, nb)``, or float
        Smearing widths (eV).
    smearing : str, optional
        ``'gauss'`` or ``'m-p'`` (:func:`~PAOFLOW.utils.smearing.metpax`).

    Returns
    -------
    ndarray, shape ``(nk, nb, ne)``
        :math:`\delta_\sigma(E - \varepsilon_{n\mathbf k})` (eV\ :sup:`-1`), each of unit integral.
    """
    from ..utils.smearing import gaussian, metpax

    function = metpax if smearing == 'm-p' else gaussian
    widths = np.broadcast_to(np.asarray(widths, dtype=float), np.shape(band_energies))
    return function(np.asarray(band_energies)[..., None], energy_grid, widths[..., None])


def write_sphere_pdos_files(
    data_controller,
    energy_grid: NDArray[np.float64],
    channel_sums: NDArray[np.float64],
    interstitial_sums: NDArray[np.float64],
    labels: list[str],
    adaptive: bool,
) -> None:
    """Reduce the partial sums of the ranks, normalize and write the sphere PDOS files.

    Parameters
    ----------
    data_controller : DataController
        ``nkpnts``; :meth:`~PAOFLOW.DataController.DataController.write_file_row_col`, which is
        collective (every rank calls it, rank 0 passes the data).
    energy_grid : ndarray, shape ``(ne,)``
        eV.
    channel_sums : ndarray, shape ``(nspin, n_channels, ne)``
        This rank's :math:`\\sum_{k,n} w_{c,n} \\delta(E - E_n)`.
    interstitial_sums : ndarray, shape ``(nspin, ne)``
        The same with :math:`1 - \\sum_c w_{c,n}`.
    labels : list of str
        :func:`sphere_channel_labels`.
    adaptive : bool
        Adaptive widths (``pdosdk`` in the names, as the atomic PDOS) or a fixed width (``pdos``).

    Returns
    -------
    None
        Writes, per spin channel ``s``: ``<label>_sphere_pdos_<s>.dat`` for every atom and
        ``l``; ``interstitial_sphere_pdos_<s>.dat``; ``sphere_pdos_sum_<s>.dat``, the sum over
        the atoms and ``l`` (``pdosdk`` for adaptive widths). Energy (eV) and states/eV per cell;
        the channels and the interstitial add up to ``dos_<s>.dat`` when the two share the energy
        grid (``emax`` below the shift: the DOS with adaptive widths is not clipped there).
    """
    quantity = 'pdosdk' if adaptive else 'pdos'
    nk_total = float(data_controller.data_attributes['nkpnts'])
    for ispin in range(channel_sums.shape[0]):
        channels = np.zeros_like(channel_sums[ispin]) if rank == 0 else None
        interstitial = np.zeros_like(interstitial_sums[ispin]) if rank == 0 else None
        comm.Reduce(np.ascontiguousarray(channel_sums[ispin]), channels, op=MPI.SUM)
        comm.Reduce(np.ascontiguousarray(interstitial_sums[ispin]), interstitial, op=MPI.SUM)
        total = None
        if rank == 0:
            channels /= nk_total
            interstitial /= nk_total
            total = channels.sum(axis=0)
        for c, label in enumerate(labels):
            data_controller.write_file_row_col(
                '%s_sphere_%s_%d.dat' % (label, quantity, ispin),
                energy_grid,
                channels[c] if rank == 0 else None,
            )
        data_controller.write_file_row_col(
            'interstitial_sphere_%s_%d.dat' % (quantity, ispin), energy_grid, interstitial
        )
        data_controller.write_file_row_col(
            'sphere_%s_sum_%d.dat' % (quantity, ispin), energy_grid, total
        )


def write_sphere_pdos(
    data_controller,
    emin: float,
    emax: float,
    ne: int,
    delta: float,
    *,
    radii: dict | None = None,
    l_max: int = SPHERE_PDOS_L_MAX,
) -> None:
    r"""The sphere PDOS of the dense pipeline (``dos(pdos_method='sphere')``).

    Parameters
    ----------
    data_controller : DataController
        After ``pao_eigh``: ``E_k``, ``v_k``, ``kgrid``, ``bnd``, ``shift``, ``nspin``; adaptive
        widths ``deltakp`` when ``adaptive_smearing`` has run.
    emin, emax : float
        Energy range (eV); ``emax`` is clipped to ``shift``.
    ne : int
        Number of energies.
    delta : float
        Gaussian width (eV) without adaptive smearing.
    radii : dict, optional
        ``{species: radius}`` in bohr; default half the nearest-neighbour distance.
    l_max : int, optional
        Largest angular momentum (0 to 7).

    Returns
    -------
    None
        :func:`write_sphere_pdos_files`.

    Notes
    -----
    The states are the ``bnd`` bands of the total DOS (``dos_<s>.dat``):

    .. math::

        g_{al}(E) = \frac{1}{N_k}\sum_{\mathbf k}\sum_{n\le{\rm bnd}} w_{al,n\mathbf k}\,
            \delta_\sigma(E - \varepsilon_{n\mathbf k}) ,

    and the interstitial file takes :math:`1 - \sum_{al} w_{al,n\mathbf k}`.
    """
    from ..hamiltonian.sphere_angular_momentum import build_sphere_operator_setup, local_kgrid
    from .do_dos import resolvable_widths

    arrays, attributes = data_controller.data_dicts()
    setup = build_sphere_operator_setup(
        data_controller, radii=radii, l_max=l_max, caller="dos(pdos_method='sphere')"
    )
    labels = sphere_channel_labels(setup.pao_catalog, l_max)
    adaptive = attributes.get('smearing') is not None and 'deltakp' in arrays
    energy_grid = np.linspace(emin, min(attributes['shift'], emax), ne)
    spacing = energy_grid[1] - energy_grid[0] if ne > 1 else 0.0
    bnd = attributes['bnd']
    kgrid = local_kgrid(data_controller)
    eigenvectors = arrays['v_k']
    if kgrid.shape[1] != eigenvectors.shape[0]:
        raise RuntimeError(
            'sphere PDOS: %d local k-points, v_k has %d' % (kgrid.shape[1], eigenvectors.shape[0])
        )
    nspin = attributes['nspin']
    channel_sums = np.zeros((nspin, len(labels), ne))
    interstitial_sums = np.zeros((nspin, ne))
    kblock = max(1, int(_BLOCK_BYTES // (8.0 * bnd * ne)))
    for ispin in range(nspin):
        energies = np.real(arrays['E_k'][:, :bnd, ispin])
        if adaptive:
            widths = resolvable_widths(arrays['deltakp'][:, :bnd, ispin], spacing)
        else:
            widths = np.full(energies.shape, float(delta))
        for start in range(0, energies.shape[0], kblock):
            block = slice(start, start + kblock)
            weights = sphere_weights_on_grid(
                data_controller, kgrid[:, block], eigenvectors[block, :, :bnd, ispin], setup
            )
            kernel = broadening(
                energy_grid,
                energies[block],
                widths[block],
                attributes['smearing'] if adaptive else 'gauss',
            )
            channel_sums[ispin] += np.einsum('kcn,kne->ce', weights, kernel)
            interstitial_sums[ispin] += np.einsum('kn,kne->e', 1.0 - weights.sum(axis=1), kernel)
    write_sphere_pdos_files(
        data_controller, energy_grid, channel_sums, interstitial_sums, labels, adaptive
    )
