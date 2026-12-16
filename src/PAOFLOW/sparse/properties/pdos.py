"""Streaming projected-DOS accumulator for the fused mesh pass (part of ``dos``).

Same output as ``spectrum.do_pdos.do_pdos_adaptive`` (energy grid, per-orbital file names,
normalization), but the weights ``|V_mn|^2`` are reduced per k-point, so the
``(nk, nawf, nawf)`` eigenvector tensor the dense kernel reads is never stored.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from mpi4py import MPI

if TYPE_CHECKING:
    from PAOFLOW.DataController import DataController

    from ..kpoint import KPoint

comm = MPI.COMM_WORLD
rank = comm.Get_rank()


class PdosAccumulator:
    """Mesh-pass accumulator of the projected DOS, adaptive (Yates) smearing.

    Parameters
    ----------
    data_controller : DataController
        Run state; supplies ``shift``, ``smearing``, ``nawf`` and ``nspin``.
    emin, emax : float
        Energy range (eV, PAO zero).  ``emax`` is clipped to ``shift``: no physical states above.
    ne : int
        Number of energy grid points.

    Attributes
    ----------
    ene : np.ndarray, shape (ne,)
    partial : np.ndarray, shape (nspin, nawf, ne)
        This rank's partial sum; :meth:`finalize` reduces it and divides by ``nkpnts``.
    """

    def __init__(self, data_controller: DataController, emin: float, emax: float, ne: int) -> None:
        from ...spectrum.do_dos import dos_energy_grid

        arrays, attr = data_controller.data_dicts()
        self.ene = dos_energy_grid(attr, emin, emax, ne)
        self.smearing = attr['smearing']
        self.nawf = attr['nawf']
        self.nspin = attr['nspin']
        self.partial = np.zeros((self.nspin, self.nawf, ne), dtype=float)

    def on_k(self, kp: KPoint) -> None:
        """Add ``|V_mn|^2 @ G(ene - E_n)^T`` for the window states ``E[:bnd]``.

        The numerically zero widths take the grid spacing
        (:func:`~PAOFLOW.spectrum.do_dos.resolvable_widths`), as in the dense PDOS and DOS; until
        16 Dec 2026 they gave spikes of height :math:`\\sim 1/\\delta` (130 times the dense PDOS at
        Γ of the Si fixture).
        """
        from ...spectrum.do_dos import resolvable_widths
        from ...utils.smearing import gaussian, metpax

        nev = kp.bnd
        func = gaussian if self.smearing == 'gauss' else metpax
        spacing = self.ene[1] - self.ene[0] if self.ene.size > 1 else 0.0
        widths = resolvable_widths(np.asarray(kp.delta), spacing)
        G = func(self.ene[:, None], kp.E[None, :nev], widths[None, :])
        self.partial[kp.ispin] += np.abs(kp.V[:, :nev]) ** 2 @ G.T

    def finalize(self, data_controller: DataController) -> None:
        """Reduce, normalize and write ``*_pdosdk_<ispin>.dat`` and ``pdosdk_sum_<ispin>.dat``.

        ``write_file_row_col`` is collective: every rank calls it, only rank 0 passes data.
        """
        from ...spectrum.do_pdos import _build_orbital_prefixes

        arrays, attr = data_controller.data_dicts()
        prefixes = _build_orbital_prefixes(arrays, self.nawf)

        for ispin in range(self.nspin):
            pdos = np.zeros((self.nawf, len(self.ene)), dtype=float) if rank == 0 else None
            comm.Reduce(np.ascontiguousarray(self.partial[ispin]), pdos, op=MPI.SUM)

            if rank == 0:
                pdos /= float(attr['nkpnts'])
                pdos_sum = np.zeros(len(self.ene), dtype=float)
                for m in range(self.nawf):
                    pdos_sum += pdos[m]
                    data_controller.write_file_row_col(
                        f'{prefixes[m]}_pdosdk_{ispin}.dat', self.ene, pdos[m]
                    )
            else:
                pdos_sum = None
                for m in range(self.nawf):
                    data_controller.write_file_row_col(
                        f'{prefixes[m]}_pdosdk_{ispin}.dat', self.ene, None
                    )

            data_controller.write_file_row_col(f'pdosdk_sum_{ispin}.dat', self.ene, pdos_sum)


class SpherePdosAccumulator:
    """Mesh-pass accumulator of the sphere PDOS (``dos(pdos_method='sphere')``), adaptive widths.

    The sparse side of :func:`~PAOFLOW.spectrum.sphere_pdos.write_sphere_pdos`: the weights of
    the window states inside the atomic spheres are computed per k-point from ``kp.V`` and
    reduced at once onto the energy grid.

    Parameters
    ----------
    engine : SparseEngine
        Supplies the run state and ``config.dense_n_max``.
    emin, emax : float
        Energy range (eV); ``emax`` is clipped to ``shift``.
    ne : int
        Number of energies.
    radii : dict or None
        ``{species: radius}`` (bohr).
    l_max : int
        Largest angular momentum.

    Attributes
    ----------
    ene : np.ndarray, shape (ne,)
    channel_sums : np.ndarray, shape (nspin, n_channels, ne)
    interstitial_sums : np.ndarray, shape (nspin, ne)
        This rank's partial sums, reduced by :meth:`finalize`.
    charge_sums : np.ndarray, shape (nspin, n_channels)
    interstitial_charges : np.ndarray, shape (nspin,)
        This rank's occupied weights
        (:func:`~PAOFLOW.spectrum.sphere_pdos.occupied_sphere_charges`), reported by
        :meth:`finalize`.
    """

    def __init__(
        self,
        engine,
        emin: float,
        emax: float,
        ne: int,
        radii: dict | None,
        l_max: int,
    ) -> None:
        from ...hamiltonian.sphere_angular_momentum import build_sphere_operator_setup
        from ...spectrum.do_dos import dos_energy_grid
        from ...spectrum.sphere_pdos import sphere_channel_labels

        self.engine = engine
        data_controller = engine.data_controller
        arrays, attr = data_controller.data_dicts()
        self.ene = dos_energy_grid(attr, emin, emax, ne)
        self.smearing = attr['smearing']
        self.setup = build_sphere_operator_setup(
            data_controller, radii=radii, l_max=l_max, caller="dos(pdos_method='sphere')"
        )
        self.labels = sphere_channel_labels(self.setup.pao_catalog, l_max)
        self.channel_sums = np.zeros((attr['nspin'], len(self.labels), ne))
        self.interstitial_sums = np.zeros((attr['nspin'], ne))
        self.charge_sums = np.zeros((attr['nspin'], len(self.labels)))
        self.interstitial_charges = np.zeros(attr['nspin'])

    def on_k(self, kp: KPoint) -> None:
        """Add ``w_cn G(ene - E_n)`` of the window states ``E[:bnd]`` at one k-point.

        The numerically zero widths take the grid spacing
        (:func:`~PAOFLOW.spectrum.do_dos.resolvable_widths`), as in the dense PDOS and DOS.

        Raises
        ------
        NotImplementedError
            ``nawf > dense_n_max``: :math:`S(\\mathbf k)^{-1/2}` is a dense per-k matrix.
        """
        from ...spectrum import sphere_pdos
        from ...spectrum.do_dos import resolvable_widths
        from ...utils.smearing import gaussian, metpax

        nawf, nev = kp.V.shape[0], kp.bnd
        if nawf > self.engine.config.dense_n_max:
            raise NotImplementedError(
                "sparse dos(pdos_method='sphere'): S(k)^-1/2 is a dense (nawf, nawf) matrix per "
                'k-point (nawf = %d > dense_n_max = %d)' % (nawf, self.engine.config.dense_n_max)
            )
        k = np.asarray(kp.kvec, dtype=float)
        if not getattr(kp, 'cart', False):
            k = k @ np.asarray(self.engine.data_controller.data_arrays['b_vectors'], dtype=float)
        weights = sphere_pdos.sphere_weights_on_grid(
            self.engine.data_controller, k[:, None], kp.V[None, :, :nev], self.setup
        )[0]
        func = gaussian if self.smearing == 'gauss' else metpax
        spacing = self.ene[1] - self.ene[0] if self.ene.size > 1 else 0.0
        widths = resolvable_widths(np.asarray(kp.delta), spacing)  # as the dense PDOS
        G = func(self.ene[:, None], kp.E[None, :nev], widths[None, :])
        self.channel_sums[kp.ispin] += weights @ G.T
        self.interstitial_sums[kp.ispin] += (1.0 - weights.sum(axis=0)) @ G.T
        channels, interstitial = sphere_pdos.occupied_sphere_charges(
            weights[None], np.asarray(kp.E[:nev])[None]
        )
        self.charge_sums[kp.ispin] += channels
        self.interstitial_charges[kp.ispin] += interstitial

    def finalize(self, data_controller: DataController) -> None:
        """Reduce, normalize and write the files of
        :func:`~PAOFLOW.spectrum.sphere_pdos.write_sphere_pdos_files` (``pdosdk``), then print
        the electrons in the spheres (:func:`~PAOFLOW.spectrum.sphere_pdos.report_sphere_charges`).
        """
        from ...spectrum.sphere_pdos import report_sphere_charges, write_sphere_pdos_files

        write_sphere_pdos_files(
            data_controller,
            self.ene,
            self.channel_sums,
            self.interstitial_sums,
            self.labels,
            adaptive=True,
        )
        report_sphere_charges(
            data_controller, self.setup, self.charge_sums, self.interstitial_charges
        )
