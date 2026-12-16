"""``rashba_edelstein``: spin/orbital Rashba--Edelstein response."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import MeshProperty, register

if TYPE_CHECKING:
    from PAOFLOW.DataController import DataController

    from ..engine import SparseEngine
    from ..kpoint import KPoint


@register
class RashbaEdelstein(MeshProperty):
    """Rashba--Edelstein tensor, inter-band (default) or intra-band.

    Default (band-diagonal): the texture is streamed by the ``spin_texture``/``orbital_texture``
    consumers over ``[emin, emax]`` (their files are written too, as dense), then
    :func:`~PAOFLOW.response.do_rashba_edelstein.ree_tensor` runs per rank on the stored
    ``velkp``/``deltakp``.  ``intra_band=True`` streams the window bands'
    :func:`~PAOFLOW.response.do_rashba_edelstein.ree_intra_diagonals` of the provider pair per
    component into
    :func:`~PAOFLOW.response.do_rashba_edelstein.ree_intra_from_products`.
    """

    method = 'rashba_edelstein'
    label = 'Rashba_Edelstein'

    def __init__(
        self,
        engine: SparseEngine,
        emin: float = -2,
        emax: float = 2,
        ne: int = 500,
        delta: float = 0.05,
        temps: float = 0.0,
        reg: float = 1e-30,
        twoD: bool = False,
        lt: float = 1.0,
        st: float = 1.0,
        write_to_file: bool = True,
        intra_band: bool = False,
        spin: bool = True,
        orbital: bool = False,
        ree_tensor: Any = None,
        ree_proj: Any = None,
    ) -> None:
        super().__init__(engine)
        attr = self.data_controller.data_attributes
        # expose the unit-defining factors to the intra-band routine, as the
        # dense method does
        attr['ree_reg'] = reg
        attr['ree_twoD'] = twoD
        attr['ree_lt'] = lt
        attr['ree_st'] = st
        self.emin, self.emax, self.ne = emin, emax, ne
        self.delta, self.temps, self.reg = delta, temps, reg
        self.twoD, self.lt, self.st = twoD, lt, st
        self.write_to_file = write_to_file
        self.intra_band = intra_band
        self.kinds = [kind for kind, wanted in (('spin', spin), ('orbital', orbital)) if wanted]
        self.ree_tensor = ree_tensor
        self.ree_proj = ree_proj
        if not intra_band:
            self.interior = 'needs absolute band indices (through the texture)'

    def energy_range(self):
        return self.emin, self.emax, 'smearing' if self.intra_band else 'none', None

    def apply_range(self, emin: float, emax: float) -> None:
        self.emin, self.emax = emin, emax

    def prepare(self) -> bool:
        from .texture import OrbitalTexture, SpinTexture

        engine = self.engine
        arrays, attr = self.data_controller.data_dicts()
        if self.intra_band:
            self.emin, self.emax = engine._clamp_to_projectable(
                'rashba_edelstein', self.emin, self.emax
            )
            if self.ree_tensor is not None:
                arrays['ree_tensor'] = np.array(self.ree_tensor)
            self.components = [(int(r[0]), int(r[1])) for r in arrays['ree_tensor']]
            self.operators = {}
            if 'orbital' in self.kinds:
                from ...hamiltonian.sphere_angular_momentum import require_atomic_orbital_operator

                require_atomic_orbital_operator(attr, 'rashba_edelstein')
            for kind, key in (('spin', 'Sj'), ('orbital', 'Lj')):
                if kind in self.kinds:
                    self.operators[kind] = engine.require_operator(
                        key, self.method, adhoc_SO=attr['adhoc_SO']
                    )
            self.P = None
            if self.ree_proj is not None:
                from ..operators import projection_operator

                arrays['ree_proj'] = np.array(self.ree_proj)
                self.P = projection_operator(self.data_controller, arrays['ree_proj'])
            self._products = {}
        else:
            # the dense method calls spin_texture / orbital_texture over [emin, emax]
            self.textures = {}
            for kind, cls in (('spin', SpinTexture), ('orbital', OrbitalTexture)):
                if kind in self.kinds:
                    texture = cls(engine, fermi_up=self.emax, fermi_dw=self.emin)
                    if not texture.prepare():
                        return False
                    self.textures[kind] = texture
        self.ene = np.linspace(self.emin, self.emax, self.ne)
        return True

    def on_k(self, kp: KPoint) -> None:
        if not self.intra_band:
            for texture in self.textures.values():
                texture.on_k(kp)
            return
        from ...response.do_rashba_edelstein import ree_intra_diagonals
        from ...response.kubo_operators import band_pair_k

        V = kp.V[:, : kp.bnd]
        for kind, operator in self.operators.items():
            observable = 'orbital_density' if kind == 'orbital' else 'spin_density'
            for ipol, spol in self.components:
                O1, O2 = band_pair_k(
                    observable, (spol, ipol), kp.dhk, V, kp.degen, operator, self.P
                )
                self._products[(kind, ipol, spol, kp.ispin, kp.ik)] = ree_intra_diagonals(O1, O2)

    def finalize(self, data_controller: DataController) -> None:
        if self.intra_band:
            self._finalize_intra(data_controller)
        else:
            self._finalize_default(data_controller)

    def _finalize_default(self, data_controller: DataController) -> None:
        from ...response.do_rashba_edelstein import ree_tensor

        arrays = data_controller.data_arrays
        for kind, texture in self.textures.items():
            texture.finalize(data_controller)
            ind_plot, txtaux = texture.selected
            ree_tensor(
                data_controller,
                self.ene,
                np.real(txtaux),
                np.take(arrays['velkp'][:, :, :, 0], ind_plot, axis=2),
                np.take(arrays['deltakp'], ind_plot, axis=1)[:, :, 0],
                np.take(arrays['E_k'], ind_plot, axis=1)[:, :, 0],
                self.temps,
                self.reg,
                self.twoD,
                self.lt,
                self.st,
                self.write_to_file,
                '' if kind == 'spin' else 'orbital_',
            )

    def _finalize_intra(self, data_controller: DataController) -> None:
        from ...response.do_rashba_edelstein import ree_intra_from_products

        arrays, attr = data_controller.data_dicts()
        nk_local, nbands, nspin = arrays['E_k'].shape
        for kind in self.operators:
            for ipol, spol in self.components:
                for ispin in range(nspin):
                    spin_velocity = np.zeros((nk_local, nbands), dtype=complex)
                    velocity_squared = np.zeros((nk_local, nbands), dtype=complex)
                    for ik in range(nk_local):
                        sv, vv = self._products.pop((kind, ipol, spol, ispin, ik))
                        spin_velocity[ik, : len(sv)] = sv
                        velocity_squared[ik, : len(vv)] = vv
                    ree_intra_from_products(
                        data_controller,
                        kind,
                        self.ene,
                        self.delta,
                        ipol,
                        spol,
                        spin_velocity,
                        velocity_squared,
                        ispin,
                    )
