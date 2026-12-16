"""``linear_response``: spin Hall, Rashba--Edelstein, conductivity and AHC tensors.

The dense method picks ``response.linear_response_eqn1``, ``_eqn3`` or ``_eqn245`` from the
response type and the ``t_odd``/``full_chi2``/``intraband``/``interband`` flags.  Their per-k
functions (on the band pair of :func:`~PAOFLOW.response.kubo_operators.band_pair_k`, a current or
spin operator against ``dH/dk_i``, reduced to a band vector or energy profile) run on each
:class:`~PAOFLOW.sparse.kpoint.KPoint`; the dense finishing functions reduce and write.  Every
kernel sums over all bands: full spectrum.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from . import MeshProperty, register

if TYPE_CHECKING:
    from PAOFLOW.DataController import DataController

    from ..engine import SparseEngine
    from ..kpoint import KPoint


def _jobs(response: str, t_odd: bool, full_chi2: bool, intraband: bool, interband: bool):
    """The ``(kind, tensor key)`` pairs the dense dispatch would run.

    ``kind``: ``'eqn1'``, ``'eqn3'``, or ``'chi2'``/``'surf'``/``'sea'`` of
    ``linear_response_eqn245``.
    """
    split = [k for k, flag in (('surf', intraband), ('sea', interband)) if flag]
    if response == 'shc':
        if t_odd:
            return [(k, 'shc_tensor') for k in split] if split else [('eqn1', 'shc_tensor')]
        return [('chi2', 'shc_tensor')] if full_chi2 else [('eqn3', 'shc_tensor')]
    if response == 'ree':
        if t_odd:
            return [('chi2', 'ree_tensor')] if full_chi2 else [('eqn3', 'ree_tensor')]
        return [(k, 'ree_tensor') for k in split] if split else [('eqn1', 'ree_tensor')]
    if response == 'cond':
        return [(k, 'ree_tensor') for k in split] if split else [('eqn1', 'ree_tensor')]
    if response == 'ahc':
        return [('chi2', 'ree_tensor')] if full_chi2 else [('eqn3', 'ree_tensor')]
    raise ValueError(f'Unknown response type: {response}')


@register
class LinearResponse(MeshProperty):
    """Linear-response tensors (see the module docstring)."""

    method = 'linear_response'
    label = 'Linear response completed'
    needs = frozenset({'full_spectrum'})

    def __init__(
        self,
        engine: SparseEngine,
        response: str = 'shc',
        gamma: float = 0.01,
        twoD: bool = False,
        t_odd: bool = False,
        full_chi2: bool = False,
        intraband: bool = False,
        interband: bool = False,
        s_tensor: Any = None,
        a_tensor: Any = None,
        eminH: float = -1.0,
        emaxH: float = 1.0,
        esize: int = 200,
        delta: float = 0.05,
    ) -> None:
        from ...response.linear_response_eqn1 import linear_response_tensors

        super().__init__(engine)
        arry, attr = self.data_controller.data_dicts()
        # the attributes and tensors the dense method sets, quirks included
        attr['response'] = response
        attr['gamma'] = gamma
        attr['twoD'] = twoD
        # the dense method clips emaxH at the shift; here with a warning
        attr['eminH'], attr['emaxH'] = engine._clamp_to_projectable('linear_response', eminH, emaxH)
        self.emin, self.emax = attr['eminH'], attr['emaxH']
        attr['esize'] = esize
        attr['intraband'] = intraband
        attr['interband'] = interband
        attr['t_odd'] = t_odd
        attr['full_chi2'] = full_chi2
        attr['lr_delta'] = self.delta = delta
        linear_response_tensors(arry, response, a_tensor, s_tensor)
        self.response = response
        self.gamma = gamma
        self.jobs = []
        for kind, key in _jobs(response, t_odd, full_chi2, intraband, interband):
            for tensor in arry[key]:
                self.jobs.append((kind, tuple(int(x) for x in tensor)))

    def energy_range(self):
        return self.emin, self.emax, 'none', None

    def prepare(self) -> bool:
        from ...utils.constants import ANGSTROM_AU, ELECTRONVOLT_SI, H_OVER_TPI

        arry, attr = self.data_controller.data_dicts()
        self.Sj = None
        if self.response in ('ree', 'shc'):
            if attr['dftSO'] == False:
                # the dense kernels call comm.Abort() here
                raise RuntimeError(
                    'sparse linear_response: relativistic calculation with SO required'
                )
            self.Sj = self.engine.require_operator('Sj', self.method)
        if attr['twoD']:
            av0 = arry['a_vectors'][0, :]
            av1 = arry['a_vectors'][1, :]
            attr['cgs_conv'] = 1.0 / (np.linalg.norm(np.cross(av0, av1)) * attr['alat'] ** 2)
        else:
            attr['cgs_conv'] = (
                1.0e8 * ANGSTROM_AU * ELECTRONVOLT_SI**2 / (H_OVER_TPI * attr['omega'])
            )
        self.ene = np.linspace(attr['eminH'], attr['emaxH'], attr['esize'])
        nspin = attr['nspin']
        self._acc = {}
        for kind, tensor in self.jobs:
            if kind in ('eqn1', 'eqn3'):
                self._acc[(kind, tensor)] = np.zeros((self.ene.size, nspin))
            else:
                for ispin in self._spins(kind, nspin):
                    self._acc[(kind, tensor, ispin)] = np.zeros(self.ene.size)
        return True

    def _spins(self, kind: str, nspin: int) -> list[int]:
        from ...response.linear_response_eqn245 import eqn245_spins

        return eqn245_spins(self.response, nspin)

    def on_k(self, kp: KPoint) -> None:
        from ...response.linear_response_eqn1 import eqn1_response_k
        from ...response.linear_response_eqn3 import eqn3_berry_k, eqn3_occupied_sum
        from ...response.linear_response_eqn245 import (
            chi2_k,
            occupied_sum,
            sea_k,
            surf_k,
            surface_sum,
        )
        from ...response.kubo_operators import band_pair_k, states_in_window, term_window_top
        from ...response.linear_response_eqn1 import RESPONSE_OBSERVABLES

        attr = self.data_controller.data_attributes
        E, ispin, ene = kp.E, kp.ispin, self.ene
        E_block, widths = E[None], kp.delta_all[None]
        observable = RESPONSE_OBSERVABLES[self.response]
        inside = states_in_window(E, term_window_top(self.data_controller, observable))
        pairs = {}
        for kind, tensor in self.jobs:
            if tensor not in pairs:
                # the pair of the dense linear_response_pairs, from the live k-point
                pairs[tensor] = band_pair_k(
                    observable, tensor, kp.dhk, kp.V, kp.degen, self.Sj, inside_window=inside
                )
            op1, op2 = pairs[tensor]
            if kind == 'eqn1':
                self._acc[(kind, tensor)][:, ispin] += eqn1_response_k(op1, op2, E, ene, self.gamma)
            elif kind == 'eqn3':
                Om = eqn3_berry_k(op1, op2, E, self.delta)
                correction = self.engine.position_curvature_at(
                    kp, observable, tensor, self.delta, 1.0e-4, self.Sj, None, inside
                )
                if correction is not None:
                    Om = Om + correction
                self._acc[(kind, tensor)][:, ispin] += eqn3_occupied_sum(
                    E_block, widths, Om[None], ene, attr['smearing']
                )
            elif (kind, tensor, ispin) in self._acc:
                if kind == 'chi2':
                    value = occupied_sum(
                        E_block, widths, chi2_k(op1, op2, E, self.gamma, self.response)[None], ene
                    )
                elif kind == 'sea':
                    value = occupied_sum(
                        E_block, widths, sea_k(op1, op2, E, self.gamma, self.response)[None], ene
                    )
                else:
                    value = surface_sum(E_block, widths, surf_k(op1, op2, self.response)[None], ene)
                self._acc[(kind, tensor, ispin)] += value

    def finalize(self, data_controller: DataController) -> None:
        from ...response.linear_response_eqn1 import eqn1_finish
        from ...response.linear_response_eqn3 import eqn3_finish
        from ...response.linear_response_eqn245 import eqn245_finish

        nspin = data_controller.data_attributes['nspin']
        for kind, tensor in self.jobs:
            if kind == 'eqn1':
                eqn1_finish(data_controller, self._acc[(kind, tensor)], self.ene, tensor)
            elif kind == 'eqn3':
                eqn3_finish(data_controller, self._acc[(kind, tensor)], self.ene, tensor)
            else:
                for ispin in self._spins(kind, nspin):
                    eqn245_finish(
                        data_controller,
                        self._acc[(kind, tensor, ispin)],
                        self.ene,
                        kind,
                        self.response,
                        tensor,
                        ispin,
                    )
