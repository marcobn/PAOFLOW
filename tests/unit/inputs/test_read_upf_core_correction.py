"""``core_correction`` of UPF v2 headers in every spelling (GitHub issue #232).

PseudoDojo, ONCVPSP and most pslibrary files write ``core_correction="T"``. Until 11 Dec 2026 only ``"true"`` was read
as true, so ``nlcc`` was False for them and ``basis_gen`` solved their radial functions without the core density in
V_xc. The files are the copies in ``PSEUDOS/library``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from PAOFLOW.basis_gen.radial import pseudize_shell
from PAOFLOW.inputs.read_upf import UPF, upf_flag

pytestmark = pytest.mark.unit

LIBRARY = Path(__file__).resolve().parents[3] / 'PSEUDOS' / 'library'


def _library_upf(name: str) -> UPF:
    path = LIBRARY / name
    if not path.exists():
        pytest.skip(f'reference UPF not available: {path}')
    return UPF(str(path))


@pytest.mark.parametrize('text', ['T', 't', ' T ', '.true.', '.TRUE.', 'true', 'True'])
def test_true_spellings(text):
    assert upf_flag(text) is True


@pytest.mark.parametrize('text', ['F', 'f', '.false.', 'false', 'FALSE', ''])
def test_false_spellings(text):
    assert upf_flag(text) is False


@pytest.mark.parametrize(
    'name, written, nlcc',
    [
        ('Ge_PseudoDojo05_PBE_sr.upf', 'T', True),  # PseudoDojo
        ('Si_ONCV_PBE_sr.UPF', 'T', True),  # ONCVPSP
        ('Pt.pz-n-rrkjus_psl.0.1.UPF', 'T', True),  # pslibrary ultrasoft, written by upflib
        ('As.pbe-n-kjpaw_psl.1.0.0.UPF', 'true', True),  # pslibrary PAW, older ld1.x
        ('O.pbe-n-nc.UPF', 'F', False),
        ('Si.pbe-tm-new-gipaw-v2.1.UPF', 'false', False),
    ],
)
def test_core_correction_of_the_library_files(name, written, nlcc):
    upf = _library_upf(name)
    assert upf.v2_header['core_correction'].strip() == written
    assert upf.nlcc is nlcc
    if nlcc:
        assert upf.rho_atc is not None and np.max(upf.rho_atc) > 0.0


def test_solved_shells_feel_the_core_density():
    """A shell the generator solves (Si 4S of an NLCC file) is lower with the core density in V_xc."""
    upf = _library_upf('Si_ONCV_PBE_sr.UPF')
    assert upf.nlcc is True
    _, _, with_core = pseudize_shell(upf, 4, 0)
    upf.nlcc = False  # the reading before the fix
    _, _, without_core = pseudize_shell(upf, 4, 0)
    assert with_core - without_core < -1.0e-3  # Hartree
