"""Fixed-spin-moment runs (tot_magnetization with smearing) write <two_fermi_energies> and no <fermi_energy>.

Until 6 Dec 2026 parse_qe_data_file_schema raised on them. Each spin's eigenvalues are now measured from its own
Fermi energy (the constraining field of the run), and Efermi is their mean.
"""

import os
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from PAOFLOW.inputs.read_QE_xml import parse_qe_data_file_schema
from PAOFLOW.utils.constants import AU

SILICON = os.path.join(
    os.path.dirname(__file__), '..', '..', 'data', 'silicon', 'silicon.save', 'data-file-schema.xml'
)


def _controller():
    arry, attr = {}, {'verbose': False}
    return SimpleNamespace(data_dicts=lambda: (arry, attr)), arry, attr


def _lsda_copy(path, out, two_ef=None, split=0.01):
    """The silicon save turned into an nspin = 2 one: down = up + split (Ha); two Fermi energies (Ha) if given."""
    tree = ET.parse(path)
    bs = tree.getroot().find('output/band_structure')
    bs.find('lsda').text = 'true'
    nb = bs.find('nbnd')
    for tag in ('nbnd_up', 'nbnd_dw'):
        ET.SubElement(bs, tag).text = nb.text
    bs.remove(nb)
    for k in bs.findall('ks_energies'):
        e = np.array(k.find('eigenvalues').text.split(), float)
        k.find('eigenvalues').text = ' '.join('%.15e' % v for v in np.concatenate([e, e + split]))
    if two_ef is not None:
        bs.remove(bs.find('fermi_energy'))
        bs.remove(bs.find('highestOccupiedLevel'))
        ET.SubElement(bs, 'two_fermi_energies').text = '%.15e %.15e' % tuple(two_ef)
    tree.write(out)
    first = np.array(bs.find('ks_energies').find('eigenvalues').text.split(), float)
    return first[: int(nb.text)]


@pytest.mark.unit
def test_each_spin_from_its_own_fermi_energy(tmp_path):
    two_ef = (0.20, 0.17)
    out = str(tmp_path / 'data-file-schema.xml')
    up = _lsda_copy(SILICON, out, two_ef=two_ef)
    ctrl, arry, attr = _controller()
    parse_qe_data_file_schema(ctrl, out)
    e = arry['my_eigsmat']
    assert attr['nspin'] == 2
    np.testing.assert_allclose(e[:, 0, 0], up * AU - two_ef[0] * AU, atol=1e-10)
    np.testing.assert_allclose(e[:, 0, 1], (up + 0.01) * AU - two_ef[1] * AU, atol=1e-10)
    assert attr['Efermi'] == pytest.approx(0.5 * (two_ef[0] + two_ef[1]) * AU)
    assert attr['two_fermi_energies'] == pytest.approx([v * AU for v in two_ef])


@pytest.mark.unit
def test_single_fermi_energy_unchanged(tmp_path):
    out = str(tmp_path / 'data-file-schema.xml')
    up = _lsda_copy(SILICON, out)
    ctrl, arry, attr = _controller()
    parse_qe_data_file_schema(ctrl, out)
    ef = float(ET.parse(out).getroot().find('output/band_structure/fermi_energy').text)
    np.testing.assert_allclose(arry['my_eigsmat'][:, 0, 0], (up - ef) * AU, atol=1e-10)
    np.testing.assert_allclose(arry['my_eigsmat'][:, 0, 1], (up + 0.01 - ef) * AU, atol=1e-10)
    assert attr['two_fermi_energies'] is None
