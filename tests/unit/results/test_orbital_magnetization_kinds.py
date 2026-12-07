"""Result kinds of the orbital magnetization (``orbital_magnetization.dat`` and its shells).

The fixtures are bcc Fe outputs of a generated ``main.py`` (``tests/data/orbital_magnetization``).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from PAOFLOW.results import discover, load
from PAOFLOW.results.discovery import match_file

pytestmark = pytest.mark.unit

FIXTURES = Path(__file__).resolve().parents[2] / 'data' / 'orbital_magnetization'


@pytest.fixture
def folder(tmp_path):
    for path in FIXTURES.glob('*.dat'):
        shutil.copy(path, tmp_path / path.name)
    # a table with the same kind of name but no header of the writer stays a generic table
    np.savetxt(tmp_path / 'om_other.dat', np.ones((3, 4)), header='x  a  b  c')
    return tmp_path


def _refs(folder) -> dict:
    return {Path(ref.files[0]).name: ref for ref in discover(str(folder))}


def test_default_names_match_by_name():
    kind, groups = match_file('orbital_magnetization.dat', '.')
    assert kind.name == 'orbital_magnetization' and groups['name'] == ''
    kind, groups = match_file('om_modern_aca_shells.dat', '.')
    assert kind.name == 'orbital_magnetization_shells' and groups['name'] == 'om_modern'
    assert match_file('om_modern.dat', '.')[0].name == 'table'  # the header decides


def test_discovery_titles_and_header_recognition(folder):
    refs = _refs(folder)
    assert refs['orbital_magnetization.dat'].kind == 'orbital_magnetization'
    assert refs['orbital_magnetization.dat'].title == 'Orbital magnetization'
    assert refs['orbital_magnetization.dat'].category == 'Electronic structure'
    assert refs['om_lowdin.dat'].kind == 'orbital_magnetization'  # custom name, by its header
    assert refs['om_lowdin.dat'].title == 'Orbital magnetization (om_lowdin)'
    shells = refs['orbital_magnetization_aca_shells.dat']
    assert shells.kind == 'orbital_magnetization_shells'
    assert shells.title == 'Atom-centred orbital moment by shell'
    assert (
        refs['om_lowdin_aca_shells.dat'].title == 'Atom-centred orbital moment by shell (om_lowdin)'
    )
    assert refs['om_other.dat'].kind == 'table'


def test_mz_first_with_the_parts(folder):
    ref = _refs(folder)['orbital_magnetization.dat']
    data = np.loadtxt(folder / 'orbital_magnetization.dat')
    dataset = load(ref, str(folder), {})
    assert dataset.x_label == 'μ − E_F (eV)' and dataset.zero == 'x'
    assert dataset.y_label == 'Orbital magnetization M, z (μB/cell)'
    assert [s.name for s in dataset.series] == ['M z']
    np.testing.assert_allclose(dataset.series[0].x, data[:, 0])
    np.testing.assert_allclose(dataset.series[0].y, data[:, 3])
    choices = dataset.options['quantity']['choices']
    assert choices[:2] == ['Orbital magnetization M, z', 'M_z and its parts']
    assert len(choices) == 13 and not any('Inter-site' in c for c in choices)  # 12 y columns
    parts = load(ref, str(folder), {'quantity': 'M_z and its parts'})
    assert [s.name for s in parts.series] == ['M z', 'ACA z', 'Σ f m z', 'Σ w Ω z']
    # 'modern': the total is the sum of its parts
    np.testing.assert_allclose(parts.series[0].y, sum(s.y for s in parts.series[1:]), atol=1e-10)
    berry_x = load(ref, str(folder), {'quantity': 'Berry term Σ w Ω, x'})
    np.testing.assert_allclose(berry_x.series[0].y, data[:, 10])


def test_inter_site_columns(folder):
    ref = _refs(folder)['om_lowdin.dat']
    dataset = load(ref, str(folder), {'quantity': 'M_z and its parts'})
    names = [s.name for s in dataset.series]
    assert names == ['M z', 'ACA z', 'Σ f m z', 'Σ w Ω z', 'inter-site z']
    total, *parts = (s.y for s in dataset.series)
    np.testing.assert_allclose(total, sum(parts), atol=1e-10)
    assert len(dataset.options['quantity']['choices']) == 16


def test_shell_curves_named_from_the_header(folder):
    ref = _refs(folder)['orbital_magnetization_aca_shells.dat']
    dataset = load(ref, str(folder), {})
    assert dataset.options['quantity']['choices'] == ['z component', 'x component', 'y component']
    names = [s.name for s in dataset.series]
    assert names[0] == 'Fe1:3S z' and 'Fe1:3D z' in names and names[-1] == 'Fe1 z'
    assert dataset.y_label == 'z component (μB/cell)'
    x = load(ref, str(folder), {'quantity': 'x component'})
    assert [s.name for s in x.series][-1] == 'Fe1 x'
    # the atom's whole on-site block is the atom-centred part of orbital_magnetization.dat
    m = np.loadtxt(folder / 'orbital_magnetization.dat')
    np.testing.assert_allclose(dataset.series[-1].y, m[:, 6], atol=1e-10)
