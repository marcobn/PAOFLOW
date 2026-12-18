"""The orbital currents and the PDOS partition of the run workflow: questions, main.py, plot.py."""

from __future__ import annotations

import runpy
import shutil
from pathlib import Path

import numpy as np
import pytest

from PAOFLOW.gen import paoflow_driver as pd
from PAOFLOW.gen.questions import WORKFLOWS
from PAOFLOW.gen.questions import orbital_currents as oc
from PAOFLOW.gen.questions.docs import field_doc
from PAOFLOW.gen.questions.model import Context
from PAOFLOW.gen.questions.resolve import resolve_form

pytestmark = pytest.mark.unit

SILICON = Path(__file__).resolve().parents[2] / 'data' / 'silicon'
WINDOW = "p.pao_hamiltonian(filtered_states='window', window_margin=WINDOW_MARGIN)"
SPHERE = "p.orbital_operator(method='sphere', radii=SPHERE_RADII)"
OHC = 'p.orbital_Hall(emin=EMIN, emax=EMAX, o_tensor=[[0, 1, 2]])'


@pytest.fixture
def workdir(tmp_path):
    shutil.copytree(SILICON / 'silicon.save', tmp_path / 'silicon.save')
    shutil.copy(SILICON / 'scf.in', tmp_path / 'scf.in')
    return tmp_path


def _form(workdir, **answers):
    return resolve_form(WORKFLOWS['run'], answers, Context(workdir=str(workdir)))


def _config(workdir, **answers):
    form = _form(workdir, **answers)
    assert form.complete, form.errors
    return form.config


def _keys(form) -> set[str]:
    """Keys of the questions the form shows."""
    return {i['key'] for i in form.to_json()['items'] if i.get('key') and i.get('visible', True)}


def _function(script: str, name: str) -> str:
    lines = script.splitlines()
    start = lines.index(f'def {name}():')
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith(('def ', 'if __name__'))),
        len(lines),
    )
    return '\n'.join(lines[start:end])


def test_defaults_leave_the_driver_as_it_was(workdir):
    cfg = _config(workdir, properties=['dos', 'orbital_Hall'])
    assert cfg['pdos_method'] == 'atomic'
    assert (cfg['orbital_operator'], cfg['filtered_states']) == ('atomic', 'keep')
    assert 'window_margin' not in cfg
    main = pd.build_run_script(cfg)
    compile(main, 'main.py', 'exec')
    run = _function(main, 'run_properties')
    assert '    p.pao_hamiltonian()' in run and OHC in run
    assert '    p.dos(do_dos=True, do_pdos=DO_PDOS, emin=EMIN, emax=EMAX, ne=NE)' in run
    for absent in ('orbital_operator', 'pdos_method', 'SPHERE_RADII', 'WINDOW_MARGIN',
                   'run_orbital_currents'):  # fmt: skip
        assert absent not in main, absent


def test_questions_follow_the_properties(workdir):
    assert not {'pdos_method', 'orbital_operator', 'filtered_states'} & _keys(
        _form(workdir, properties=['bands'])
    )
    assert 'pdos_method' in _keys(_form(workdir, properties=['dos']))
    assert 'pdos_method' not in _keys(_form(workdir, properties=['dos'], do_pdos=False))
    keys = _keys(_form(workdir, properties=['linear_response'], lr_observable='orbital_density'))
    assert {'orbital_operator', 'filtered_states'} <= keys and 'window_margin' not in keys
    assert 'orbital_operator' not in _keys(
        _form(workdir, properties=['linear_response'], lr_observable='charge_current')
    )
    keys = _keys(_form(workdir, properties=['orbital_Hall'], filtered_states='window'))
    assert 'window_margin' in keys
    for key in ('pdos_method', 'orbital_operator', 'filtered_states', 'window_margin'):
        question = next(q for q in WORKFLOWS['run'].questions() if q.key == key)
        assert question.level == 'advanced' and question.cli
        assert field_doc(question.doc) is not None, question.doc


def test_sphere_obstacles(workdir, monkeypatch):
    assert oc.sphere_obstacle(None, False, 'internal') is None
    assert 'internal projections' in oc.sphere_obstacle(None, False, 'projwfc')
    assert 'ultrasoft' in oc.sphere_obstacle({'ultrasoft': True}, False, 'internal')
    assert oc.sphere_obstacle({'paw': True}, False, 'internal') is None
    assert 'spin-orbit' in oc.sphere_obstacle({'paw': True}, True, 'internal')
    # the questions disappear with an ultrasoft save
    monkeypatch.setattr(oc, 'save_summary', lambda answers, context: {'ultrasoft': True})
    keys = _keys(_form(workdir, properties=['dos', 'orbital_Hall']))
    assert not {'pdos_method', 'orbital_operator'} & keys and 'filtered_states' in keys
    cfg = _config(workdir, properties=['dos', 'orbital_Hall'])
    assert cfg['pdos_method'] == 'atomic' and cfg['orbital_operator'] == 'atomic'


def test_window_in_the_standard_run(workdir):
    cfg = _config(workdir, properties=['bands', 'orbital_Hall'], filtered_states='window',
                  window_margin=0.5)  # fmt: skip
    assert cfg['window_margin'] == 0.5 and not oc.separate_run(cfg)
    main = pd.build_run_script(cfg)
    compile(main, 'main.py', 'exec')
    assert 'WINDOW_MARGIN = 0.5' in main
    run = _function(main, 'run_properties')
    assert WINDOW in run and OHC in run
    assert 'run_orbital_currents' not in main


def test_window_with_geometric_responses_runs_apart(workdir):
    form = _form(workdir, properties=['spin_Hall', 'orbital_Hall', 'anomalous_Hall'],
                 filtered_states='window')  # fmt: skip
    notes = [i.get('text', '') for i in form.to_json()['items'] if i.get('type') == 'note']
    assert any('run_orbital_currents()' in text and 'spin_Hall, anomalous_Hall' in text
               for text in notes)  # fmt: skip
    cfg = form.config
    assert oc.separate_run(cfg)
    main = pd.build_run_script(cfg)
    compile(main, 'main.py', 'exec')
    standard = _function(main, 'run_properties')
    orbital = _function(main, 'run_orbital_currents')
    assert '    p.pao_hamiltonian()' in standard and WINDOW not in standard
    assert 'p.spin_Hall(' in standard and 'p.anomalous_Hall(' in standard
    assert OHC not in standard and OHC in orbital and WINDOW in orbital
    assert 'p.spin_Hall(' not in orbital
    driver = _function(main, 'main')
    assert driver.index('run_properties()') < driver.index('run_orbital_currents()')


def test_orbital_kubo_runs_apart_from_a_spin_hall_run(workdir):
    cfg = _config(workdir, properties=['spin_Hall', 'linear_response'], spin_orbit=True,
                  lr_observable='orbital_current', filtered_states='window',
                  orbital_operator='sphere')  # fmt: skip
    main = pd.build_run_script(cfg)
    compile(main, 'main.py', 'exec')
    standard = _function(main, 'run_properties')
    orbital = _function(main, 'run_orbital_currents')
    assert 'kubo_response' not in standard and SPHERE not in standard
    assert orbital.index(SPHERE) < orbital.index("observable='orbital_current'")
    assert 'SPHERE_RADII = None' in main


def test_sphere_operator_before_the_orbital_currents(workdir):
    cfg = _config(workdir, properties=['dos', 'orbital_Hall'], orbital_operator='sphere')
    main = pd.build_run_script(cfg)
    compile(main, 'main.py', 'exec')
    run = _function(main, 'run_properties')
    assert run.index('p.adaptive_smearing()') < run.index(SPHERE) < run.index(OHC)
    assert run.index(SPHERE) < run.index('p.dos(')


def test_sparse_and_hamiltonian_changes(workdir):
    cfg = _config(workdir, properties=['spin_Hall', 'orbital_Hall', 'hamiltonian_changes',
                  'sparse'], adhoc_soc=[('Si', 0.0, 0.1)], filtered_states='window',
                  orbital_operator='sphere')  # fmt: skip
    main = pd.build_run_script(cfg)
    compile(main, 'main.py', 'exec')
    orbital = _function(main, 'run_orbital_currents')
    assert 'sparse=True,' in orbital and '    with p.sparse.fused():' in orbital
    assert orbital.index(WINDOW) < orbital.index('modify_hamiltonian(p)')
    assert "p.orbital_operator(method='sphere', radii=SPHERE_RADII, adhoc_SO=bool(ADHOC_SOC))" in (
        orbital
    )
    # the operator is not a mesh property: it stays out of the fused block
    fused = orbital.index('with p.sparse.fused():')
    assert orbital.index('p.orbital_operator(') < fused < orbital.index(OHC)


def test_doubling_refuses_the_sphere_routes(workdir):
    form = _form(workdir, properties=['dos', 'hamiltonian_changes'], pdos_method='sphere',
                 doubling='1 0 0')  # fmt: skip
    assert 'DFT cell' in form.errors.get('doubling', '')
    form = _form(workdir, properties=['orbital_Hall', 'hamiltonian_changes'],
                 orbital_operator='sphere', doubling='0 0 1')  # fmt: skip
    assert 'sphere orbital operator' in form.errors.get('doubling', '')
    assert _form(workdir, properties=['dos', 'hamiltonian_changes'], doubling='1 0 0').complete


@pytest.mark.parametrize(
    ('method', 'calls'),
    [
        ('atomic', ['p.dos(do_dos=True, do_pdos=DO_PDOS, emin=EMIN, emax=EMAX, ne=NE)']),
        ('sphere', ["p.dos(do_dos=True, do_pdos=DO_PDOS, emin=EMIN, emax=EMAX, ne=NE, "
                    "pdos_method='sphere', radii=SPHERE_RADII)"]),
        ('both', ['p.dos(do_dos=True, do_pdos=DO_PDOS, emin=EMIN, emax=EMAX, ne=NE)',
                  "p.dos(do_dos=False, do_pdos=DO_PDOS, emin=EMIN, emax=EMAX, ne=NE, "
                  "pdos_method='sphere', radii=SPHERE_RADII)"]),
    ],
)  # fmt: skip
def test_pdos_partition_calls(workdir, method, calls):
    cfg = _config(workdir, properties=['dos'], pdos_method=method)
    main = pd.build_run_script(cfg)
    compile(main, 'main.py', 'exec')
    found = [line.strip() for line in main.splitlines() if line.strip().startswith('p.dos(')]
    assert found == calls
    assert ('SPHERE_RADII = None' in main) == (method != 'atomic')


def _write(path: Path, energy: np.ndarray, values: np.ndarray) -> None:
    np.savetxt(path, np.column_stack([energy, values]))


def test_plot_groups_the_atomic_and_sphere_pdos(workdir, tmp_path, monkeypatch):
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    cfg = _config(workdir, properties=['dos'], pdos_method='both')
    plot = pd.build_plot_script(cfg)
    compile(plot, 'plot.py', 'exec')
    assert plot.count('_pdos_groups(') == 3  # the helper and the two panels
    output = tmp_path / cfg['outputdir']
    output.mkdir()
    energy = np.linspace(-8.0, 4.0, 61)
    bump = np.exp(-((energy + 2.0) ** 2))
    for atom in ('Si1', 'Si2'):
        _write(output / f'{atom}_3s_pdosdk_0.dat', energy, bump)
        for m in ('x', 'y', 'z'):
            _write(output / f'{atom}_3p{m}_pdosdk_0.dat', energy, 0.5 * bump)
        for l, weight in (('s', 1.0), ('p', 0.8), ('d', 0.1), ('f', 0.001)):
            _write(output / f'{atom}_{l}_sphere_pdosdk_0.dat', energy, weight * bump)
    _write(output / 'interstitial_sphere_pdosdk_0.dat', energy, 2.0 * bump)
    for name in ('pdosdk_sum_0.dat', 'sphere_pdosdk_sum_0.dat', 'dosdk_0.dat'):
        _write(output / name, energy, 9.0 * bump)
    (tmp_path / 'plot.py').write_text(plot)
    namespace = runpy.run_path(str(tmp_path / 'plot.py'), run_name='plot_under_test')

    files, labels, groups, y_lim = namespace['_pdos_groups']('atomic')
    assert labels == ['Si1 3p', 'Si1 3s', 'Si2 3p', 'Si2 3s']
    assert [len(group) for group in groups] == [3, 1, 3, 1] and len(files) == 8
    assert y_lim == pytest.approx((0.0, 1.1 * 1.5))
    files, labels, groups, _ = namespace['_pdos_groups']('sphere')
    # f is below 2% of the largest channel (the interstitial)
    assert labels == ['Si1 d', 'Si1 p', 'Si1 s', 'Si2 d', 'Si2 p', 'Si2 s', 'interstitial']

    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, 'show', lambda: None)
    namespace['plot_density_of_states']()
    titles = [figure.texts[0].get_text() if figure.texts else figure.axes[0].get_title()
              for figure in map(plt.figure, plt.get_fignums())]  # fmt: skip
    assert any('atomic spheres' in title for title in titles)
    plt.close('all')
