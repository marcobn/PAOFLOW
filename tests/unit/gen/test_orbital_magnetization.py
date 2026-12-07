"""The orbital-magnetization property of the run workflow: menu, questions, main.py and plot.py."""

from __future__ import annotations

import runpy
import shutil
from pathlib import Path

import pytest

from PAOFLOW.gen import paoflow_driver as pd
from PAOFLOW.gen.questions import WORKFLOWS
from PAOFLOW.gen.questions.model import Context
from PAOFLOW.gen.questions.orbital_magnetization import optional_radius, save_warning
from PAOFLOW.gen.questions.resolve import resolve_form
from PAOFLOW.gen.system_summary import read_save_summary

pytestmark = pytest.mark.unit

SILICON = Path(__file__).resolve().parents[2] / 'data' / 'silicon'
FIXTURES = Path(__file__).resolve().parents[2] / 'data' / 'orbital_magnetization'
CALL = 'p.orbital_magnetization('
NO_DIPOLES = 'p.gradient_and_momenta(position_dipoles=False)'


@pytest.fixture
def workdir(tmp_path):
    shutil.copytree(SILICON / 'silicon.save', tmp_path / 'silicon.save')
    shutil.copy(SILICON / 'scf.in', tmp_path / 'scf.in')
    return tmp_path


def _config(workdir, **answers):
    form = resolve_form(WORKFLOWS['run'], answers, Context(workdir=str(workdir)))
    assert form.complete, form.errors
    return form.config


def _function(script: str, name: str) -> str:
    """Source of one top-level function of a generated script."""
    lines = script.splitlines()
    start = lines.index(f'def {name}():')
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith(('def ', 'if __name__'))),
        len(lines),
    )
    return '\n'.join(lines[start:end])


def test_menu_entry_and_window():
    keys = [key for key, _ in pd.PROPERTY_MENU]
    assert keys[-1] == 'orbital_magnetization' and len(keys) == 25
    assert 'orbital_magnetization' in pd.ENERGY_WINDOW_PROPERTIES


def test_alone_runs_in_the_standard_run_without_dipoles(workdir):
    cfg = _config(workdir, properties=['orbital_magnetization'])
    # the window of orbital_magnetization when no other property reads EMIN..EMAX
    assert (cfg['emin'], cfg['emax'], cfg['ne']) == (-1.0, 1.0, 201)
    assert cfg['om_method'] == 'modern' and cfg['om_temperature'] == 0.0
    assert cfg['om_sphere_radius'] is None and cfg['om_inter_site'] is False
    main = pd.build_run_script(cfg)
    compile(main, 'main.py', 'exec')
    run = _function(main, 'run_properties')
    assert NO_DIPOLES in run and CALL in run
    assert run.index(NO_DIPOLES) < run.index(CALL)
    assert 'def run_orbital_magnetization' not in main
    for line in ("OM_METHOD = 'modern'", 'OM_TEMPERATURE = 0.0', 'OM_SPHERE_RADIUS = None',
                 'OM_INTER_SITE = False'):  # fmt: skip
        assert line in main, line


def test_window_defaults_stay_with_other_properties(workdir):
    cfg = _config(workdir, properties=['dos', 'orbital_magnetization'])
    assert (cfg['emin'], cfg['emax'], cfg['ne']) == (-8.0, 4.0, 1000)
    # the DOS reads no interband velocity: one run, the gradients without dipoles
    main = pd.build_run_script(cfg)
    assert NO_DIPOLES in _function(main, 'run_properties')
    assert 'def run_orbital_magnetization' not in main


@pytest.mark.parametrize('other', ['orbital_Hall', 'anomalous_Hall', 'transport'])
def test_velocity_properties_move_it_to_its_own_instance(workdir, other):
    cfg = _config(workdir, properties=[other, 'orbital_magnetization'])
    main = pd.build_run_script(cfg)
    compile(main, 'main.py', 'exec')
    run = _function(main, 'run_properties')
    assert CALL not in run and 'position_dipoles=False' not in run
    separate = _function(main, 'run_orbital_magnetization')
    assert NO_DIPOLES in separate and CALL in separate
    assert separate.index('p.pao_eigh()') < separate.index(NO_DIPOLES) < separate.index(CALL)
    body = _function(main, 'main')
    assert body.index('run_properties()') < body.index('run_orbital_magnetization()')


def test_aca_needs_no_gradient_change(workdir):
    cfg = _config(workdir, properties=['orbital_Hall', 'orbital_magnetization'], om_method='aca')
    main = pd.build_run_script(cfg)
    run = _function(main, 'run_properties')
    assert CALL in run and 'p.gradient_and_momenta()' in run
    assert 'def run_orbital_magnetization' not in main


def test_atom_centred_options(workdir):
    cfg = _config(
        workdir, properties=['orbital_magnetization'], om_method='aca', om_sphere_radius='2.2',
        om_temperature=300.0,
    )  # fmt: skip
    assert cfg['om_sphere_radius'] == 2.2 and cfg['om_temperature'] == 300.0
    assert 'OM_SPHERE_RADIUS = 2.2' in pd.build_run_script(cfg)
    cfg = _config(workdir, properties=['orbital_magnetization'], om_inter_site=True)
    assert cfg['om_inter_site'] is True and 'OM_INTER_SITE = True' in pd.build_run_script(cfg)
    # the itinerant part alone keeps neither
    cfg = _config(
        workdir, properties=['orbital_magnetization'], om_method='itinerant', om_inter_site=True
    )
    assert cfg['om_sphere_radius'] is None and cfg['om_inter_site'] is False


def test_projwfc_and_sparse_keep_the_itinerant_part(workdir):
    for answers in ({'projector': 'projwfc'}, {}):
        props = ['spin_Hall', 'orbital_magnetization'] + ([] if answers else ['sparse'])
        cfg = _config(workdir, properties=props, **answers)
        assert cfg['om_method'] == 'itinerant'
    # projwfc: the default velocity has no dipoles, so one run serves both properties
    cfg = _config(workdir, properties=['spin_Hall', 'orbital_magnetization'], projector='projwfc')
    main = pd.build_run_script(cfg)
    assert 'def run_orbital_magnetization' not in main
    assert NO_DIPOLES in _function(main, 'run_properties')


def test_optional_radius():
    assert optional_radius('') is None and optional_radius(' 2.5 ') == 2.5
    for text in ('x', '0', '-1'):
        with pytest.raises(ValueError):
            optional_radius(text)


def test_save_warnings(workdir):
    summary = read_save_summary(str(workdir / 'silicon.save'))
    assert summary['magnetic'] is False
    assert 'spin-degenerate' in save_warning(summary)
    assert save_warning(None) is None
    base = {'lsda': False, 'noncolin': True, 'spinorbit': True, 'magnetic': True}
    assert save_warning(base) is None
    assert 'non-magnetic' in save_warning({**base, 'magnetic': False})
    collinear = {'lsda': True, 'noncolin': False, 'spinorbit': False, 'magnetic': True}
    assert 'no spin-orbit' in save_warning(collinear)


def test_warning_note_in_the_form(workdir):
    form = resolve_form(
        WORKFLOWS['run'], {'properties': ['orbital_magnetization']}, Context(workdir=str(workdir))
    )
    texts = [item.get('text', '') for item in form.to_json()['items'] if item.get('type') == 'note']
    assert any('time-reversal symmetry' in text for text in texts)


def test_plot_script_draws_mz(workdir, tmp_path, monkeypatch):
    matplotlib = pytest.importorskip('matplotlib')
    matplotlib.use('Agg')
    cfg = _config(workdir, properties=['orbital_magnetization'])
    plot = pd.build_plot_script(cfg)
    compile(plot, 'plot.py', 'exec')
    assert 'def plot_orbital_magnetization()' in plot
    assert "('Orbital magnetization M_z', plot_orbital_magnetization)" in plot
    # plot.py reads OUTPUTDIR next to itself
    output = tmp_path / cfg['outputdir']
    output.mkdir()
    shutil.copy(FIXTURES / 'orbital_magnetization.dat', output / 'orbital_magnetization.dat')
    (tmp_path / 'plot.py').write_text(plot)
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, 'show', lambda: None)
    namespace = runpy.run_path(str(tmp_path / 'plot.py'), run_name='plot_under_test')
    namespace['plot_orbital_magnetization']()
    lines = plt.gcf().axes[0].get_lines()
    labels = [line.get_label() for line in lines if not line.get_label().startswith('_')]
    assert labels[0] == 'total M' and len(labels) == 4  # 'modern': every part but inter-site
    plt.close('all')
