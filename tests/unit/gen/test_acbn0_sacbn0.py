"""The sACBN0 presets of the ACBN0 workflow: questions, main.acbn0.py, plot.acbn0.py and the run plan."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from PAOFLOW.gen import outputs
from PAOFLOW.gen import paoflow_driver as pd
from PAOFLOW.gen.questions import WORKFLOWS
from PAOFLOW.gen.questions import acbn0 as qa
from PAOFLOW.gen.questions.docs import question_doc
from PAOFLOW.gen.questions.model import Context
from PAOFLOW.gen.questions.resolve import resolve_form

pytestmark = pytest.mark.unit

SILICON = Path(__file__).resolve().parents[2] / 'data' / 'silicon'


@pytest.fixture
def workdir(tmp_path):
    shutil.copytree(SILICON / 'silicon.save', tmp_path / 'silicon.save')
    shutil.copy(SILICON / 'scf.in', tmp_path / 'scf.in')
    return tmp_path


def _form(workdir, **answers):
    return resolve_form(WORKFLOWS['acbn0'], answers, Context(workdir=str(workdir)))


def _config(workdir, **answers):
    form = _form(workdir, **answers)
    assert form.complete, form.errors
    return form.config


def _keys(form) -> set[str]:
    return {i['key'] for i in form.to_json()['items'] if i.get('key') and i.get('visible', True)}


def _notes(form) -> str:
    return '\n'.join(str(i.get('text', '')) for i in form.to_json()['items'] if not i.get('key'))


def test_default_is_acbn0_and_the_script_has_no_sacbn0(workdir):
    cfg = _config(workdir, hubbard=[['Si-3p', '0.5']])
    assert cfg['sacbn0'] == 'acbn0' and 'sacbn0_options' not in cfg
    main = pd.build_acbn0_script(cfg)
    compile(main, 'main.acbn0.py', 'exec')
    assert 'SACBN0' not in main and 'bond_acbn0' not in main
    without = dict(cfg)
    del without['sacbn0']
    assert pd.build_acbn0_script(without) == main


def test_metals_preset_passes_the_rpa_options_to_acbn0(workdir):
    cfg = _config(workdir, sacbn0='metals', hubbard=[['Cu-3d', '2.0']])
    assert cfg['sacbn0_options'] == {
        'mapping': 'self_free',
        'screening': 'rpa',
        'rpa_local_fields': True,
        'rpa_matrix_elements': 'exact',
    }
    main = pd.build_acbn0_script(cfg)
    compile(main, 'main.acbn0.py', 'exec')
    assert "    mapping='self_free'," in main and "    screening='rpa'," in main
    assert '        **SACBN0,' in main and 'USE_LOCAL_BASIS = True' in main


def test_selective_preset_screens_the_d_shells_by_default(workdir):
    cfg = _config(workdir, sacbn0='selective', hubbard=[['Zn-3d', '2'], ['O-2p', '1']])
    options = cfg['sacbn0_options']
    assert options['screened_shells'] == ['Zn-3d'] and options['screening_constraint'] == 'screened'
    main = pd.build_acbn0_script(cfg)
    assert (
        "    screened_shells=['Zn-3d']," in main and "    screening_constraint='screened'," in main
    )


def test_screened_shells_must_be_hubbard_manifolds(workdir):
    form = _form(workdir, sacbn0='selective', hubbard=[['Zn-3d', '2']], screened_shells='Ga-3d')
    assert not form.complete and 'screened_shells' in form.errors


def test_rpa_tuning_is_kept_only_when_changed(workdir):
    cfg = _config(workdir, sacbn0='metals', hubbard=[['Cu-3d', '2']], rpa_qstep=1, rpa_qmax=8.0)
    assert cfg['sacbn0_options']['rpa_qstep'] == 1 and cfg['sacbn0_options']['rpa_qmax'] == 8.0


def test_custom_preset_without_rpa(workdir):
    cfg = _config(workdir, sacbn0='custom', screening='lindhard', hubbard=[['Ni-3d', '2']])
    assert cfg['sacbn0_options'] == {'mapping': 'self_free', 'screening': 'lindhard'}
    form = _form(workdir, sacbn0='custom', screening='lindhard', hubbard=[['Ni-3d', '2']])
    assert not {'rpa_local_fields', 'rpa_qstep'} & _keys(form)
    assert {'mapping', 'screening', 'screening_constraint', 'hubbard_J'} <= _keys(form)


def test_custom_bare_published_is_plain_acbn0_options(workdir):
    cfg = _config(
        workdir, sacbn0='custom', screening='none', mapping='published', hubbard=[['Ni-3d', '2']]
    )
    assert cfg['sacbn0_options'] == {}
    assert 'SACBN0' not in pd.build_acbn0_script(cfg)


def test_sacbn0_needs_the_internal_projector(workdir):
    form = _form(workdir, sacbn0='metals', projector='projwfc', hubbard=[['Cu-3d', '2']])
    assert 'switching the projector to internal' in _notes(form)
    assert form.config['projector'] == 'internal'


def test_no_sacbn0_with_intersite_v(workdir):
    form = _form(workdir, use_intersite_v=True, sacbn0='metals', hubbard=[['Cu-3d', '2']])
    assert 'sacbn0' not in _keys(form)
    assert form.config['sacbn0'] == 'acbn0' and 'sacbn0_options' not in form.config


def test_bond_preset_runs_paoflow_alone(workdir):
    form = _form(workdir, sacbn0='bond', bond_eps_start='11.9', bond_floor='0.1')
    assert form.complete, form.errors
    assert {'bond_nfft', 'bond_eps_start', 'bond_tol', 'bond_floor', 'nk'} <= _keys(form)
    assert not {'hubbard', 'projection', 'conv_thr', 'gaussian_threshold'} & _keys(form)
    cfg = form.config
    assert (cfg['bond_eps_start'], cfg['bond_floor'], cfg['bond_nfft']) == (11.9, 0.1, 24)
    main = pd.build_acbn0_script(cfg)
    compile(main, 'main.acbn0.py', 'exec')
    assert 'EPS_START = 11.9' in main and 'FLOOR = 0.1' in main and 'p.bond_acbn0(' in main
    assert "SAVEDIR = 'silicon.save'" in main and 'IBRAV = 2' in main
    assert 'ACBN0(' not in main and 'MPI_QE' not in main
    plot = pd.build_acbn0_plot_script(cfg)
    compile(plot, 'plot.acbn0.py', 'exec')
    assert 'def plot_bond_u():' in plot
    steps = outputs.run_plan('acbn0', cfg)
    assert steps[0].label.startswith('sACBN0 bond U') and not steps[0].qe_launch


def test_bond_preset_blank_answers_are_none(workdir):
    cfg = _config(workdir, sacbn0='bond')
    assert cfg['bond_eps_start'] is None and cfg['bond_floor'] is None
    main = pd.build_acbn0_script(cfg)
    assert 'EPS_START = None' in main and 'FLOOR = None' in main


def test_bond_note_on_a_save_that_cannot_carry_it(workdir, monkeypatch):
    assert qa._bond_save_problem({'savedir': 'silicon.save'}, Context(workdir=str(workdir))) is None
    summary = {'nat': 4, 'kgrid': [8, 8, 6], 'kshift': [1, 1, 1], 'lsda': False, 'noncolin': False}
    monkeypatch.setattr(qa, 'save_summary', lambda a, c: summary)
    problem = qa._bond_save_problem({}, Context(workdir=str(workdir)))
    assert '4 atoms' in problem and 'unshifted' in problem
    form = _form(workdir, sacbn0='bond')
    assert 'cannot carry the bond U' in _notes(form)


def test_rpa_note_on_a_shifted_template(workdir):
    context = Context(workdir=str(workdir))
    answers = {'prefix': 'silicon', 'sacbn0': 'metals'}
    assert qa._rpa_template_problem(answers, context) is None  # no silicon.scf.in
    shutil.copy(SILICON / 'scf.in', workdir / 'silicon.scf.in')  # 4 4 4 1 1 1
    assert 'shifted' in qa._rpa_template_problem(answers, context)
    text = (SILICON / 'scf.in').read_text().replace('4 4 4 1 1 1', '4 4 4 0 0 0')
    (workdir / 'silicon.nscf.in').write_text(text)
    assert qa._rpa_template_problem(answers, context) is None  # the nscf template wins


def test_every_new_question_has_its_documentation():
    for question in WORKFLOWS['acbn0'].questions():
        if question.doc:
            assert question_doc('acbn0', question.key, question.doc), question.key


def test_options_follow_the_acbn0_signature():
    import inspect

    from PAOFLOW.ACBN0 import ACBN0

    params = inspect.signature(ACBN0.__init__).parameters
    options = qa.sacbn0_options(
        'custom',
        {'screening': 'rpa', 'mapping': 'self_free', 'hubbard_J': True, 'screening_smearing': 0.2,
         'rpa_qstep': 1, 'rpa_qmax': 7.0, 'rpa_intraband': 'rpa', 'rpa_local_fields': True,
         'rpa_matrix_elements': 'exact', 'screened_shells': ['Zn-3d'], 'screening_constraint': 'screened'},
    )  # fmt: skip
    assert set(options) <= set(params)
    assert list(options) == [p for p in params if p in options]  # signature order
