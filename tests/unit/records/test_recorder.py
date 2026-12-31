"""The run record (``paoflow_outputs.json``): what the recorder writes, and that it changes
nothing else."""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

from PAOFLOW.results import ResultsFolder

pytestmark = pytest.mark.unit

DATA = Path(__file__).resolve().parents[2] / 'data'
SI = DATA / 'silicon' / 'Reference'


def test_output_manifest(tmp_path):
    from PAOFLOW.records.recorder import MANIFEST, write_output_manifest

    out = tmp_path / 'output'
    out.mkdir()
    shutil.copy(SI / 'bands_0.dat', out / 'bands_0.dat')
    attributes = {'opath': str(out), 'Efermi': np.float64(5.26), 'nspin': 1, 'savedir': 'si.save'}
    write_output_manifest(attributes, start_time=0.0)
    write_output_manifest(attributes, start_time=0.0)
    manifest = json.loads((out / MANIFEST).read_text())
    run = manifest['runs'][-1]
    assert len(manifest['runs']) == 2 and run['fermi_energy_dft_ev'] == 5.26
    (entry,) = run['files']
    assert (
        entry.items()
        >= {
            'file': 'bands_0.dat',
            'bytes': os.path.getsize(out / 'bands_0.dat'),
            'kind': 'bands',
            'category': 'Electronic structure',
            'labels': {'spin': '0'},
        }.items()
    )
    assert len(entry['sha256']) == 64 and manifest['manifest'] == 2
    # an absolute save path names the user: only its last name is recorded
    write_output_manifest({**attributes, 'savedir': '/home/someone/si.save'}, start_time=0.0)
    assert json.loads((out / MANIFEST).read_text())['runs'][-1]['savedir'] == 'si.save'
    folder = ResultsFolder(str(out))
    assert folder.load(folder.find('manifest')).table[0]['name'] == 'paoflow'


def _validate(path):
    """Check a run record against the JSON Schema that ships with the package."""
    jsonschema = pytest.importorskip('jsonschema')
    from PAOFLOW.records import recorder

    schema = Path(recorder.__file__).with_name('run_record.schema.json')
    jsonschema.validate(json.loads(Path(path).read_text()), json.loads(schema.read_text()))


def _si_bands(work, outputdir):
    from PAOFLOW.PAOFLOW import PAOFLOW

    paoflow = PAOFLOW(workpath=str(work), savedir='silicon.save', outputdir=outputdir)
    paoflow.read_atomic_proj_QE()
    paoflow.projectability()
    paoflow.pao_hamiltonian()
    paoflow.bands(ibrav=2, nk=20)
    paoflow.pao_eigh()
    paoflow.dos(emin=-12.0, emax=2.0, ne=200)
    paoflow.finish_execution()


def test_the_recorder_does_not_change_the_outputs(tmp_path, monkeypatch):
    """The same run with and without the recorder writes byte-identical files."""
    from PAOFLOW.records import recorder

    shutil.copytree(SI.parent / 'silicon.save', tmp_path / 'silicon.save')
    _si_bands(tmp_path, 'recorded')
    monkeypatch.setattr(recorder, '_record_call', lambda *args: None)
    _si_bands(tmp_path, 'plain')
    recorded = {p.name: p.read_bytes() for p in (tmp_path / 'recorded').iterdir()}
    plain = {p.name: p.read_bytes() for p in (tmp_path / 'plain').iterdir()}
    assert recorded.pop(recorder.MANIFEST) and len(plain) > 5
    assert recorded == plain


def test_plain_function_steps_share_one_entry(tmp_path):
    """The electron-phonon writers and pyskeaf record through one explicit call each."""
    from PAOFLOW.records.recorder import MANIFEST, record_function_call

    shutil.copy(SI / 'dosdk_0.dat', tmp_path / 'dosdk_0.dat')
    os.utime(tmp_path / 'dosdk_0.dat')
    record_function_call(str(tmp_path), 'elphon.write_mobility', {'label': 'n-type'})
    phonons = tmp_path / 'phonon'
    phonons.mkdir()
    (phonons / 'si.dyn1').write_text('dynamical matrix')
    (phonons / 'phonopy.yaml').write_text('phonopy:\n  version: "2.38.1"\n')
    (phonons / 'ph.out').write_text('a log, not hashed')
    record_function_call(
        str(tmp_path), 'elphon.write_eliashberg', {'mu_star': 0.1}, inputs=[str(phonons), None]
    )
    record_function_call(str(tmp_path / 'missing'), 'never raises')
    _validate(tmp_path / MANIFEST)
    (run,) = json.loads((tmp_path / MANIFEST).read_text())['runs']
    assert [call['method'] for call in run['calls']] == [
        'elphon.write_mobility',
        'elphon.write_eliashberg',
    ]
    assert run['status'] == 'finished' and run['files'][0]['kind'] == 'dos'
    assert run['input_versions'] == {'phonopy': '2.38.1'}
    assert sorted(os.path.basename(stamp['file']) for stamp in run['input_files']) == [
        'phonopy.yaml',
        'si.dyn1',
    ]
    assert len(run['files'][0]['sha256']) == 64


# Workflow layers outside the orchestrators: one function per property, called by the drivers.
WORKFLOW_FOLDERS = ('elphon/workflows', 'models/electron_phonon')
# Public functions there that write files and reach no record_function_call, with the reason.
# A new name belongs here only when its files are not results.
UNRECORDED = {
    'quadrupole_inputs': 'writes ph.x inputs and a run script, not results',
    'write_supercell_displacements': 'writes pw.x inputs, not results',
    'write_fd_run_script': 'writes a shell script',
    'write_zg_run_script': 'writes a shell script',
    'plot_thermal_spectral_function': 'a figure of recorded data',
    'plot_thermal_summary': 'a figure of recorded data',
    # gaps, to close: each needs its record_function_call (and catalogue terms where missing)
    'quadrupoles': 'GAP: quadrupole.fmt has no catalogue term yet',
    'band_structure': 'GAP: model workflow, not recorded',
    'phonon_dispersion': 'GAP: model workflow, not recorded',
    'superconductivity': 'GAP: model workflow, not recorded',
    'self_energy': 'GAP: model workflow, not recorded',
    'mobility': 'GAP: model workflow, not recorded',
    'phonon_assisted_absorption': 'GAP: model workflow, not recorded',
}
_WRITE_CALLS = {'savetxt', 'save', 'savez', 'savez_compressed', 'dump', 'savefig', 'to_csv'}
_WRITE_CALLS |= {'write_text', 'write_bytes', 'copy', 'copy2', 'copyfile'}


def _unrecorded_writers(folder: Path) -> set[str]:
    """Public functions of the modules of ``folder`` that write a file, directly or through a
    function of the same folder, and reach no ``record_function_call`` (read from the source)."""
    import ast

    def name(call):
        return call.func.attr if isinstance(call.func, ast.Attribute) else call.func.id

    def writes(call):
        if not isinstance(call.func, (ast.Attribute, ast.Name)):
            return False
        if name(call) == 'open':
            mode = call.args[1] if len(call.args) > 1 else None
            mode = next((k.value for k in call.keywords if k.arg == 'mode'), mode)
            return isinstance(mode, ast.Constant) and bool(set(str(mode.value)) & set('wax'))
        return name(call) in _WRITE_CALLS or name(call).startswith('write_')

    calls, writers = {}, set()
    for module in folder.glob('*.py'):
        for function in ast.parse(module.read_text()).body:
            if isinstance(function, ast.FunctionDef):
                found = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
                calls[function.name] = {
                    name(c) for c in found if isinstance(c.func, (ast.Attribute, ast.Name))
                }
                if any(writes(call) for call in found):
                    writers.add(function.name)

    def reaching(names):  # the functions that call one of ``names``, through any chain
        while True:
            more = {function for function, called in calls.items() if called & names} - names
            if not more:
                return names
            names = names | more

    unrecorded = (writers | reaching(writers)) - reaching({'record_function_call'})
    return {function for function in unrecorded if not function.startswith('_')}


def test_workflow_functions_that_write_files_are_recorded(tmp_path):
    """A workflow function outside the orchestrators that writes files calls
    ``record_function_call``; the exceptions are named in ``UNRECORDED`` with their reason."""
    import PAOFLOW

    source = Path(PAOFLOW.__file__).parent
    found = set().union(*(_unrecorded_writers(source / folder) for folder in WORKFLOW_FOLDERS))
    assert found - set(UNRECORDED) == set(), 'add record_function_call (fair-records skill)'
    assert set(UNRECORDED) - found == set(), 'recorded now: remove from UNRECORDED'
    # the check itself: a writer without the call is found, one with the call is not
    (tmp_path / 'module.py').write_text(
        'def silent(path):\n    _table(path)\n'
        'def recorded(path):\n    _table(path)\n    record_function_call(path, "step")\n'
        'def _table(path):\n    np.savetxt(path, [0.0])\n'
        'def reads(path):\n    return open(path).read()\n'
    )
    assert _unrecorded_writers(tmp_path) == {'silent'}


def test_run_record_follows_the_run(tmp_path, monkeypatch):
    """The record is rewritten after each call of the script: unfinished until
    ``finish_execution``, one entry per run, with the inputs, the calls and no absolute path."""
    from PAOFLOW.PAOFLOW import PAOFLOW
    from PAOFLOW.records.recorder import MANIFEST

    work = tmp_path / 'case'
    shutil.copytree(SI.parent / 'silicon.save', work / 'silicon.save')
    monkeypatch.chdir(work)
    paoflow = PAOFLOW(savedir='silicon.save', outputdir=str(work / 'output'), verbose=False)
    paoflow.read_atomic_proj_QE()
    paoflow.projectability()
    paoflow.pao_hamiltonian()
    paoflow.bands(ibrav=2, nk=20)
    path = work / 'output' / MANIFEST
    _validate(path)
    (run,) = json.loads(path.read_text())['runs']
    assert run['status'] == 'unfinished' and 'finished' not in run
    assert [call['method'] for call in run['calls']] == [
        'PAOFLOW',
        'PAOFLOW.read_atomic_proj_QE',
        'PAOFLOW.projectability',
        'PAOFLOW.pao_hamiltonian',
        'PAOFLOW.bands',
    ]
    assert run['calls'][-1]['arguments']['nk'] == 20 and run['replayable']
    assert run['calls'][0]['arguments']['outputdir'] == 'output'
    assert 'sha256' not in run['files'][0]
    inputs = run['inputs']
    assert inputs['engine'] == 'Quantum ESPRESSO' and inputs['functional'] == 'PBE'
    assert re.fullmatch(r'\d+\.\d+(\.\d+)?', inputs['version'])
    assert np.shape(inputs['cell_bohr']) == (3, 3) and len(inputs['positions_bohr']) == 2
    assert {'silicon.save/data-file-schema.xml', 'silicon.save/atomic_proj.xml'} <= {
        entry['file'] for entry in inputs['files']
    }
    paoflow.finish_execution()
    _validate(path)
    text = path.read_text()
    (done,) = json.loads(text)['runs']
    assert done['run_id'] == run['run_id'] and done['status'] == 'finished'
    assert done['started_utc'].endswith('Z') and done['finished_utc'].endswith('Z')
    assert all(len(entry['sha256']) == 64 for entry in done['files'])
    assert any(axis['unit'] for entry in done['files'] for axis in entry.get('axes', []))
    assert done['infrastructure']['mpi_ranks'] == 1 and done['environment']['numpy']
    assert str(tmp_path) not in text and platform.node() not in text


def test_run_record_arguments_and_failures(tmp_path):
    """Arrays, callables and objects are described, not stored; a call that raises is recorded as
    failed and the exception still reaches the script."""
    from PAOFLOW.records.recorder import MANIFEST, encode_argument, recorded

    assert encode_argument([1, 'a', {'b': 2.0}]) == ([1, 'a', {'b': 2.0}], True)
    encoded, rebuildable = encode_argument(np.zeros((2, 3)))
    assert encoded['array'] == [2, 3] and len(encoded['sha256']) == 64 and not rebuildable
    assert encode_argument(len) == ({'callable': 'builtins.len'}, False)
    assert encode_argument(Path('x'))[0]['object'].endswith('Path')
    assert encode_argument('/nowhere/secret/si.save') == ({'path_outside_folder': 'si.save'}, False)

    class Controller:
        rank = 0
        data_attributes = {'opath': str(tmp_path)}
        data_arrays = {}

    @recorded
    class Driver:
        def __init__(self):
            self.data_controller = Controller()

        def step(self, weights, scale=2.0):
            """Docstring kept."""
            return self.inner(scale)

        def inner(self, scale):
            return scale

        def broken(self):
            raise ValueError('stop')

    driver = Driver()
    assert driver.step(np.ones(3)) == 2.0 and Driver.step.__doc__ == 'Docstring kept.'
    with pytest.raises(ValueError):
        driver.broken()
    (run,) = json.loads((tmp_path / MANIFEST).read_text())['runs']
    assert [(call['method'], call['status']) for call in run['calls']] == [
        ('Driver', 'ok'),
        ('Driver.step', 'ok'),
        ('Driver.broken', 'failed'),
    ]
    assert run['status'] == 'unfinished' and not run['replayable']


def test_output_manifest_records_the_source_commit(monkeypatch, tmp_path):
    """From a git checkout the manifest carries the commit and whether tracked files were modified;
    an installed package (no checkout around it) records the version only."""
    import subprocess

    from PAOFLOW.records import recorder

    package = Path(recorder.__file__).resolve().parents[1]
    revision = recorder.source_revision()
    try:
        top = subprocess.run(['git', '-C', str(package), 'rev-parse', '--show-toplevel'],
                             capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
        in_checkout = (Path(top) / 'src' / 'PAOFLOW').resolve() == package
    except (OSError, subprocess.CalledProcessError):
        in_checkout = False
    if in_checkout:
        assert len(revision['commit']) == 40 and isinstance(revision['modified'], bool)
        out = tmp_path / 'output'
        out.mkdir()
        recorder.write_output_manifest({'opath': str(out)}, start_time=0.0)
        run = json.loads((out / recorder.MANIFEST).read_text())['runs'][-1]
        assert run['paoflow_commit'] == revision['commit']
        assert run['paoflow_tree_modified'] == revision['modified']
    else:
        assert revision is None

    def no_git(*args, **kwargs):
        raise FileNotFoundError('git')

    recorder.source_revision.cache_clear()
    monkeypatch.setattr(recorder.subprocess, 'run', no_git)
    try:
        assert recorder.source_revision() is None
        record = recorder.run_record({}, 0.0, str(tmp_path))
        assert 'paoflow_commit' not in record and record['paoflow']
    finally:
        recorder.source_revision.cache_clear()


def test_frequency_unit_comes_from_the_call(tmp_path):
    """The catalogue cannot know the unit of a phonon frequency axis: the ``units`` argument of
    the call that wrote the file gives it."""
    from PAOFLOW.records.recorder import MANIFEST, recorded

    class Controller:
        rank = 0
        data_attributes = {'opath': str(tmp_path)}
        data_arrays = {}

    @recorded
    class Driver:
        def __init__(self):
            self.data_controller = Controller()

        def phonon_dos(self, units='THz'):
            (tmp_path / 'phonon_dos.dat').write_text('0.0 1.0\n')

    Driver().phonon_dos(units='cm-1')
    (run,) = json.loads((tmp_path / MANIFEST).read_text())['runs']
    (entry,) = [e for e in run['files'] if e['file'] == 'phonon_dos.dat']
    assert entry['kind'] == 'phonon_dos'
    assert entry['axes'][0] == {'quantity': 'Frequency', 'unit': 'cm-1'}


def test_sheet_unit_follows_twoD(tmp_path):
    """``twoD=True`` writes sheet conductivities (e^2/hbar): the record follows the file header."""
    from PAOFLOW.records.recorder import MANIFEST, recorded

    class Controller:
        rank = 0
        data_attributes = {'opath': str(tmp_path)}
        data_arrays = {}

    @recorded
    class Driver:
        def __init__(self):
            self.data_controller = Controller()

        def anomalous_Hall(self, twoD=False):
            (tmp_path / ('ahcEf_%s.dat' % ('xy' if twoD else 'yz'))).write_text('0.0 1.0\n')

    driver = Driver()
    driver.anomalous_Hall()
    driver.anomalous_Hall(twoD=True)
    (run,) = json.loads((tmp_path / MANIFEST).read_text())['runs']
    units = {e['file']: e['axes'][1]['unit'] for e in run['files'] if e['file'].startswith('ahc')}
    assert units == {'ahcEf_yz.dat': 'S/cm', 'ahcEf_xy.dat': 'e^2/hbar, sheet'}


def _approx(expected: dict) -> dict:
    """Floats compared with pytest.approx, other values exactly: pytest 9.2 rejects a dict
    that holds lists."""
    return {k: pytest.approx(v) if isinstance(v, float) else v for k, v in expected.items()}


def test_dft_settings_of_the_save():
    """Cutoffs, threshold, smearing, k mesh (eV) and QE parallel layout and wall time, from the XML."""
    from PAOFLOW.utils.constants import AU
    from PAOFLOW.records.recorder import dft_settings

    xml = Path(__file__).parents[2] / 'data' / 'snte' / 'data-file-schema.xml'
    qe = dft_settings('data-file-schema.xml', xml.read_text())
    assert qe == _approx(
        {
            'ecutwfc_ev': 30.0 * AU,
            'ecutrho_ev': 300.0 * AU,
            'conv_thr_ev': 5e-9 * AU,
            'smearing_type': 'gaussian',
            'smearing_width_ev': 5e-4 * AU,
            'kmesh': [15, 15, 1],
            'kmesh_offset': [0.0, 0.0, 0.0],
            'mpi_ranks': 8,
            'threads_per_rank': 1,
            'wall_seconds': 139.0667879581451,
        }
    )
    vasprun = (
        '<incar>\n <i name="ENCUT">    520.00000000</i>\n'
        ' <i type="int" name="ISMEAR">    -1</i>\n <i name="SIGMA">      0.05000000</i>\n'
        ' <i name="EDIFF">      0.00000100</i>\n</incar>\n<kpoints>\n'
        ' <generation param="Monkhorst-Pack">\n'
        '  <v type="int" name="divisions">       8        8        5 </v>\n'
        '  <v name="usershift">      0.00000000       0.00000000       0.25000000 </v>\n'
        ' </generation>\n</kpoints>\n'
    )
    assert dft_settings('vasprun.xml', vasprun) == _approx(
        {
            'ecutwfc_ev': 520.0,
            'conv_thr_ev': 1e-6,
            'smearing_type': 'fd',
            'smearing_width_ev': 0.05,
            'kmesh': [8, 8, 5],
            'kmesh_offset': [0.5, 0.5, 0.25],
        }
    )
    assert dft_settings('other.xml', vasprun) == {}


def test_a_loaded_file_links_the_run_to_its_parent(tmp_path, monkeypatch):
    """A file read back with restart_load or load_sparse_hamiltonian is hashed as an input, so
    the run that wrote it is found by its sha256."""
    from PAOFLOW.records.recorder import MANIFEST, recorded, sha256_file

    monkeypatch.chdir(tmp_path)
    (tmp_path / 'out').mkdir()
    (tmp_path / 'out' / 'sparse_hamiltonian.npz').write_bytes(b'bonds')
    (tmp_path / 'dump_0.json').write_bytes(b'state')

    class Controller:
        rank = 0
        data_attributes = {'opath': str(tmp_path / 'out')}
        data_arrays = {}

    @recorded
    class Driver:
        def __init__(self):
            self.data_controller = Controller()

        def restart_load(self, fname_prefix='paoflow_dump'):
            pass

        def load_sparse_hamiltonian(self, fname='sparse_hamiltonian.npz'):
            pass

    driver = Driver()
    driver.restart_load('dump')
    driver.load_sparse_hamiltonian()
    (run,) = json.loads((tmp_path / 'out' / MANIFEST).read_text())['runs']
    hashes = {stamp['file']: stamp['sha256'] for stamp in run['input_files']}
    assert hashes == {
        'dump_0.json': sha256_file('dump_0.json'),
        'out/sparse_hamiltonian.npz': sha256_file('out/sparse_hamiltonian.npz'),
    }


@pytest.mark.unit
def test_complete_legacy_run_fills_the_fields_of_older_records(tmp_path: Path) -> None:
    """A record of the older writer (no run_id, status, UTC times) is readable like a new one."""
    from PAOFLOW.records.recorder import complete_legacy_run, run_of_file

    old = {
        'paoflow': '4.0.0',
        'started': '2026-12-19T15:07:46',
        'finished': '2026-12-19T15:08:27',
        'files': [{'file': 'a.dat', 'bytes': 1}],
    }
    run = complete_legacy_run(old)
    assert run['status'] == 'finished'
    assert run['started_utc'].endswith('Z') and run['finished_utc'].endswith('Z')
    assert run['run_id'] == complete_legacy_run(old)['run_id']
    assert complete_legacy_run(run) == run
    (tmp_path / 'paoflow_outputs.json').write_text(json.dumps({'manifest': 1, 'runs': [old]}))
    (tmp_path / 'a.dat').write_text('0')
    found = run_of_file(str(tmp_path), 'a.dat')
    assert found is not None and found[0]['run_id'] == run['run_id']
