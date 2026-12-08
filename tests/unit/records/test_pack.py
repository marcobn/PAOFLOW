"""``paoflow-pack`` and ``paoflow-unpack``: a run of the Si fixture packed, opened and checked."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from PAOFLOW.gen.cases import load_case
from PAOFLOW.records.pack import (
    CRATE,
    author_text,
    main_pack,
    main_unpack,
    pack,
    parse_author,
    parse_doi,
    unpack,
)

pytestmark = pytest.mark.unit

SAVE = Path(__file__).parents[2] / 'data' / 'silicon' / 'silicon.save'


@pytest.fixture
def calculation(tmp_path, monkeypatch):
    """A folder with a DFT save, a driver script and the outputs of one run of it."""
    from PAOFLOW.PAOFLOW import PAOFLOW

    work = tmp_path / 'si_bands'
    work.mkdir()
    shutil.copytree(SAVE, work / 'silicon.save')
    (work / 'silicon.save' / 'wfc1.dat').write_bytes(b'wavefunctions')
    (work / 'main.py').write_text('# the driver\n')
    (work / 'scf.in').write_text('&control\n/\n')
    (work / 'slurm-1.out').write_text('a log with the name of the cluster')
    monkeypatch.chdir(work)
    monkeypatch.setattr(sys, 'argv', ['main.py'])
    paoflow = PAOFLOW(savedir='silicon.save', outputdir='output', verbose=False)
    paoflow.read_atomic_proj_QE()
    paoflow.projectability()
    paoflow.pao_hamiltonian()
    paoflow.bands(ibrav=2, nk=20)
    paoflow.finish_execution()
    return work


# What names a machine, a person or a job, as a run under a scheduler sees it.
IDENTIFYING = {
    'HOSTNAME': 'zq-host-zq',
    'USER': 'zq-user-zq',
    'LOGNAME': 'zq-user-zq',
    'SLURM_JOB_ID': '9876501234',
    'SLURM_JOB_NAME': 'zq-jobname-zq',
    'SLURM_JOB_PARTITION': 'zq-partition-zq',
    'SLURM_CLUSTER_NAME': 'zq-cluster-zq',
    'SLURM_SUBMIT_HOST': 'zq-login-zq',
    'SLURM_JOB_NODELIST': 'zq-node[01-02]',
    'SLURM_JOB_ACCOUNT': 'zq-account-zq',
    'SLURM_NTASKS': '4',  # read by the record (cores): the scheduler branch runs
    'PBS_JOBID': '5550123987.zq-server-zq',
    'PBS_JOBNAME': 'zq-pbsname-zq',
    'PBS_QUEUE': 'zq-queue-zq',
    'PBS_O_HOST': 'zq-pbshost-zq',
}


@pytest.fixture
def scheduler(monkeypatch):
    """The environment of a scheduler job, and a host name, all with values to search for."""
    import platform
    import socket

    for name, value in IDENTIFYING.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(socket, 'gethostname', lambda: IDENTIFYING['HOSTNAME'])
    monkeypatch.setattr(platform, 'node', lambda: IDENTIFYING['HOSTNAME'])
    # the record reads the machine once per process: read it again here, and again afterwards
    from PAOFLOW.records import recorder

    cached = (recorder.environment, recorder.infrastructure)
    for function in cached:
        function.cache_clear()
    yield
    for function in cached:
        function.cache_clear()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_author_with_and_without_orcid():
    assert parse_author('Ada Lovelace 0000-0002-1825-0097') == {
        'name': 'Ada Lovelace',
        'orcid': '0000-0002-1825-0097',
    }
    assert parse_author(' Ada Lovelace ') == {'name': 'Ada Lovelace'}
    full = 'Ada Lovelace 0000-0002-1825-0097, University of London'
    assert parse_author(full)['affiliation'] == 'University of London'
    assert author_text(parse_author(full)) == full


def test_pack_then_unpack_preserves_every_file(calculation, tmp_path, capsys):
    """The package holds outputs, inputs, script and description, not the wavefunctions or the
    logs; unpacking gives the same bytes, a case Studio opens, and the steps in order."""
    arguments = [
        '--no-questions',
        '--title',
        'Si bands',
        '--author',
        'A. Person 0000-0002-1825-0097',
    ]
    assert main_pack([str(calculation), *arguments]) == 0
    printed = capsys.readouterr().out
    assert '[x] Authors: A. Person' in printed and 'Deposit on Zenodo' in printed
    assert '[x] Not included, listed by checksum' in printed
    archive = calculation / 'si_bands-package.zip'
    names = set(zipfile.ZipFile(archive).namelist())
    assert {'README.md', CRATE, 'case.json', 'main.py', 'scf.in', 'output/bands_0.dat'} <= names
    assert 'silicon.save/data-file-schema.xml' in names
    assert not {'silicon.save/wfc1.dat', 'slurm-1.out'} & names

    assert main_unpack([str(archive), '-o', str(tmp_path / 'opened')]) == 0
    printed = capsys.readouterr().out
    assert 'Read them before you run them' in printed
    assert 'all match' in printed and 'DFT steps first' in printed and 'python main.py' in printed
    opened = tmp_path / 'opened'
    for name in names - {'README.md', CRATE}:
        assert _sha256(opened / name) == _sha256(calculation / name), name
    case = load_case(opened)
    assert (
        case.scripts
        and case.title == 'Si bands'
        and case.steps[0]['command'] == ['python', 'main.py']
    )
    readme = (opened / 'README.md').read_text()
    assert 'Quantum ESPRESSO' in readme and '`bands`' in readme and 'wfc1.dat' in readme
    assert 'PAOFLOW.bands(' in readme and str(calculation) not in readme
    assert 'These steps took' in readme and '- Wall time: ' in readme  # PAOFLOW and pw.x


def test_nothing_names_the_machine_the_user_or_the_job(scheduler, calculation, tmp_path):
    """The record and every file of the package hold no host, user, partition, cluster or job
    name, no job ID and no absolute path, for a run made under a scheduler."""
    record = calculation / 'output' / 'paoflow_outputs.json'
    assert json.loads(record.read_text())['runs'][-1]['infrastructure']['cores'] == 4
    package = pack(calculation, tmp_path / 'package.zip')['path']
    forbidden = {value for name, value in IDENTIFYING.items() if name != 'SLURM_NTASKS'}
    forbidden |= {part for value in forbidden for part in value.split('.')}
    forbidden |= {str(tmp_path), str(Path.home())}
    with zipfile.ZipFile(package) as archive:
        texts = {name: archive.read(name) for name in archive.namelist()}
    texts['run record'] = record.read_bytes()
    leaks = {
        (name, word) for name, text in texts.items() for word in forbidden if word.encode() in text
    }
    assert leaks == set()


def test_crate_describes_the_run(calculation):
    """A Workflow Run Crate: the script is the workflow, the run its action, every file has a
    checksum and its PAOFLOW term, and every reference inside the crate resolves."""
    author = {'name': 'A. Person', 'affiliation': 'An Institute'}
    result = pack(calculation, authors=[author], license='CC-BY-4.0')
    with zipfile.ZipFile(result['path']) as archive:
        graph = json.loads(archive.read(CRATE))['@graph']
        names = set(archive.namelist())
    by_id = {entity['@id']: entity for entity in graph}
    root = by_id['./']
    assert by_id[by_id['#author-1']['affiliation']['@id']]['name'] == 'An Institute'
    assert {ref['@id'] for ref in root['conformsTo']} >= {
        'https://w3id.org/ro/wfrun/process/0.6',
        'https://w3id.org/ro/wfrun/workflow/0.6',
    }
    assert root['mainEntity'] == {'@id': 'main.py'} and root['license']['@id'].endswith('CC-BY-4.0')
    assert 'ComputationalWorkflow' in by_id['main.py']['@type']
    (action,) = [entity for entity in graph if entity['@type'] == 'CreateAction']
    assert action['instrument'] == {'@id': 'main.py'} and action['endTime'].endswith('+00:00')
    assert {'@id': 'output/bands_0.dat'} in action['result']
    assert {'@id': 'silicon.save/data-file-schema.xml'} in action['object']
    usage = {by_id[ref['@id']]['name']: by_id[ref['@id']] for ref in action['resourceUsage']}
    assert usage['MPI ranks']['value'] == 1 and usage['Threads per MPI rank']['value'] >= 1
    assert usage['Wall time of the PAOFLOW steps']['unitCode'].endswith('/unit/SEC')
    bands = by_id['output/bands_0.dat']
    assert bands['about'] == {'@id': '#term-bands'} and len(bands['sha256']) == 64
    assert any('optimade' in link for link in by_id['#structure-cell_bohr']['sameAs'])
    assert {ref['@id'] for ref in root['hasPart']} == names - {CRATE}
    local = {
        value['@id']
        for entity in graph
        for value in (v for vs in entity.values() for v in (vs if isinstance(vs, list) else [vs]))
        if isinstance(value, dict) and not value['@id'].startswith('http')
    }
    assert local <= set(by_id)


def test_a_changed_package_is_reported(calculation, tmp_path, capsys):
    result = pack(calculation)
    damaged = tmp_path / 'damaged.zip'
    with zipfile.ZipFile(result['path']) as source, zipfile.ZipFile(damaged, 'w') as target:
        for name in source.namelist():
            data = source.read(name)
            target.writestr(name, b'edited' if name == 'output/bands_0.dat' else data)
    assert unpack(damaged, tmp_path / 'a')['bad'] == ['output/bands_0.dat']
    assert main_unpack([str(damaged), '-o', str(tmp_path / 'b')]) == 1
    assert 'output/bands_0.dat' in capsys.readouterr().out


def test_unpack_refuses_paths_outside_the_folder_and_other_zips(tmp_path):
    escaping = tmp_path / 'escaping.zip'
    with zipfile.ZipFile(escaping, 'w') as archive:
        archive.writestr(CRATE, '{"@graph": []}')
        archive.writestr('../outside.txt', 'x')
    with pytest.raises(ValueError, match='outside the package'):
        unpack(escaping, tmp_path / 'a')
    assert not (tmp_path / 'outside.txt').exists()
    other = tmp_path / 'other.zip'
    with zipfile.ZipFile(other, 'w') as archive:
        archive.writestr('notes.txt', 'x')
    with pytest.raises(ValueError, match='not a PAOFLOW package'):
        unpack(other, tmp_path / 'b')
    # a zip that expands beyond the limit is refused before anything is written
    large = tmp_path / 'large.zip'
    with zipfile.ZipFile(large, 'w') as archive:
        archive.writestr(CRATE, '{"@graph": []}')
    with pytest.raises(ValueError, match='--max-size'):
        unpack(large, tmp_path / 'c', max_gb=1e-9)
    assert not (tmp_path / 'c').exists()
    (tmp_path / 'full').mkdir()
    (tmp_path / 'full' / 'mine.txt').write_text('keep')
    with pytest.raises(FileExistsError):
        unpack(other, tmp_path / 'full')


def test_pack_needs_a_run_record_and_says_what_changed(calculation, tmp_path, capsys):
    (tmp_path / 'empty').mkdir()
    assert main_pack([str(tmp_path / 'empty'), '--no-questions']) == 1
    assert 'folder where you ran' in capsys.readouterr().err
    (calculation / 'output' / 'bands_0.dat').write_text('edited after the run')
    lines = dict((text, fine) for fine, text in pack(calculation)['checklist'])
    assert lines['Changed since the run that recorded them: output/bands_0.dat'] is False
    assert lines['Authors missing: answer the question, or pass --author "Name ORCID"'] is False


def test_crate_passes_the_validator(calculation, tmp_path):
    """The crate against the run-crate profiles, when the validator is installed (dev extra)."""
    validator = shutil.which('rocrate-validator')
    if validator is None:
        pytest.skip('rocrate-validator is not installed (pip install roc-validator)')
    (calculation / 'case.json').write_text(json.dumps({'title': 'Si', 'tags': ['bands', 'Si']}))
    result = pack(calculation, license='CC-BY-4.0', doi='10.5281/zenodo.1234567')
    folder = unpack(result['path'], tmp_path / 'opened')['folder']
    done = subprocess.run(
        [validator, 'validate', str(folder)],
        capture_output=True,
        text=True,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_doi_in_any_form():
    for text in (
        '10.5281/zenodo.42',
        'doi:10.5281/zenodo.42',
        ' https://doi.org/10.5281/zenodo.42',
    ):
        assert parse_doi(text) == '10.5281/zenodo.42'
    with pytest.raises(ValueError):
        parse_doi('zenodo.42')


def test_crate_fields_zenodo_reads(calculation, capsys):
    """What rocrate-inveniordm maps to the Zenodo record: the reserved DOI as identifier, one
    subject per keyword, the licence link from the identifier of the licence entity."""
    (calculation / 'case.json').write_text(json.dumps({'title': 'Si', 'tags': ['bands', 'Si']}))
    arguments = ['--no-questions', '--license', 'CC-BY-4.0', '--doi', 'doi:10.5281/zenodo.42']
    assert main_pack([str(calculation), *arguments]) == 0
    capsys.readouterr()
    with zipfile.ZipFile(calculation / 'si_bands-package.zip') as archive:
        graph = json.loads(archive.read(CRATE))['@graph']
        readme = archive.read('README.md').decode()
    by_id = {entity['@id']: entity for entity in graph}
    root = by_id['./']
    assert root['identifier'] == 'https://doi.org/10.5281/zenodo.42'
    assert root['keywords'] == ['bands', 'Si']
    licence = by_id[root['license']['@id']]
    assert licence['identifier'] == 'https://spdx.org/licenses/CC-BY-4.0'
    assert json.loads((calculation / 'case.json').read_text())['doi'] == '10.5281/zenodo.42'
    assert 'https://doi.org/10.5281/zenodo.42' in readme
    assert main_pack([str(calculation), '--no-questions', '--doi', 'zenodo.42']) == 1


def test_one_package_from_several_workflow_folders(calculation, tmp_path, monkeypatch):
    """Workflows of a paper packed from their parent folder (one DOI): one Dataset per workflow
    folder, and one README section per distinct material and DFT setup."""
    from PAOFLOW.PAOFLOW import PAOFLOW

    paper = tmp_path / 'paper'
    paper.mkdir()
    shutil.move(calculation, paper / 'si_bands')
    other = paper / 'si_dos'
    other.mkdir()
    shutil.copytree(SAVE, other / 'silicon.save')
    (other / 'main.py').write_text('# the second driver\n')
    (other / 'case.json').write_text(json.dumps({'title': 'Si DOS', 'summary': 'Figure 3.'}))
    monkeypatch.chdir(other)
    paoflow = PAOFLOW(savedir='silicon.save', outputdir='output', verbose=False)
    paoflow.read_atomic_proj_QE()
    paoflow.projectability()
    paoflow.pao_hamiltonian()
    paoflow.bands(ibrav=2, nk=10)
    paoflow.finish_execution()
    record = paper / 'si_bands' / 'output' / 'paoflow_outputs.json'
    data = json.loads(record.read_text())
    data['runs'][0]['inputs']['functional'] = 'PBEsol'  # a second DFT setup
    record.write_text(json.dumps(data))

    result = pack(paper, license='CC-BY-4.0')
    with zipfile.ZipFile(result['path']) as archive:
        graph = json.loads(archive.read(CRATE))['@graph']
        readme = archive.read('README.md').decode()
        names = set(archive.namelist())
    by_id = {entity['@id']: entity for entity in graph}
    root_parts = {ref['@id'] for ref in by_id['./']['hasPart']}
    assert {'si_bands/', 'si_dos/'} <= root_parts
    bands, dos = by_id['si_bands/'], by_id['si_dos/']
    assert bands['@type'] == 'Dataset' and bands['name'] == 'si_bands'
    assert bands['description'] == 'Si2: bands.'
    assert (dos['name'], dos['description']) == ('Si DOS', 'Figure 3.')
    for dataset, folder in ((bands, 'si_bands/'), (dos, 'si_dos/')):
        parts = {ref['@id'] for ref in dataset['hasPart']}
        assert parts == {name for name in names if name.startswith(folder)}
        assert by_id[dataset['mentions']['@id']]['@type'] == 'CreateAction'
    assert 'Exchange-correlation functional: PBEsol' in readme
    assert 'Exchange-correlation functional: PBE\n' in readme
    assert '## Material and DFT calculation of `si_bands/`' in readme
    assert '## Material and DFT calculation of `si_dos/`' in readme
    assert json.loads((paper / 'case.json').read_text())['summary'] == 'Si2: bands.'
    validator = shutil.which('rocrate-validator')
    if validator is not None:  # the validator test skips without it; this crate is checked too
        folder = unpack(result['path'], tmp_path / 'opened')['folder']
        done = subprocess.run(
            [validator, 'validate', str(folder)],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            check=False,
        )
        assert done.returncode == 0, done.stdout + done.stderr
