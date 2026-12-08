"""Every generated driver averages the projectability with the BZ weights of the k-points.

``projectability(k_weights=True)`` gives the full-grid band count and shift on an irreducible-wedge nscf
(with the default ``pao_hamiltonian(expand_wedge=True)``) and changes nothing on a full grid, so the
generators write it in every driver that projects a QE save.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from PAOFLOW.gen.cases import copy_case, list_cases
from PAOFLOW.gen.outputs import workflow_outputs
from PAOFLOW.gen.questions import WORKFLOWS
from PAOFLOW.gen.questions.model import Context
from PAOFLOW.gen.questions.resolve import resolve_form

pytestmark = pytest.mark.unit

GEN = Path(__file__).resolve().parents[3] / 'src' / 'PAOFLOW' / 'gen'
CALL = re.compile(r'\.projectability\(([^)]*)\)')
GENERATED = [case for case in list_cases() if not case.scripts]


def _calls(text: str) -> list[str]:
    return CALL.findall(text)


def _drivers(case, folder: Path) -> list[str]:
    """The generated Python files of a case, from its answers in a copy of the case."""
    copy_case(case, folder)
    form = resolve_form(WORKFLOWS[case.workflow], case.answers, Context(workdir=str(folder)))
    assert form.complete, form.errors
    return [
        f.content() for f in workflow_outputs(case.workflow, form.config) if f.path.endswith('.py')
    ]


def test_every_projectability_line_of_the_generators_has_the_weights():
    """The source of every generator: a new driver template cannot drop the weights."""
    found = []
    for path in sorted(GEN.rglob('*.py')):
        for arguments in _calls(path.read_text()):
            found.append((path.relative_to(GEN).as_posix(), arguments))
    assert len(found) >= 8, found
    missing = [item for item in found if 'k_weights=True' not in item[1]]
    assert not missing, missing


@pytest.mark.parametrize('case', GENERATED, ids=[case.name for case in GENERATED])
def test_generated_drivers_of_the_cases_use_the_weights(case, tmp_path):
    for text in _drivers(case, tmp_path):
        for arguments in _calls(text):
            assert 'k_weights=True' in arguments, arguments


def test_the_cases_reach_the_property_and_landauer_drivers(tmp_path):
    """The parametrized test above is not empty: the cases generate projectability calls."""
    workflows = set()
    for case in GENERATED:
        if any(_calls(text) for text in _drivers(case, tmp_path / case.name)):
            workflows.add(case.workflow)
    assert {'run', 'landauer'} <= workflows, workflows
