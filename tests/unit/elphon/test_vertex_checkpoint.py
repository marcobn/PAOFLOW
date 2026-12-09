"""Per-q checkpoint of the DFPT vertex build: a killed build resumes from the finished q-cells."""

from types import SimpleNamespace

import numpy as np
import pytest

import PAOFLOW.elphon.coupling_cache as coupling_cache
import PAOFLOW.elphon.dfpt_vertex as dfpt_vertex
from PAOFLOW.elphon.coupling_cache import (
    load_partial_cell,
    partial_cells_dir,
    store_partial_cell,
)
from PAOFLOW.elphon.do_pao_eph_dense_q import prepare_dense_vertex

pytestmark = pytest.mark.unit

NG = (2, 1, 2)
QG = (2, 1, 2)
NAT = 2


def _grid(n):
    return np.array(
        [
            [i / n[0], j / n[1], k / n[2]]
            for i in range(n[0])
            for j in range(n[1])
            for k in range(n[2])
        ]
    )


class _FakeSetup:
    """Stand-in for ``CoarseVertexSetup``: deterministic g_q(k) for every coarse q, with a call log."""

    calls: list = []

    def __init__(self, save_dir, coupling_dir, qgrid, prefix=None, pseudo_dir=None):
        self.members = [SimpleNamespace(q_cryst=q) for q in _grid(qgrid)]
        self.files = SimpleNamespace(dyn=[])

    def long_range_tensors(self):
        return np.zeros((3, 3)), np.zeros((NAT, 3, 3))

    def coarse_q(self):
        return np.array([m.q_cryst for m in self.members])

    def pao_vertex_k(self, member, A, ng, basis, bands, kpoints=None):
        _FakeSetup.calls.append(tuple(np.round(member.q_cryst, 6)))
        nk, nawf = A.shape[2], A.shape[1]
        seed = int(round(1000 * float(member.q_cryst @ np.array([1.0, 7.0, 49.0]))))
        rng = np.random.default_rng(seed)
        full = rng.standard_normal((nk, nawf, nawf, 3 * NAT)) + 1j * rng.standard_normal(
            (nk, nawf, nawf, 3 * NAT)
        )
        rows = np.arange(nk) if kpoints is None else np.asarray(kpoints, dtype=int)
        return full[rows]

    def clear_cache(self):
        pass


def _build(tmp_path, cache_dir, cell_dtype='complex128'):
    nawf, nbnd = 3, 4
    kpts = _grid(NG)
    A = np.ones((nbnd, nawf, kpts.shape[0]), dtype=complex)
    out = prepare_dense_vertex(
        A, kpts, np.eye(3), np.eye(3), str(tmp_path / 'ph'), QG, None, NG, lambda q: None,
        source='dfpt', masses_amu=np.array([1.0, 2.0]), save_dir=str(tmp_path / 'save'),
        cache_dir=cache_dir, cache_tag='fake', cell_dtype=cell_dtype,
    )  # fmt: skip
    g = np.array(out['g_ReRp'])
    out['window'].Free()
    return g


@pytest.fixture
def fake_dfpt(monkeypatch, tmp_path):
    (tmp_path / 'ph').mkdir()
    (tmp_path / 'save').mkdir()
    monkeypatch.setattr(dfpt_vertex, 'CoarseVertexSetup', _FakeSetup)
    _FakeSetup.calls = []
    return tmp_path


@pytest.mark.parametrize('cell_dtype', ['complex128', 'complex64'])
def test_killed_build_resumes_from_the_finished_cells(fake_dfpt, monkeypatch, cell_dtype):
    tmp_path = fake_dfpt
    reference = _build(tmp_path, None, cell_dtype)  # no cache: no checkpoint
    nq = int(np.prod(QG))
    assert len(_FakeSetup.calls) == nq

    # first attempt: every q-cell is checkpointed, then the job dies before the entry is stored
    cache = str(tmp_path / 'cache')

    def killed(*args, **kwargs):
        raise RuntimeError('node failure')

    monkeypatch.setattr(coupling_cache, 'store_dense_vertex', killed)
    _FakeSetup.calls = []
    with pytest.raises(RuntimeError, match='node failure'):
        _build(tmp_path, cache, cell_dtype)
    assert len(_FakeSetup.calls) == nq
    (partial,) = [p for p in (tmp_path / 'cache').iterdir() if p.name.endswith('.partial')]
    assert len(list(partial.glob('q_*.npy'))) == nq
    assert not list(partial.glob('*.tmp.npy'))

    # one cell lost (as if the node died while writing it): only that q is recomputed
    sorted(partial.glob('q_*.npy'))[1].unlink()
    monkeypatch.undo()
    monkeypatch.setattr(dfpt_vertex, 'CoarseVertexSetup', _FakeSetup)
    _FakeSetup.calls = []
    resumed = _build(tmp_path, cache, cell_dtype)
    assert len(_FakeSetup.calls) == 1
    assert resumed.dtype == np.dtype(cell_dtype)
    assert np.array_equal(resumed, reference)
    assert not partial.exists()  # removed once the entry is complete
    assert list((tmp_path / 'cache').glob('g_ReRp_*.npy'))

    # a later run reads the finished entry and builds nothing
    _FakeSetup.calls = []
    again = _build(tmp_path, cache, cell_dtype)
    assert _FakeSetup.calls == []
    assert np.array_equal(again, reference)


def test_partial_cell_round_trip_and_guards(tmp_path):
    cache, key = str(tmp_path), 'abc'
    rng = np.random.default_rng(3)
    window = (rng.standard_normal((2, 2, 3, 2, 1, 2, 2, 1, 2)) + 0j).astype(np.complex64)
    cell = window[..., 1, 0, 1]  # a strided view, as in the shared window
    store_partial_cell(cache, key, (1, 0, 1), cell)
    target = np.zeros_like(window)
    assert load_partial_cell(cache, key, (1, 0, 1), target[..., 1, 0, 1])
    assert np.array_equal(target[..., 1, 0, 1], cell)
    assert not load_partial_cell(cache, key, (0, 0, 0), target[..., 0, 0, 0])
    with pytest.raises(ValueError):
        load_partial_cell(cache, key, (1, 0, 1), np.zeros(cell.shape, dtype=np.complex128))
    assert partial_cells_dir(cache, key).endswith('g_ReRp_abc.partial')
