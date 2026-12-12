"""The driver stages on a model metal whose answers are analytic (``model_metal`` in conftest.py).

Three parabolic pockets: the extremal orbits, cyclotron masses, Onsager slopes, the gap between two
sheets and its breakdown field are known in closed form, and the synthetic experiment is built from
them with weak peaks of known origin. Until 11 Dec 2026 these stages were checked only on the NbSn2
example (real data, tests/integration/agentic), whose digitised peaks differed between the x86-64 CI
runner and arm64; the workflow is now tested on the model, and the NbSn2 case stays an example.
"""

from __future__ import annotations

import numpy as np
import pytest

from PAOFLOW.agentic.qo_analysis import QuantumOscillationAnalysis
from PAOFLOW.agentic.qo_analysis.fermi_sheets import breakdown_field

pytestmark = pytest.mark.unit


@pytest.fixture
def analysis(model_metal, tmp_path) -> QuantumOscillationAnalysis:
    qo = QuantumOscillationAnalysis(
        model_metal.main, output_dir=tmp_path / 'qo', sweep_angle='polar', fixed_angle=0.0,
        primitive_cell=model_metal.primitive_cell, parent_bands=model_metal.parent_bands,
        system_name='model metal',
    )  # fmt: skip
    qo.add_reference_run('SR', model_metal.reference)
    qo.field_directions(model_metal.directions)
    qo.read_experiment(lk_table=model_metal.lk_table)
    return qo


def test_inventory_and_field_directions(analysis):
    inventory = analysis.fermi_surface_inventory()
    assert inventory['groups'] == [[1, 2], [3, 4], [5, 6]]
    assert not inventory['missing_bands'] and not inventory['empty_bands']
    pieces = inventory['pieces']
    assert pieces.pieces.tolist() == [1, 1, 1]  # gamma is one piece across the zone corner
    assert pieces.kind.tolist() == [
        'electron pockets (occupied)', 'hole pockets (empty)', 'electron pockets (occupied)'
    ]  # fmt: skip
    # the wall artefact of band 1 (3 copies) is below the robustness cut
    assert len(analysis.orbits()) == 6 * len(analysis.orbits().polar_deg.unique())
    report = (analysis.output_dir / 'geometry' / 'geometry.md').read_text()
    assert report.count('-> OK') == 3 and 'MISMATCH' not in report


def test_digitised_map_matches_the_model(analysis, model_metal):
    digitised = analysis.digitize_fft_map(model_metal.fft_map, **model_metal.map_calibration,
                                          angles=model_metal.measured, prominence=0.2)  # fmt: skip
    peaks = digitised['peaks']
    assert len(peaks) == len(model_metal.pockets) * len(model_metal.measured)
    for peak in peaks.itertuples():
        model = np.array([p.frequency(peak.angle_deg) for p in model_metal.pockets])
        assert np.min(np.abs(model - peak.freq_T) / model) < 0.015  # one pixel is 1.2 % in F
    validation = digitised['validation']
    assert len(validation) == 9 and validation.ok.all()
    assert validation.dev_pct.abs().median() < 1.0
    assert digitised['striping'].empty
    sweep = analysis.sweep_comparison(trials=20)
    assert sweep['rate'] == 1.0 and sweep['n'] == len(peaks)


def test_reference_run_shifts(analysis, model_metal):
    shifts = analysis.compare_runs()['SR']['shifts'].set_index('ref_band')
    for pocket in model_metal.pockets:
        row = shifts.loc[pocket.reference_band]
        assert row.median_shift_pct == pytest.approx(pocket.reference_shift_pct, abs=0.01)
        assert row.bands == ','.join(map(str, pocket.bands))
        assert row.pairs == len(model_metal.polar)


def test_fermi_level_scan_follows_onsager(analysis, model_metal):
    """dF/dE of electron and hole pockets against the Onsager slope of their band mass (ratio 1)."""
    scan = analysis.fermi_level_scan(model_metal.fermi_scan, bands=[1, 2, 3])
    pairs = scan['pairs']
    assert len(pairs) == len(model_metal.pockets) * len(model_metal.polar)
    assert set(pairs.carrier) == {'e', 'h'}
    np.testing.assert_allclose(pairs.ratio, 1.0, atol=1e-3)
    assert scan['median_ratio'] == pytest.approx(1.0, abs=1e-3)


def test_breakdown_gap_and_weak_peaks(analysis, model_metal):
    contacts = analysis.breakdown_gaps(bands=[1, 3, 5])
    assert contacts.pair.tolist() == ['1-3']  # gamma is far from both
    contact = contacts.iloc[0]
    assert contact.k_gap_invA == pytest.approx(model_metal.gap, abs=contact.voxel_invA / 2)
    assert contact.B0_T == pytest.approx(breakdown_field(contact.k_gap_invA), rel=1e-2)
    assert contact.B0_T < 40.0  # touching at the default contact field of weak_peak_analysis

    analysis.read_experiment(sweep_peaks=model_metal.sweep_peaks)
    sweep = analysis.sweep_comparison(trials=20)
    assert sweep['rate'] == 1.0 and sweep['n'] == len(model_metal.pockets) * len(
        model_metal.measured
    )
    weak = analysis.weak_peak_analysis()
    expected = model_metal.weak
    combinations = expected['harmonic'] + expected['contact'] + expected['no_contact']
    assert weak['weak']['n'] == combinations + expected['unexplained']
    assert weak['weak']['harmonics'] == expected['harmonic']
    assert weak['weak']['rate'] == pytest.approx(combinations / weak['weak']['n'])
    assert weak['touching_groups'] == [('1,2', '3,4')]
    assert weak['parents'] == {'contact': expected['contact'], 'no contact': expected['no_contact']}


def test_direction_analysis_recovers_the_mass_enhancement(analysis, model_metal):
    result = analysis.direction_analysis()
    assert set(result['sheets']) == {d['label'] for d in model_metal.directions}
    for table in result['sheets'].values():
        assert len(table) == len(model_metal.pockets)  # each Kramers pair is one sheet
    best = result['anisotropy'][('[001]', '[100]')].set_index('label')
    for pocket in model_metal.pockets:
        row = best.loc[pocket.label]
        assert row['1+lambda_ref'] == pytest.approx(pocket.mass_enhancement)
        assert row['1+lambda_cmp'] == pytest.approx(pocket.mass_enhancement)
        assert row.verdict == 'anisotropy reproduced'
