"""The QE HUBBARD card of DFT+U+V (``ACBN0.hubbard_card``).

QE (``card_hubbard``, Modules/read_cards.f90, 7.4-7.5) reads the V lines of an ordered atom pair by their order of
appearance: standard-standard, standard-background, background-background, background-standard.  A second ``U``
line of a species is not applied in DFT+U+V, so the on-site U of a two-manifold species is written as the three
on-site V lines of every atom, and the intersite lines of each pair are written with ``i <= j`` in that order.
"""

from __future__ import annotations

import warnings

from PAOFLOW.ACBN0 import ACBN0

SI_POSITIONS = [
    'ATOMIC_POSITIONS (crystal)',
    'Si 0.00 0.00 0.00',
    'Si 0.25 0.25 0.25',
]


def _driver(uvals, vvals, positions=None):
    driver = ACBN0.__new__(ACBN0)
    driver.hubbard_tag = 'HUBBARD (ortho-atomic)'
    driver.uVals = dict(uvals)
    driver.vVals = dict(vvals)
    driver.jVals = {}
    driver.hubbard_J = False
    driver.cards = {'ATOMIC_POSITIONS': positions} if positions else {}
    return driver


def test_two_manifold_on_site_u_is_written_as_ordered_v_lines():
    driver = _driver(
        {'Si-3s': 0.0, 'Si-3p': 2.0},
        {
            ('Si-3s', 'Si-3s', 1, 2): 0.51,
            ('Si-3s', 'Si-3p', 1, 2): 0.73,
            ('Si-3p', 'Si-3s', 1, 2): 0.73,
            ('Si-3p', 'Si-3p', 1, 2): 1.75,
        },
        SI_POSITIONS,
    )
    assert driver.hubbard_card() == [
        'HUBBARD (ortho-atomic)',
        ' V Si-3s Si-3s 1 1 0.000100',
        ' V Si-3s Si-3p 1 1 0.000100',
        ' V Si-3p Si-3p 1 1 2.000000',
        ' V Si-3s Si-3s 2 2 0.000100',
        ' V Si-3s Si-3p 2 2 0.000100',
        ' V Si-3p Si-3p 2 2 2.000000',
        ' V Si-3s Si-3s 1 2 0.510000',
        ' V Si-3s Si-3p 1 2 0.730000',
        ' V Si-3p Si-3p 1 2 1.750000',
    ]


def test_intersite_lines_are_put_in_qe_channel_order():
    # pp first, the s-p channel stored as p-s on (2, 1), ss last: QE would read pp as standard-standard.
    driver = _driver(
        {'Si-3s': 1.0, 'Si-3p': 2.0},
        {
            ('Si-3p', 'Si-3p', 1, 2): 1.75,
            ('Si-3p', 'Si-3s', 2, 1): 0.73,
            ('Si-3s', 'Si-3s', 1, 2): 0.51,
        },
        SI_POSITIONS,
    )
    assert driver.hubbard_card()[-3:] == [
        ' V Si-3s Si-3s 1 2 0.510000',
        ' V Si-3s Si-3p 1 2 0.730000',
        ' V Si-3p Si-3p 1 2 1.750000',
    ]


def test_missing_lower_channel_is_filled_to_keep_the_count():
    driver = _driver(
        {'Si-3s': 0.0, 'Si-3p': 2.0},
        {('Si-3s', 'Si-3s', 1, 2): 0.5, ('Si-3p', 'Si-3p', 1, 2): 1.0},
        SI_POSITIONS,
    )
    assert driver.hubbard_card()[-3:] == [
        ' V Si-3s Si-3s 1 2 0.500000',
        ' V Si-3s Si-3p 1 2 0.000100',
        ' V Si-3p Si-3p 1 2 1.000000',
    ]


def test_single_manifold_species_keep_u_lines():
    driver = _driver(
        {'Ni-3d': 6.0, 'O-2p': 3.0},
        {('Ni-3d', 'O-2p', 1, 3): 0.8},
        [
            'ATOMIC_POSITIONS (crystal)',
            'Ni 0 0 0',
            'Ni 0.5 0.5 0.5',
            'O 0.25 0.25 0.25',
            'O 0.75 0.75 0.75',
        ],
    )
    assert driver.hubbard_card() == [
        'HUBBARD (ortho-atomic)',
        ' U Ni-3d 6.000000',
        ' U O-2p 3.000000',
        ' V Ni-3d O-2p 1 3 0.800000',
    ]


def test_dft_plus_u_card_is_unchanged():
    driver = _driver({'Si-3s': 1.0, 'Si-3p': 2.0}, {}, SI_POSITIONS)
    assert driver.hubbard_card() == [
        'HUBBARD (ortho-atomic)',
        ' U Si-3s 1.000000',
        ' U Si-3p 2.000000',
    ]


def test_without_positions_the_old_card_is_written_with_a_warning():
    driver = _driver({'Si-3s': 0.0, 'Si-3p': 2.0}, {('Si-3s', 'Si-3s', 1, 2): 0.5})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        card = driver.hubbard_card()
    assert card[1:3] == [' U Si-3s 0.000100', ' U Si-3p 2.000000']
    assert any('does not apply' in str(w.message) for w in caught)
