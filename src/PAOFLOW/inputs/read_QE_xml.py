from __future__ import annotations

import xml.etree.cElementTree as ET

import numpy as np
from mpi4py import MPI
from numpy.typing import NDArray

from ..utils.constants import AU


def uniform_grid_from_kpoints(
    kpoints_cart: NDArray[np.float64], b_vectors: NDArray[np.float64]
) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Recover the Monkhorst-Pack grid of an explicit, complete k-point list.

    Parameters
    ----------
    kpoints_cart : NDArray[np.float64], shape ``(nk, 3)``
        k-points in Cartesian coordinates (units of ``2 pi / alat``), in file
        order.
    b_vectors : NDArray[np.float64], shape ``(3, 3)``
        Reciprocal lattice vectors as rows, same units.

    Returns
    -------
    grid : tuple of int
        ``(nk1, nk2, nk3)``.
    shift : tuple of int
        ``(k1, k2, k3)``, 0 for a Gamma-centred axis and 1 for a half-step
        offset (the ``K_POINTS automatic`` convention).

    Raises
    ------
    ValueError
        If the list is not a complete uniform grid, or not in the order of
        ``K_POINTS automatic`` (third index fastest), which the PAO Fourier
        transforms assume.

    Notes
    -----
    Explicit lists such as the full grid required by EPW and wannier90 leave
    no ``monkhorst_pack`` element in ``data-file-schema.xml``.  Crystal
    coordinates may be given in any periodic image (e.g. ``[0, 1)`` or
    ``(-1/2, 1/2]``).
    """
    kcryst = np.linalg.solve(np.asarray(b_vectors).T, np.asarray(kpoints_cart).T).T
    frac = np.round(kcryst % 1.0, 6) % 1.0
    grid, shift, labels = [], [], []
    for axis in range(3):
        values = np.unique(frac[:, axis])
        n = values.size
        offset = values[0] * n
        if not np.allclose(values, (np.arange(n) + offset) / n, atol=1e-5) or not (
            np.isclose(offset, 0.0, atol=1e-4) or np.isclose(offset, 0.5, atol=1e-4)
        ):
            raise ValueError('explicit k-point list is not a uniform grid along axis %d' % axis)
        grid.append(n)
        shift.append(int(round(2 * offset)))
        labels.append(np.round(frac[:, axis] * n - offset).astype(int) % n)
    n1, n2, n3 = grid
    flat = (labels[0] * n2 + labels[1]) * n3 + labels[2]
    if flat.size != n1 * n2 * n3 or not np.array_equal(flat, np.arange(flat.size)):
        raise ValueError(
            'explicit k-point list is not the complete %dx%dx%d grid in K_POINTS automatic '
            'order (third index fastest)' % (n1, n2, n3)
        )
    return (n1, n2, n3), tuple(shift)


def qe_occupations(output_elem: ET.Element) -> tuple[str | None, float | None]:
    """Smearing type and width of the ``pw.x`` run (``data-file-schema.xml``).

    Parameters
    ----------
    output_elem : xml.etree.ElementTree.Element
        The ``output`` element of ``data-file-schema.xml``.

    Returns
    -------
    smearing : str or None
        QE's name of the smearing (``'gaussian'``, ``'mp'``, ``'mv'``, ``'fd'``), as accepted by
        the ``smearing`` keyword of ``pw.x``; ``None`` for fixed occupations.
    degauss_ry : float or None
        The width in Ry (``degauss`` of the ``pw.x`` input); ``None`` for fixed occupations.

    Notes
    -----
    The schema stores the width in Hartree (``<smearing degauss="0.01">mp</smearing>`` for
    ``degauss = 0.02`` Ry), so

    .. math::

        \\sigma_{\\mathrm{Ry}} = 2\\,\\sigma_{\\mathrm{Ha}}.

    For Fermi-Dirac occupations (``'fd'``) the width is the electronic temperature
    :math:`k_B T`.
    """
    smearing = output_elem.find('band_structure/smearing')
    if smearing is None:
        return None, None
    return smearing.text.strip(), 2.0 * float(smearing.attrib['degauss'])


def parse_qe_data_file_schema(data_controller, fname):
    """Parse the ``data-file-schema.xml`` file produced by Quantum ESPRESSO (≥7.0).

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required attributes: ``verbose``.
    fname : str
        Full path to the ``data-file-schema.xml`` file.

    Returns
    -------
    None
        Populates ``data_arrays`` and ``data_attributes`` with all structural,
        electronic, and k-grid information extracted from the XML file.
    """
    import re

    arry, attr = data_controller.data_dicts()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    verbose = attr['verbose']

    Hart2eV = AU  # CODATA 2018, as QE 7.x writes the save

    tree = ET.parse(fname)
    root = tree.getroot()

    qe_version = float(
        re.findall(r'\d+\.\d+', root.find('general_info/creator').attrib['VERSION'])[0]
    )

    dftSO = True if root.find('input/spin/spinorbit').text == 'true' else False

    elem = root.find('output')

    species, pseudos = [], []
    lspecies = elem.findall('atomic_species/species')
    for s in lspecies:
        species.append(s.attrib['name'])
        pseudos.append(s.find('pseudo_file').text)

    astruct = elem.find('atomic_structure')
    alat = float(astruct.attrib['alat'])
    natoms = int(astruct.attrib['nat'])

    basis_elem = elem.find('basis_set')
    ecutwfc = float(basis_elem.find('ecutwfc').text) * 2
    ecutrho = (
        float(basis_elem.find('ecutrho').text) * 2
    )  # it is read in Ha and must be converted to Ry

    a_vectors, b_vectors = [], []
    vec_array = lambda n, e, s: np.array(e.find('%s%d' % (s, n)).text.split(), dtype=float)
    for i in range(1, 4):
        a_vectors.append(vec_array(i, astruct, 'cell/a'))
        b_vectors.append(vec_array(i, basis_elem, 'reciprocal_lattice/b'))
    a_vectors = np.array(a_vectors) / alat
    b_vectors = np.array(b_vectors)

    atoms = []
    tau = np.empty((natoms, 3), dtype=float)
    latoms = elem.findall('atomic_structure/atomic_positions/atom')
    for i in range(natoms):
        atoms.append(latoms[i].attrib['name'].strip())
        tau[i, :] = np.array(latoms[i].text.split(), dtype=float)

    qe_smearing, qe_degauss = qe_occupations(elem)
    insulator = qe_smearing is None

    dftMag = False
    mag_elem = elem.find('magnetization/do_magnetization')
    if mag_elem is not None:
        if mag_elem.text == 'true':
            dftMag = True

    mp_elem = elem.find('band_structure/starting_k_points/monkhorst_pack')
    bs = elem.find('band_structure')
    nkpnts = int(bs.find('nks').text)
    nelec = int(float(bs.find('nelec').text))
    if qe_version > 7.3:
        nawf = int(astruct.attrib['num_of_atomic_wfc'])
    else:
        nawf = int(bs.find('num_of_atomic_wfc').text)
    lsda = True if bs.find('lsda').text == 'true' else False
    nspin = 2 if lsda else 1

    if nspin == 1:
        nbnds = int(bs.find('nbnd').text)
    else:
        nb_up = int(bs.find('nbnd_up').text)
        nb_dw = int(bs.find('nbnd_dw').text)
        if nb_up != nb_dw and verbose:
            print('nbnd_up (%d) != nbnd_dw (%d)' % (nb_up, nb_dw))
        nbnds = np.max([nb_up, nb_dw])

    if rank == 0 and verbose:
        print('Insulator: {0}'.format(insulator))
        print('Magnetic: {0}'.format(dftMag))
        print('Number of kpoints: {0:d}'.format(nkpnts))
        print('Number of electrons: {0:f}'.format(nelec))
        print('Number of bands: {0:d}'.format(nbnds))

    # A fixed-spin-moment run (tot_magnetization with smearing) has one Fermi energy per spin,
    # <two_fermi_energies>, and no <fermi_energy>.  Each spin's eigenvalues are then taken from
    # its own Fermi energy: that is the constraining field of the run (a uniform spin-only
    # Zeeman shift), so one chemical potential at 0 reproduces the constrained occupations.
    two_ef = None
    ef_text = None
    if bs.find('fermi_energy') is not None:
        ef_text = bs.find('fermi_energy').text
    elif bs.find('two_fermi_energies') is not None and nspin == 2:
        two_ef = np.array(bs.find('two_fermi_energies').text.split(), dtype=float) * Hart2eV
    else:
        try:
            ef_text = bs.find('highestOccupiedLevel').text
        except Exception as e:
            print('Fermi energy not located in QE data file.')
            raise e
    Efermi = float(ef_text) * Hart2eV if two_ef is None else float(np.mean(two_ef))

    kpnts = np.empty((nkpnts, 3), dtype=float)
    kpnt_weights = np.empty((nkpnts), dtype=float)
    eigs = np.empty((nbnds, nkpnts, nspin), dtype=float)

    kse = bs.findall('ks_energies')
    for i, k in enumerate(kse):
        kp = k.find('k_point')
        kpnts[i, :] = np.array(kp.text.split(), dtype=float)
        kpnt_weights[i] = float(kp.attrib['weight'])
        eigs[:, i, :] = (
            np.array(k.find('eigenvalues').text.split(), dtype=float).reshape((nspin, nbnds)).T
        )
    if two_ef is None:
        eigs = eigs * Hart2eV - Efermi
    else:
        eigs = eigs * Hart2eV - two_ef[np.newaxis, np.newaxis, :]
        if rank == 0:
            print('Two Fermi energies (fixed spin moment): up %.6f, down %.6f eV; each spin is measured '
                  'from its own (constraining field %.6f eV)' % (two_ef[0], two_ef[1], 0.5 * (two_ef[0] - two_ef[1])))  # fmt: skip

    if mp_elem is not None:
        mpg = mp_elem.attrib
        k1, k2, k3 = int(mpg['k1']), int(mpg['k2']), int(mpg['k3'])
        nk1, nk2, nk3 = int(mpg['nk1']), int(mpg['nk2']), int(mpg['nk3'])
    else:
        # Explicit K_POINTS list (e.g. the full grid required by EPW/wannier90).
        (nk1, nk2, nk3), (k1, k2, k3) = uniform_grid_from_kpoints(kpnts, b_vectors)
    if verbose:
        print(f'DFT Fermi energy: {Efermi:.9f} eV')
        print('Monkhorst and Pack grid:', nk1, nk2, nk3, k1, k2, k3)

    sym_rot, shifts = [], []
    eq_atoms, sym_info, time_rev = [], [], []

    lsyms = elem.findall('symmetries/symmetry')
    for i, sym in enumerate(lsyms):
        info = sym.find('info')
        if info.text == 'crystal_symmetry':
            sym_info.append(info.attrib['name'])

            shift_text = sym.find('fractional_translation').text
            shifts.append([float(v) for v in shift_text.split()])

            eq_atom_text = sym.find('equivalent_atoms').text
            eq_atoms.append([int(v) for v in eq_atom_text.split()])

            if 'time_reversal' in info.attrib:
                time_rev.append(info.attrib['time_reversal'])

            rots = []
            for rot in sym.find('rotation').text.split('\n'):
                line = rot.split()
                if len(line) != 0:
                    rots.append([float(v) for v in rot.split()])
            sym_rot.append(rots)

    shifts = np.array(shifts)
    eq_atoms = np.array(eq_atoms) - 1
    sym_info = np.array(sym_info)

    sym_rot = np.transpose(np.array(sym_rot), axes=(0, 2, 1))

    if len(time_rev) == 0:
        time_rev = np.zeros(sym_info.shape[0], dtype=bool)
    else:
        time_rev = np.array([True if v == 'true' else False for v in time_rev])

    omega = alat**3 * a_vectors[0, :].dot(np.cross(a_vectors[1, :], a_vectors[2, :]))

    attrs = [
        ('qe_version', qe_version),
        ('alat', alat),
        ('nk1', nk1),
        ('nk2', nk2),
        ('nk3', nk3),
        ('ok1', k1),
        ('ok2', k2),
        ('ok3', k3),
        ('natoms', natoms),
        ('ecutrho', ecutrho),
        ('ecutwfc', ecutwfc),
        ('nawf', nawf),
        ('nbnds', nbnds),
        ('nspin', nspin),
        ('nkpnts', nkpnts),
        ('nelec', nelec),
        ('Efermi', Efermi),
        (
            'two_fermi_energies',
            None if two_ef is None else [float(v) for v in two_ef],
        ),  # eV, fixed spin moment
        ('omega', omega),
        ('dftSO', dftSO),
        ('dftMAG', dftMag),
        ('insulator', insulator),
        ('qe_smearing', qe_smearing),  # pw.x smearing type of the run (None: fixed occupations)
        ('qe_degauss', qe_degauss),  # its width in Ry (not PAOFLOW's own 'degauss', in eV)
    ]
    for s, v in attrs:
        attr[s] = v

    spec = [(species[i], pseudos[i]) for i in range(len(species))]
    arrys = [
        ('tau', tau),
        ('atoms', atoms),
        ('species', spec),
        ('a_vectors', a_vectors),
        ('b_vectors', b_vectors),
        ('equiv_atom', eq_atoms),
        ('kpnts', kpnts),
        ('kpnts_wght', kpnt_weights),
        ('my_eigsmat', eigs),
        ('sym_rot', sym_rot),
        ('sym_shift', shifts),
        ('sym_info', sym_info),
        ('sym_TR', time_rev),
    ]
    for s, v in arrys:
        arry[s] = v


def parse_qe_data_file(data_controller, fpath, fname):
    """Parse the legacy ``data-file.xml`` produced by Quantum ESPRESSO (≤6.x).

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required attributes: ``verbose``.
    fpath : str
        Directory containing the XML file.
    fname : str
        Name of the XML file (relative to ``fpath``).

    Returns
    -------
    None
        Populates ``data_arrays`` and ``data_attributes`` with structural,
        electronic, and k-grid information extracted from the legacy XML format.
    """
    import re
    from os.path import join

    arry, attr = data_controller.data_dicts()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    verbose = attr['verbose']

    Hart2eV = AU  # CODATA 2018, as QE 7.x writes the save

    tree = ET.parse(join(fpath, fname))
    root = tree.getroot()

    qe_version = float(re.findall(r'\d+\.\d+', root.find('HEADER/CREATOR').attrib['VERSION'])[0])

    dftSO = root.find('SPIN/SPIN-ORBIT_CALCULATION').text.replace('\n', '').strip()
    dftSO = True if dftSO == 'T' else False

    species, pseudos = [], []
    alat = float(root.find('CELL/LATTICE_PARAMETER').text)
    nspec = int(root.find('IONS/NUMBER_OF_SPECIES').text)
    natoms = int(root.find('IONS/NUMBER_OF_ATOMS').text)

    for i in range(1, nspec + 1):
        spec_elem = root.find('IONS/SPECIE.%d' % i)
        species.append(spec_elem.find('ATOM_TYPE').text.replace('\n', '').strip())
        pseudos.append(spec_elem.find('PSEUDO').text.replace('\n', '').split()[0])

    mpg = root.find('BRILLOUIN_ZONE/MONKHORST_PACK_OFFSET').attrib
    k1, k2, k3 = int(mpg['k1']), int(mpg['k2']), int(mpg['k3'])

    mpg = root.find('BRILLOUIN_ZONE/MONKHORST_PACK_GRID').attrib
    nk1, nk2, nk3 = int(mpg['nk1']), int(mpg['nk2']), int(mpg['nk3'])

    ecutrho = float(root.find('PLANE_WAVES/RHO_CUTOFF').text.strip())

    a_vectors, b_vectors = [], []
    a_elem = root.find('CELL/DIRECT_LATTICE_VECTORS')
    b_elem = root.find('CELL/RECIPROCAL_LATTICE_VECTORS')
    vec_array = lambda n, e, s: np.array(e.find('%s%d' % (s, n)).text.split(), dtype=float)
    for i in range(1, 4):
        a_vectors.append(vec_array(i, a_elem, 'a'))
        b_vectors.append(vec_array(i, b_elem, 'b'))
    a_vectors = np.array(a_vectors) / alat
    b_vectors = np.array(b_vectors)

    atoms = []
    tau = np.empty((natoms, 3), dtype=float)
    for i in range(natoms):
        latom = root.find('IONS/ATOM.%d' % (i + 1))
        atoms.append(latom.attrib['SPECIES'].strip())
        tau[i, :] = np.array(latom.attrib['tau'].split(), dtype=float)

    insulator = False if root.find('OCCUPATIONS/SMEARING_METHOD').text.strip() == 'T' else True

    if root.find('MAGNETIZATION_INIT').text.strip() == 'T':
        raise NotImplementedError('Two Fermi energies unhandled')

    bs = root.find('BAND_STRUCTURE_INFO')
    nkpnts = int(bs.find('NUMBER_OF_K-POINTS').text.strip())
    nawf = int(bs.find('NUMBER_OF_ATOMIC_WFC').text.strip())
    nbnds = int(bs.find('NUMBER_OF_BANDS').text.strip())
    nelec = int(float(bs.find('NUMBER_OF_ELECTRONS').text.strip()))
    Efermi = float(bs.find('FERMI_ENERGY').text.strip()) * Hart2eV
    if verbose:
        print(f'DFT Fermi energy: {Efermi:.9f} eV')
        print('Monkhorst and Pack grid:', nk1, nk2, nk3, k1, k2, k3)
    lsda = True if root.find('SPIN/LSDA').text.strip() == 'T' else False
    nspin = 2 if lsda else 1

    if rank == 0 and verbose:
        print('Number of kpoints: {0:d}'.format(nkpnts))
        print('Number of electrons: {0:d}'.format(nelec))
        print('Number of bands: {0:d}'.format(nbnds))

    kpnts = np.empty((nkpnts, 3), dtype=float)
    kpnt_weights = np.empty((nkpnts), dtype=float)
    eigs = np.empty((nbnds, nkpnts, nspin), dtype=float)

    ev = root.find('EIGENVALUES')
    data_tags = ['DATAFILE'] if nspin == 1 else ['DATAFILE.1', 'DATAFILE.2']
    for i in range(nkpnts):
        k = ev.find('K-POINT.%d' % (i + 1))
        kpnts[i, :] = np.array(k.find('K-POINT_COORDS').text.split(), dtype=float)
        kpnt_weights[i] = float(k.find('WEIGHT').text)
        for ispin, ftag in enumerate(data_tags):
            efname = k.find(ftag).attrib['iotk_link']
            eroot = ET.parse(join(fpath, efname)).getroot()
            eigs[:, i, ispin] = np.array(eroot.find('EIGENVALUES').text.split(), dtype=float)
    eigs = eigs * Hart2eV - Efermi

    dftMag = False
    if root.find('SPIN/SPIN-ORBIT_DOMAG').text.replace('\n', '').strip() == 'T':
        dftMag = True

    sym_rot, shifts = [], []
    eq_atoms, sym_info, time_rev = [], [], []

    lsyms = root.find('SYMMETRIES')
    nsyms = int(lsyms.find('NUMBER_OF_SYMMETRIES').text)
    for i in range(1, nsyms + 1):
        sym = lsyms.find('SYMM.%d' % i)

        shift_text = sym.find('FRACTIONAL_TRANSLATION').text
        shifts.append([float(v) for v in shift_text.split()])

        eq_atom_text = sym.find('EQUIVALENT_IONS').text
        eq_atoms.append([int(v) for v in eq_atom_text.split()])

        info = sym.find('INFO')
        sym_info.append(info.attrib['NAME'])
        time_rev.append(int(info.attrib['T_REV']))

        rots = []
        for rot in sym.find('ROTATION').text.split('\n'):
            line = rot.split()
            if len(line) != 0:
                rots.append([float(v) for v in line])
        sym_rot.append(rots)

    shifts = np.array(shifts)
    eq_atoms = np.array(eq_atoms) - 1

    sym_rot = np.transpose(np.array(sym_rot), axes=(0, 2, 1))

    sym_info = np.array(sym_info)
    time_rev = np.array(time_rev, dtype=bool)

    # Compute the cell volume
    omega = alat**3 * a_vectors[0, :].dot(np.cross(a_vectors[1, :], a_vectors[2, :]))

    # Add the attributes and arrays to the data controller
    attrs = [
        ('qe_version', qe_version),
        ('alat', alat),
        ('nk1', nk1),
        ('nk2', nk2),
        ('nk3', nk3),
        ('ok1', k1),
        ('ok2', k2),
        ('ok3', k3),
        ('natoms', natoms),
        ('ecutrho', ecutrho),
        ('nawf', nawf),
        ('nbnds', nbnds),
        ('nspin', nspin),
        ('nkpnts', nkpnts),
        ('nelec', nelec),
        ('Efermi', Efermi),
        ('omega', omega),
        ('dftSO', dftSO),
        ('dftMAG', dftMag),
        ('insulator', insulator),
    ]
    for s, v in attrs:
        attr[s] = v

    spec = [(species[i], pseudos[i]) for i in range(len(species))]
    arrys = [
        ('tau', tau),
        ('atoms', atoms),
        ('species', spec),
        ('a_vectors', a_vectors),
        ('b_vectors', b_vectors),
        ('equiv_atom', eq_atoms),
        ('kpnts', kpnts),
        ('kpnts_wght', kpnt_weights),
        ('my_eigsmat', eigs),
        ('sym_rot', sym_rot),
        ('sym_shift', shifts),
        ('sym_info', sym_info),
        ('sym_TR', time_rev),
    ]
    for s, v in arrys:
        arry[s] = v


def parse_qe_atomic_proj(data_controller, fname):
    """Parse the ``atomic_proj.xml`` file produced by Quantum ESPRESSO ``projwfc.x``.

    Parameters
    ----------
    data_controller : DataController
        Object providing ``data_arrays`` and ``data_attributes``.
        Required attributes: ``verbose``, ``save_overlaps``, ``qe_version``.
    fname : str
        Full path to the ``atomic_proj.xml`` file.

    Returns
    -------
    None
        Populates ``data_arrays`` and ``data_attributes`` with projection
        matrices, overlap matrices, eigenvalues, and k-grid weights.
    """

    arry, attr = data_controller.data_dicts()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    verbose = attr['verbose']
    save_overlaps = attr['save_overlaps']

    tree = ET.parse(fname)
    root = tree.getroot()
    qe_version = attr['qe_version']

    elem = root.find('HEADER')
    if qe_version > 6.5:
        header = elem.attrib
        nkpnts = int(header['NUMBER_OF_K-POINTS'])
        nspin = int(header['NUMBER_OF_SPIN_COMPONENTS'])
        nbnds = int(header['NUMBER_OF_BANDS'])
        nawf = int(header['NUMBER_OF_ATOMIC_WFC'])
    else:
        nbnds = int(elem.find('NUMBER_OF_BANDS').text)
        nkpnts = int(elem.find('NUMBER_OF_K-POINTS').text)
        nspin = int(elem.find('NUMBER_OF_SPIN_COMPONENTS').text)
        nawf = int(elem.find('NUMBER_OF_ATOMIC_WFC').text)

    if nspin == 4:
        nspin = 1

    wavefunctions = np.empty((nbnds, nawf, nkpnts, nspin), dtype=complex)
    overlaps = np.empty((nawf, nawf, nkpnts), dtype=complex) if save_overlaps else None

    if qe_version > 6.5:
        elem = root.find('EIGENSTATES')
        ewfc = elem.findall('PROJS')
        for ispin in range(nspin):
            for i in range(nkpnts):
                ik = ispin * nkpnts + i
                for j, proj in enumerate(ewfc[ik].findall('ATOMIC_WFC')):
                    ind = int(proj.attrib['index']) - 1
                    text = [float(v) for v in proj.text.split()]
                    for k in range(len(text) // 2):
                        k2 = 2 * k
                        wavefunctions[k, ind, i, ispin] = complex(text[k2], text[k2 + 1])

        if save_overlaps:
            elem = root.find('OVERLAPS')
            if elem is None:
                if rank == 0 and verbose:
                    print(
                        'WARNING: save_overlaps=True but <OVERLAPS> not found in atomic_proj.xml. Skipping overlaps.'
                    )
                save_overlaps = False
                overlaps = None
            else:
                for i, ovp in enumerate(elem.findall('OVPS')):
                    dim = int(ovp.attrib['dim'])
                    # ispin = int(ovp.attrib['spin']) - 1
                    text = ovp.text.split()
                    for j in range(len(text) // 2):
                        j2 = 2 * j
                        i1 = j // dim
                        i2 = j % dim
                        v1, v2 = float(text[j2]), float(text[j2 + 1])
                        overlaps[i1, i2, i // nspin] = complex(v1, v2)

    else:

        def read_wf(kpnt, i, ispin):
            for j, wf in enumerate(kpnt):
                text = wf.text.replace(',', ' ').split()
                wft = np.array(text, dtype=float).reshape((nbnds, 2))
                wavefunctions[:, j, i, ispin] = wft[:, 0] + 1j * wft[:, 1]

        elem = root.find('PROJECTIONS')
        for i, kpnt in enumerate(elem):
            if nspin == 1:
                read_wf(kpnt, i, 0)
            else:
                for ispin in range(nspin):
                    nele = kpnt.find('SPIN.%d' % (ispin + 1))
                    read_wf(nele, i, ispin)

        if save_overlaps:
            elem = root.find('OVERLAPS')
            for i, kpnt in enumerate(elem):
                for j, ovp in enumerate(kpnt):
                    # ispin = int(ovp.tag.split('.')[1]) - 1
                    text = ovp.text.replace(',', ' ').split()
                    for k in range(len(text) // 2):
                        k0, k1 = k // nbnds, k % nbnds
                        k2 = 2 * k
                        v1, v2 = float(text[k2]), float(text[k2 + 1])
                        overlaps[k0, k1, i // nspin] = complex(v1, v2)

    arrys = [('U', wavefunctions)]
    if save_overlaps:
        arrys += [('Sks', overlaps)]
    for s, v in arrys:
        arry[s] = v
