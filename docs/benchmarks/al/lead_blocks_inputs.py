"""Inputs of the lead-block test of the Landauer benchmark.

Usage: python lead_blocks_inputs.py   (run by run_lead_blocks.sh in <work folder>/lead_blocks)

Writes one folder per cell: Al-H-Al junctions with M ideal Al atoms on each side of the H (the case
alh_junction_landauer has M = 4) and pristine wires of the same length as controls. The geometry at
the H (two displaced Al, H) is that of the case, and the Al spacing is 0.375 alat = 4.5 bohr. Each
folder gets scf.in, nscf.in, the driver of the case (../alh/main.landauer.py) for its prefix and
the pwcond.x inputs. run_lead_blocks.sh runs them.
"""

from pathlib import Path

A = 0.375  # Al spacing, alat (alat = 12 bohr)
TEMPLATE = """ &CONTROL
    calculation='{calc}',
    restart_mode='from_scratch',
    pseudo_dir = './',
    outdir='./',
    prefix='{prefix}'
 /
 &SYSTEM
    ibrav = 6,
    celldm(1) =12.0,
    celldm(3) ={c:.4f},
    nat= {nat},
    ntyp= {ntyp},
    ecutwfc = 18.0,
    occupations='smearing',
    smearing='methfessel-paxton',
    degauss=0.01
{extra} /
 &ELECTRONS
    conv_thr = 1.0e-8
    mixing_beta = 0.3
 /
ATOMIC_SPECIES
 Al 26.98 Al.pbe-rrkj.UPF
{h_species}ATOMIC_POSITIONS (alat)
{positions}
K_POINTS (automatic)
 1 1 {nk} 0 0 {shift}
"""


def write(prefix: str, m: int, hydrogen: bool) -> None:
    """Inputs of the cell ``prefix``: ``m`` ideal Al atoms on each side, with or without the H."""
    left = [('Al', 0.0, 0.375 - A * i) for i in range(m)][::-1]
    if hydrogen:
        middle = [
            ('Al', -0.02779870, 0.75537515),
            ('H', 0.19269012, 0.93750000),
            ('Al', -0.02779870, 1.11962485),
        ]
    else:
        middle = [('Al', 0.0, 0.75), ('Al', 0.0, 1.125)]
    right = [('Al', 0.0, 1.5 + A * i) for i in range(m)]
    atoms = left + middle + right
    n_al = 2 * m + 2
    positions = '\n'.join(f'{s:2s} {x:14.8f}     0.00000000 {z:14.8f}' for s, x, z in atoms)
    # the k density along the wire of the case: 4 (scf) and 8 (nscf) points for 10 Al atoms
    nk_scf, nk_nscf = -(-40 // n_al), max(2, -(-80 // n_al))
    common = dict(
        prefix=prefix,
        c=A * n_al,
        nat=len(atoms),
        ntyp=2 if hydrogen else 1,
        h_species=' H  1.0   H.pbe-van_bm.UPF\n' if hydrogen else '',
        positions=positions,
    )
    folder = Path(prefix)
    folder.mkdir(exist_ok=True)
    (folder / 'scf.in').write_text(
        TEMPLATE.format(calc='scf', extra='', nk=nk_scf, shift=1, **common)
    )
    extra = f'    nosym=.true.\n    noinv=.true.\n    nbnd={6 * n_al}\n'
    (folder / 'nscf.in').write_text(
        TEMPLATE.format(calc='nscf', extra=extra, nk=nk_nscf, shift=0, **common)
    )
    driver = Path('../alh/main.landauer.py').read_text().replace("'alh.save'", f"'{prefix}.save'")
    driver = driver.replace('EIGENCHANNEL_ENERGY = 0.0', 'EIGENCHANNEL_ENERGY = None')
    driver = driver.replace('CURRENT = True', 'CURRENT = False')
    if not hydrogen:
        driver = driver.replace(", os.path.join(HERE, 'H.pbe-van_bm.UPF')", '')
    (folder / 'main.landauer.py').write_text(driver)
    # pwcond.x: the 901 energies of the PAOFLOW grid in four runs side by side
    for i, (start, n) in enumerate(((0, 226), (226, 225), (451, 225), (676, 225))):
        (folder / f'cond{i}.in').write_text(f""" &inputcond
    outdir = './'
    prefixl = 'al5'
    prefixs = '{prefix}'
    tran_file = 'trans.{prefix}.{i}'
    ikind = 1
    energy0 = {2.0 - 0.01 * start:.2f}
    denergy = -0.01
    ewind = 1.0
    epsproj = 1.d-3
 /
    1
    0.0 0.0 1.0
    {n}
""")


for cell, m, hydrogen in (
    ('alh16', 7, True),
    ('alh22', 10, True),
    ('al22', 10, False),
    ('alh30', 14, True),
    ('al30', 14, False),
):
    write(cell, m, hydrogen)
